"""One query as one sandboxed agent session, and what the two agents share.

`Runner(agent, out).ask(query, candidates, video_zip)` answers one query. The query's workspace (workspace.py: the two
images, zoom.py, the prompt and, for the full video, the frames in between) goes into a fresh folder, the agent's CLI
runs on it in the container (harness/sandbox.py), and its model requests go through this run's broker
(harness/broker.py), which holds the API key and caps the requests of one session. The answer is the CLI's own final
output, never a file in the workspace. A rate limit pauses every session of the run until it resets, an upstream
error is asked again after a backoff, and a problem that would fail every query alike stops the run (`Halt`): the key
refused, the sandbox unable to start, three queries in a row that never reached the model, or the harness changed
since the run started.

Each session keeps its trajectory in `<run>/sessions/<query id>/<k>/`: the CLI's raw events (events.jsonl), a
timestamped trace (trace.jsonl), stderr, every view the agent made (views/), the prompt and session.json.

Agent config keys shared by both agents: `timeout_s` (seconds per session, 600 in the paper), `max_model_requests`
(per session, 40 in the paper), `max_views` (8; the staged workflow has its own budgets), `stages` (the staged
workflow's budgets; the paper's are the defaults) and `image` (the container image, default
agentap/harness/agent-tracker.sif).
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

from . import workspace
from .harness import broker as broker_module, sandbox, trace

PACKAGE = Path(__file__).resolve().parent
HARNESS_FILES = ("session.py", "workspace.py", "harness/zoom.py", "harness/prompt_staged.md", "harness/schema.json",
                 "harness/inside.py", "harness/sandbox.py", "harness/broker.py", "harness/trace.py")
TRANSIENT_BACKOFF_S = (60, 300, 900)
MAX_RATE_WAIT_S = 2 * 3600
HALT_AFTER = 3
TRANSIENT_ERROR = re.compile(r"at capacity|overloaded|server.?error|internal.?error|stream disconnected|API Error: 5\d\d|"
                             r"connection error|temporarily unavailable|try again later", re.I)
RATE_LIMIT = re.compile(r"rate.?limit|usage limit|too many requests|hit your (?:\w+\s+)*limit", re.I)
ZOOM_COMMAND = re.compile(r"^(python3?|/usr/\S*python3?)\s+(\./|/opt/work/)?zoom\.py(\s|$)")
SHELL_SYNTAX = re.compile(r"[;&|`$<>()\n]")
_digests, _digest_lock = {}, threading.Lock()


class Halt(RuntimeError):
    """A problem that would fail every query alike: the run stops, and the queries not asked yet stay unasked."""


def api_key(name):
    value = os.environ.get(name)
    if not value:
        raise Halt(f"set {name} in the environment")
    return value


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    path = Path(path)
    info = path.stat()
    key = (str(path.resolve()), info.st_ino, info.st_mtime_ns, info.st_size)
    with _digest_lock:
        if key not in _digests:
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                while chunk := handle.read(1 << 22):
                    digest.update(chunk)
            _digests[key] = digest.hexdigest()
        return _digests[key]


def cli_version(binary, parse):
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    return parse(out) if out else "unknown"


def read_regular(path):
    """The bytes of a regular file, refusing a symbolic link or anything else the agent could have put in its place."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{path} is not a regular file")
        with os.fdopen(fd, "rb") as handle:
            fd = None
            return handle.read()
    finally:
        if fd is not None:
            os.close(fd)


def unwrap(command):
    """`/bin/bash -lc 'python3 zoom.py marks'` -> `python3 zoom.py marks`."""
    try:
        words = shlex.split(command)
    except ValueError:
        return command
    if len(words) == 3 and words[0].endswith(("bash", "sh", "zsh")) and words[1] in ("-lc", "-c"):
        return words[2].strip()
    return command


def new_commands():
    return {"run": 0, "failed": 0, "other": 0, "other_examples": []}


def count_command(commands, command, failed):
    """Count a shell command; `other` counts those that are not a plain `python3 zoom.py ...`."""
    commands["run"] += 1
    commands["failed"] += bool(failed)
    command = unwrap(command)
    if not ZOOM_COMMAND.match(command) or SHELL_SYNTAX.search(command):
        commands["other"] += 1
        if len(commands["other_examples"]) < 5:
            commands["other_examples"].append(command[:160])


class Agent:
    """What one agent CLI adds to the shared session. agents/codex.py and agents/claude_code.py implement it."""

    name = "agent"
    title = "the agent"

    def __init__(self, config):
        self.config = config
        self.image = Path(config.get("image") or sandbox.IMAGE)

    def setup(self):
        """Find the CLI and check its version: {"version", "binary": {name: sha256}}."""
        raise NotImplementedError

    def protocol(self):
        """The broker's Protocol for this agent's endpoint (it reads the API key)."""
        raise NotImplementedError

    def policy(self):
        """(models, effort) the broker allows."""
        raise NotImplementedError

    def prepare(self, work):
        """Anything the CLI needs in the workspace besides what workspace.build writes."""

    def command(self, work, socket_dir, names, protected, check=False):
        """argv of the session in the container; with check, of `python3 zoom.py info` in the same container."""
        raise NotImplementedError

    def stdin(self, prompt, names, images):
        return prompt

    def summarize(self, lines):
        """{"usage", "errors", "commands", "produced" (bool), "answer" (str), "extra" (dict)} from the CLI's events."""
        raise NotImplementedError


def classify(summary, stats, text, timed_out=False):
    """Why a session ended: answer, refused (the key), rate_limit, transient (an upstream error), never_reached (the
    model produced nothing) or no_answer. A provider status counts only as the last one the broker forwarded: a 429
    or 5xx the CLI recovered from says nothing about how the session ended. A session that ran out of time while the
    provider was answering timed out on its own and is not asked again as if the provider had failed."""
    stats = stats or {}
    last = stats.get("last_status")
    statuses = {last: 1} if last else stats.get("statuses", {})
    if text:
        return "answer"
    if {"401", "403"} & set(statuses):
        return "refused"
    stalled = timed_out and last in (None, "200")
    if not stalled and ("429" in statuses or any(RATE_LIMIT.search(e) for e in summary["errors"])):
        return "rate_limit"
    if not stalled and (any(TRANSIENT_ERROR.search(e) for e in summary["errors"])
                        or any(c.startswith("5") for c in statuses) or str(summary.get("status", "")).startswith("5")):
        return "transient"
    return "no_answer" if summary["produced"] else "never_reached"


def _total(usages):
    total = {}
    for usage in usages:
        for key, value in (usage or {}).items():
            total[key] = total.get(key, 0) + (value or 0)
    return total


def _folder_name(query_id):
    name = re.sub(r"[^A-Za-z0-9._-]+", "__", query_id)
    return name if name not in ("", ".", "..") else "query"


class Runner:
    """One run of an agent: its broker, the preflight, the pause after a rate limit, and the halt."""

    def __init__(self, agent, out, workdir_root=None):
        self.agent, self.out = agent, Path(out)
        self.workdir_root = workdir_root or os.environ.get("TMPDIR")
        self.lock = threading.Lock()
        self.halted, self.misses, self.paused_until, self.preflight = None, 0, 0.0, False
        self.out.mkdir(parents=True, exist_ok=True)
        setup = agent.setup()
        own = sys.modules[type(agent).__module__].__file__          # the agent's own module
        if not agent.image.is_file():
            raise Halt(f"no container image {agent.image}; build it with `bash agentap/harness/build_sif.sh`")
        self.harness = {"agent": agent.name, "version": setup["version"], "binary": setup["binary"],
                        "image": {agent.image.name: file_digest(agent.image)},
                        "files": {**{name: file_digest(PACKAGE / name) for name in HARNESS_FILES},
                                  f"agents/{Path(own).name}": file_digest(own)}}
        self._check_harness()
        self.broker = broker_module.start(agent.protocol(), "agentap-")
        self.broker.log_path = self.out / "broker.jsonl"

    def _check_harness(self):
        """A run keeps one harness: a resumed run refuses another CLI, image or harness file, which would mix two
        versions in one result."""
        path = self.out / "harness.json"
        if path.is_file():
            stored = json.loads(path.read_text())
            changed = sorted(k for k in set(stored) | set(self.harness) if k != "at" and stored.get(k) != self.harness.get(k))
            if changed:
                raise Halt(f"the harness changed since this run started ({', '.join(changed)}); use a new run folder")
        else:
            path.write_text(json.dumps({**self.harness, "at": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")

    def close(self):
        self.broker.close()

    def halt(self, reason):
        with self.lock:
            self.halted = self.halted or reason
        raise Halt(self.halted)

    def _wait_if_paused(self):
        while True:
            with self.lock:
                left = self.paused_until - time.time()
            if left <= 0:
                return
            time.sleep(min(30.0, left))

    def ask(self, query, task, candidates=None, video_zip=None):
        """Answer one query: {"id", "text", "usage", "seconds", "sessions", "receipt"} and "answer_text" when the
        agent answered, or "error". Raises Halt when the run has to stop."""
        record = {"id": query["id"], "started_at": datetime.now(timezone.utc).isoformat(), "sessions": []}
        started, rate_waited, transient = time.monotonic(), 0.0, 0
        while True:
            if self.halted:
                raise Halt(self.halted)
            self._wait_if_paused()
            brief, text = self._session(query, task, candidates, video_zip, record)
            record["sessions"].append(brief)
            outcome = brief["outcome"]
            if outcome == "answer":
                record["text"] = text
                break
            if outcome == "refused":
                self.halt(f"the provider refused the API key (401/403); see {brief['folder']}")
            if outcome == "rate_limit":
                wait = brief.get("reset_in_s") or 60.0 * 2 ** min(len(record["sessions"]) - 1, 4)
                wait = min(max(float(wait), 30.0), 900.0)
                if rate_waited + wait > MAX_RATE_WAIT_S:
                    self.halt(f"the rate limit did not clear after {rate_waited / 3600:.1f} h")
                rate_waited += wait
                with self.lock:                  # a rate limit is the key's, not the query's: every session waits
                    self.paused_until = max(self.paused_until, time.time() + wait)
                continue
            if outcome == "transient" and transient < len(TRANSIENT_BACKOFF_S):
                time.sleep(TRANSIENT_BACKOFF_S[transient])
                transient += 1
                continue
            if outcome == "never_reached":
                with self.lock:
                    self.misses += 1
                    misses = self.misses
                if misses >= HALT_AFTER:
                    self.halt(f"{misses} queries in a row never reached the model; last: {brief['errors'][:2]} "
                              f"(see {brief['folder']})")
            record["error"] = f"{outcome}: {brief['errors'][:2]}" if brief["errors"] else outcome
            break
        if record.get("text"):
            with self.lock:
                self.misses = 0
        record["usage"] = _total(s.get("usage") for s in record["sessions"])
        record["seconds"] = round(time.monotonic() - started, 1)
        return record

    def _session(self, query, task, candidates, video_zip, record):
        """One session: its workspace, the CLI in the container with a broker socket, and how it ended."""
        config = self.agent.config
        index = len(record["sessions"]) + 1
        query_folder = self.out / "sessions" / _folder_name(query["id"])
        query_folder.mkdir(parents=True, exist_ok=True)
        while (query_folder / str(index)).exists():      # an earlier start of this query kept its sessions
            index += 1
        private = query_folder / str(index)
        private.mkdir()
        root = Path(tempfile.mkdtemp(prefix="agentap-", dir=self.workdir_root))
        work = root / "work"
        brief = {"folder": str(private.relative_to(self.out)), "outcome": "error", "errors": []}
        try:
            try:
                names, prompt, receipt = workspace.build(
                    work, query, task, self.agent.name, candidates, video_zip, int(config.get("max_views", 8)),
                    config.get("stages"))
                (work / ".tmp").mkdir()
                self.agent.prepare(work)
                images = [(("image/png" if n.endswith(".png") else "image/jpeg"), (work / n).read_bytes()) for n in names]
                (private / "prompt.txt").write_text(prompt)
            except Exception as error:
                self.halt(f"the workspace could not be built: {type(error).__name__}: {error}")
            protected = [*names, "zoom.py", *([workspace.ARCHIVE] if video_zip is not None else [])]
            session = {"query": query["id"], "session": index, "agent": self.agent.name,
                       "model": config["model"], "started_at": datetime.now(timezone.utc).isoformat(),
                       "inputs": receipt}
            (private / "session.json").write_text(json.dumps(session, indent=2) + "\n")
            begun = time.monotonic()
            models, effort = self.agent.policy()
            with self.broker.session(query["id"][:120], models, effort,
                                     int(config.get("max_model_requests", 40))) as endpoint:
                self._preflight(work, endpoint.directory, names, protected)
                argv = self.agent.command(work, endpoint.directory, names, protected)
                try:
                    captured = trace.run_capture(argv, self.agent.stdin(prompt, names, images),
                                                 sandbox.host_environment(), private, work,
                                                 timeout_s=float(config.get("timeout_s", 600)))
                except OSError as error:
                    self.halt(f"the sandbox could not start: {error}")
                stats = endpoint.snapshot()
            summary = self.agent.summarize(captured["lines"])
            text = (summary.get("answer") or "").strip()
            outcome = classify(summary, stats, text, captured["timed_out"])
            changed = [name for name in protected
                       if not _intact(work / name, receipt, name)]
            if changed and outcome == "answer":
                outcome, text = "inputs_changed", ""
            usage = summary["usage"] if any(summary["usage"].values()) else {}
            brief.update(outcome=outcome, seconds=round(time.monotonic() - begun, 1), usage=usage,
                         exit_code=captured["returncode"], timed_out=captured["timed_out"],
                         commands=summary["commands"], errors=summary["errors"][:5], broker=stats,
                         views=len(list((private / "views").glob("*.png"))) if (private / "views").is_dir() else 0,
                         **({"reset_in_s": stats["reset_in_s"]} if stats.get("reset_in_s") else {}),
                         **summary.get("extra", {}))
            if captured["save_errors"]:
                brief["save_errors"] = captured["save_errors"][:5]
            (private / "final.json").write_text(text)
            session.update(brief, final=text, finished_at=datetime.now(timezone.utc).isoformat())
            (private / "session.json").write_text(json.dumps(session, indent=2) + "\n")
            record["receipt"] = receipt
            return brief, text
        finally:
            shutil.rmtree(root, ignore_errors=True)           # removes links, never follows them

    def _preflight(self, work, socket_dir, names, protected):
        """Once per run, before the first session: the container starts and the tool reads both images."""
        with self.lock:
            if self.preflight:
                return
            argv = self.agent.command(work, socket_dir, names, protected, check=True)
            result = subprocess.run(argv, capture_output=True, text=True, timeout=300, env=sandbox.host_environment())
            if result.returncode != 0 or result.stdout.count('"image"') < 2:
                self.halted = (f"the sandbox failed its preflight (exit {result.returncode}): "
                               f"{(result.stderr or result.stdout).strip()[-600:]}")
                raise Halt(self.halted)
            self.preflight = True


def _intact(path, receipt, name):
    """Whether a read-only input is still the file the workspace wrote."""
    expected = None
    for role in ("reference", "target"):
        if receipt[role]["file"] == name:
            expected = receipt[role]["sha256"]
    if name == "zoom.py":
        expected = receipt["zoom_sha256"]
    if expected is None:                      # the frame archive: mounted read-only, not hashed again
        return path.is_file()
    try:
        return sha256(read_regular(path)) == expected
    except (OSError, ValueError):
        return False
