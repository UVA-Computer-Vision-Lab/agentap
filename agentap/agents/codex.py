"""The Codex agent: one `codex exec` session per query in the container (harness/sandbox.py). Its model requests go
through the host broker to an OpenAI Responses endpoint, which holds the API key.

Agent config keys (configs/agents/*.yaml with `agent: codex`):

    model                 the model name the endpoint knows
    base_url              https://api.openai.com/v1, another Responses endpoint, or a vLLM server on this host
                          (http://127.0.0.1:<port>/v1)
    api_key_env           the variable that holds the key; null for a local server without one
    reasoning_effort      Codex's model_reasoning_effort (high in the paper)
    codex_bin             the native Codex binary (default: `codex` on PATH)
    codex_version         the run refuses a Codex of another version (0.160.1 in the paper)
    timeout_s, max_model_requests, max_views, image: see session.py

With a key, the broker forwards Codex's Responses body as it is, after its checks. Without one (a local vLLM server),
it also folds Codex's developer messages into `instructions`, drops `text` (Codex's --output-schema, which vLLM would
apply to every turn, tool calls included) and keeps only the shell and view_image tools.
"""
import json
import os
from pathlib import Path
import shutil
import time
from urllib.parse import urlsplit
from uuid import UUID

from ..harness import sandbox
from ..harness.broker import MAX_BODY, PolicyError, Protocol, check_content
from ..harness.sandbox import MODEL_PORT, SCHEMA, WORK
from .. import session

RELEASE, HOME = "/opt/codex", "/opt/codex-home"
MODEL_TOKEN = "local-broker-holds-no-provider-secret"
# Features that would let the agent reach beyond the two images: the ChatGPT apps (connected accounts) and plugins.
FEATURES_OFF = ("apps", "plugins", "remote_plugin", "tool_suggest", "skill_mcp_dependency_install")
LOCAL_HOSTS = ("127.0.0.1", "localhost")

# The broker's body policy.
ALLOWED_FIELDS = {"model", "instructions", "input", "tools", "tool_choice", "parallel_tool_calls", "stream", "store",
                  "reasoning", "text", "include", "prompt_cache_key", "max_output_tokens", "temperature", "top_p",
                  "truncation", "client_metadata", "service_tier", "metadata", "safety_identifier",
                  "prompt_cache_retention"}
DROPPED_FIELDS = ("client_metadata", "service_tier", "metadata", "safety_identifier", "prompt_cache_retention")
LOCAL_TOOLS = {"exec_command", "write_stdin", "view_image"}
LOCAL_DROPPED = ("prompt_cache_key", "include", "text", "truncation")


def _tools(tools):
    if not isinstance(tools, list):
        raise PolicyError("tools must be a list")
    for tool in tools:
        kind = tool.get("type") if isinstance(tool, dict) else None
        if kind == "namespace":
            _tools(tool.get("tools", []))
        elif kind not in {"function", "custom"}:
            raise PolicyError(f"server-side tool: {kind}")


def validate(path, raw, policy=None):
    """The body to forward, or PolicyError. policy: {"models": set, "effort": str or None}."""
    if not 0 < len(raw) <= MAX_BODY:
        raise PolicyError("body size")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise PolicyError("body must be an object")
    extra = set(data) - ALLOWED_FIELDS
    if extra:
        raise PolicyError("unsupported fields: " + ",".join(sorted(extra)))
    for field in DROPPED_FIELDS:
        data.pop(field, None)
    _tools(data.get("tools", []))
    check_content(data.get("input"))
    check_content(data.get("instructions"))
    if not isinstance(data.get("model"), str) or not data["model"]:
        raise PolicyError("model required")
    if policy:
        if data["model"] not in policy["models"]:
            raise PolicyError(f"model {data['model']!r} is not this run's")
        effort = (data.get("reasoning") or {}).get("effort")
        if policy.get("effort") and effort not in (None, policy["effort"]):
            raise PolicyError(f"reasoning effort {effort!r} is not this run's")
    data["store"] = False
    if not path.endswith("/compact"):
        data["stream"] = True
    return data


def validate_local(path, raw, policy=None):
    """validate(), then what a chat-template model behind vLLM's /v1/responses cannot take as it is."""
    data = validate(path, raw, policy)
    developer, kept = [], []
    for item in data.get("input") or []:
        if isinstance(item, dict) and item.get("type", "message") == "message" and item.get("role") == "developer":
            content = item.get("content")
            parts = [content] if isinstance(content, str) else \
                [part.get("text", "") for part in content or [] if isinstance(part, dict)]
            developer.append("\n\n".join(p for p in parts if p))
        else:
            kept.append(item)
    if isinstance(data.get("input"), list):
        data["input"] = kept
    if developer:
        data["instructions"] = "\n\n".join([data.get("instructions") or "", *developer]).strip()
    data["tools"] = [tool for tool in data.get("tools", [])
                     if tool.get("type") == "function" and tool.get("name") in LOCAL_TOOLS]
    for field in LOCAL_DROPPED:
        data.pop(field, None)
    return data


def reset_seconds(body, retry_after=None):
    """Seconds until a rate limit resets, from a 429 reply, or None."""
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if isinstance(data, dict):
        for scope in (data.get("error") if isinstance(data.get("error"), dict) else {}, data):
            if isinstance(scope.get("resets_in_seconds"), (int, float)):
                return float(scope["resets_in_seconds"])
            if isinstance(scope.get("resets_at"), (int, float)):
                return max(0.0, float(scope["resets_at"]) - time.time())
    return float(retry_after) if retry_after and retry_after.isdigit() else None


class ResponsesProtocol(Protocol):
    """POST /v1/responses (and /v1/responses/compact, with a key) forwarded to `base_url`."""

    def __init__(self, base_url, api_key_env):
        url = urlsplit(base_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError(f"base_url must be an http(s) URL, not {base_url}")
        if url.scheme == "http" and url.hostname not in LOCAL_HOSTS:
            raise ValueError(f"plain http only to a server on this host, not {base_url}")
        tls = url.scheme == "https"
        self.upstream = {"host": url.hostname, "port": url.port or (443 if tls else 80), "tls": tls}
        self.prefix = url.path.rstrip("/")
        self.local = not api_key_env
        self.headers = {} if self.local else {"Authorization": "Bearer " + session.api_key(api_key_env)}

    def route(self, path):
        if path == "/v1/responses":
            return self.prefix + "/responses"
        if path == "/v1/responses/compact" and not self.local:      # vLLM has no compaction endpoint
            return self.prefix + "/responses/compact"
        return None

    def validate(self, path, raw, policy):
        return (validate_local if self.local else validate)(path, raw, policy)

    def client_headers(self, headers):
        forwarded = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        ids = headers.get_all("session-id", []) or headers.get_all("session_id", [])
        if ids:                                # the only client header forwarded, and only as a UUID
            if len(ids) != 1 or str(UUID(ids[0])) != ids[0].lower():
                raise PolicyError("one UUID session-id")
            forwarded["session-id"] = ids[0]
        return forwarded

    def auth_headers(self):
        return self.headers

    def reset_seconds(self, body, response):
        return reset_seconds(body, response.getheader("retry-after"))


def codex_binary(explicit=None):
    found = explicit or shutil.which("codex")
    if not found:
        raise FileNotFoundError("codex is not on PATH; install the Codex CLI or set codex_bin in the agent config")
    path = Path(os.path.realpath(os.path.expanduser(found)))
    with open(path, "rb") as handle:
        if handle.read(4) != b"\x7fELF":
            raise ValueError(f"{path} is not the native Codex binary (a Node.js wrapper cannot run in the container); "
                             "set codex_bin to the binary itself")
    return path


def release_folder(codex_bin):
    """The standalone release that holds codex (<release>/bin/codex beside codex-package.json), or None."""
    folder = codex_bin.parent.parent if codex_bin.parent.name == "bin" else codex_bin.parent
    return folder if (folder / "codex-package.json").is_file() else None


class CodexAgent(session.Agent):
    name, title = "codex", "Codex"

    def setup(self):
        self.binary = codex_binary(self.config.get("codex_bin"))
        version = session.cli_version(self.binary, lambda out: out.split()[-1])
        wanted = self.config.get("codex_version")
        if wanted and version != str(wanted):
            raise RuntimeError(f"Codex {version} is installed but the agent config pins {wanted}")
        release = release_folder(self.binary)
        if release:                            # the whole release, read-only: its rg and helpers come along
            self.mounts = [(release, RELEASE)]
            self.inside = f"{RELEASE}/{self.binary.relative_to(release)}"
        else:
            self.mounts = [(self.binary, f"{RELEASE}/bin/codex")]
            self.inside = f"{RELEASE}/bin/codex"
        return {"version": version, "binary": {self.binary.name: session.file_digest(self.binary)}}

    def protocol(self):
        return ResponsesProtocol(self.config["base_url"], self.config.get("api_key_env"))

    def policy(self):
        return {self.config["model"]}, self.config.get("reasoning_effort", "high")

    def command(self, work, socket_dir, names, protected, check=False):
        environment = {"PATH": f"{RELEASE}/bin:{RELEASE}/codex-path:/usr/local/bin:/usr/bin:/bin", "HOME": WORK,
                       "CODEX_HOME": HOME, "TMPDIR": f"{WORK}/.tmp", "LANG": "C.UTF-8", "TERM": "dumb",
                       "HARNESS_MODEL_TOKEN": MODEL_TOKEN}
        if check:
            inner = ["python3", f"{WORK}/zoom.py", "info"]
        else:
            effort = self.config.get("reasoning_effort", "high")
            inner = [self.inside, "exec", "-i", f"{WORK}/{names[0]}", "-i", f"{WORK}/{names[1]}",
                     "-m", self.config["model"], "-c", f'model_reasoning_effort="{effort}"',
                     "-c", 'web_search="disabled"', "-c", "tools.web_search=false",
                     "-c", "check_for_update_on_startup=false"]
            for feature in FEATURES_OFF:
                inner += ["--disable", feature]
            inner += ["--ephemeral", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
                      "--output-schema", SCHEMA,
                      # Inside the container, the container is the sandbox: Codex's own bwrap cannot mount there.
                      "--dangerously-bypass-approvals-and-sandbox"]
            # Every model request goes to the relay port, with an inert token; the broker adds the key.
            provider = {"model_provider": '"harness"', "model_providers.harness.name": '"agentap broker"',
                        "model_providers.harness.base_url": f'"http://127.0.0.1:{MODEL_PORT}/v1"',
                        "model_providers.harness.wire_api": '"responses"',
                        "model_providers.harness.env_key": '"HARNESS_MODEL_TOKEN"',
                        "model_providers.harness.supports_websockets": "false",
                        "features.responses_websockets": "false", "features.responses_websockets_v2": "false"}
            for key, value in provider.items():
                inner += ["-c", f"{key}={value}"]
            inner += ["--json", "-"]
        return sandbox.apptainer_command(work, self.image, socket_dir, self.mounts, environment, inner, protected)

    def summarize(self, lines):
        """Turns, tool use and token usage from `codex exec --json` events; the answer is the last agent message of
        the last completed turn."""
        items, usage, errors, turns, message, answer = {}, {}, [], 0, "", ""
        commands = session.new_commands()
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type", "")
            if kind == "turn.started":
                message = ""
            elif kind == "turn.completed":
                turns += 1
                answer = message
                for key, value in (event.get("usage") or {}).items():
                    if isinstance(value, (int, float)):
                        usage[key] = usage.get(key, 0) + value
            elif kind == "item.completed":
                item = event.get("item") or {}
                items[item.get("type", "unknown")] = items.get(item.get("type", "unknown"), 0) + 1
                if item.get("type") == "agent_message":
                    message = item.get("text") or ""
                elif item.get("type") == "error":
                    errors.append(item.get("message", "")[:300])
                elif item.get("type") == "command_execution":
                    session.count_command(commands, item.get("command") or "", item.get("exit_code") not in (0, None))
            elif kind in ("error", "turn.failed"):
                answer = "" if kind == "turn.failed" else answer
                errors.append(str(event.get("message") or (event.get("error") or {}).get("message") or kind)[:300])
        return {"usage": {"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0),
                          "reasoning_tokens": usage.get("reasoning_output_tokens", 0),
                          "cached_input_tokens": usage.get("cached_input_tokens", 0)},
                "errors": errors, "commands": commands,
                # The model produced something: a 200 can still carry only an error, so this is output, not a status.
                "produced": bool(usage) or turns > 0 or any(kind != "error" for kind in items), "answer": answer,
                "extra": {"turns": turns, "items": items}}
