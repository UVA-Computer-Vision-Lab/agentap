"""The Claude Code agent: one `claude -p` session per query in the container (harness/sandbox.py). Its tools are Bash
(to run zoom.py) and Read (Claude Code's way to look at an image). Its model requests go through the host broker to
an Anthropic Messages endpoint, which holds the API key.

Agent config keys (configs/agents/*.yaml with `agent: claude_code`):

    model                 the model name the endpoint knows
    base_url              https://api.anthropic.com, another Messages endpoint (Tinker's, for Inkling 2), or a vLLM
                          server on this host (http://127.0.0.1:<port>)
    api_key_env           the variable that holds the key; null for a local server without one
    auth                  x-api-key (Anthropic's API, the default there) or bearer (other endpoints, the default there)
    effort                Claude Code's --effort (high in the paper)
    claude_bin            the Claude Code binary (default: `claude` on PATH)
    claude_version        the run refuses a Claude Code of another version
    timeout_s, max_model_requests, max_views, image: see session.py
"""
import base64
import json
import math
import os
from pathlib import Path
import re
import shutil
from urllib.parse import urlsplit

from ..harness import sandbox
from ..harness.broker import MAX_BODY, PolicyError, Protocol, check_content
from ..harness.sandbox import MODEL_PORT, WORK
from .. import session

CLAUDE = "/opt/claude/claude"
MODEL_KEY = "local-broker-holds-no-provider-secret"
LOCAL_HOSTS = ("127.0.0.1", "localhost")

# The broker's body policy.
ROUTES = {"/v1/messages", "/v1/messages?beta=true", "/v1/messages/count_tokens", "/v1/messages/count_tokens?beta=true"}
ALLOWED_FIELDS = {"model", "messages", "system", "tools", "tool_choice", "max_tokens", "stream", "temperature", "top_p",
                  "top_k", "thinking", "output_config", "metadata", "stop_sequences", "service_tier",
                  "context_management"}
DROPPED_FIELDS = ("service_tier",)
TOOL_FIELDS = {"type", "name", "description", "input_schema", "cache_control", "defer_loading", "strict",
               "input_examples", "eager_input_streaming"}
CONTEXT_EDITS = {"clear_thinking_20251015", "clear_tool_uses_20250919"}
BETA = re.compile(r"^[a-z0-9-]{3,64}$")
CLIENT_HEADERS = {"anthropic-version": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
                  "user-agent": re.compile(r"^claude-cli/[\w.() ,;:/-]{1,120}$"),
                  "x-app": re.compile(r"^cli$")}


def validate(path, raw, policy=None):
    """The body to forward, or PolicyError. policy: {"models": set, "effort": str or None}."""
    if path not in ROUTES:
        raise PolicyError("endpoint forbidden")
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
    tools = data.get("tools", [])
    if not isinstance(tools, list):
        raise PolicyError("tools must be a list")
    for tool in tools:
        # Server-side tools (web search, code execution, ...) carry a type; Claude Code's own tools are custom.
        if not isinstance(tool, dict) or tool.get("type", "custom") != "custom" or set(tool) - TOOL_FIELDS:
            raise PolicyError("only custom tools")
    check_content(data.get("messages"))
    check_content(data.get("system"))
    context = data.get("context_management", {})
    if not isinstance(context, dict) or set(context) - {"edits"}:
        raise PolicyError("unsupported context management")
    for edit in context.get("edits", []):
        if not isinstance(edit, dict) or edit.get("type") not in CONTEXT_EDITS:
            raise PolicyError("unsupported context operation")
    if not isinstance(data.get("model"), str) or not data["model"]:
        raise PolicyError("model required")
    if policy:
        if data["model"] not in policy["models"]:
            raise PolicyError(f"model {data['model']!r} is not this run's")
        effort = (data.get("output_config") or {}).get("effort")
        if policy.get("effort") and effort not in (None, policy["effort"]):
            raise PolicyError(f"effort {effort!r} is not this run's")
    return data


class MessagesProtocol(Protocol):
    """POST /v1/messages and /v1/messages/count_tokens forwarded under `base_url`."""
    response_headers = ("Content-Type", "request-id", "retry-after")

    def __init__(self, base_url, api_key_env, auth=None):
        url = urlsplit(base_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError(f"base_url must be an http(s) URL, not {base_url}")
        if url.scheme == "http" and url.hostname not in LOCAL_HOSTS:
            raise ValueError(f"plain http only to a server on this host, not {base_url}")
        tls = url.scheme == "https"
        self.upstream = {"host": url.hostname, "port": url.port or (443 if tls else 80), "tls": tls}
        prefix = url.path.rstrip("/")
        self.prefix = prefix[:-3] if prefix.endswith("/v1") else prefix      # ROUTES start with /v1
        self.anthropic = url.hostname == "api.anthropic.com"
        auth = auth or ("x-api-key" if self.anthropic else "bearer")
        if auth not in ("x-api-key", "bearer"):
            raise ValueError(f"auth must be x-api-key or bearer, not {auth}")
        key = session.api_key(api_key_env) if api_key_env else None
        self.headers = {} if key is None else {"x-api-key": key} if auth == "x-api-key" else \
            {"Authorization": "Bearer " + key}

    def route(self, path):
        return self.prefix + path if path in ROUTES else None

    def validate(self, path, raw, policy):
        return validate(path, raw, policy)

    def client_headers(self, headers):
        forwarded = {"Content-Type": "application/json", "Accept": (headers.get("Accept") or "application/json")[:100]}
        for name, pattern in CLIENT_HEADERS.items():         # the client's own identity, never its credentials
            value = headers.get(name)
            if value and pattern.match(value):
                forwarded[name] = value
        if self.anthropic:                     # other endpoints may refuse betas they do not know
            betas = [b.strip() for b in (headers.get("anthropic-beta") or "").split(",") if BETA.match(b.strip())]
            if betas:
                forwarded["anthropic-beta"] = ",".join(betas)
        forwarded.setdefault("anthropic-version", "2023-06-01")
        return forwarded

    def auth_headers(self):
        return self.headers

    def reset_seconds(self, body, response):
        retry = response.getheader("retry-after")
        return float(retry) if retry and retry.isdigit() else None


def claude_binary(explicit=None):
    """The real executable behind `claude` (the installer links it to a versioned single binary)."""
    found = explicit or shutil.which("claude")
    if not found:
        raise FileNotFoundError("claude is not on PATH; install Claude Code or set claude_bin in the agent config")
    path = Path(os.path.realpath(os.path.expanduser(found)))
    with open(path, "rb") as handle:
        if handle.read(4) != b"\x7fELF":
            raise ValueError(f"{path} is not Claude Code's native binary (a Node.js install cannot run in the "
                             "container); install it with the native installer or set claude_bin to the binary")
    return path


def _usage_counters(value):
    if not isinstance(value, dict):
        return {}
    counters = {key: value.get(key) for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                                               "cache_read_input_tokens")}
    details = value.get("output_tokens_details")
    counters["reasoning_tokens"] = details.get("thinking_tokens") if isinstance(details, dict) else None
    valid = {}
    for key, count in counters.items():
        if isinstance(count, bool) or not isinstance(count, (int, float)):
            continue
        try:
            if count >= 0 and math.isfinite(count):
                valid[key] = count
        except OverflowError:
            pass
    return valid


def summarize_usage(events):
    """Session totals: the terminal result's counters, or the assistant messages' when it has none. One provider
    message can appear as several events with cumulative counters, so each message keeps its maxima."""
    messages, aliases, terminal = {}, {}, {}
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        if event.get("type") == "result":
            terminal.update(_usage_counters(event.get("usage")))
            continue
        message = event.get("message")
        if event.get("type") != "assistant" or not isinstance(message, dict) or message.get("model") == "<synthetic>":
            continue
        identifiers = [(kind, value) for kind, value in (("message", message.get("id")), ("uuid", event.get("uuid")))
                       if isinstance(value, str) and value]
        known = [aliases[key] for key in identifiers if key in aliases]
        identity = known[0] if known else identifiers[0] if identifiers else ("anonymous", index)
        counters = messages.setdefault(identity, {})
        for previous in set(known) - {identity}:
            for key, value in messages.pop(previous).items():
                counters[key] = max(counters.get(key, 0), value)
            for key, value in list(aliases.items()):
                if value == previous:
                    aliases[key] = identity
        for key in identifiers:
            aliases[key] = identity
        for key, value in _usage_counters(message.get("usage")).items():
            counters[key] = max(counters.get(key, 0), value)
    usage = {}
    for counters in messages.values():
        for key, value in counters.items():
            usage[key] = usage.get(key, 0) + value
    usage.update(terminal)
    return {"input_tokens": usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
                            + usage.get("cache_read_input_tokens", 0),
            "cached_input_tokens": usage.get("cache_read_input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0), "reasoning_tokens": usage.get("reasoning_tokens", 0)}


class ClaudeCodeAgent(session.Agent):
    name, title = "claude_code", "Claude Code"

    def setup(self):
        self.binary = claude_binary(self.config.get("claude_bin"))
        version = session.cli_version(self.binary, lambda out: out.split()[0])
        wanted = self.config.get("claude_version")
        if wanted and version != str(wanted):
            raise RuntimeError(f"Claude Code {version} is installed but the agent config pins {wanted}")
        return {"version": version, "binary": {self.binary.name: session.file_digest(self.binary)}}

    def protocol(self):
        return MessagesProtocol(self.config["base_url"], self.config.get("api_key_env"), self.config.get("auth"))

    def policy(self):
        return {self.config["model"]}, self.config.get("effort")

    def prepare(self, work):
        (work / ".claude-home").mkdir()

    def command(self, work, socket_dir, names, protected, check=False):
        environment = {"PATH": "/opt/claude:/usr/local/bin:/usr/bin:/bin", "HOME": WORK, "TMPDIR": f"{WORK}/.tmp",
                       "LANG": "C.UTF-8", "TERM": "dumb", "CLAUDE_CONFIG_DIR": f"{WORK}/.claude-home",
                       "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{MODEL_PORT}", "ANTHROPIC_API_KEY": MODEL_KEY,
                       "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
                       "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}
        if check:
            inner = ["python3", f"{WORK}/zoom.py", "info"]
        else:
            schema = json.loads((sandbox.HERE / "schema.json").read_text())
            inner = [CLAUDE, "-p", "--bare", "--input-format", "stream-json", "--output-format", "stream-json",
                     "--verbose", "--model", self.config["model"], "--tools", "Bash,Read",
                     "--dangerously-skip-permissions", "--no-session-persistence", "--strict-mcp-config",
                     "--json-schema", json.dumps(schema)]
            if self.config.get("effort"):
                inner += ["--effort", str(self.config["effort"])]
        return sandbox.apptainer_command(work, self.image, socket_dir, [(self.binary, CLAUDE)], environment, inner,
                                         protected)

    def stdin(self, prompt, names, images):
        """The stream-json user message: the instructions, then each image after its file name."""
        content = [{"type": "text", "text": prompt}]
        for label, name, (mime, data) in zip(("IMAGE 1", "IMAGE 2"), names, images):
            content += [{"type": "text", "text": f"{label} ({name}):"},
                        {"type": "image", "source": {"type": "base64", "media_type": mime,
                                                     "data": base64.b64encode(data).decode()}}]
        return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"

    def summarize(self, lines):
        """Tool use, the structured answer and its usage from `claude -p --output-format stream-json` events."""
        tools, commands, reads = {}, session.new_commands(), 0
        pending, result, assistant, events = {}, {}, 0, []
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            events.append(event)
            kind = event.get("type")
            if kind == "assistant":
                message = event.get("message") or {}
                if message.get("model") != "<synthetic>":          # Claude Code writes errors as synthetic messages
                    assistant += 1
                for block in message.get("content") or []:
                    if not isinstance(block, dict) or block.get("type") != "tool_use":
                        continue
                    name, args = block.get("name", "?"), block.get("input") or {}
                    tools[name] = tools.get(name, 0) + 1
                    pending[block.get("id")] = (name, str(args.get("command", "")))
                    reads += name == "Read"
            elif kind == "user":
                for block in (event.get("message") or {}).get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        name, command = pending.pop(block.get("tool_use_id"), (None, ""))
                        if name == "Bash":
                            session.count_command(commands, command, block.get("is_error"))
            elif kind == "result":
                result = event
        for name, command in pending.values():               # a Bash call the session ended before answering
            if name == "Bash":
                session.count_command(commands, command, True)
        usage = summarize_usage(events)
        error = str(result.get("result") or "")[:300] if result.get("is_error") else ""
        answer = result.get("structured_output")
        status = str(result.get("api_error_status") or "")
        return {"usage": usage, "errors": [error] if error else [], "commands": commands,
                "produced": any(usage.values()) or assistant > 0,
                "answer": json.dumps(answer) if answer is not None else "",
                "status": status,
                "extra": {"tools": tools, "images_read": reads,
                          "result": {k: result.get(k) for k in ("subtype", "is_error", "api_error_status", "num_turns",
                                                                "duration_ms", "terminal_reason")}}}
