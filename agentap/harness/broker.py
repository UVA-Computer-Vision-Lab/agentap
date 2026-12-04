"""The host-side model broker for an agent in a network-less container, shared by Codex and Claude Code.

The container has no network and no credential. The agent's CLI sends its model requests to 127.0.0.1:18080, which
inside.py relays to a Unix socket bound read-only from the host; the broker listens there and holds the API key. Each
session gets its own socket in its own private directory (`Broker.session`), with a policy: the run's model and
effort, and a cap on model requests. The broker reads a request only up to MAX_BODY, drops a client idle for
CLIENT_IDLE_S, lets the protocol validate the body and choose the client headers worth keeping (never its
credentials), adds the key, forwards to the provider without following redirects, and streams the reply back. It
logs session, path, status and reason only, never bodies or keys. The session's counts tell the runner whether the
model was reached and whether the provider refused the key (401/403) or hit a rate limit (429).

A `Protocol` (agents/codex.py: OpenAI Responses; agents/claude_code.py: Anthropic Messages) supplies the routes, the
body policy, the headers and the key.
"""
from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import shutil
import socketserver
import ssl
import tempfile
import threading
import time

MAX_BODY = 32 * 1024 * 1024
CLIENT_IDLE_S, UPSTREAM_IDLE_S = 120, 600
IMAGE_PREFIXES = ("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,",
                  "data:image/gif;base64,")


class PolicyError(ValueError):
    """A request outside the inference the harness needs."""


def check_content(value):
    """Images inline only; no file ids, remote URLs or server-side content operations."""
    if isinstance(value, list):
        for child in value:
            check_content(child)
    elif isinstance(value, dict):
        kind = value.get("type", "")
        if isinstance(kind, str) and (kind.startswith(("web_", "mcp_", "server_", "computer_", "code_interpreter",
                                                       "file_search", "image_generation"))
                                      or kind in {"input_file", "item_reference", "document"}):
            raise PolicyError(f"server-side content: {kind}")
        for key, child in value.items():
            if key in {"url", "image_url"}:
                if not isinstance(child, str) or not child.startswith(IMAGE_PREFIXES):
                    raise PolicyError("only inline images")
            if key in {"file_url", "file_id", "container_id", "server_url"}:
                raise PolicyError("remote content reference")
            check_content(child)


def socket_base():
    """A short private base for the socket directories: a Unix socket path must stay under 108 bytes."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    return runtime if runtime and os.path.isdir(runtime) and os.access(runtime, os.W_OK) and len(runtime) < 40 \
        else "/tmp"


class Protocol:
    """One provider's side of the broker. Subclasses implement the hooks; `upstream` is (host, port, tls)."""

    upstream = {"host": "", "port": 443, "tls": True}
    response_headers = ("Content-Type",)

    def route(self, path):
        """The upstream path for a POST to `path`, or None to refuse it."""
        raise NotImplementedError

    def validate(self, path, raw, policy):
        """The body to forward (a dict), or PolicyError."""
        raise NotImplementedError

    def client_headers(self, headers):
        """Headers to forward from the client's request (never its credentials); PolicyError to refuse."""
        return {"Content-Type": "application/json"}

    def auth_headers(self):
        raise NotImplementedError

    def reset_seconds(self, body, headers):
        """Seconds until the rate limit resets, from a 429 reply, or None."""
        return None


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, broker, policy, label):
        self.broker, self.policy, self.label = broker, policy, label
        self.lock = threading.Lock()
        self.stats = {"admitted": 0, "forwarded": 0, "rejected": 0, "statuses": {}, "rejections": []}
        super().__init__(str(path), _Handler)

    def record(self, path, status, reason, forwarded):
        with self.lock:
            key = "forwarded" if forwarded else "rejected"
            self.stats[key] += 1
            if forwarded:
                self.stats["statuses"][str(status)] = self.stats["statuses"].get(str(status), 0) + 1
                self.stats["last_status"] = str(status)     # how the session's last model request ended
            elif len(self.stats["rejections"]) < 10:
                self.stats["rejections"].append(f"{path[:80]}: {reason[:160]}")
        self.broker.log(self.label, path, status, reason)

    def snapshot(self):
        """A copy of the stats, taken under the lock: a handler thread may still be recording."""
        with self.lock:
            return json.loads(json.dumps(self.stats))


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"              # one request per connection
    timeout = CLIENT_IDLE_S                    # an idle or stalled client is dropped

    def log_message(self, *args):
        pass

    # The broker's own refusals are 400 (405 for a method): never 401/403/429, which the session reads as the provider
    # refusing the key or a rate limit, and which the CLIs retry. Only forwarded statuses are the provider's.
    def _reject(self, status, reason):
        self.server.record(self.path, status, reason, forwarded=False)
        body = json.dumps({"error": {"message": "harness broker: " + reason, "type": "broker_policy"}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reject(405, "GET forbidden")

    def do_CONNECT(self):
        self._reject(405, "CONNECT forbidden")

    def do_POST(self):
        protocol = self.server.broker.protocol
        try:
            upstream_path = protocol.route(self.path)
            if upstream_path is None:
                raise PolicyError("endpoint forbidden")
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or not lengths[0].isdigit():
                raise PolicyError("one Content-Length required")
            if not 0 < int(lengths[0]) <= MAX_BODY:
                raise PolicyError("body size")
            if self.headers.get("Transfer-Encoding") or self.headers.get("Upgrade"):
                raise PolicyError("transfer encodings and upgrades forbidden")
            if self.headers.get("Content-Encoding", "identity") != "identity":
                raise PolicyError("compressed requests unsupported")
            raw = self.rfile.read(int(lengths[0]))
            if len(raw) != int(lengths[0]):
                raise PolicyError("truncated body")
            body = json.dumps(protocol.validate(self.path, raw, self.server.policy), allow_nan=False).encode()
            headers = protocol.client_headers(self.headers)
        except (PolicyError, ValueError, TypeError, AttributeError, RecursionError) as error:
            self._reject(400, str(error)[:300])
            return
        with self.server.lock:                 # admitted under the lock, so concurrent requests cannot pass the cap
            capped = self.server.stats["admitted"] >= self.server.policy["max_requests"]
            self.server.stats["admitted"] += not capped
        if capped:
            self._reject(400, f"the session's cap of {self.server.policy['max_requests']} model requests is used up")
            return
        self._forward(upstream_path, body, headers)

    def _forward(self, upstream_path, body, headers):
        protocol = self.server.broker.protocol
        upstream = protocol.upstream
        if upstream["tls"]:
            conn = http.client.HTTPSConnection(upstream["host"], upstream["port"], timeout=UPSTREAM_IDLE_S,
                                               context=ssl.create_default_context())
        else:                                  # only for tests against a local fake provider
            conn = http.client.HTTPConnection(upstream["host"], upstream["port"], timeout=UPSTREAM_IDLE_S)
        started = False
        try:
            conn.request("POST", upstream_path, body=body, headers={**headers, **protocol.auth_headers()})
            response = conn.getresponse()
            if 300 <= response.status < 400:
                self._reject(502, "upstream redirect forbidden")
                return
            self.server.record(self.path, response.status, "forwarded", forwarded=True)
            first = b""
            if response.status == 429:                 # a short error; keep when the usage window resets
                first = response.read(1 << 16)
                reset = protocol.reset_seconds(first, response)
                if reset is not None:
                    with self.server.lock:
                        self.server.stats["reset_in_s"] = reset
            self.send_response(response.status)
            for name in protocol.response_headers:
                if response.getheader(name):
                    self.send_header(name, response.getheader(name))
            self.send_header("Connection", "close")
            self.end_headers()
            started = True
            if first:
                self.wfile.write(first)
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException) as error:
            if not started:
                self._reject(502, f"upstream unavailable: {type(error).__name__}")
        finally:
            conn.close()


class Broker:
    """One broker per run. It holds the protocol (and so the key); each session gets its own socket."""

    def __init__(self, protocol, directory, log_path):
        self.protocol = protocol
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.log_path, self.log_lock = Path(log_path), threading.Lock()

    def log(self, label, path, status, reason):
        with self.log_lock, self.log_path.open("a") as log:
            log.write(json.dumps({"at": time.time(), "session": label, "path": path[:200], "status": status,
                                  "reason": reason[:300]}) + "\n")

    @contextmanager
    def session(self, label, models, effort, max_requests):
        """A socket for one agent session in its own private directory; yields the server (its .stats)."""
        directory = Path(tempfile.mkdtemp(prefix="s-", dir=self.directory))
        server = _Server(directory / "model.sock", self, {"models": set(models), "effort": effort,
                                                          "max_requests": int(max_requests)}, label)
        (directory / "model.sock").chmod(0o600)
        server.directory = directory
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield server
        finally:
            server.shutdown()
            server.server_close()
            shutil.rmtree(directory, ignore_errors=True)

    def close(self):
        shutil.rmtree(self.directory, ignore_errors=True)


def start(protocol, prefix):
    """A broker in a fresh private directory under socket_base(); its log starts there (the runner moves it)."""
    directory = tempfile.mkdtemp(prefix=prefix, dir=socket_base())
    return Broker(protocol, directory, Path(directory) / "broker.jsonl")
