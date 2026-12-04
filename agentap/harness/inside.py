#!/usr/bin/env python3
"""Container entry point of every agent session: check the boundary, relay the model port, run the agent's CLI.

    python3 inside.py --socket /run/broker/model.sock --port 18080 -- /opt/codex/bin/codex exec ...
    python3 inside.py --socket /run/broker/model.sock --port 18080 -- /opt/claude/claude -p ...

It refuses to start unless the network namespace has only a loopback interface and no route, the process has no
capabilities and runs with no-new-privileges. Then it listens on 127.0.0.1:<port> and copies each connection to the
broker's Unix socket (bound read-only from the host), sets HOME from HARNESS_HOME, and runs the CLI, whose model
endpoint is that port. Runs on the container's Python.
"""
import argparse
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import sys
import threading


def verify_boundary():
    # /proc/net/dev belongs to this network namespace; /sys/class/net can still show the host's interfaces.
    interfaces = sorted(line.split(":")[0].strip() for line in Path("/proc/net/dev").read_text().splitlines()[2:])
    if interfaces != ["lo"]:
        sys.exit(f"refusing to run: network interfaces {interfaces}, expected only lo")
    if len(Path("/proc/net/route").read_text().splitlines()) > 1:
        sys.exit("refusing to run: the namespace has an IPv4 route")
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    for key in ("CapEff", "CapPrm", "CapAmb"):
        if int(status[key].strip(), 16):
            sys.exit(f"refusing to run: {key} is not empty")
    if status.get("NoNewPrivs", "0").strip() != "1":
        sys.exit("refusing to run: no-new-privileges is not set")


def pipe(source, sink):
    try:
        while chunk := source.recv(65536):
            sink.sendall(chunk)
    except OSError:
        pass
    finally:
        for sock in (source, sink):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Relay(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(port, socket_path):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            upstream.connect(socket_path)
            back = threading.Thread(target=pipe, args=(upstream, self.request), daemon=True)
            back.start()
            pipe(self.request, upstream)
            back.join()
            upstream.close()

    server = Relay(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    verify_boundary()
    if not os.path.exists(args.socket):
        sys.exit(f"no broker socket at {args.socket}")
    serve(args.port, args.socket)
    if os.environ.get("HARNESS_HOME"):
        os.environ["HOME"] = os.environ.pop("HARNESS_HOME")
    process = subprocess.Popen(command, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
    sys.exit(process.wait())


if __name__ == "__main__":
    main()
