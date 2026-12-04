"""Capture a CLI session as it runs, keeping raw bytes, a timestamped event journal and immutable view versions.

The output folder is host-owned and never mounted into the agent. Only regular PNGs reached through directory
descriptors without following symlinks are copied out of its workspace. Neither a broken log destination nor a
blocked stdin pipe may discard an answer already received from the CLI.

Image versions are observations, not a lossless file-write history: a file overwritten before the host observes
it cannot be recovered. Snapshots therefore get their own timestamped ``harness.views`` events, never an older
stdout event's timestamp. ``t``/``at`` describe journal observation order; stdout entries additionally retain
``received_t``/``received_at`` from the pipe reader.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import select
import signal
import stat
import subprocess
import threading
import time
import uuid


def _error(errors, what, error):
    message = f"{what}: {type(error).__name__}: {error}"[:500]
    if message not in errors:
        errors.append(message)


def _invalid_constant(value):
    raise ValueError(f"not a JSON number: {value}")


def _directory(path):
    """Open an absolute directory path without following a symlink in any component."""
    path = Path(path).absolute()
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:]:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _complete_png(data):
    """Reject truncated/in-progress PNGs without importing a decoder into the host-side recorder."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    offset = 8
    while offset + 12 <= len(data):
        size = int.from_bytes(data[offset:offset + 4], "big")
        kind = data[offset + 4:offset + 8]
        end = offset + 12 + size
        if end > len(data):
            return False
        if offset == 8 and (kind != b"IHDR" or size != 13):
            return False
        if kind == b"IEND":
            return size == 0 and end == len(data)
        offset = end
    return False


def snapshot_views(work, private, seq, seen=None, save_errors=None, stat_cache=None):
    """Keep new/changed PNG contents under views/<seq>/<name>, plus a latest views/<name> compatibility copy.

    ``seen`` maps names to saved SHA-256 values across calls. Returned entries can be attached directly to a trace
    observation event: {source, path, sha256}. ``stat_cache`` avoids reading unchanged files again. A file which
    changes during reading, is replaced, or has not reached its PNG end marker is skipped and retried later.
    Missing views/ is normal; other read/write failures are recorded and skipped.
    """
    seen = {} if seen is None else seen
    errors = [] if save_errors is None else save_errors
    stat_cache = {} if stat_cache is None else stat_cache
    entries, work_fd, views_fd = [], None, None
    try:
        work_fd = _directory(work)
        try:
            views_fd = os.open("views", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=work_fd)
        except FileNotFoundError:
            return entries
        with os.scandir(views_fd) as listing:
            names = sorted(entry.name for entry in listing if entry.name.endswith(".png"))
        for name in names:
            fd = None
            try:
                # O_NONBLOCK also prevents a raced-in FIFO from hanging before its type can be checked.
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=views_fd)
                before = os.fstat(fd)
                if not stat.S_ISREG(before.st_mode):
                    continue
                signature = _signature(before)
                if stat_cache.get(name) == signature:
                    continue
                with os.fdopen(fd, "rb") as source:
                    fd = None
                    data = source.read()
                    after = os.fstat(source.fileno())
                current = os.stat(name, dir_fd=views_fd, follow_symlinks=False)
                if signature != _signature(after) or signature != _signature(current):
                    _error(errors, f"view {name}", OSError("changed during observation; skipped this version"))
                    continue
                if not _complete_png(data):
                    _error(errors, f"view {name}", OSError("incomplete or invalid PNG; skipped this version"))
                    continue
                digest = hashlib.sha256(data).hexdigest()
                if seen.get(name) == digest:
                    stat_cache[name] = signature
                    continue
                relative = Path("views") / f"{seq:06d}" / name
                target = Path(private) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as saved:
                    saved.write(data)
                seen[name] = digest
                stat_cache[name] = signature
                entries.append({"source": f"views/{name}", "path": relative.as_posix(), "sha256": digest})
                # The immutable version is already safe if updating this compatibility name fails.
                latest = Path(private) / "views" / name
                temporary = latest.with_name(f".{name}.{uuid.uuid4().hex}.tmp")
                try:
                    os.link(target, temporary)
                    os.replace(temporary, latest)
                finally:
                    temporary.unlink(missing_ok=True)
            except OSError as error:
                _error(errors, f"view {name}", error)
            finally:
                if fd is not None:
                    os.close(fd)
    except OSError as error:
        _error(errors, "views", error)
    finally:
        for fd in (views_fd, work_fd):
            if fd is not None:
                os.close(fd)
    return entries


def _reader(stream, kind, messages, stop):
    """Drain a pipe independently of stdin and disk writes, with a bounded final drain after the CLI exits."""
    fd = stream.fileno()
    finish_by = None
    try:
        os.set_blocking(fd, False)
        while True:
            if stop.is_set():
                finish_by = finish_by or time.monotonic() + 0.2
                if time.monotonic() >= finish_by:
                    break
            ready = select.select([fd], [], [], 0.05 if finish_by is None else 0)[0]
            if not ready:
                if finish_by is not None:
                    break
                continue
            try:
                data = os.read(fd, 65536)
            except BlockingIOError:
                continue
            if not data:
                break
            messages.put((kind, data, time.monotonic(), datetime.now(timezone.utc).isoformat()))
    except (OSError, ValueError) as error:
        if not stop.is_set():
            messages.put(("error", (kind, error), None, None))


def _input(stream, data, messages, stop):
    fd = stream.fileno()
    try:
        os.set_blocking(fd, False)
        offset = 0
        while offset < len(data) and not stop.is_set():
            if not select.select([], [fd], [], 0.05)[1]:
                continue
            try:
                offset += os.write(fd, data[offset:offset + 65536])
            except BlockingIOError:
                continue
    except BrokenPipeError:
        pass                              # a CLI can finish or fail before consuming all its input
    except (OSError, ValueError) as error:
        if not stop.is_set():
            messages.put(("error", ("stdin", error), None, None))
    finally:
        try:
            stream.close()
        except OSError:
            pass


def run_capture(argv, input_text, env, private, work, keep_views=True, timeout_s=600):
    """Run one CLI; return returncode, timed_out, decoded lines and save_errors after closing and reaping it.

    All destinations are opened before spawning, so preparation/spawn failures raise without reaching the model.
    Once spawned, ordinary capture failures are recorded while received stdout remains available in ``lines``.
    Interrupts still propagate, after terminating the process group and flushing the data already received; their
    ``capture_result`` attribute carries the same result dictionary so callers can account for completed work.
    """
    timeout_s = float(timeout_s)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and greater than zero")
    data = input_text.encode("utf-8")
    private = Path(private)
    sinks, errors, lines, threads = {}, [], [], []
    process = None
    stop, watchdog_stop, messages = threading.Event(), threading.Event(), queue.Queue()
    seen, stat_cache, pending, seq = {}, {}, b"", 0
    timed_out, started = False, time.monotonic()
    watchdog = None
    interrupted = None

    def write(kind, chunk):
        sink = sinks.get(kind)
        if sink is not None:
            try:
                remaining = memoryview(chunk)
                while remaining:
                    written = sink.write(remaining)
                    if not written:
                        raise OSError("write made no progress")
                    remaining = remaining[written:]
                sink.flush()
            except (OSError, ValueError) as error:
                _error(errors, kind, error)
                try:
                    sink.close()
                except OSError:
                    pass
                sinks[kind] = None

    def event(text, received=None, at=None, parsed=None):
        nonlocal seq
        seq += 1
        if parsed is None:
            try:
                parsed = json.loads(text, parse_constant=_invalid_constant)
            except (ValueError, RecursionError):
                parsed = None
            if not isinstance(parsed, dict):
                parsed = {"type": "harness.unparsed", "text": text}
        entry = {"seq": seq, "t": time.monotonic() - started,
                 "at": datetime.now(timezone.utc).isoformat(), "event": parsed}
        if received is not None:
            entry.update(received_t=max(0.0, received - started), received_at=at)
        write("trace", (json.dumps(entry, ensure_ascii=True) + "\n").encode("utf-8"))

    def observe_views():
        nonlocal seq
        if not keep_views:
            return
        views = snapshot_views(work, private, seq + 1, seen, errors, stat_cache)
        if views:
            seq += 1
            entry = {"seq": seq, "t": time.monotonic() - started,
                     "at": datetime.now(timezone.utc).isoformat(),
                     "event": {"type": "harness.views", "message":
                               "Images observed by the recorder at this time. Versions overwritten before "
                               "observation cannot be recovered; these are not exact file creation/read times."},
                     "views": views}
            write("trace", (json.dumps(entry) + "\n").encode("utf-8"))

    def consume(item):
        nonlocal pending
        kind, chunk, received, at = item
        if kind == "error":
            _error(errors, *chunk)
            return
        write(kind, chunk)
        if kind == "events":
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                text = line.decode("utf-8", errors="replace")
                lines.append(text)
                event(text, received, at)

    def kill_group():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as error:
            _error(errors, "process cleanup", error)

    def enforce_deadline():
        nonlocal timed_out
        # Parsing, slow filesystems and image snapshots must never postpone terminating a paid CLI session.
        if not watchdog_stop.wait(max(0.0, started + timeout_s - time.monotonic())):
            if process.poll() is None:
                timed_out = True
                kill_group()

    try:
        # No model process exists until all three logs are writable.
        for kind, name in (("events", "events.jsonl"), ("stderr", "stderr.log"), ("trace", "trace.jsonl")):
            sinks[kind] = open(private / name, "wb", buffering=0)
        started = time.monotonic()
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True, env=env, bufsize=0)
        try:
            watchdog = threading.Thread(target=enforce_deadline, daemon=True)
            watchdog.start()
            for target, args in ((_reader, (process.stdout, "events", messages, stop)),
                                 (_reader, (process.stderr, "stderr", messages, stop)),
                                 (_input, (process.stdin, data, messages, stop))):
                thread = threading.Thread(target=target, args=args, daemon=True)
                threads.append(thread)
                thread.start()
            deadline = started + timeout_s
            while process.poll() is None:
                left = deadline - time.monotonic()
                if left <= 0:
                    timed_out = True
                    break
                try:
                    consume(messages.get(timeout=min(0.05, left)))
                    observe_views()
                except queue.Empty:
                    pass
        except Exception as error:
            _error(errors, "capture", error)
        finally:
            # Also retire children left in this session after a normally exiting CLI. Descendants that detached
            # into a different session cannot keep us waiting for EOF on inherited pipes.
            kill_group()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as error:
                _error(errors, "process reap", error)
            watchdog_stop.set()
            if watchdog is not None and watchdog.ident is not None:
                watchdog.join(timeout=0.5)
            stop.set()
            for thread in threads:
                if thread.ident is not None:
                    thread.join(timeout=0.5)
            while True:
                try:
                    consume(messages.get_nowait())
                except queue.Empty:
                    break
            if pending:
                text = pending.decode("utf-8", errors="replace")
                lines.append(text)
                event(text)
            # A final file write need not be followed by a CLI event (notably at a timeout).
            observe_views()
    except BaseException as error:
        interrupted = error
        raise
    finally:
        if process is not None:
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    stream.close()
                except OSError as error:
                    _error(errors, "pipe close", error)
        for kind, sink in sinks.items():
            if sink is not None:
                try:
                    sink.close()
                except OSError as error:
                    _error(errors, kind, error)
        if interrupted is not None and process is not None:
            interrupted.capture_result = {"returncode": process.returncode, "timed_out": timed_out,
                                          "lines": lines, "save_errors": errors}
    return {"returncode": process.returncode, "timed_out": timed_out, "lines": lines, "save_errors": errors}
