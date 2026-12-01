"""LAN-only review server (RS-01): serve registered static pages and collect JSON answers.

``python3 -m service.review_server {start,stop,status,serve} --root DIR [--host H] [--port 8742]``

The root holds ``pages.json`` (a JSON object mapping page id to title; only listed pages are
registered) and ``pages/<page_id>.html``. ``GET /`` lists registered pages, ``GET /p/<page_id>``
serves one, ``GET /api/answer/<page_id>`` returns the stored answer for a registered page (JSON
``null`` with 200 when none, so a first load logs no error), ``GET /favicon.ico`` is 204,
``POST /api/answer/<page_id>`` with a JSON object body (at most 1 MiB) stores it in
``answers.json`` keyed by page id (atomic tmp + ``os.replace``, last write wins) and appends one
timestamped file under ``history/``. Binding is limited to loopback, RFC1918 and link-local
addresses; ``0.0.0.0`` require ``--allow-any-lan`` and public addresses are always refused.
``start`` daemonises ``serve``; ``serve`` records ``{pid, host, port, start, module}``
in ``.review_server.pid`` under the root (``start`` is the process start-time token).
``stop`` and ``status`` read it. Stdlib only, no authentication.
"""

from __future__ import annotations

import argparse
import fcntl
import ipaddress
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_DEFAULT_PORT = 8742
_MAX_BODY = 1024 * 1024
_PID_NAME = ".review_server.pid"
_PAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_LOCK = threading.Lock()


class _BindRefused(ValueError):
    pass


class _AnswersCorrupt(Exception):
    pass


def _reject_constant(name: str) -> Any:
    raise ValueError(f"invalid JSON constant {name}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _check_bind(host: str, allow_any_lan: bool) -> None:
    try:
        addr = ipaddress.ip_address(host)
    except ValueError as exc:
        raise _BindRefused(f"host must be an IP address, got {host!r}") from exc
    if isinstance(addr, ipaddress.IPv4Address) and addr.is_unspecified:
        if not allow_any_lan:
            raise _BindRefused(f"refusing wildcard bind {host}; pass --allow-any-lan")
        return
    if not isinstance(addr, ipaddress.IPv4Address):
        raise _BindRefused(f"refusing non-IPv4 bind address {host}; server is IPv4 only")
    if addr.is_loopback or addr.is_link_local:
        return
    if any(
        addr in ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    ):
        return
    raise _BindRefused(f"refusing non-private bind address {host}")


def _registered(root: Path) -> dict[str, str]:
    try:
        data = json.loads((root / "pages.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(k): str(v)
        for k, v in data.items()
        if isinstance(k, str) and _PAGE_ID.fullmatch(k) and (root / "pages" / f"{k}.html").is_file()
    }


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _store_answer(root: Path, page_id: str, answer: dict[str, Any]) -> None:
    with _LOCK:
        path = root / "answers.json"
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            current = {}
        except (OSError, ValueError, RecursionError) as exc:
            raise _AnswersCorrupt(str(exc)) from exc
        if not isinstance(current, dict):
            raise _AnswersCorrupt("answers.json is not a JSON object")
        current[page_id] = answer
        _atomic_write(path, json.dumps(current, indent=2, sort_keys=True) + "\n")
        history = root / "history"
        history.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        n = 0
        while (target := history / f"{stamp}-{page_id}-{n}.json").exists():
            n += 1
        record = {"page_id": page_id, "received_at": stamp, "answer": answer}
        _atomic_write(target, json.dumps(record, indent=2, sort_keys=True) + "\n")


def _load_answer(root: Path, page_id: str) -> dict[str, Any] | None:
    with _LOCK:
        try:
            current = json.loads((root / "answers.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
    answer = current.get(page_id) if isinstance(current, dict) else None
    return answer if isinstance(answer, dict) else None


def _make_handler(root: Path, allow_hosts: tuple[str, ...] = ()) -> type[BaseHTTPRequestHandler]:
    allowed = {h.lower() for h in allow_hosts}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, body: str, ctype: str = "text/plain; charset=utf-8") -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code: int, obj: object) -> None:
            self._send(code, json.dumps(obj), "application/json")

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            match = re.fullmatch(r"(?:\[([0-9a-f:.]+)\]|([^:\[\]\s]+))(?::([0-9]{1,5}))?", host)
            if not match or (match[3] is not None and int(match[3]) > 65535):
                return False
            name = match[1] or match[2]
            try:
                ipaddress.ip_address(name)
            except ValueError:
                return name == "localhost" or name in allowed
            return True

        def do_GET(self) -> None:
            if not self._host_ok():
                self.close_connection = True
                self._json(421, {"error": "misdirected request"})
                return
            path = self.path.split("?", 1)[0]
            pages = _registered(root)
            if path == "/":
                items = "".join(
                    f'<li><a href="/p/{escape(k)}">{escape(v)}</a></li>'
                    for k, v in sorted(pages.items())
                )
                head = "<!doctype html><title>Review pages</title><h1>Review pages</h1>"
                html = f"{head}<ul>{items}</ul>"
                self._send(200, html, "text/html; charset=utf-8")
                return
            if path.startswith("/p/") and path[3:] in pages:
                text = (root / "pages" / f"{path[3:]}.html").read_text(encoding="utf-8")
                self._send(200, text, "text/html; charset=utf-8")
                return
            if path == "/favicon.ico":
                # Pages stay self-contained (no links); answer the browser's own request empty.
                self.send_response(204)
                self.end_headers()
                return
            prefix = "/api/answer/"
            if path.startswith(prefix):
                page_id = path[len(prefix) :]
                if page_id not in pages:
                    self._json(404, {"error": "unknown page"})
                    return
                answer = _load_answer(root, page_id)
                # Nothing saved yet is a normal state, not an error: answer null.
                self._json(200, answer)
                return
            self._send(404, "not found\n")

        def do_POST(self) -> None:
            if not self._host_ok():
                self.close_connection = True
                self._json(421, {"error": "misdirected request"})
                return
            path = self.path.split("?", 1)[0]
            prefix = "/api/answer/"
            page_id = path[len(prefix) :] if path.startswith(prefix) else ""
            if page_id not in _registered(root):
                self._json(404, {"error": "unknown page"})
                return
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self.close_connection = True
                self._json(415, {"error": "content type must be application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._json(411, {"error": "content length required"})
                return
            if length < 0 or length > _MAX_BODY:
                self.close_connection = True
                self._json(413 if length > _MAX_BODY else 400, {"error": "invalid body size"})
                return
            raw = self.rfile.read(length)
            try:
                answer = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant,
                                    parse_float=_finite_float)
                # Validate the same recursive encoder before any storage mutation.
                json.dumps({"answer": answer}, indent=2, sort_keys=True, allow_nan=False)
            except (UnicodeDecodeError, ValueError, RecursionError):
                self._json(400, {"error": "invalid JSON"})
                return
            if not isinstance(answer, dict):
                self._json(400, {"error": "body must be a JSON object"})
                return
            try:
                _store_answer(root, page_id, answer)
            except _AnswersCorrupt:
                self._json(500, {"error": "stored answers unreadable; not overwritten"})
                return
            self._json(200, {"ok": True})

    return Handler


def _pid_path(root: Path) -> Path:
    return root / _PID_NAME


def _read_pid(root: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(_pid_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("pid"), int) else None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    return stat.rpartition(")")[2].split()[:1] != ["Z"]  # a zombie has exited


def _start_token(pid: int) -> str | None:
    """Field 22 of /proc/<pid>/stat (process start time in clock ticks)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    fields = stat.rpartition(")")[2].split()
    return fields[19] if len(fields) > 19 else None


def _is_server(info: dict[str, Any]) -> bool:
    """True only if the recorded pid is alive, is this module's server, and is the same process."""
    pid = info["pid"]
    token = info.get("start")
    if pid <= 0 or not isinstance(token, str) or not _alive(pid):
        return False
    if _start_token(pid) != token:
        return False
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    args = raw.decode("utf-8", "replace").split("\0")
    return "service.review_server" in args and "serve" in args


def _serve(root: Path, host: str, port: int, allow_hosts: tuple[str, ...] = ()) -> int:
    # Keep a stable lock inode for the server lifetime, including startup/cleanup.
    with (root / ".review_server.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("error: server already owns this root", file=sys.stderr)
            return 2
        info = _read_pid(root)
        if info and _is_server(info):
            print("error: live pid file already owns this root", file=sys.stderr)
            return 2
        return _serve_locked(root, host, port, allow_hosts)


def _serve_locked(root: Path, host: str, port: int, allow_hosts: tuple[str, ...]) -> int:
    try:
        server = ThreadingHTTPServer((host, port), _make_handler(root, allow_hosts))
    except OSError as exc:
        print(f"error: cannot bind {host}:{port}: {exc}", file=sys.stderr)
        return 2
    actual = server.server_address[1]
    record = {
        "pid": os.getpid(),
        "host": host,
        "port": actual,
        "start": _start_token(os.getpid()),
        "module": "service.review_server",
    }
    _atomic_write(_pid_path(root), json.dumps(record))
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    print(f"serving {root} on http://{host}:{actual}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        info = _read_pid(root)
        if info and info["pid"] == os.getpid():
            _pid_path(root).unlink(missing_ok=True)
    return 0


def _start(root: Path, args: argparse.Namespace) -> int:
    info = _read_pid(root)
    if info and _is_server(info):
        print(f"already running pid {info['pid']} on {info.get('host')}:{info.get('port')}")
        return 1
    if info and not _alive(info["pid"]):
        _pid_path(root).unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "service.review_server", "serve", "--root", str(root)]
    cmd += ["--host", args.host, "--port", str(args.port)]
    for name in args.allow_host:
        cmd += ["--allow-host", name]
    if args.allow_any_lan:
        cmd.append("--allow-any-lan")
    proc = subprocess.Popen(
        cmd,
        cwd=Path(__file__).resolve().parents[1],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        info = _read_pid(root)
        if info and info["pid"] == proc.pid:
            print(f"started pid {proc.pid} on http://{info['host']}:{info['port']}/")
            return 0
        if proc.poll() is not None:
            print(f"server exited with code {proc.returncode}", file=sys.stderr)
            return 1
        time.sleep(0.05)
    proc.terminate()
    print("server did not start in time", file=sys.stderr)
    return 1


def _status(root: Path) -> int:
    info = _read_pid(root)
    if info and _is_server(info):
        print(f"running pid {info['pid']} on http://{info.get('host')}:{info.get('port')}/")
        return 0
    print("not running")
    return 1


def _stop(root: Path) -> int:
    info = _read_pid(root)
    if not info or not _is_server(info):
        if not info or not _alive(info["pid"]):
            _pid_path(root).unlink(missing_ok=True)
        print("not running")
        return 1
    os.kill(info["pid"], signal.SIGTERM)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _alive(info["pid"]):
        time.sleep(0.05)
    if _alive(info["pid"]):
        msg = f"pid {info['pid']} still alive after SIGTERM; not removing pid file"
        print(msg, file=sys.stderr)
        return 1
    _pid_path(root).unlink(missing_ok=True)
    print(f"stopped pid {info['pid']}")
    return 0


def _check_root(root: Path) -> None:
    """Reject non-ignored roots in Git, including not-yet-created descendants."""
    root = root.resolve()
    existing = root
    while not existing.exists():
        existing = existing.parent
    probe = subprocess.run(
        ["git", "-C", str(existing), "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True,
    )
    if probe.returncode == 0 and probe.stdout.strip() == "true":
        ignored = subprocess.run(
            ["git", "-C", str(existing), "check-ignore", "-q", str(root)],
            capture_output=True,
        )
        if ignored.returncode != 0:
            raise ValueError(f"refusing root inside git work tree unless gitignored: {root}")
    elif any((parent / ".git").exists() for parent in (existing, *existing.parents)):
        raise ValueError(f"cannot verify gitignored root: {root}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m service.review_server", description=__doc__)
    parser.add_argument("command", choices=("start", "stop", "status", "serve"))
    parser.add_argument("--root", type=Path, default=Path("/work/embed-write/output/review-server"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=_DEFAULT_PORT)
    parser.add_argument("--allow-host", action="append", default=[], metavar="NAME")
    parser.add_argument("--allow-any-lan", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        _check_root(root)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.command in ("start", "serve"):
        try:
            _check_bind(args.host, args.allow_any_lan)
        except _BindRefused as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not root.is_dir():
            print(f"error: root {root} is not a directory", file=sys.stderr)
            return 2
        if args.command == "serve":
            return _serve(root, args.host, args.port, tuple(args.allow_host))
        return _start(root, args)
    return _status(root) if args.command == "status" else _stop(root)


if __name__ == "__main__":
    sys.exit(main())
