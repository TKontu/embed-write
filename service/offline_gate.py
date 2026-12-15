"""Process-tree offline network enforcement for test suites (AP-06, invariant I9).

Composes ``service.network_guard`` without modifying it to enforce hard loopback-only
network denial across Python child processes (via ``sitecustomize.py``) and Node.js
child processes (via ``NODE_OPTIONS="--require ..."``), with subprocess positive
controls verified before any suite result is trusted.

Caller: CLI (``python3 -m service.offline_gate``) and ``tests/test_offline_gate.py``;
unwired in the live Tauri app shell until AP-01 mounts startup checks.
Standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from service.network_guard import (
    NetworkGuardError,
    NetworkPolicy,
    check_host,
    check_url,
)

ENV_GUARD_FLAG = "EMBED_WRITE_OFFLINE_GUARD"
_INET_FAMILIES = (socket.AF_INET, socket.AF_INET6)

_RUN_GATE_RE = re.compile(
    r"Ran\s+(?P<run>\d+)\s+tests\s+in\s+[0-9.]+\s*s,\s*skipped=(?P<skipped>\d+):\s*(?P<status>OK|FAILED)"
    r"(?:\s*\(failures=(?P<failures>\d+),\s*errors=(?P<errors>\d+))?"
)
_NODE_METRIC_RE = {
    "tests": re.compile(r"^#\s*tests\s+(\d+)\s*$", re.MULTILINE),
    "pass": re.compile(r"^#\s*pass\s+(\d+)\s*$", re.MULTILINE),
    "fail": re.compile(r"^#\s*fail\s+(\d+)\s*$", re.MULTILINE),
    "skipped": re.compile(r"^#\s*skipped\s+(\d+)\s*$", re.MULTILINE),
}


@dataclass(frozen=True)
class ControlCheck:
    """Result of one positive or negative control in a guarded subprocess."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "detail": self.detail,
            "name": self.name,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class OfflineSuiteReport:
    """Structured result for one offline test-suite execution."""

    suite: str
    passed: bool
    returncode: int
    tests_run: int
    tests_passed: int
    tests_failed: int
    tests_skipped: int
    duration_seconds: float
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "duration_seconds": round(self.duration_seconds, 3),
            "passed": self.passed,
            "returncode": self.returncode,
            "suite": self.suite,
            "summary": self.summary,
            "tests_failed": self.tests_failed,
            "tests_passed": self.tests_passed,
            "tests_run": self.tests_run,
            "tests_skipped": self.tests_skipped,
        }


@dataclass(frozen=True)
class OfflineGateReport:
    """Aggregate report for positive controls and guarded suite runs (no score keys, I8)."""

    suite_arg: str
    controls_passed: bool
    controls: tuple[ControlCheck, ...]
    suites: tuple[OfflineSuiteReport, ...]
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "controls": [c.to_dict() for c in self.controls],
            "controls_passed": self.controls_passed,
            "passed": self.passed,
            "suite_arg": self.suite_arg,
            "suites": [s.to_dict() for s in self.suites],
        }


def _decode_host(host: object) -> object:
    if isinstance(host, bytes):
        try:
            return host.decode("ascii")
        except UnicodeDecodeError:
            return ""
    return host


def _check_inet_address(address: object, policy: NetworkPolicy) -> None:
    if not isinstance(address, tuple) or len(address) < 2:
        raise NetworkGuardError(f"denied: unsupported address {address!r}")
    check_host(_decode_host(address[0]), address[1], policy)


def install_offline_guard(policy: NetworkPolicy | None = None) -> Callable[[], None]:
    """Install process-wide socket and DNS offline guard; return a restore callable."""
    active_policy = NetworkPolicy() if policy is None else policy

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto
    orig_create_connection = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo
    orig_gethostbyname = socket.gethostbyname
    orig_gethostbyname_ex = socket.gethostbyname_ex
    orig_getfqdn = socket.getfqdn

    def guarded_connect(self: socket.socket, address: object) -> object:
        if self.family in _INET_FAMILIES:
            _check_inet_address(address, active_policy)
        return orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: object) -> int:
        if self.family in _INET_FAMILIES:
            _check_inet_address(address, active_policy)
        return orig_connect_ex(self, address)

    def guarded_sendto(self: socket.socket, data: object, *args: object) -> int:
        if self.family in _INET_FAMILIES:
            address = args[-1] if args else None
            _check_inet_address(address, active_policy)
        return orig_sendto(self, data, *args)

    def guarded_create_connection(address: object, *args: object, **kwargs: object) -> socket.socket:
        _check_inet_address(address, active_policy)
        return orig_create_connection(address, *args, **kwargs)

    def guarded_getaddrinfo(host: object, port: object, *args: object, **kwargs: object) -> list:
        if host is not None:
            check_host(_decode_host(host), 0, active_policy)
        return orig_getaddrinfo(host, port, *args, **kwargs)

    def guarded_gethostbyname(hostname: object) -> str:
        check_host(_decode_host(hostname), 0, active_policy)
        return orig_gethostbyname(hostname)

    def guarded_gethostbyname_ex(hostname: object) -> tuple[str, list[str], list[str]]:
        check_host(_decode_host(hostname), 0, active_policy)
        return orig_gethostbyname_ex(hostname)

    def guarded_getfqdn(name: str = "") -> str:
        if not name:
            return "localhost"
        check_host(_decode_host(name), 0, active_policy)
        return orig_getfqdn(name)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = guarded_sendto  # type: ignore[method-assign]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = guarded_gethostbyname  # type: ignore[assignment]
    socket.gethostbyname_ex = guarded_gethostbyname_ex  # type: ignore[assignment]
    socket.getfqdn = guarded_getfqdn  # type: ignore[assignment]

    restored = False

    def restore() -> None:
        nonlocal restored
        if restored:
            return
        restored = True
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign]
        socket.socket.sendto = orig_sendto  # type: ignore[method-assign]
        socket.create_connection = orig_create_connection  # type: ignore[assignment]
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]
        socket.gethostbyname = orig_gethostbyname  # type: ignore[assignment]
        socket.gethostbyname_ex = orig_gethostbyname_ex  # type: ignore[assignment]
        socket.getfqdn = orig_getfqdn  # type: ignore[assignment]

    return restore


@contextlib.contextmanager
def offline_environment(policy: NetworkPolicy | None = None) -> Iterator[None]:
    """Context manager enforcing the Python offline guard and restoring on exit."""
    restore = install_offline_guard(policy)
    try:
        yield
    finally:
        restore()


_SITECUSTOMIZE_SOURCE = '''"""Auto-generated offline network guard for child Python processes (AP-06, I9)."""

import ipaddress
import os
import socket

if os.environ.get("EMBED_WRITE_OFFLINE_GUARD") == "1":
    try:
        from service.offline_gate import install_offline_guard as _install
    except Exception:
        class NetworkGuardError(PermissionError):
            """Fallback offline guard error when service.offline_gate is not importable."""

        _INET = (socket.AF_INET, socket.AF_INET6)

        def _is_loopback(host):
            if not isinstance(host, str):
                return False
            h = host.strip().lower()
            if h.startswith("[") and h.endswith("]"):
                h = h[1:-1]
            h = h.rstrip(".")
            if not h:
                return False
            if h == "localhost":
                return True
            try:
                addr = ipaddress.ip_address(h.split("%", 1)[0])
            except ValueError:
                return False
            return addr.is_loopback and getattr(addr, "ipv4_mapped", None) is None

        def _check_host(host, port):
            if isinstance(host, bytes):
                try:
                    host = host.decode("ascii")
                except UnicodeDecodeError:
                    host = ""
            if not isinstance(port, int) or isinstance(port, bool) or not 0 <= port <= 65535:
                raise NetworkGuardError(f"denied: invalid port {port!r}")
            if not _is_loopback(host):
                raise NetworkGuardError(f"denied: {host!r}:{port} is not loopback")

        def _check_addr(addr):
            if not isinstance(addr, tuple) or len(addr) < 2:
                raise NetworkGuardError(f"denied: unsupported address {addr!r}")
            _check_host(addr[0], addr[1])

        def _install():
            oc, oce, osend = socket.socket.connect, socket.socket.connect_ex, socket.socket.sendto
            occ, ogai = socket.create_connection, socket.getaddrinfo
            ogh, oghe, ogf = socket.gethostbyname, socket.gethostbyname_ex, socket.getfqdn

            def _connect(self, addr):
                if self.family in _INET:
                    _check_addr(addr)
                return oc(self, addr)

            def _connect_ex(self, addr):
                if self.family in _INET:
                    _check_addr(addr)
                return oce(self, addr)

            def _sendto(self, data, *args):
                if self.family in _INET:
                    _check_addr(args[-1] if args else None)
                return osend(self, data, *args)

            def _create(addr, *args, **kwargs):
                _check_addr(addr)
                return occ(addr, *args, **kwargs)

            def _getaddrinfo(host, port, *args, **kwargs):
                if host is not None:
                    _check_host(host, 0)
                return ogai(host, port, *args, **kwargs)

            def _gethostbyname(hostname):
                _check_host(hostname, 0)
                return ogh(hostname)

            def _gethostbyname_ex(hostname):
                _check_host(hostname, 0)
                return oghe(hostname)

            def _getfqdn(name=""):
                if not name:
                    return "localhost"
                _check_host(name, 0)
                return ogf(name)

            socket.socket.connect = _connect
            socket.socket.connect_ex = _connect_ex
            socket.socket.sendto = _sendto
            socket.create_connection = _create
            socket.getaddrinfo = _getaddrinfo
            socket.gethostbyname = _gethostbyname
            socket.gethostbyname_ex = _gethostbyname_ex
            socket.getfqdn = _getfqdn

    _install()
'''


_NODE_PRELOAD_SOURCE = r'''/* Auto-generated Node.js offline network preload guard (AP-06, invariant I9). */
'use strict';

const net = require('node:net');
const tls = require('node:tls');
const http = require('node:http');
const https = require('node:https');
const dns = require('node:dns');

class OfflineNetworkError extends Error {
  constructor(message) {
    super(message);
    this.name = 'OfflineNetworkError';
    this.code = 'ERR_OFFLINE_NETWORK_DENIED';
  }
}

globalThis.OfflineNetworkError = OfflineNetworkError;

function normalizeHost(raw) {
  if (typeof raw !== 'string') return '';
  let h = raw.trim().toLowerCase();
  if (h.startsWith('[') && h.endsWith(']')) {
    h = h.slice(1, -1);
  }
  const pct = h.indexOf('%');
  if (pct !== -1) {
    h = h.slice(0, pct);
  }
  while (h.endsWith('.')) {
    h = h.slice(0, -1);
  }
  return h;
}

function isPureIpv6Loopback(h) {
  if (!h.includes(':') || h.includes('.')) return false;
  const parts = h.split('::');
  if (parts.length > 2) return false;
  const left = parts[0] ? parts[0].split(':') : [];
  const right = parts.length === 2 && parts[1] ? parts[1].split(':') : [];
  const missing = parts.length === 2 ? 8 - (left.length + right.length) : 0;
  if (missing < 0 || (parts.length === 1 && left.length !== 8)) return false;
  const groups = left.concat(Array(missing).fill('0'), right);
  if (groups.length !== 8) return false;
  for (let i = 0; i < 8; i++) {
    if (!/^[0-9a-f]{1,4}$/.test(groups[i])) return false;
    const val = parseInt(groups[i], 16);
    if (i < 7 && val !== 0) return false;
    if (i === 7 && val !== 1) return false;
  }
  return true;
}

function isPureIpv4Loopback(h) {
  const m = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(h);
  if (!m) return false;
  const octets = [Number(m[1]), Number(m[2]), Number(m[3]), Number(m[4])];
  if (octets.some((n) => n < 0 || n > 255)) return false;
  return octets[0] === 127;
}

function isLoopbackHost(raw) {
  const h = normalizeHost(raw);
  if (!h) return false;
  if (h === 'localhost') return true;
  if (isPureIpv4Loopback(h)) return true;
  if (isPureIpv6Loopback(h)) return true;
  return false;
}

function assertLoopbackHost(host, context) {
  if (!isLoopbackHost(host)) {
    throw new OfflineNetworkError(
      `Offline guard denied ${context} to non-loopback host: ${String(host)}`
    );
  }
}

function extractHostFromHostHeader(hostVal) {
  if (typeof hostVal !== 'string') return '';
  const trimmed = hostVal.trim();
  if (trimmed.startsWith('[')) {
    const end = trimmed.indexOf(']');
    if (end !== -1) return trimmed.slice(0, end + 1);
  }
  const firstColon = trimmed.indexOf(':');
  const lastColon = trimmed.lastIndexOf(':');
  if (firstColon !== -1 && firstColon === lastColon) {
    return trimmed.slice(0, firstColon);
  }
  return trimmed;
}

function checkConnectArgs(args, context) {
  if (!args || args.length === 0) return;
  let first = args[0];
  let second = args[1];
  if (Array.isArray(first)) {
    first = first[0];
    second = undefined;
  }
  if (typeof first === 'object' && first !== null) {
    if (first.path && !first.host && !first.hostname && !first.port) {
      return; // UNIX IPC socket
    }
    const host = first.hostname ?? first.host ?? first.servername ?? 'localhost';
    assertLoopbackHost(extractHostFromHostHeader(host), context);
    return;
  }
  if (typeof first === 'string') {
    if (/^\d+$/.test(first)) {
      const host = typeof second === 'string' ? second : 'localhost';
      assertLoopbackHost(host, context);
      return;
    }
    return; // UNIX IPC socket path
  }
  if (typeof first === 'number') {
    const host = typeof second === 'string' ? second : 'localhost';
    assertLoopbackHost(host, context);
    return;
  }
  throw new OfflineNetworkError(`Offline guard denied ${context} with unsupported arguments`);
}

function checkHttpRequestArgs(args, context) {
  if (!args || args.length === 0) {
    throw new OfflineNetworkError(`Offline guard denied ${context} with empty arguments`);
  }
  const first = args[0];
  if (typeof first === 'string' || first instanceof URL) {
    let parsed;
    try {
      parsed = first instanceof URL ? first : new URL(first);
    } catch (_err) {
      throw new OfflineNetworkError(`Offline guard denied ${context} with unparsable URL`);
    }
    assertLoopbackHost(parsed.hostname, context);
    return;
  }
  if (typeof first === 'object' && first !== null) {
    if (first.socketPath && !first.host && !first.hostname) {
      return; // UNIX IPC socket
    }
    const rawHost = first.hostname ?? first.host ?? 'localhost';
    assertLoopbackHost(extractHostFromHostHeader(rawHost), context);
    return;
  }
  throw new OfflineNetworkError(`Offline guard denied ${context} with unsupported target`);
}

// 1. Patch net.Socket.prototype.connect
const origSocketConnect = net.Socket.prototype.connect;
net.Socket.prototype.connect = function guardedSocketConnect(...args) {
  checkConnectArgs(args, 'net.Socket.connect');
  return origSocketConnect.apply(this, args);
};

// 2. Patch tls.connect
const origTlsConnect = tls.connect;
tls.connect = function guardedTlsConnect(...args) {
  checkConnectArgs(args, 'tls.connect');
  return origTlsConnect.apply(this, args);
};

// 3. Patch http.request / http.get / https.request / https.get
const origHttpRequest = http.request;
http.request = function guardedHttpRequest(...args) {
  checkHttpRequestArgs(args, 'http.request');
  return origHttpRequest.apply(this, args);
};

const origHttpGet = http.get;
http.get = function guardedHttpGet(...args) {
  checkHttpRequestArgs(args, 'http.get');
  return origHttpGet.apply(this, args);
};

const origHttpsRequest = https.request;
https.request = function guardedHttpsRequest(...args) {
  checkHttpRequestArgs(args, 'https.request');
  return origHttpsRequest.apply(this, args);
};

const origHttpsGet = https.get;
https.get = function guardedHttpsGet(...args) {
  checkHttpRequestArgs(args, 'https.get');
  return origHttpsGet.apply(this, args);
};

// 4. Patch dns.lookup and dns.resolve*
const origDnsLookup = dns.lookup;
dns.lookup = function guardedDnsLookup(hostname, ...rest) {
  assertLoopbackHost(hostname, 'dns.lookup');
  return origDnsLookup.call(this, hostname, ...rest);
};

for (const key of Object.keys(dns)) {
  if (key.startsWith('resolve') && typeof dns[key] === 'function') {
    const origFn = dns[key];
    dns[key] = function guardedDnsResolve(hostname, ...rest) {
      assertLoopbackHost(hostname, `dns.${key}`);
      return origFn.call(this, hostname, ...rest);
    };
  }
}

if (dns.promises) {
  const origPromisesLookup = dns.promises.lookup;
  dns.promises.lookup = function guardedDnsPromisesLookup(hostname, ...rest) {
    try {
      assertLoopbackHost(hostname, 'dns.promises.lookup');
    } catch (err) {
      return Promise.reject(err);
    }
    return origPromisesLookup.call(this, hostname, ...rest);
  };

  for (const key of Object.keys(dns.promises)) {
    if (key.startsWith('resolve') && typeof dns.promises[key] === 'function') {
      const origFn = dns.promises[key];
      dns.promises[key] = function guardedDnsPromisesResolve(hostname, ...rest) {
        try {
          assertLoopbackHost(hostname, `dns.promises.${key}`);
        } catch (err) {
          return Promise.reject(err);
        }
        return origFn.call(this, hostname, ...rest);
      };
    }
  }
}

// 5. Patch globalThis.fetch
if (typeof globalThis.fetch === 'function') {
  const origFetch = globalThis.fetch;
  globalThis.fetch = function guardedFetch(input, init) {
    let urlStr = '';
    if (typeof input === 'string') {
      urlStr = input;
    } else if (input instanceof URL) {
      urlStr = input.href;
    } else if (input && typeof input === 'object' && typeof input.url === 'string') {
      urlStr = input.url;
    }
    let parsed;
    try {
      parsed = new URL(urlStr);
    } catch (_err) {
      return Promise.reject(
        new OfflineNetworkError(`Offline guard denied fetch with invalid URL: ${String(urlStr)}`)
      );
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return Promise.reject(
        new OfflineNetworkError(`Offline guard denied fetch with scheme: ${parsed.protocol}`)
      );
    }
    try {
      assertLoopbackHost(parsed.hostname, 'fetch');
    } catch (err) {
      return Promise.reject(err);
    }
    return origFetch.call(this, input, init);
  };
}
'''


def write_python_sitecustomize(dest_dir: Path) -> Path:
    """Write self-contained sitecustomize.py activating the offline guard in child Pythons."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "sitecustomize.py"
    path.write_text(_SITECUSTOMIZE_SOURCE, encoding="utf-8")
    return path


def write_node_offline_preload(dest_dir: Path) -> Path:
    """Write self-contained CommonJS preload module enforcing Node.js offline guard."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "offline_guard.cjs"
    path.write_text(_NODE_PRELOAD_SOURCE, encoding="utf-8")
    return path


def _repo_root(root: Path | None = None) -> Path:
    if root is not None:
        return Path(root).resolve()
    return Path(__file__).resolve().parent.parent


def _python_guarded_env(guard_dir: Path, repo_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    parts = [str(guard_dir), str(repo_root)]
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env[ENV_GUARD_FLAG] = "1"
    return env


def _node_guarded_env(preload_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    req_flag = f"--require {preload_path}"
    existing = env.get("NODE_OPTIONS", "").strip()
    env["NODE_OPTIONS"] = f"{existing} {req_flag}".strip() if existing else req_flag
    return env


_PYTHON_CONTROLS_SCRIPT = r"""
import json
import socket
import threading

from service.network_guard import NetworkGuardError

results = []

def check_blocked(name, fn):
    try:
        fn()
    except NetworkGuardError as exc:
        results.append({"name": name, "passed": True, "detail": str(exc)})
    except Exception as exc:
        results.append({"name": name, "passed": False, "detail": f"wrong exception {type(exc).__name__}: {exc}"})
    else:
        results.append({"name": name, "passed": False, "detail": "call succeeded instead of raising NetworkGuardError"})

check_blocked(
    "python_create_connection_non_loopback",
    lambda: socket.create_connection(("example.com", 443), timeout=1),
)

def _raw_connect():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.connect(("8.8.8.8", 53))
    finally:
        s.close()

check_blocked("python_socket_connect_non_loopback", _raw_connect)

def _udp_sendto():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.sendto(b"x", ("8.8.8.8", 53))
    finally:
        s.close()

check_blocked("python_udp_sendto_non_loopback", _udp_sendto)
check_blocked("python_getaddrinfo_non_loopback", lambda: socket.getaddrinfo("example.com", 443))
check_blocked("python_gethostbyname_non_loopback", lambda: socket.gethostbyname("example.com"))
check_blocked(
    "python_mapped_ipv6_loopback_denied",
    lambda: socket.create_connection(("::ffff:127.0.0.1", 80), timeout=1),
)

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.bind(("127.0.0.1", 0))
srv.listen(2)
port = srv.getsockname()[1]

def _accept():
    try:
        conn, _ = srv.accept()
        conn.close()
    except OSError:
        pass

t = threading.Thread(target=_accept, daemon=True)
t.start()
try:
    with socket.create_connection(("127.0.0.1", port), timeout=2):
        pass
    results.append({"name": "python_loopback_connect_allowed", "passed": True, "detail": f"connected 127.0.0.1:{port}"})
except Exception as exc:
    results.append({"name": "python_loopback_connect_allowed", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
finally:
    srv.close()
    t.join(timeout=2)

print(json.dumps(results))
"""


_NODE_CONTROLS_SCRIPT = r"""
'use strict';
const net = require('node:net');
const http = require('node:http');
const dns = require('node:dns');

async function run() {
  const results = [];

  function checkSyncBlocked(name, fn) {
    try {
      fn();
      results.push({ name, passed: false, detail: 'call succeeded instead of throwing OfflineNetworkError' });
    } catch (err) {
      if (err && err.name === 'OfflineNetworkError') {
        results.push({ name, passed: true, detail: err.message });
      } else {
        results.push({ name, passed: false, detail: `wrong error ${err && err.name}: ${err && err.message}` });
      }
    }
  }

  checkSyncBlocked('node_net_connect_non_loopback', () => net.connect(443, '8.8.8.8'));
  checkSyncBlocked('node_http_get_non_loopback', () => http.get('http://example.com/'));
  checkSyncBlocked('node_dns_lookup_non_loopback', () => dns.lookup('example.com', () => {}));
  checkSyncBlocked('node_mapped_ipv6_loopback_denied', () => net.connect(80, '::ffff:127.0.0.1'));

  try {
    await fetch('https://example.com/');
    results.push({ name: 'node_fetch_non_loopback', passed: false, detail: 'fetch resolved instead of rejecting' });
  } catch (err) {
    if (err && err.name === 'OfflineNetworkError') {
      results.push({ name: 'node_fetch_non_loopback', passed: true, detail: err.message });
    } else {
      results.push({ name: 'node_fetch_non_loopback', passed: false, detail: `wrong error ${err && err.name}: ${err && err.message}` });
    }
  }

  await new Promise((resolve) => {
    const srv = http.createServer((_req, res) => {
      res.writeHead(200, { 'Content-Type': 'text/plain' });
      res.end('ok');
    });
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      const req = http.get(`http://127.0.0.1:${port}/`, (res) => {
        res.resume();
        res.on('end', () => {
          const ok = res.statusCode === 200;
          results.push({
            name: 'node_loopback_http_allowed',
            passed: ok,
            detail: `HTTP ${res.statusCode} from 127.0.0.1:${port}`,
          });
          srv.close(() => resolve());
        });
      });
      req.on('error', (err) => {
        results.push({ name: 'node_loopback_http_allowed', passed: false, detail: String(err) });
        srv.close(() => resolve());
      });
    });
  });

  console.log(JSON.stringify(results));
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


def verify_python_guard_controls(repo_root: Path | None = None) -> list[ControlCheck]:
    """Run Python positive & loopback controls in a real guarded child process."""
    root = _repo_root(repo_root)
    tmp = Path(tempfile.mkdtemp(prefix="offline_py_ctrl_"))
    try:
        write_python_sitecustomize(tmp)
        env = _python_guarded_env(tmp, root)
        proc = subprocess.run(
            [sys.executable, "-c", _PYTHON_CONTROLS_SCRIPT],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return [
                ControlCheck(
                    name="python_controls_runner",
                    passed=False,
                    detail=f"exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:400]}",
                )
            ]
        raw = json.loads(proc.stdout.strip().splitlines()[-1])
        return [ControlCheck(name=r["name"], passed=bool(r["passed"]), detail=str(r["detail"])) for r in raw]
    except Exception as exc:
        return [ControlCheck(name="python_controls_runner", passed=False, detail=f"{type(exc).__name__}: {exc}")]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def verify_node_guard_controls(repo_root: Path | None = None) -> list[ControlCheck]:
    """Run Node.js positive & loopback controls in a real guarded child process."""
    root = _repo_root(repo_root)
    tmp = Path(tempfile.mkdtemp(prefix="offline_node_ctrl_"))
    try:
        preload = write_node_offline_preload(tmp)
        env = _node_guarded_env(preload)
        proc = subprocess.run(
            ["node", "-e", _NODE_CONTROLS_SCRIPT],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return [
                ControlCheck(
                    name="node_controls_runner",
                    passed=False,
                    detail=f"exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:400]}",
                )
            ]
        raw = json.loads(proc.stdout.strip().splitlines()[-1])
        return [ControlCheck(name=r["name"], passed=bool(r["passed"]), detail=str(r["detail"])) for r in raw]
    except Exception as exc:
        return [ControlCheck(name="node_controls_runner", passed=False, detail=f"{type(exc).__name__}: {exc}")]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _parse_python_gate_output(output: str) -> tuple[int, int, int, int, str]:
    match = _RUN_GATE_RE.search(output)
    if not match:
        last_lines = " | ".join(line.strip() for line in output.strip().splitlines()[-5:] if line.strip())
        return 0, 0, 0, 0, last_lines
    run = int(match.group("run"))
    skipped = int(match.group("skipped"))
    failures = int(match.group("failures") or 0)
    errors = int(match.group("errors") or 0)
    failed = failures + errors
    passed = max(0, run - skipped - failed)
    return run, passed, failed, skipped, match.group(0)


def _parse_node_test_output(output: str) -> tuple[int, int, int, int, str]:
    def _last(key: str) -> int:
        matches = _NODE_METRIC_RE[key].findall(output)
        return int(matches[-1]) if matches else 0

    tests_run = _last("tests")
    tests_passed = _last("pass")
    tests_failed = _last("fail")
    tests_skipped = _last("skipped")
    summary = f"tests={tests_run} pass={tests_passed} fail={tests_failed} skipped={tests_skipped}"
    return tests_run, tests_passed, tests_failed, tests_skipped, summary


def _run_python_suite(root: Path, jobs: int) -> OfflineSuiteReport:
    tmp = Path(tempfile.mkdtemp(prefix="offline_py_suite_"))
    t0 = time.monotonic()
    try:
        write_python_sitecustomize(tmp)
        env = _python_guarded_env(tmp, root)
        proc = subprocess.run(
            [sys.executable, str(root / "scripts" / "run_gate.py"), "--jobs", str(jobs)],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        duration = time.monotonic() - t0
        combined = f"{proc.stdout}\n{proc.stderr}"
        run, passed_cnt, failed_cnt, skipped_cnt, summary = _parse_python_gate_output(combined)
        return OfflineSuiteReport(
            suite="python",
            passed=(proc.returncode == 0 and failed_cnt == 0 and run > 0),
            returncode=proc.returncode,
            tests_run=run,
            tests_passed=passed_cnt,
            tests_failed=failed_cnt,
            tests_skipped=skipped_cnt,
            duration_seconds=duration,
            summary=summary,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_node_suite(root: Path, suite: str) -> OfflineSuiteReport:
    suite_dir = root / suite
    tmp = Path(tempfile.mkdtemp(prefix=f"offline_{suite}_suite_"))
    t0 = time.monotonic()
    try:
        preload = write_node_offline_preload(tmp)
        env = _node_guarded_env(preload)
        proc = subprocess.run(
            ["npm", "test"],
            cwd=suite_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        duration = time.monotonic() - t0
        combined = f"{proc.stdout}\n{proc.stderr}"
        run, passed_cnt, failed_cnt, skipped_cnt, summary = _parse_node_test_output(combined)
        return OfflineSuiteReport(
            suite=suite,
            passed=(proc.returncode == 0 and failed_cnt == 0 and run > 0),
            returncode=proc.returncode,
            tests_run=run,
            tests_passed=passed_cnt,
            tests_failed=failed_cnt,
            tests_skipped=skipped_cnt,
            duration_seconds=duration,
            summary=summary,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_offline_gate(
    suite: str,
    *,
    jobs: int = 8,
    repo_root: Path | None = None,
) -> OfflineGateReport:
    """Verify positive controls, then execute the selected offline test suite(s)."""
    root = _repo_root(repo_root)
    controls: list[ControlCheck] = []
    if suite in ("python", "all"):
        controls.extend(verify_python_guard_controls(root))
    if suite in ("docmodel", "editor", "all"):
        controls.extend(verify_node_guard_controls(root))

    controls_passed = bool(controls) and all(c.passed for c in controls)
    if not controls_passed:
        return OfflineGateReport(
            suite_arg=suite,
            controls_passed=False,
            controls=tuple(controls),
            suites=(),
            passed=False,
        )

    suite_reports: list[OfflineSuiteReport] = []
    targets = ("python", "docmodel", "editor") if suite == "all" else (suite,)
    for target in targets:
        if target == "python":
            suite_reports.append(_run_python_suite(root, jobs))
        else:
            suite_reports.append(_run_node_suite(root, target))

    overall_passed = controls_passed and all(s.passed for s in suite_reports)
    return OfflineGateReport(
        suite_arg=suite,
        controls_passed=controls_passed,
        controls=tuple(controls),
        suites=tuple(suite_reports),
        passed=overall_passed,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m service.offline_gate",
        description="Run test suites under hard loopback-only offline network enforcement (AP-06, I9).",
    )
    parser.add_argument(
        "--suite",
        required=True,
        choices=("python", "docmodel", "editor", "all"),
        help="Suite(s) to execute under the offline guard.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
        help="Worker count passed to scripts/run_gate.py for the python suite (default: 8).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit deterministic JSON report to stdout.",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    report = run_offline_gate(args.suite, jobs=args.jobs)
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        ctrl_ok = sum(1 for c in report.controls if c.passed)
        print(f"offline_gate controls: {ctrl_ok}/{len(report.controls)} passed")
        for s in report.suites:
            state = "OK" if s.passed else "FAILED"
            print(f"offline_gate suite={s.suite}: {state} ({s.summary}, {s.duration_seconds:.1f}s)")
    return 0 if report.passed else 1


__all__ = [
    "ControlCheck",
    "ENV_GUARD_FLAG",
    "NetworkGuardError",
    "NetworkPolicy",
    "OfflineGateReport",
    "OfflineSuiteReport",
    "check_host",
    "check_url",
    "install_offline_guard",
    "main",
    "offline_environment",
    "run_offline_gate",
    "verify_node_guard_controls",
    "verify_python_guard_controls",
    "write_node_offline_preload",
    "write_python_sitecustomize",
]


if __name__ == "__main__":
    sys.exit(main())
