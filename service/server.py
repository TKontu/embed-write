"""Local analysis service (SV-01): loopback HTTP, batched requests, stdlib only.

Endpoints: ``GET /v1/health``, ``GET /v1/debug`` (optional read-only AP-05 snapshot),
``POST /v1/batch`` with ``{"items": [{"id", "text"}, ...]}``, and
``POST /v1/export-context`` with ``{"signals": [...]}`` (wired to
``analysis.signal_contract.format_signals_for_llm_context`` for Stage-2 / UI LLM context export).
The handler is called once per request with the whole item list and returns one result per item.

Wires SV-05: the bind host is checked with ``check_host`` (fail closed) and the service runs inside
``guard_sockets`` for its lifetime, so outbound connects made by handlers are guarded.
SV-03: ``/v1/batch`` enforces the dirty-node contract (``service.contract.validate_items``) unless
constructed with ``contract=False``. Production client: ``service.client.AnalysisClient``.
"""

from __future__ import annotations

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Sequence

from service.contract import DEFAULT_MAX_NODE_CHARS, ContractError, validate_items
from service.network_guard import NetworkGuardError, NetworkPolicy, check_host, guard_sockets
from service.oversize import drain_refused_body

Handler = Callable[[Sequence[dict]], Sequence[Any]]


def echo_handler(items: Sequence[dict]) -> list:
    """Test handler: returns each item's text."""
    return [item["text"] for item in items]


class _BadRequest(Exception):
    pass


_OPTIONAL_STR_FIELDS: tuple[str, ...] = ("hash", "level", "section_id", "section_heading")


def _parse_batch_payload(
    raw: bytes,
    max_batch: int,
    max_node_chars: int | None = None,
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    """Parse a batch payload into ``(items, deleted_sections)`` (SV-03, LY-09)."""
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise _BadRequest(f"malformed JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise _BadRequest("body must be an object with an 'items' list")
    items = payload["items"]
    if len(items) > max_batch:
        raise _BadRequest(f"batch of {len(items)} exceeds max_batch {max_batch}")
    for i, item in enumerate(items):
        if not (
            isinstance(item, dict)
            and isinstance(item.get("id"), str)
            and isinstance(item.get("text"), str)
        ):
            raise _BadRequest(f"items[{i}] must have string 'id' and 'text'")
        for field in _OPTIONAL_STR_FIELDS:
            if field in item and not isinstance(item[field], str):
                raise _BadRequest(f"items[{i}].{field} must be a string")
    if max_node_chars is not None:
        try:
            validate_items(items, max_node_chars)
        except ContractError as exc:
            raise _BadRequest(f"contract: {exc}") from exc

    raw_deleted = payload.get("deleted_sections")
    if raw_deleted is None:
        deleted_sections: tuple[str, ...] = ()
    else:
        if not isinstance(raw_deleted, list):
            raise _BadRequest("deleted_sections must be a list of non-empty strings")
        if len(raw_deleted) > max_batch:
            raise _BadRequest(
                f"deleted_sections of {len(raw_deleted)} exceeds max_batch {max_batch}"
            )
        for i, sec_id in enumerate(raw_deleted):
            if not isinstance(sec_id, str) or not sec_id.strip():
                raise _BadRequest(f"deleted_sections[{i}] must be a non-empty string")
        deleted_sections = tuple(raw_deleted)

    out = []
    for item in items:
        parsed = {"id": item["id"], "text": item["text"]}
        for field in _OPTIONAL_STR_FIELDS:
            if field in item:
                parsed[field] = item[field]
        out.append(parsed)
    return out, deleted_sections


def _parse_items(raw: bytes, max_batch: int, max_node_chars: int | None = None) -> list:
    """Parse a batch; when ``max_node_chars`` is set, enforce the SV-03 dirty-node contract."""
    items, _ = _parse_batch_payload(raw, max_batch, max_node_chars)
    return items


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token!r}")


def _parse_export_context_payload(raw: bytes) -> list[dict[str, Any]]:
    """Parse a POST /v1/export-context body into a list of signal mappings."""
    try:
        payload = json.loads(raw, parse_constant=_reject_non_finite_constant)
    except (ValueError, UnicodeDecodeError) as exc:
        raise _BadRequest(f"malformed JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("signals"), list):
        raise _BadRequest("body must be an object with a 'signals' list")
    signals = payload["signals"]
    for i, sig in enumerate(signals):
        if not isinstance(sig, dict):
            raise _BadRequest(f"signals[{i}] must be a JSON object")
    return signals


class AnalysisService:
    """Loopback-only HTTP analysis service dispatching batches to a pluggable handler."""

    def __init__(
        self,
        handler: Handler,
        host: str = "127.0.0.1",
        port: int = 0,
        policy: NetworkPolicy = NetworkPolicy(),
        max_batch: int = 256,
        max_body_bytes: int = 1 << 20,
        contract: bool = True,
        max_node_chars: int = DEFAULT_MAX_NODE_CHARS,
        debug_handler: Callable[[], dict[str, Any]] | None = None,
    ):
        if debug_handler is not None and not callable(debug_handler):
            raise TypeError("debug_handler must be callable or None")
        check_host(host, port, policy)  # fail closed before binding
        self._handler = handler
        self._debug_handler = debug_handler
        self._policy = policy
        self._max_batch = max_batch
        self._max_body = max_body_bytes
        self._max_node_chars = max_node_chars if contract else None
        self._server = ThreadingHTTPServer((host, port), self._make_request_handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None
        self._guard: contextlib.ExitStack | None = None

    @property
    def address(self) -> tuple:
        return self._server.server_address[:2]

    def start(self) -> "AnalysisService":
        if self._thread is not None:
            return self
        guard = contextlib.ExitStack()
        guard.enter_context(guard_sockets(self._policy))
        self._guard = guard
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join()
            self._thread = None
        self._server.server_close()
        if self._guard is not None:
            self._guard.close()
            self._guard = None

    def __enter__(self) -> "AnalysisService":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _make_request_handler(self):
        service = self

        class _RequestHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def _send_bytes(self, status: int, data: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _send(self, status: int, body: dict) -> None:
                self._send_bytes(status, json.dumps(body, allow_nan=False).encode())

            def do_GET(self):
                if self.path == "/v1/health":
                    self._send(200, {"status": "ok"})
                elif self.path == "/v1/debug":
                    if service._debug_handler is None:
                        self._send(404, {"error": "debug endpoint not configured"})
                        return
                    try:
                        payload = service._debug_handler()
                        data = json.dumps(payload, allow_nan=False).encode()
                    except Exception:
                        self._send(500, {"error": "debug handler failed"})
                        return
                    self._send_bytes(200, data)
                elif self.path == "/v1/export-context":
                    self.close_connection = True
                    self._send(405, {"error": "method not allowed"})
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})

            def do_PUT(self):
                self.close_connection = True
                if self.path in ("/v1/debug", "/v1/export-context"):
                    self._send(405, {"error": "method not allowed"})
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})

            def do_DELETE(self):
                self.close_connection = True
                if self.path in ("/v1/debug", "/v1/export-context"):
                    self._send(405, {"error": "method not allowed"})
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})

            def do_POST(self):
                if self.path == "/v1/debug":
                    self.close_connection = True
                    self._send(405, {"error": "method not allowed"})
                    return
                if self.path == "/v1/export-context":
                    try:
                        length = int(self.headers.get("Content-Length", ""))
                    except ValueError:
                        self.close_connection = True
                        self._send(400, {"error": "Content-Length required"})
                        return
                    if length < 0 or length > service._max_body:
                        self.close_connection = True
                        self._send(413, {"error": f"body exceeds {service._max_body} bytes"})
                        drain_refused_body(self, length)
                        return
                    try:
                        signals = _parse_export_context_payload(self.rfile.read(length))
                    except _BadRequest as exc:
                        self._send(400, {"error": str(exc)})
                        return
                    try:
                        from analysis.signal_contract import format_signals_for_llm_context

                        envelope = format_signals_for_llm_context(signals)
                        raw_response = json.dumps(envelope, allow_nan=False).encode()
                    except (ValueError, TypeError) as exc:
                        self._send(400, {"error": str(exc)})
                        return
                    self._send_bytes(200, raw_response)
                    return
                if self.path != "/v1/batch":
                    self.close_connection = True
                    self._send(404, {"error": f"unknown path {self.path}"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    self.close_connection = True
                    self._send(400, {"error": "Content-Length required"})
                    return
                if length < 0 or length > service._max_body:
                    self.close_connection = True
                    self._send(413, {"error": f"body exceeds {service._max_body} bytes"})
                    drain_refused_body(self, length)
                    return
                try:
                    items, deleted_sections = _parse_batch_payload(
                        self.rfile.read(length), service._max_batch, service._max_node_chars
                    )
                except _BadRequest as exc:
                    self._send(400, {"error": str(exc)})
                    return
                try:
                    handle_batch_fn = getattr(service._handler, "handle_batch", None)
                    if deleted_sections and callable(handle_batch_fn):
                        outputs = list(
                            handle_batch_fn(items, deleted_sections=deleted_sections)
                        )
                    else:
                        outputs = list(service._handler(items))
                    if len(outputs) != len(items):
                        raise ValueError(
                            f"handler returned {len(outputs)} results for {len(items)} items"
                        )
                    results = [{"id": it["id"], "result": out} for it, out in zip(items, outputs)]
                    raw_response = json.dumps({"results": results}, allow_nan=False).encode()
                except NetworkGuardError as exc:
                    self._send(500, {"error": f"network guard: {exc}"})
                    return
                except Exception as exc:  # handler failure must not take the server down
                    self._send(500, {"error": f"handler failed: {type(exc).__name__}: {exc}"})
                    return
                self._send_bytes(200, raw_response)

        return _RequestHandler
