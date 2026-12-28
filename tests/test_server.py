"""Integration tests for the local analysis service (SV-01) with a stub urllib client."""

import json
import queue
import socket
import struct
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from service import oversize
from service.network_guard import NetworkGuardError, NetworkPolicy
from service.server import AnalysisService, echo_handler


def _call(service, method, path, body=None):
    host, port = service.address
    req = urllib.request.Request(f"http://{host}:{port}{path}", data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def _post(service, payload):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return _call(service, "POST", "/v1/batch", data)


class RecordingHandler:
    def __init__(self):
        self.calls = []

    def __call__(self, items):
        self.calls.append(list(items))
        return [item["text"].upper() for item in items]


class AnalysisServiceTest(unittest.TestCase):
    def test_health(self):
        with AnalysisService(echo_handler, contract=False) as svc:
            self.assertEqual(_call(svc, "GET", "/v1/health"), (200, {"status": "ok"}))

    def test_batch_in_order_single_handler_call(self):
        handler = RecordingHandler()
        items = [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}, {"id": "c", "text": "z"}]
        with AnalysisService(handler, contract=False) as svc:
            status, body = _post(svc, {"items": items})
        self.assertEqual(status, 200)
        self.assertEqual(
            body["results"],
            [{"id": "a", "result": "X"}, {"id": "b", "result": "Y"}, {"id": "c", "result": "Z"}],
        )
        self.assertEqual(handler.calls, [items])

    def test_batch_preserves_optional_metadata_fields(self):
        from service.contract import node_hash

        handler = RecordingHandler()
        text = "Measured latency was 12 ms."
        items = [
            {
                "id": "b1",
                "text": text,
                "hash": node_hash(text),
                "level": "block",
                "section_id": "sec-results",
                "section_heading": "3. Results",
            },
            {
                "id": "b2",
                "text": "Minimal item without optional fields.",
            },
        ]
        with AnalysisService(handler, contract=False) as svc:
            status, body = _post(svc, {"items": items})
        self.assertEqual(status, 200)
        self.assertEqual(len(body["results"]), 2)
        self.assertEqual(handler.calls, [items])

        # Also verify with SV-03 contract=True enabled
        handler_c = RecordingHandler()
        t2 = "Second block."
        items_c = [
            {
                "id": "b1",
                "text": text,
                "hash": node_hash(text),
                "level": "block",
                "section_id": "sec-results",
                "section_heading": "3. Results",
            },
            {
                "id": "b2",
                "text": t2,
                "hash": node_hash(t2),
            },
        ]
        with AnalysisService(handler_c, contract=True) as svc:
            status, _ = _post(svc, {"items": items_c})
        self.assertEqual(status, 200)
        self.assertEqual(handler_c.calls, [items_c])

    def test_batch_rejects_non_string_optional_metadata_400(self):
        with AnalysisService(echo_handler, contract=False) as svc:
            for field in ("hash", "level", "section_id", "section_heading"):
                for bad_val in (123, True, None, ["a"], {"k": "v"}):
                    with self.subTest(field=field, bad_val=bad_val):
                        status, body = _post(
                            svc,
                            {"items": [{"id": "a", "text": "x", field: bad_val}]},
                        )
                        self.assertEqual(status, 400)
                        self.assertIn("error", body)

    def test_bad_requests_400(self):
        with AnalysisService(echo_handler, max_batch=2, contract=False) as svc:
            cases = [
                b"{not json",
                {"items": "nope"},
                {"nope": []},
                {"items": [{"id": 1, "text": "x"}]},
                {"items": [{"id": "a"}]},
                {"items": ["a"]},
                [1, 2],
                {"items": [{"id": str(i), "text": "t"} for i in range(3)]},
            ]
            for case in cases:
                with self.subTest(case=case):
                    status, body = _post(svc, case)
                    self.assertEqual(status, 400)
                    self.assertIn("error", body)
            self.assertEqual(_call(svc, "GET", "/v1/health")[0], 200)

    def test_oversize_body_413(self):
        with AnalysisService(echo_handler, max_body_bytes=64, contract=False) as svc:
            status, body = _post(svc, {"items": [{"id": "a", "text": "x" * 200}]})
        self.assertEqual(status, 413)
        self.assertIn("error", body)

    def test_unknown_path_404(self):
        with AnalysisService(echo_handler, contract=False) as svc:
            self.assertEqual(_call(svc, "GET", "/nope")[0], 404)
            self.assertEqual(_call(svc, "POST", "/nope", b"{}")[0], 404)

    def test_non_loopback_bind_refused(self):
        with self.assertRaises(NetworkGuardError):
            AnalysisService(echo_handler, host="0.0.0.0")
        with self.assertRaises(NetworkGuardError):
            AnalysisService(echo_handler, host="192.0.2.1")

    def test_handler_outbound_connect_denied_500(self):
        seen = []

        def leaky(items):
            try:
                socket.create_connection(("192.0.2.1", 80), timeout=1)
            except NetworkGuardError as exc:
                seen.append(exc)
                raise
            return [None for _ in items]

        with AnalysisService(leaky, policy=NetworkPolicy(), contract=False) as svc:
            status, body = _post(svc, {"items": [{"id": "a", "text": "x"}]})
            self.assertEqual(status, 500)
            self.assertIn("error", body)
            self.assertEqual(len(seen), 1)
            self.assertEqual(_call(svc, "GET", "/v1/health")[0], 200)

    def test_stop_releases_port(self):
        svc = AnalysisService(echo_handler, contract=False)
        svc.start()
        host, port = svc.address
        svc.stop()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, port))
        finally:
            s.close()

    def test_debug_endpoint_unconfigured_returns_404(self):
        with AnalysisService(echo_handler, contract=False) as svc:
            status, body = _call(svc, "GET", "/v1/debug")
            self.assertEqual(status, 404)
            self.assertEqual(body, {"error": "debug endpoint not configured"})

    def test_debug_endpoint_configured_returns_200_json(self):
        calls = 0

        def debug_fn():
            nonlocal calls
            calls += 1
            return {"caches": [], "latency": [], "disagreement": [], "calls": calls}

        with AnalysisService(echo_handler, contract=False, debug_handler=debug_fn) as svc:
            status, body = _call(svc, "GET", "/v1/debug")
            self.assertEqual(status, 200)
            self.assertEqual(body["calls"], 1)
            status2, body2 = _call(svc, "GET", "/v1/debug")
            self.assertEqual(status2, 200)
            self.assertEqual(body2["calls"], 2)

    def test_debug_endpoint_rejects_nan_and_hides_exception_details(self):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val):
                def bad_debug(v=bad_val):
                    return {"bad": v}

                with AnalysisService(echo_handler, contract=False, debug_handler=bad_debug) as svc:
                    status, body = _call(svc, "GET", "/v1/debug")
                    self.assertEqual(status, 500)
                    self.assertEqual(body, {"error": "debug handler failed"})
                    self.assertNotIn("Traceback", body["error"])

        def failing_debug():
            raise RuntimeError("SECRET_TOKEN_12345 in /private/path")

        with AnalysisService(echo_handler, contract=False, debug_handler=failing_debug) as svc:
            status, body = _call(svc, "GET", "/v1/debug")
            self.assertEqual(status, 500)
            self.assertIn("error", body)
            self.assertNotIn("SECRET_TOKEN_12345", body["error"])
            self.assertNotIn("Traceback", body["error"])
            # Server remains healthy after debug handler exception
            self.assertEqual(_call(svc, "GET", "/v1/health"), (200, {"status": "ok"}))

    def test_batch_rejects_non_finite_floats_with_500_strict_json(self):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val):
                def bad_handler(items, v=bad_val):
                    return [{"score": v} for _ in items]

                with AnalysisService(bad_handler, contract=False) as svc:
                    status, body = _post(svc, {"items": [{"id": "a", "text": "x"}]})
                    self.assertEqual(status, 500)
                    self.assertIn("error", body)
                    self.assertIn("ValueError", body["error"])
                    self.assertEqual(_call(svc, "GET", "/v1/health"), (200, {"status": "ok"}))

    def test_request_handler_send_enforces_strict_json_without_allow_nan_kwarg(self):
        import inspect

        svc = AnalysisService(echo_handler, contract=False)
        try:
            sig = inspect.signature(svc._server.RequestHandlerClass._send)
            self.assertNotIn("allow_nan", sig.parameters)
        finally:
            svc.stop()

    def test_debug_endpoint_read_only_methods_return_405(self):
        with AnalysisService(echo_handler, contract=False, debug_handler=lambda: {"ok": True}) as svc:
            for method, payload in (("POST", b"{}"), ("PUT", b"{}"), ("DELETE", None)):
                with self.subTest(method=method):
                    status, body = _call(svc, method, "/v1/debug", payload)
                    self.assertEqual(status, 405)
                    self.assertIn("error", body)

    def test_debug_handler_must_be_callable_or_none(self):
        with self.assertRaises(TypeError):
            AnalysisService(echo_handler, contract=False, debug_handler="not-callable")  # type: ignore[arg-type]

    def test_batch_deleted_sections_forwarded_to_handle_batch(self):
        class BatchAwareHandler:
            def __init__(self):
                self.direct_calls = []
                self.batch_calls = []

            def __call__(self, items):
                self.direct_calls.append(list(items))
                return [item["text"].upper() for item in items]

            def handle_batch(self, items, *, deleted_sections=()):
                self.batch_calls.append((list(items), tuple(deleted_sections)))
                return [item["text"].upper() for item in items]

        handler = BatchAwareHandler()
        with AnalysisService(handler, max_batch=4, contract=False) as svc:
            status, body = _post(
                svc,
                {
                    "items": [{"id": "s1", "text": "hello"}],
                    "deleted_sections": ["sec-2", "sec-3"],
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(body["results"], [{"id": "s1", "result": "HELLO"}])

            status_empty, body_empty = _post(
                svc,
                {"items": [], "deleted_sections": ["sec-1"]},
            )
            self.assertEqual(status_empty, 200)
            self.assertEqual(body_empty, {"results": []})

            # Absent or None deleted_sections preserves plain __call__ dispatch
            status_plain, body_plain = _post(
                svc,
                {"items": [{"id": "s2", "text": "ok"}], "deleted_sections": None},
            )
            self.assertEqual(status_plain, 200)
            self.assertEqual(body_plain["results"], [{"id": "s2", "result": "OK"}])

        self.assertEqual(
            handler.batch_calls,
            [
                ([{"id": "s1", "text": "hello"}], ("sec-2", "sec-3")),
                ([], ("sec-1",)),
            ],
        )
        self.assertEqual(handler.direct_calls, [[{"id": "s2", "text": "ok"}]])

    def test_batch_deleted_sections_invalid_rejected_400(self):
        with AnalysisService(echo_handler, max_batch=2, contract=False) as svc:
            bad_cases = [
                {"items": [], "deleted_sections": "sec-1"},
                {"items": [], "deleted_sections": 123},
                {"items": [], "deleted_sections": {"sec-1": True}},
                {"items": [], "deleted_sections": [""]},
                {"items": [], "deleted_sections": ["   "]},
                {"items": [], "deleted_sections": [123]},
                {"items": [], "deleted_sections": [None]},
                {"items": [], "deleted_sections": ["sec-1", "sec-2", "sec-3"]},
            ]
            for case in bad_cases:
                with self.subTest(case=case):
                    status, body = _post(svc, case)
                    self.assertEqual(status, 400)
                    self.assertIn("error", body)
            self.assertEqual(_call(svc, "GET", "/v1/health")[0], 200)

    def test_create_analysis_service_deleted_sections_and_debug_endpoint(self):
        from analysis.signals import BANNED_WORDS
        from service.analysis_handler import create_analysis_service
        from service.contract import node_hash

        svc, handler = create_analysis_service(
            embed_fn=lambda nodes: {n.node_id: (1.0,) for n in nodes},
            classify_fn=lambda nodes, embs: [],
            slow_review_fn=lambda text, ctx: [],
            enforce_gates=False,
        )
        t1 = "Loopback section one."
        t2 = "Loopback section two."
        try:
            with svc:
                s1, b1 = _post(
                    svc,
                    {
                        "items": [
                            {"id": "sec-1::s0", "section_id": "sec-1", "text": t1, "hash": node_hash(t1)},
                            {"id": "sec-2::s0", "section_id": "sec-2", "text": t2, "hash": node_hash(t2)},
                        ]
                    },
                )
                self.assertEqual(s1, 200)
                self.assertEqual(len(b1["results"]), 2)

                s2, b2 = _post(
                    svc,
                    {"items": [], "deleted_sections": ["sec-1", "sec-1", "sec-2"]},
                )
                self.assertEqual(s2, 200)
                self.assertEqual(b2, {"results": []})

                dbg_status, dbg_body = _call(svc, "GET", "/v1/debug")
                self.assertEqual(dbg_status, 200)
                self.assertEqual(dbg_body["forgotten_sections_total"], 2)
                serialized = json.dumps(dbg_body).lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, serialized)
        finally:
            handler.shutdown(wait=True)

        self.assertEqual(len(handler._section_nodes), 0)
        self.assertEqual(len(handler._fast_path._section_nodes), 0)
        self.assertEqual(len(handler._fast_path._node_section), 0)


class OversizeBodyChecks:
    """LP-15: the 413 reaches a client that is still sending; shared by both servers' tests.

    ``serve(ends)`` starts a server whose handler class went through ``recording`` and returns
    ``(port, path)``. Waits are on the handler's end, with a timeout, never a fixed sleep.
    """

    PIECE = b"x" * 100_000
    WAIT = 30.0  # for the handler's end, far above the bounds the tests set

    def serve(self, ends):
        raise NotImplementedError

    @staticmethod
    def recording(handler_class, ends):
        """The handler class, putting what ``handle`` raised (or None) in ``ends`` as it returns."""

        class Recording(handler_class):
            def handle(self):
                raised = None
                try:
                    super().handle()
                except BaseException as exc:
                    raised = exc
                    raise
                finally:
                    ends.put(raised)

        return Recording

    def bounds(self, *, seconds, size=8 << 20):
        for name, value in (("DRAIN_SECONDS", seconds), ("DRAIN_MAX_BYTES", size)):
            patcher = mock.patch.object(oversize, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def announce(self, port, path, length):
        """A connection that has sent the request head and none of the body."""
        conn = socket.create_connection(("127.0.0.1", port), timeout=self.WAIT)
        self.addCleanup(conn.close)
        conn.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                     "Content-Type: application/json\r\n"
                     f"Content-Length: {length}\r\n\r\n".encode())
        return conn

    def reply(self, conn):
        """Everything up to the server's half-close: the status and the JSON body."""
        data = b""
        while piece := conn.recv(65536):
            data += piece
        head, _, body = data.partition(b"\r\n\r\n")
        return int(head.split()[1]), json.loads(body)

    def assert_clean_end(self, ends):
        self.assertIsNone(ends.get(timeout=self.WAIT))

    def test_slow_client_sending_the_whole_body_gets_its_413(self):
        ends = queue.Queue()
        port, path = self.serve(ends)
        for attempt in range(4):
            with self.subTest(attempt=attempt):
                conn = self.announce(port, path, 12 * len(self.PIECE))
                try:
                    for _ in range(12):
                        conn.sendall(self.PIECE)
                        time.sleep(0.05)  # the client's own pace, not a wait for the server
                    status, body = self.reply(conn)
                except OSError as exc:
                    status, body = f"413 lost: {exc!r}", {}
                self.assertEqual(status, 413)
                self.assertIn("error", body)
                self.assert_clean_end(ends)

    def test_client_that_never_sends_gets_its_413_first_and_is_closed_after_the_bound(self):
        self.bounds(seconds=5.0)
        ends = queue.Queue()
        port, path = self.serve(ends)
        start = time.monotonic()
        conn = self.announce(port, path, 2_000_000)
        self.assertEqual(self.reply(conn)[0], 413)
        self.assertLess(time.monotonic() - start, 5.0)
        self.assertTrue(ends.empty(), "the handler ended without waiting for the body")
        self.assert_clean_end(ends)
        self.assertGreaterEqual(time.monotonic() - start, 5.0)

    def test_time_bound_is_a_total_not_a_limit_per_read(self):
        self.bounds(seconds=1.0)
        ends = queue.Queue()
        port, path = self.serve(ends)
        conn = self.announce(port, path, 2_000_000)
        give_up = time.monotonic() + self.WAIT
        while ends.empty() and time.monotonic() < give_up:
            try:
                conn.sendall(b"x")
            except OSError:
                break  # closed on us, as it should be
            time.sleep(0.05)
        self.assertLess(time.monotonic(), give_up, "a trickling client held the handler")
        self.assert_clean_end(ends)

    def test_client_beyond_the_byte_bound_is_cut_off(self):
        # The time bound lies beyond WAIT, so only the byte bound can end the handler in time.
        self.bounds(seconds=10 * self.WAIT, size=300_000)
        ends = queue.Queue()
        port, path = self.serve(ends)
        declared = 100_000_000
        conn = self.announce(port, path, declared)
        sent = 0
        with self.assertRaises(OSError):
            while sent < declared:
                conn.sendall(self.PIECE)
                sent += len(self.PIECE)
        self.assertLess(sent, declared)
        self.assert_clean_end(ends)

    def test_byte_bound_ends_the_read_while_the_client_holds_the_connection(self):
        self.bounds(seconds=10 * self.WAIT, size=300_000)
        ends = queue.Queue()
        port, path = self.serve(ends)
        conn = self.announce(port, path, 2_000_000)
        self.assertEqual(self.reply(conn)[0], 413)
        conn.sendall(self.PIECE * 2)
        with self.assertRaises(queue.Empty):
            ends.get(timeout=0.3)  # below the bound the handler still reads
        conn.sendall(self.PIECE)
        self.assert_clean_end(ends)

    def test_client_that_disconnects_meanwhile_raises_nothing(self):
        self.bounds(seconds=10 * self.WAIT)
        ends = queue.Queue()
        port, path = self.serve(ends)
        for reset in (False, True):
            with self.subTest(reset=reset):
                conn = self.announce(port, path, 2_000_000)
                self.assertEqual(self.reply(conn)[0], 413)
                conn.sendall(self.PIECE)
                self.assertTrue(ends.empty(), "the handler ended while the client was sending")
                if reset:
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                conn.close()
                self.assert_clean_end(ends)


class AnalysisServiceOversizeTest(OversizeBodyChecks, unittest.TestCase):
    def serve(self, ends):
        svc = AnalysisService(echo_handler, contract=False)
        svc._server.RequestHandlerClass = self.recording(svc._server.RequestHandlerClass, ends)
        svc.start()
        self.addCleanup(svc.stop)
        return svc.address[1], "/v1/batch"


class ExportContextEndpointTest(unittest.TestCase):
    """Tests for POST /v1/export-context LLM context export endpoint (D-211 M2a)."""

    @staticmethod
    def _sample_signals() -> list[dict]:
        from analysis.signal_contract import (
            PairedAnchor,
            SignalPair,
            SignalProvenance,
            build_signal_v2,
        )

        prov = SignalProvenance(basis="LLM-built provisional", expert_count=0)
        ts = "2026-12-28T06:00:00Z"
        pair_rep = SignalPair(
            pair_id="pair-rep-1",
            anchor_a=PairedAnchor(
                node_id="s1",
                section_id="sec-1",
                section_heading="Introduction",
                section_type="introduction",
                sentence_text="Thermal drift remained below two millivolts.",
                context_text="Thermal drift remained below two millivolts.",
                highlight_span=(0, 44),
            ),
            anchor_b=PairedAnchor(
                node_id="s9",
                section_id="sec-3",
                section_heading="Discussion",
                section_type="discussion",
                sentence_text="Thermal drift remained below two millivolts.",
                context_text="Thermal drift remained below two millivolts.",
                highlight_span=(0, 44),
            ),
        )
        pair_con = SignalPair(
            pair_id="pair-con-1",
            anchor_a=PairedAnchor(
                node_id="s2",
                section_id="sec-2",
                section_heading="Methods",
                section_type="methods",
                sentence_text="Pressure drop measured 18.5 kPa.",
                context_text="Pressure drop measured 18.5 kPa.",
                highlight_span=(0, 32),
            ),
            anchor_b=PairedAnchor(
                node_id="s8",
                section_id="sec-3",
                section_heading="Results",
                section_type="results",
                sentence_text="Pressure drop measured 31.2 kPa.",
                context_text="Pressure drop measured 31.2 kPa.",
                highlight_span=(0, 32),
            ),
        )
        return [
            build_signal_v2(
                node_id="s1",
                level="document",
                kind="source_coverage",
                subkind="unaddressed_source_item",
                label="Source coverage",
                confidence=0.88,
                method_ref="d192-source-coverage-retrieval",
                layer="provisional",
                computed_at=ts,
                provenance=prov,
                observation="unaddressed_source_item",
                section_id="sec-1",
                section_heading="Introduction",
                section_type="introduction",
                evidence={"fact_id": "fact-1"},
            ),
            build_signal_v2(
                node_id="s2",
                level="sentence",
                kind="cross_section_consistency",
                subkind="quantity_conflict",
                label="Cross-section quantity difference",
                confidence=0.91,
                method_ref="d192-consistency-numbers",
                layer="provisional",
                computed_at=ts,
                provenance=prov,
                observation="quantity_conflict",
                section_id="sec-2",
                section_heading="Methods",
                section_type="methods",
                pair=pair_con,
            ),
            build_signal_v2(
                node_id="s3",
                level="sentence",
                kind="contextual_density",
                subkind="framing_metadiscourse",
                label="Framing passage",
                confidence=0.77,
                method_ref="d192-contextual-density",
                layer="provisional",
                computed_at=ts,
                provenance=prov,
                observation="framing_metadiscourse",
                section_id="sec-1",
                section_heading="Introduction",
                section_type="introduction",
                evidence={"FluffCandidate": "internal", "concrete_count": 0},
            ),
            build_signal_v2(
                node_id="s1",
                level="sentence",
                kind="redundancy",
                subkind="repeated_passage",
                label="Repeated passage",
                confidence=0.96,
                method_ref="rd01-d194-cosine",
                layer="provisional",
                computed_at=ts,
                provenance=prov,
                observation="repeated_passage",
                section_id="sec-1",
                section_heading="Introduction",
                section_type="introduction",
                pair=pair_rep,
            ),
        ]

    def test_export_context_valid_signals_returns_200_envelope(self):
        from analysis.signals import NON_DIRECTIVE_BANNED_TERMS

        signals = self._sample_signals()
        with AnalysisService(echo_handler, contract=False) as svc:
            status, body = _call(
                svc,
                "POST",
                "/v1/export-context",
                json.dumps({"signals": signals}).encode(),
            )
        self.assertEqual(status, 200)
        self.assertEqual(body["schema"], "stw.signal/v2")
        self.assertIsInstance(body["epistemic_notice"], str)
        self.assertTrue(body["epistemic_notice"].strip())
        grounding_kinds = [entry["kind"] for entry in body["grounding_and_consistency"]]
        structural_kinds = [entry["kind"] for entry in body["structural_awareness_only"]]
        self.assertEqual(grounding_kinds, ["source_coverage", "cross_section_consistency"])
        self.assertEqual(structural_kinds, ["contextual_density", "repeated_passage"])
        raw = json.dumps(body)
        self.assertNotIn("FluffCandidate", raw)
        self.assertNotIn("detect_fluff", raw)
        self.assertNotIn("redundancy", raw)
        for term in NON_DIRECTIVE_BANNED_TERMS:
            self.assertNotIn(term.lower(), raw.lower())

    def test_export_context_bad_requests_return_400(self):
        with AnalysisService(echo_handler, contract=False) as svc:
            bad_cases = [
                b"{not json",
                json.dumps([1, 2, 3]).encode(),
                json.dumps({}).encode(),
                json.dumps({"signals": "not-a-list"}).encode(),
                json.dumps({"signals": ["not-a-mapping"]}).encode(),
                json.dumps({"signals": [{"schema": "wrong/v1"}]}).encode(),
            ]
            for payload in bad_cases:
                with self.subTest(payload=payload):
                    status, body = _call(svc, "POST", "/v1/export-context", payload)
                    self.assertEqual(status, 400)
                    self.assertIn("error", body)
            self.assertEqual(_call(svc, "GET", "/v1/health"), (200, {"status": "ok"}))

    def test_export_context_non_post_returns_405(self):
        with AnalysisService(echo_handler, contract=False) as svc:
            for method, payload in (("GET", None), ("PUT", b"{}"), ("DELETE", None)):
                with self.subTest(method=method):
                    status, body = _call(svc, method, "/v1/export-context", payload)
                    self.assertEqual(status, 405)
                    self.assertIn("error", body)


if __name__ == "__main__":
    unittest.main()
