"""Tests for live two-layer analysis service handler (LY-01..LY-08, D-191, D-194)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from analysis.fast_path import DirtyNode, EditedSection
from analysis.label_store import CandidateLabelStore
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import BANNED_WORDS, Signal
from service.analysis_handler import (
    AnalysisHandlerError,
    TwoLayerAnalysisHandler,
    create_analysis_service,
)
from service.client import AnalysisClient
from service.network_guard import NetworkGuardError

REPO = Path(__file__).resolve().parents[1]


def _sig(
    node_id: str,
    kind: str = "move",
    *,
    level: str = "sentence",
    value: object = "report_finding_or_observation",
    confidence: float = 0.85,
    method_ref: str = "fast/mv135-bundle",
    layer: str = "provisional",
) -> Signal:
    return Signal(
        node_id=node_id,
        level=level,
        kind=kind,
        value=value,
        confidence=confidence,
        method_ref=method_ref,
        layer=layer,
        computed_at="2026-12-25T09:00:00Z",
    )


def _enable_flags(*kinds: str) -> dict[str, SignalFlag]:
    flags = default_flags()
    for kind in kinds:
        flags[kind] = replace(flags[kind], enabled=True)
    return flags


def _fake_embed(nodes: tuple[DirtyNode, ...]) -> dict[str, tuple[float, float]]:
    return {n.node_id: (float(len(n.text)), 1.0) for n in nodes}


def _fake_classify(nodes: tuple[DirtyNode, ...], embeddings: object) -> list[Signal]:
    del embeddings
    return [_sig(n.node_id, "move", confidence=0.85) for n in nodes]


class ModuleLoadIsolationTest(unittest.TestCase):
    def test_module_loads_without_heavy_dependencies(self):
        code = "\n".join(
            [
                "import sys",
                "import service.analysis_handler as m",
                "for banned in ('torch', 'transformers', 'onnxruntime', 'lmdb'):",
                "    assert banned not in sys.modules, f'{banned} must not be imported at load time'",
                "assert hasattr(m, 'TwoLayerAnalysisHandler')",
                "assert hasattr(m, 'AnalysisHandlerError')",
                "assert hasattr(m, 'create_analysis_service')",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class LiveVisibilityAndGatePolicyTest(unittest.TestCase):
    def test_loads_real_g04_visibility_and_respects_i6_gates(self):
        handler = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            redundancy_fn=lambda nodes, embs: [
                _sig(
                    n.node_id,
                    "redundancy",
                    value={"paired_node_id": "s0", "repetition": True},
                    confidence=0.92,
                    method_ref="rd-fast/d194",
                )
                for n in nodes
            ],
        )
        try:
            # Real experiments/results/G-04.md visibility policy
            self.assertTrue(handler.visibility.gate_passed)
            self.assertEqual(handler.visibility.mode_for("move"), "cautious")
            self.assertEqual(handler.visibility.mode_for("redundancy"), "show_provisional")
            self.assertEqual(handler.visibility.mode_for("hedged"), "show_provisional")
            self.assertEqual(
                handler.visibility.mode_for("states_own_conclusion"), "show_provisional"
            )

            # I6: redundancy gate G-04 passed -> enabled by default; move gate G-01 pending -> off
            self.assertTrue(handler.flags["redundancy"].enabled)
            self.assertFalse(handler.flags["move"].enabled)

            res = handler.on_dirty(
                [DirtyNode(node_id="s1", text="Repeated observation.", section_id="sec1")]
            )
            kinds = [sig["kind"] for sig in res["visible"]]
            self.assertEqual(kinds, ["redundancy"])
            self.assertEqual(res["visible"][0]["value"]["paired_node_id"], "s0")
            self.assertEqual(res["visible"][0]["layer"], "provisional")
        finally:
            handler.shutdown()

    def test_cautious_move_filtered_until_show_cautious_true(self):
        flags = _enable_flags("move", "redundancy")
        handler_hidden = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            signal_flags=flags,
            enforce_gates=False,
            show_cautious=False,
        )
        handler_shown = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            signal_flags=flags,
            enforce_gates=False,
            show_cautious=True,
        )
        try:
            node = DirtyNode(node_id="s1", text="We found a clear pattern.", section_id="sec1")
            res_hidden = handler_hidden.on_dirty([node])
            self.assertEqual(res_hidden["emitted_count"], 1)
            self.assertEqual(res_hidden["visible"], [])

            res_shown = handler_shown.on_dirty([node])
            self.assertEqual(len(res_shown["visible"]), 1)
            self.assertEqual(res_shown["visible"][0]["kind"], "move")
            self.assertEqual(res_shown["visible"][0]["layer"], "provisional")
        finally:
            handler_hidden.shutdown()
            handler_shown.shutdown()


class TwoLayerAsyncDistillationAndMonitorTest(unittest.TestCase):
    def test_non_blocking_slow_path_distillation_and_disagreement_monitor(self):
        slow_started = threading.Event()
        allow_slow_finish = threading.Event()

        def slow_review(text: str, context: dict) -> list[Signal]:
            slow_started.set()
            allow_slow_finish.wait(timeout=5.0)
            out: list[Signal] = []
            if "First synthetic sentence." in text:
                out.append(
                    _sig(
                        "s1",
                        "move",
                        value="explain_mechanism_or_cause",
                        confidence=0.95,
                        method_ref="slow/llm-v1",
                        layer="confirmed",
                    )
                )
            if "Second synthetic sentence." in text:
                out.append(
                    _sig(
                        "s2",
                        "move",
                        value="report_finding_or_observation",
                        confidence=0.93,
                        method_ref="slow/llm-v1",
                        layer="confirmed",
                    )
                )
            return out

        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "candidates.jsonl"
            label_store = CandidateLabelStore(store_path)

            handler = TwoLayerAnalysisHandler(
                embed_fn=_fake_embed,
                classify_fn=lambda nodes, embs: [
                    _sig(
                        n.node_id,
                        "move",
                        value="report_finding_or_observation",
                        confidence=0.60,
                        method_ref="fast/mv135-bundle",
                        layer="provisional",
                    )
                    for n in nodes
                ],
                slow_review_fn=slow_review,
                label_store=label_store,
                model_version="slow-llm-v1",
                signal_flags=_enable_flags("move", "redundancy"),
                enforce_gates=False,
                show_cautious=True,
                triage_cutoff=0.7302,
            )
            try:
                n1 = DirtyNode(node_id="s1", text="First synthetic sentence.", section_id="sec1")
                n2 = DirtyNode(node_id="s2", text="Second synthetic sentence.", section_id="sec1")
                sec = EditedSection(
                    section_id="sec1",
                    text="First synthetic sentence. Second synthetic sentence.",
                    context={"model": "slow-llm-v1"},
                    sentence_hashes={
                        "s1": n1.resolved_hash(),
                        "s2": n2.resolved_hash(),
                    },
                )

                # Warm fast path must return well under 100 ms without waiting for slow_review
                res = handler.on_dirty([n1, n2], edited_sections=[sec])
                self.assertLess(res["elapsed_ms"], 100.0)
                self.assertGreaterEqual(res["triaged_count"], 1)
                self.assertTrue(slow_started.wait(timeout=2.0))

                # Let slow path complete and flush via shutdown(wait=True)
                allow_slow_finish.set()
                handler.shutdown(wait=True)

                # Confirmed signals replaced provisional in reconciler
                cur_s1 = handler.current_signal("s1", "sentence", "move")
                self.assertIsNotNone(cur_s1)
                self.assertEqual(cur_s1["layer"], "confirmed")
                self.assertEqual(cur_s1["value"], "explain_mechanism_or_cause")

                # DS-01 CandidateLabelStore recorded accepted fresh slow-layer verdicts
                candidates = list(label_store.iter_candidates())
                self.assertGreaterEqual(len(candidates), 2)
                self.assertTrue(all(c["source"] == "slow_layer" for c in candidates))
                self.assertTrue(all(c["model_version"] == "slow-llm-v1" for c in candidates))

                # LY-08 DisagreementMonitor tracked fast-vs-slow comparison (1 disagreed, 1 agreed)
                payload = handler.debug_payload()
                serialized = json.dumps(payload).lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, serialized)
                move_stats = payload["disagreement"]["kinds"]["move"]
                self.assertGreaterEqual(move_stats["total"], 2)
                self.assertGreaterEqual(move_stats["disagreements"], 1)
                self.assertIsNotNone(move_stats["rate"])
            finally:
                allow_slow_finish.set()
                handler.shutdown(wait=True)

    def test_d194_objective_paired_repetition_and_warm_latency_under_100ms(self):
        def objective_redundancy_fn(nodes: tuple[DirtyNode, ...], embeddings: object) -> list[Signal]:
            del embeddings
            if len(nodes) < 2:
                return []
            a, b = nodes[0], nodes[1]
            return [
                _sig(
                    a.node_id,
                    "redundancy",
                    value={"paired_node_id": b.node_id, "pair_ids": [a.node_id, b.node_id]},
                    confidence=0.94,
                    method_ref="rd-fast/d194-objective",
                ),
                _sig(
                    b.node_id,
                    "redundancy",
                    value={"paired_node_id": a.node_id, "pair_ids": [a.node_id, b.node_id]},
                    confidence=0.94,
                    method_ref="rd-fast/d194-objective",
                ),
            ]

        handler = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            redundancy_fn=objective_redundancy_fn,
        )
        try:
            nodes = [
                DirtyNode(node_id="s1", text="Alpha repeats beta.", section_id="sec1"),
                DirtyNode(node_id="s2", text="Beta repeats alpha.", section_id="sec2"),
            ]
            # Warm-up pass
            handler.on_dirty(nodes)
            # Timed warm pass
            res = handler.on_dirty(nodes)
            self.assertLess(res["elapsed_ms"], 100.0)
            self.assertEqual(len(res["visible"]), 2)
            by_node = {s["node_id"]: s for s in res["visible"]}
            self.assertEqual(by_node["s1"]["value"]["paired_node_id"], "s2")
            self.assertEqual(by_node["s2"]["value"]["paired_node_id"], "s1")
            self.assertEqual(by_node["s1"]["method_ref"], "rd-fast/d194-objective")
            self.assertEqual(by_node["s1"]["layer"], "provisional")
        finally:
            handler.shutdown()

    def test_forget_section_drops_slow_state(self):
        handler = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=lambda text, ctx: [
                _sig("s1", "redundancy", value={"paired_node_id": "s0"}, layer="confirmed")
            ],
        )
        try:
            n1 = DirtyNode(node_id="s1", text="Text one.", section_id="sec1")
            handler.on_dirty([n1], edited_sections=[EditedSection("sec1", "Text one.")])
            handler.forget_section("sec1")
            with self.assertRaises(AnalysisHandlerError):
                handler.forget_section("")
        finally:
            handler.shutdown()


class LoopbackServiceIntegrationTest(unittest.TestCase):
    def test_serves_v1_batch_over_loopback_and_rejects_non_loopback(self):
        with self.assertRaises(NetworkGuardError):
            create_analysis_service(
                embed_fn=_fake_embed,
                classify_fn=_fake_classify,
                host="0.0.0.0",
            )

        service, handler = create_analysis_service(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            redundancy_fn=lambda nodes, embs: [
                _sig(
                    n.node_id,
                    "redundancy",
                    value={"paired_node_id": "s0"},
                    confidence=0.91,
                    method_ref="rd-fast/d194",
                )
                for n in nodes
            ],
        )
        with service:
            host, port = service.address
            self.assertEqual(host, "127.0.0.1")
            client = AnalysisClient(f"http://{host}:{port}")
            try:
                out = client.analyze(
                    {"s1": "Repeated claim in section two."},
                    known_hashes={},
                )
                self.assertIn("s1", out)
                entry = out["s1"]
                self.assertEqual(entry["node_id"], "s1")
                self.assertEqual(len(entry["signals"]), 1)
                sig = entry["signals"][0]
                self.assertEqual(sig["kind"], "redundancy")
                self.assertEqual(sig["value"]["paired_node_id"], "s0")
                self.assertEqual(sig["confidence"], 0.91)
                self.assertEqual(sig["method_ref"], "rd-fast/d194")
                self.assertEqual(sig["layer"], "provisional")
            finally:
                client.close()
                handler.shutdown()


class FailClosedValidationTest(unittest.TestCase):
    def test_rejects_invalid_hooks_flags_items_and_post_shutdown_calls(self):
        with self.assertRaises(AnalysisHandlerError):
            TwoLayerAnalysisHandler(embed_fn="not-callable", classify_fn=_fake_classify)  # type: ignore[arg-type]

        with self.assertRaises(AnalysisHandlerError):
            TwoLayerAnalysisHandler(embed_fn=_fake_embed, classify_fn="not-callable")  # type: ignore[arg-type]

        # I6 fail-closed: enabling move when G-01 has not passed raises AnalysisHandlerError
        with self.assertRaises(AnalysisHandlerError):
            TwoLayerAnalysisHandler(
                embed_fn=_fake_embed,
                classify_fn=_fake_classify,
                signal_flags=_enable_flags("move"),
            )

        # Unregistered signal flag raises
        with self.assertRaises(AnalysisHandlerError):
            TwoLayerAnalysisHandler(
                embed_fn=_fake_embed,
                classify_fn=_fake_classify,
                signal_flags={"unknown_kind": SignalFlag("unknown_kind", ("G-04",), True)},
            )

        # Label store without slow_review_fn or model_version raises
        with tempfile.TemporaryDirectory() as tmp:
            store = CandidateLabelStore(Path(tmp) / "labels.jsonl")
            with self.assertRaises(AnalysisHandlerError):
                TwoLayerAnalysisHandler(
                    embed_fn=_fake_embed,
                    classify_fn=_fake_classify,
                    label_store=store,
                    model_version="v1",
                )
            with self.assertRaises(AnalysisHandlerError):
                TwoLayerAnalysisHandler(
                    embed_fn=_fake_embed,
                    classify_fn=_fake_classify,
                    slow_review_fn=lambda t, c: [],
                    label_store=store,
                )

        handler = TwoLayerAnalysisHandler(embed_fn=_fake_embed, classify_fn=_fake_classify)
        with self.assertRaises(AnalysisHandlerError):
            handler("not-a-sequence")  # type: ignore[arg-type]
        with self.assertRaises(AnalysisHandlerError):
            handler([{"id": "", "text": "x"}])
        with self.assertRaises(AnalysisHandlerError):
            handler([{"id": "s1", "text": "x", "hash": "wrong"}])

        handler.shutdown()
        with self.assertRaises(AnalysisHandlerError):
            handler([{"id": "s1", "text": "x"}])
        with self.assertRaises(AnalysisHandlerError):
            handler.on_dirty([DirtyNode(node_id="s1", text="x")])


class MetadataAndTriageCutoffSyncTest(unittest.TestCase):
    def test_preserves_section_heading_level_section_id_and_hash_metadata(self):
        seen_nodes: list[DirtyNode] = []
        seen_contexts: list[dict] = []
        slow_done = threading.Event()

        def capture_classify(nodes: tuple[DirtyNode, ...], embeddings: object) -> list[Signal]:
            del embeddings
            seen_nodes.extend(nodes)
            return [_sig(n.node_id, "move", value="claim", confidence=0.5) for n in nodes]

        def capture_slow(text: str, ctx: dict) -> list[Signal]:
            del text
            seen_contexts.append(dict(ctx))
            slow_done.set()
            return []

        from service.contract import node_hash

        text = "The turbine blade temperature stayed below 850 K during the soak."
        item_hash = node_hash(text)
        handler = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=capture_classify,
            slow_review_fn=capture_slow,
        )
        try:
            nodes, edited = handler._parse_batch_items(
                [
                    {
                        "id": "p1",
                        "text": text,
                        "hash": item_hash,
                        "level": "paragraph",
                        "section_id": "sec-methods",
                        "section_heading": "Experimental Methods",
                    }
                ]
            )
            self.assertEqual(len(nodes), 1)
            self.assertEqual(nodes[0].level, "paragraph")
            self.assertEqual(nodes[0].section_id, "sec-methods")
            self.assertEqual(nodes[0].content_hash, item_hash)
            self.assertEqual(len(edited), 1)
            self.assertEqual(edited[0].section_id, "sec-methods")
            self.assertEqual(edited[0].context.get("section_heading"), "Experimental Methods")

            handler(
                [
                    {
                        "id": "p1",
                        "text": text,
                        "hash": item_hash,
                        "level": "paragraph",
                        "section_id": "sec-methods",
                        "section_heading": "Experimental Methods",
                    }
                ]
            )
            self.assertTrue(slow_done.wait(timeout=3.0))
            self.assertEqual(seen_nodes[0].level, "paragraph")
            self.assertEqual(seen_nodes[0].section_id, "sec-methods")
            self.assertTrue(
                any(ctx.get("section_heading") == "Experimental Methods" for ctx in seen_contexts)
            )

            with self.assertRaises(AnalysisHandlerError):
                handler([{"id": "p2", "text": "abc", "section_heading": 123}])
        finally:
            handler.shutdown(wait=True)

    def test_triage_cutoff_syncs_with_role_accept_tau_or_preserves_default(self):
        from service.analysis_handler import DEFAULT_TRIAGE_CUTOFF

        # 1. Default preserved when neither triage_cutoff nor role_accept_tau is supplied.
        h_default = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=lambda t, c: [],
        )
        try:
            self.assertAlmostEqual(h_default.triage_cutoff, DEFAULT_TRIAGE_CUTOFF, places=6)
            assert h_default.triage is not None
            self.assertAlmostEqual(h_default.triage._cutoff, DEFAULT_TRIAGE_CUTOFF, places=6)
        finally:
            h_default.shutdown(wait=True)

        # 2. Explicit role_accept_tau syncs triage_cutoff.
        h_tau = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=lambda t, c: [],
            role_accept_tau=0.8871,
        )
        try:
            self.assertAlmostEqual(h_tau.triage_cutoff, 0.8871, places=6)
            assert h_tau.triage is not None
            self.assertAlmostEqual(h_tau.triage._cutoff, 0.8871, places=6)
        finally:
            h_tau.shutdown(wait=True)

        # 3. classify_fn.role_accept_tau is picked up automatically when triage_cutoff is omitted.
        def _clf_with_tau(nodes: tuple[DirtyNode, ...], embeddings: object) -> list[Signal]:
            return _fake_classify(nodes, embeddings)

        _clf_with_tau.role_accept_tau = 0.8654  # type: ignore[attr-defined]
        h_auto = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_clf_with_tau,
            slow_review_fn=lambda t, c: [],
        )
        try:
            self.assertAlmostEqual(h_auto.triage_cutoff, 0.8654, places=6)
            assert h_auto.triage is not None
            self.assertAlmostEqual(h_auto.triage._cutoff, 0.8654, places=6)
        finally:
            h_auto.shutdown(wait=True)

        # 4. Explicit triage_cutoff takes precedence over role_accept_tau.
        h_override = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_clf_with_tau,
            slow_review_fn=lambda t, c: [],
            role_accept_tau=0.8871,
            triage_cutoff=0.61,
        )
        try:
            self.assertAlmostEqual(h_override.triage_cutoff, 0.61, places=6)
        finally:
            h_override.shutdown(wait=True)

        # 5. create_analysis_service propagates role_accept_tau.
        svc, h_svc = create_analysis_service(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=lambda t, c: [],
            role_accept_tau=0.8871,
        )
        try:
            self.assertAlmostEqual(h_svc.triage_cutoff, 0.8871, places=6)
        finally:
            svc.stop()
            h_svc.shutdown(wait=True)

        # 6. Invalid role_accept_tau fails closed.
        with self.assertRaises(AnalysisHandlerError):
            TwoLayerAnalysisHandler(
                embed_fn=_fake_embed,
                classify_fn=_fake_classify,
                role_accept_tau=1.5,
            )

    def test_handle_batch_deleted_sections_forgets_slow_signals_and_tracks_counter(self):
        from service.contract import node_hash

        def slow_review(text: str, context: dict) -> list[Signal]:
            del context
            out: list[Signal] = []
            if "Alpha observation." in text:
                out.append(
                    _sig(
                        "sec-1::s0",
                        "move",
                        value="report_finding_or_observation",
                        confidence=0.94,
                        method_ref="slow/llm-v1",
                        layer="confirmed",
                    )
                )
            if "Beta observation." in text:
                out.append(
                    _sig(
                        "sec-2::s0",
                        "move",
                        value="explain_mechanism_or_cause",
                        confidence=0.92,
                        method_ref="slow/llm-v1",
                        layer="confirmed",
                    )
                )
            return out

        flags = _enable_flags("move")
        handler = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=slow_review,
            signal_flags=flags,
            enforce_gates=False,
            triage_cutoff=0.99,
        )
        t1 = "Alpha observation."
        t2 = "Beta observation."
        item1 = {"id": "sec-1::s0", "section_id": "sec-1", "text": t1, "hash": node_hash(t1)}
        item2 = {"id": "sec-2::s0", "section_id": "sec-2", "text": t2, "hash": node_hash(t2)}
        try:
            self.assertEqual(handler.debug_payload()["forgotten_sections_total"], 0)
            out = handler.handle_batch([item1, item2])
            self.assertEqual(len(out), 2)

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                s1 = handler.current_signal("sec-1::s0", "sentence", "move")
                s2 = handler.current_signal("sec-2::s0", "sentence", "move")
                if (
                    s1 is not None
                    and s1["layer"] == "confirmed"
                    and s2 is not None
                    and s2["layer"] == "confirmed"
                ):
                    break
                time.sleep(0.02)
            self.assertEqual(handler.current_signal("sec-1::s0", "sentence", "move")["layer"], "confirmed")
            self.assertEqual(handler.current_signal("sec-2::s0", "sentence", "move")["layer"], "confirmed")

            # Deleting sec-2 with non-empty items drops sec-2 confirmed signal while keeping sec-1
            out_after = handler.handle_batch([item1], deleted_sections=["sec-2"])
            self.assertEqual(len(out_after), 1)
            self.assertIsNone(handler.current_signal("sec-2::s0", "sentence", "move"))
            self.assertEqual(handler.current_signal("sec-1::s0", "sentence", "move")["layer"], "confirmed")
            self.assertEqual(handler.debug_payload()["forgotten_sections_total"], 1)

            # Deleting sec-1 with empty items still forgets sec-1 and returns []
            out_empty = handler.handle_batch([], deleted_sections=["sec-1"])
            self.assertEqual(out_empty, [])
            self.assertIsNone(handler.current_signal("sec-1::s0", "sentence", "move"))
            self.assertEqual(handler.debug_payload()["forgotten_sections_total"], 2)

            # Invalid deleted_sections raises AnalysisHandlerError
            for bad in ("sec-1", [""], ["   "], [123], [None]):
                with self.subTest(bad=bad):
                    with self.assertRaises(AnalysisHandlerError):
                        handler.handle_batch([], deleted_sections=bad)  # type: ignore[arg-type]
        finally:
            handler.shutdown(wait=True)

        with self.assertRaises(AnalysisHandlerError):
            handler.handle_batch([], deleted_sections=["sec-3"])


class FastPathForgetWiringAndChurnTest(unittest.TestCase):
    def test_empty_items_handle_batch_and_direct_forget_section_clear_fast_path_state(self):
        from service.contract import node_hash

        handler = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=lambda text, ctx: [],
            signal_flags=_enable_flags("move"),
            enforce_gates=False,
            triage_cutoff=0.99,
        )
        t1 = "First section synthetic sentence."
        t2 = "Second section synthetic sentence."
        item1 = {"id": "sec-1::s0", "section_id": "sec-1", "text": t1, "hash": node_hash(t1)}
        item2 = {"id": "sec-2::s0", "section_id": "sec-2", "text": t2, "hash": node_hash(t2)}
        try:
            handler.handle_batch([item1, item2])
            self.assertIn("sec-1", handler._fast_path._section_nodes)
            self.assertIn("sec-2", handler._fast_path._section_nodes)
            self.assertEqual(handler._fast_path._node_section.get("sec-1::s0"), "sec-1")
            self.assertEqual(handler._fast_path._node_section.get("sec-2::s0"), "sec-2")

            assert handler.slow_path is not None
            forget_calls: list[str] = []
            lock_violations: list[str] = []
            orig_forget = handler.slow_path.forget

            def spy_forget(target_id: str) -> None:
                if handler._fast_path._state_lock.locked():
                    lock_violations.append(f"fast_path._state_lock held for {target_id}")
                if handler._reconciler._lock.locked():
                    lock_violations.append(f"reconciler._lock held for {target_id}")
                forget_calls.append(target_id)
                orig_forget(target_id)

            handler.slow_path.forget = spy_forget  # type: ignore[method-assign]

            # Empty-items /v1/batch deletion must clear FastPath + Handler + SlowPath without duplicate forgets
            out = handler.handle_batch([], deleted_sections=["sec-1"])
            self.assertEqual(out, [])
            self.assertNotIn("sec-1", handler._section_nodes)
            self.assertNotIn("sec-1", handler._fast_path._section_nodes)
            self.assertNotIn("sec-1::s0", handler._fast_path._node_section)
            self.assertEqual(forget_calls.count("sec-1"), 1)
            self.assertEqual(forget_calls.count("sec-1::s0"), 1)
            self.assertIn("sec-2", handler._fast_path._section_nodes)
            self.assertEqual(handler._fast_path._node_section.get("sec-2::s0"), "sec-2")

            # Direct forget_section must clear remaining FastPath + Handler + SlowPath state
            forget_calls.clear()
            handler.forget_section("sec-2")
            self.assertEqual(len(handler._section_nodes), 0)
            self.assertEqual(len(handler._fast_path._section_nodes), 0)
            self.assertEqual(len(handler._fast_path._node_section), 0)
            self.assertEqual(forget_calls.count("sec-2"), 1)
            self.assertEqual(forget_calls.count("sec-2::s0"), 1)
            self.assertEqual(lock_violations, [])
        finally:
            handler.shutdown(wait=True)

        assert handler.slow_path is not None
        self.assertEqual(len(handler.slow_path._guard._current), 0)
        self.assertEqual(len(handler.slow_path._held), 0)
        self.assertEqual(len(handler.slow_path._owner), 0)

    def test_duplicate_deleted_sections_deduplicated_and_atomically_validated(self):
        from service.contract import node_hash

        handler = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=lambda text, ctx: [],
            signal_flags=_enable_flags("move"),
            enforce_gates=False,
        )
        t1 = "Synthetic one."
        t2 = "Synthetic two."
        t3 = "Synthetic three."
        t4 = "Synthetic four."
        try:
            handler.handle_batch(
                [
                    {"id": "sec-1::s0", "section_id": "sec-1", "text": t1, "hash": node_hash(t1)},
                    {"id": "sec-2::s0", "section_id": "sec-2", "text": t2, "hash": node_hash(t2)},
                    {"id": "sec-3::s0", "section_id": "sec-3", "text": t3, "hash": node_hash(t3)},
                    {"id": "sec-4::s0", "section_id": "sec-4", "text": t4, "hash": node_hash(t4)},
                ]
            )
            # Duplicate section IDs in empty-items handle_batch increment counter by 1, not 2
            self.assertEqual(handler.handle_batch([], deleted_sections=["sec-1", "sec-1"]), [])
            self.assertEqual(handler.forgotten_sections_total, 1)
            self.assertEqual(handler.debug_payload()["forgotten_sections_total"], 1)

            # Duplicate section IDs in on_dirty preserve first-seen order and deduplicate count
            res = handler.on_dirty(
                [DirtyNode(node_id="sec-4::s0", text=t4, section_id="sec-4")],
                deleted_sections=["sec-3", "sec-2", "sec-3"],
            )
            self.assertEqual(res["forgotten_sections"], ["sec-3", "sec-2"])
            self.assertEqual(handler.forgotten_sections_total, 3)

            # Atomic validation: invalid later element fails before any mutation
            with self.assertRaises(AnalysisHandlerError):
                handler.handle_batch([], deleted_sections=["sec-4", "sec-4", ""])
            self.assertEqual(handler.forgotten_sections_total, 3)
            self.assertIn("sec-4", handler._fast_path._section_nodes)

            # Raw str/bytes rejected
            for bad in ("sec-4", b"sec-4"):
                with self.assertRaises(AnalysisHandlerError):
                    handler.handle_batch([], deleted_sections=bad)  # type: ignore[arg-type]
        finally:
            handler.shutdown(wait=True)

    def test_same_section_in_dirty_and_deleted_and_moved_sentence_survives_old_delete(self):
        def slow_review(text: str, context: dict) -> list[Signal]:
            out: list[Signal] = []
            if "Moving sentence." in text:
                sec_tag = context.get("section", "default")
                out.append(
                    _sig(
                        "s-move",
                        "move",
                        value="explain_mechanism_or_cause",
                        confidence=0.95,
                        method_ref=f"slow/{sec_tag}",
                        layer="confirmed",
                    )
                )
            return out

        handler = TwoLayerAnalysisHandler(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=slow_review,
            signal_flags=_enable_flags("move"),
            enforce_gates=False,
            triage_cutoff=0.99,
        )
        try:
            # 1. Section ID appears in both dirty_nodes and deleted_sections -> 0 leaks
            n_del = DirtyNode(node_id="sec-del::s0", text="Deleted text.", section_id="sec-del")
            handler.on_dirty([n_del])
            handler.on_dirty(
                [DirtyNode(node_id="sec-del::s0", text="Updated before delete.", section_id="sec-del")],
                deleted_sections=["sec-del"],
            )
            self.assertNotIn("sec-del", handler._section_nodes)
            self.assertNotIn("sec-del", handler._fast_path._section_nodes)
            self.assertNotIn("sec-del::s0", handler._fast_path._node_section)
            assert handler.slow_path is not None
            self.assertNotIn("sec-del", handler.slow_path._guard._current)
            self.assertNotIn("sec-del::s0", handler.slow_path._guard._current)

            # 2. Sentence moves from sec-old to sec-new, then sec-old is deleted -> s-move survives
            n_old = DirtyNode(node_id="s-move", text="Moving sentence.", section_id="sec-old")
            handler.on_dirty(
                [n_old],
                edited_sections=[
                    EditedSection(
                        "sec-old",
                        "Moving sentence.",
                        context={"section": "sec-old"},
                        sentence_hashes={"s-move": n_old.resolved_hash()},
                    )
                ],
            )

            n_new = DirtyNode(node_id="s-move", text="Moving sentence.", section_id="sec-new")
            handler.on_dirty(
                [n_new],
                edited_sections=[
                    EditedSection(
                        "sec-new",
                        "Moving sentence.",
                        context={"section": "sec-new"},
                        sentence_hashes={"s-move": n_new.resolved_hash()},
                    )
                ],
            )

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                cur = handler.current_signal("s-move", "sentence", "move")
                if cur is not None and cur["layer"] == "confirmed" and cur["method_ref"] == "slow/sec-new":
                    break
                time.sleep(0.02)
            cur_before = handler.current_signal("s-move", "sentence", "move")
            self.assertIsNotNone(cur_before)
            self.assertEqual(cur_before["layer"], "confirmed")
            self.assertEqual(cur_before["method_ref"], "slow/sec-new")

            # Delete sec-old via empty-items handle_batch
            handler.handle_batch([], deleted_sections=["sec-old"])
            self.assertNotIn("sec-old", handler._section_nodes)
            self.assertNotIn("sec-old", handler._fast_path._section_nodes)
            self.assertEqual(handler._fast_path._node_section.get("s-move"), "sec-new")
            self.assertIn("s-move", handler._fast_path._section_nodes.get("sec-new", set()))
            self.assertIn("s-move", handler._section_nodes.get("sec-new", set()))
            self.assertIn("s-move", handler.slow_path._guard._current)
            cur_after = handler.current_signal("s-move", "sentence", "move")
            self.assertIsNotNone(cur_after)
            self.assertEqual(cur_after["layer"], "confirmed")
            self.assertEqual(cur_after["method_ref"], "slow/sec-new")
        finally:
            handler.shutdown(wait=True)

    def test_2000_section_loopback_http_churn_bounded_memory_and_debug_endpoint(self):
        import urllib.request
        from service.contract import node_hash

        def _http_json(url: str, method: str, payload: dict | None = None) -> tuple[int, dict]:
            data = json.dumps(payload).encode("utf-8") if payload is not None else None
            req = urllib.request.Request(url, data=data, method=method)
            if data is not None:
                req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        service, handler = create_analysis_service(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            slow_review_fn=lambda text, ctx: [],
            signal_flags=_enable_flags("move"),
            enforce_gates=False,
            triage_cutoff=0.99,
            max_workers=2,
            max_pending=32,
            cache_entries=64,
            max_batch=64,
        )
        total_sections = 2000
        chunk_size = 20
        try:
            with service:
                host, port = service.address
                base_url = f"http://{host}:{port}"
                prev_ids: list[str] = []

                for chunk_idx, start in enumerate(range(0, total_sections, chunk_size)):
                    batch_sec_ids = [f"sec-{i}" for i in range(start, start + chunk_size)]
                    items = []
                    for sec_id in batch_sec_ids:
                        text = f"Synthetic sentence for {sec_id}."
                        items.append(
                            {
                                "id": f"{sec_id}::s0",
                                "section_id": sec_id,
                                "text": text,
                                "hash": node_hash(text),
                            }
                        )

                    if prev_ids and chunk_idx % 2 == 1:
                        # Non-empty items + deleted_sections (with intentional duplicate to test dedup)
                        del_payload = list(prev_ids) + [prev_ids[0]]
                        status, body = _http_json(
                            f"{base_url}/v1/batch",
                            "POST",
                            {"items": items, "deleted_sections": del_payload},
                        )
                        self.assertEqual(status, 200)
                        self.assertEqual(len(body["results"]), chunk_size)
                    else:
                        if prev_ids:
                            # Empty items: [] + deleted_sections (with intentional duplicate)
                            del_payload = list(prev_ids) + [prev_ids[-1]]
                            status_del, body_del = _http_json(
                                f"{base_url}/v1/batch",
                                "POST",
                                {"items": [], "deleted_sections": del_payload},
                            )
                            self.assertEqual(status_del, 200)
                            self.assertEqual(body_del, {"results": []})
                        status, body = _http_json(
                            f"{base_url}/v1/batch",
                            "POST",
                            {"items": items},
                        )
                        self.assertEqual(status, 200)
                        self.assertEqual(len(body["results"]), chunk_size)

                    prev_ids = batch_sec_ids

                # Delete final chunk with empty items: []
                status_final, body_final = _http_json(
                    f"{base_url}/v1/batch",
                    "POST",
                    {"items": [], "deleted_sections": list(prev_ids) + [prev_ids[0]]},
                )
                self.assertEqual(status_final, 200)
                self.assertEqual(body_final, {"results": []})

                # GET /v1/debug must report exact deduplicated count and 0 I8 forbidden keys
                dbg_status, dbg_body = _http_json(f"{base_url}/v1/debug", "GET")
                self.assertEqual(dbg_status, 200)
                self.assertEqual(dbg_body["forgotten_sections_total"], total_sections)
                serialized = json.dumps(dbg_body).lower()
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, serialized)
        finally:
            handler.shutdown(wait=True)

        self.assertEqual(len(handler._section_nodes), 0)
        self.assertEqual(len(handler._fast_path._section_nodes), 0)
        self.assertEqual(len(handler._fast_path._node_section), 0)
        assert handler.slow_path is not None
        self.assertEqual(len(handler.slow_path._guard._current), 0)
        self.assertEqual(len(handler.slow_path._held), 0)
        self.assertEqual(len(handler.slow_path._owner), 0)


if __name__ == "__main__":
    unittest.main()
