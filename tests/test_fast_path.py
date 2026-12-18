"""Tests for LY-01 fast-path orchestrator (analysis/fast_path.py)."""

from __future__ import annotations

import time
import unittest
from dataclasses import replace
from hashlib import sha256
from threading import Event

from analysis.fast_path import DirtyNode, EditedSection, FastPath, FastPathResult
from analysis.reconcile_layers import LayerReconciler
from analysis.signal_gates import default_flags
from analysis.signals import Signal
from analysis.slow_path import SlowPath
from analysis.triage import TriageSession
from analysis.visibility import VisibilityPolicy


def _sig(
    node_id: str,
    kind: str = "move",
    *,
    level: str = "sentence",
    value: object = "claim",
    confidence: float = 0.8,
    method_ref: str = "fast/v1",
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
        computed_at="2026-12-15T00:00:00Z",
    )


def _enable_flags(*kinds: str):
    flags = default_flags()
    for k in kinds:
        flags[k] = replace(flags[k], enabled=True)
    return flags


def _fake_embed(nodes):
    return {n.node_id: (float(len(n.text)), 1.0) for n in nodes}


def _fake_classify(nodes, embeddings):
    return [_sig(n.node_id, "move", confidence=0.85) for n in nodes]


class FastPathI6FlagEnforcementTest(unittest.TestCase):
    def test_default_flags_suppress_all_unpassed_signal_kinds(self):
        reconciler = LayerReconciler()
        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            sequence_fn=lambda nodes, moves: [_sig(n.node_id, "sequence_fit") for n in nodes],
            register_fn=lambda nodes, embs: [_sig(n.node_id, "register_fit") for n in nodes],
            reconciler=reconciler,
        )
        node = DirtyNode(node_id="s1", text="A claim sentence.", section_id="sec1")
        res = fp.on_dirty([node])
        self.assertIsInstance(res, FastPathResult)
        self.assertEqual(res.emitted, ())
        self.assertEqual(res.visible, ())
        self.assertEqual(res.reconciled, {})
        self.assertEqual(reconciler.state("s1", "sentence", "move"), "empty")
        self.assertEqual(reconciler.state("s1", "sentence", "sequence_fit"), "empty")
        self.assertEqual(reconciler.state("s1", "sentence", "register_fit"), "empty")

    def test_only_enabled_flags_are_offered_to_reconciler(self):
        reconciler = LayerReconciler()
        visibility = VisibilityPolicy.from_rates(
            {"move": 0.05, "sequence_fit": 0.05, "register_fit": 0.05},
            gate_passed=True,
        )
        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            sequence_fn=lambda nodes, moves: [_sig(n.node_id, "sequence_fit") for n in nodes],
            register_fn=lambda nodes, embs: [_sig(n.node_id, "register_fit") for n in nodes],
            reconciler=reconciler,
            flags=_enable_flags("move"),
            visibility=visibility,
        )
        node = DirtyNode(node_id="s1", text="A claim sentence.", section_id="sec1")
        res = fp.on_dirty([node])
        self.assertEqual([s.kind for s in res.emitted], ["move"])
        self.assertEqual([s.kind for s in res.visible], ["move"])
        self.assertEqual(reconciler.state("s1", "sentence", "move"), "provisional")
        self.assertEqual(reconciler.state("s1", "sentence", "sequence_fit"), "empty")
        self.assertEqual(reconciler.state("s1", "sentence", "register_fit"), "empty")

    def test_hook_returning_confirmed_layer_is_rejected(self):
        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=lambda nodes, embs: [_sig(n.node_id, "move", layer="confirmed") for n in nodes],
            flags=_enable_flags("move"),
        )
        with self.assertRaises(ValueError):
            fp.on_dirty([DirtyNode(node_id="s1", text="Text.")])


class FastPathReconciliationAndVisibilityTest(unittest.TestCase):
    def test_provisional_does_not_overwrite_confirmed_of_same_revision(self):
        reconciler = LayerReconciler()
        text = "Confirmed sentence."
        content_hash = sha256(text.encode("utf-8")).hexdigest()
        confirmed = _sig("s1", "move", value="evidence", layer="confirmed", method_ref="slow/v1")
        reconciler.offer(confirmed, content_hash)

        visibility = VisibilityPolicy.from_rates({"move": 0.05}, gate_passed=True)
        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=lambda nodes, embs: [_sig("s1", "move", value="claim", layer="provisional")],
            reconciler=reconciler,
            flags=_enable_flags("move"),
            visibility=visibility,
        )
        res = fp.on_dirty([DirtyNode(node_id="s1", text=text)])
        self.assertEqual(res.reconciled[("s1", "sentence", "move")], "ignored_provisional")
        self.assertEqual(reconciler.current("s1", "sentence", "move"), confirmed)
        self.assertEqual(res.visible, (confirmed,))

    def test_unpassed_g04_hides_provisional_and_shows_confirmed(self):
        reconciler = LayerReconciler()
        text_confirmed = "Already confirmed."
        confirmed = _sig("s1", "move", value="evidence", layer="confirmed", method_ref="slow/v1")
        reconciler.offer(confirmed, sha256(text_confirmed.encode("utf-8")).hexdigest())

        unpassed = VisibilityPolicy.from_rates({"move": 0.01}, gate_passed=False)
        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=lambda nodes, embs: [_sig(n.node_id, "move", layer="provisional") for n in nodes],
            reconciler=reconciler,
            flags=_enable_flags("move"),
            visibility=unpassed,
        )
        res = fp.on_dirty([
            DirtyNode(node_id="s1", text=text_confirmed),
            DirtyNode(node_id="s2", text="Fresh provisional."),
        ])
        self.assertEqual(len(res.emitted), 2)
        # s1 has confirmed (visible), s2 has provisional (hidden while G-04 unpassed)
        self.assertEqual(res.visible, (confirmed,))


class FastPathSlowPathForgetAndTriageTest(unittest.TestCase):
    def test_deleted_sections_invoke_slow_path_forget(self):
        reconciler = LayerReconciler()

        def review(text, context):
            return [_sig("s-del", "move", value="claim", layer="confirmed", method_ref="slow/v1")]

        slow = SlowPath(review, reconciler=reconciler)
        self.addCleanup(slow.shutdown)
        self.assertEqual(slow.submit("sec-del", "Old section text.", {}).result(2), "accepted")
        self.assertIsNotNone(slow.current("s-del", "sentence", "move"))

        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            reconciler=reconciler,
            slow_path=slow,
            flags=_enable_flags("move"),
        )
        res = fp.on_dirty([], deleted_sections=("sec-del",))
        self.assertEqual(res.forgotten_sections, ("sec-del",))
        self.assertIsNone(slow.current("s-del", "sentence", "move"))
        self.assertEqual(reconciler.state("s-del", "sentence", "move"), "empty")

    def test_triage_receives_edited_sections_and_low_confidence_without_blocking(self):
        entered = Event()
        release = Event()
        reviewed_texts: list[str] = []

        def blocking_review(text, context):
            reviewed_texts.append(text)
            entered.set()
            if not release.wait(3):
                raise TimeoutError("review was not released")
            return []

        reconciler = LayerReconciler()
        slow = SlowPath(blocking_review, max_workers=2, max_pending=8, reconciler=reconciler)
        self.addCleanup(slow.shutdown)
        self.addCleanup(release.set)
        triage = TriageSession(slow, session_id="sess-1", cutoff=0.7)

        def classify(nodes, embs):
            out = []
            for n in nodes:
                conf = 0.4 if n.node_id == "s-low" else 0.95
                out.append(_sig(n.node_id, "move", confidence=conf))
            return out

        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=classify,
            reconciler=reconciler,
            slow_path=slow,
            triage=triage,
            flags=_enable_flags("move"),
        )
        t0 = time.perf_counter()
        res = fp.on_dirty(
            [
                DirtyNode(node_id="s-low", text="Uncertain sentence.", section_id="sec-1"),
                DirtyNode(node_id="s-high", text="Confident sentence.", section_id="sec-1"),
            ],
            edited_sections=(
                EditedSection(
                    section_id="sec-1",
                    text="Uncertain sentence. Confident sentence.",
                    context={"genre": "report"},
                ),
            ),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Must not block on slow-path futures (blocking_review waits up to 3s)
        self.assertLess(elapsed_ms, 500.0)
        # Edited section sec-1 + low-confidence s-low = 2 triaged submissions (not s-high)
        self.assertEqual(res.triaged_count, 2)
        self.assertEqual(triage.call_count, 2)
        self.assertTrue(entered.wait(1))
        release.set()


class FastPathWarmLatencyBenchmarkTest(unittest.TestCase):
    def test_warm_on_dirty_under_100ms_for_20_dirty_sentences(self):
        reconciler = LayerReconciler()
        visibility = VisibilityPolicy.from_rates(
            {"move": 0.05, "sequence_fit": 0.08, "register_fit": 0.09},
            gate_passed=True,
        )
        fp = FastPath(
            embed_fn=lambda nodes: {n.node_id: (float(i), 0.5, 0.25) for i, n in enumerate(nodes)},
            classify_fn=lambda nodes, embs: [
                _sig(n.node_id, "move", confidence=0.82) for n in nodes
            ],
            sequence_fn=lambda nodes, moves: [
                _sig(n.node_id, "sequence_fit", value=0.9, confidence=0.88) for n in nodes
            ],
            register_fn=lambda nodes, embs: [
                _sig(n.node_id, "register_fit", value=0.12, confidence=0.91) for n in nodes
            ],
            reconciler=reconciler,
            flags=_enable_flags("move", "sequence_fit", "register_fit"),
            visibility=visibility,
        )
        nodes = tuple(
            DirtyNode(
                node_id=f"s-{i}",
                text=f"Synthetic sentence number {i} for warm latency check.",
                section_id=f"sec-{i // 5}",
            )
            for i in range(20)
        )
        # Warm-up call
        fp.on_dirty(nodes)

        # Timed warm run
        result = fp.on_dirty(nodes)
        self.assertEqual(len(result.emitted), 60)
        self.assertEqual(len(result.visible), 60)
        self.assertLess(
            result.elapsed_ms,
            100.0,
            f"warm on_dirty took {result.elapsed_ms:.2f} ms (limit < 100 ms)",
        )


class FastPathRedundancyHookTest(unittest.TestCase):
    def test_redundancy_fn_non_callable_rejected(self):
        with self.assertRaises(TypeError):
            FastPath(
                embed_fn=_fake_embed,
                classify_fn=_fake_classify,
                redundancy_fn="not-callable",
            )

    def test_redundancy_fn_default_none_unchanged_and_i6_default_off_hides_provisional(self):
        reconciler = LayerReconciler()
        fp_default = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            reconciler=reconciler,
        )
        node = DirtyNode(node_id="s1", text="Repeated claim.", section_id="sec1")
        res_default = fp_default.on_dirty([node])
        self.assertEqual(res_default.emitted, ())
        self.assertEqual(res_default.visible, ())

        calls = []

        def red_fn(nodes, embs):
            calls.append((nodes, embs))
            return [
                _sig(
                    n.node_id,
                    "redundancy",
                    value={"other_node_id": "s0", "verdict": "repetition", "source": "fast_scorer"},
                    confidence=0.88,
                    method_ref="rd-02-fast-recap-check",
                    layer="provisional",
                )
                for n in nodes
            ]

        fp_off = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            redundancy_fn=red_fn,
            reconciler=reconciler,
        )
        res_off = fp_off.on_dirty([node])
        self.assertEqual(len(calls), 1)
        self.assertEqual(res_off.emitted, ())
        self.assertEqual(res_off.visible, ())
        self.assertEqual(reconciler.state("s1", "sentence", "redundancy"), "empty")

    def test_redundancy_fn_enabled_reconciles_and_filters_via_ly07(self):
        reconciler = LayerReconciler()
        visibility = VisibilityPolicy.from_rates({"redundancy": 0.05}, gate_passed=True)
        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            redundancy_fn=lambda nodes, embs: [
                _sig(
                    n.node_id,
                    "redundancy",
                    value={"other_node_id": "s0", "verdict": "repetition", "source": "fast_scorer"},
                    confidence=0.91,
                    method_ref="rd-02-fast-recap-check",
                    layer="provisional",
                )
                for n in nodes
            ],
            reconciler=reconciler,
            flags=_enable_flags("redundancy"),
            visibility=visibility,
        )
        node = DirtyNode(node_id="s2", text="Repeated claim.", section_id="sec2")
        res = fp.on_dirty([node])
        self.assertEqual([s.kind for s in res.emitted], ["redundancy"])
        self.assertEqual([s.kind for s in res.visible], ["redundancy"])
        self.assertEqual(res.visible[0].layer, "provisional")
        self.assertEqual(res.visible[0].method_ref, "rd-02-fast-recap-check")
        self.assertEqual(reconciler.state("s2", "sentence", "redundancy"), "provisional")

        # Unpassed G-04 visibility hides provisional redundancy even if flag enabled
        fp_hidden = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            redundancy_fn=lambda nodes, embs: [
                _sig(
                    n.node_id,
                    "redundancy",
                    value={"other_node_id": "s0", "verdict": "repetition", "source": "fast_scorer"},
                    confidence=0.91,
                    method_ref="rd-02-fast-recap-check",
                    layer="provisional",
                )
                for n in nodes
            ],
            reconciler=LayerReconciler(),
            flags=_enable_flags("redundancy"),
            visibility=VisibilityPolicy.from_rates({"redundancy": 0.05}, gate_passed=False),
        )
        res_hidden = fp_hidden.on_dirty([node])
        self.assertEqual(len(res_hidden.emitted), 1)
        self.assertEqual(res_hidden.visible, ())

    def test_redundancy_fn_non_provisional_signal_raises_value_error(self):
        fp = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            redundancy_fn=lambda nodes, embs: [
                _sig(n.node_id, "redundancy", layer="confirmed", method_ref="rd-02-slow-recap-check")
                for n in nodes
            ],
            flags=_enable_flags("redundancy"),
        )
        with self.assertRaises(ValueError):
            fp.on_dirty([DirtyNode(node_id="s1", text="Text.")])

    def test_warm_on_dirty_with_redundancy_fn_under_100ms(self):
        reconciler = LayerReconciler()
        visibility = VisibilityPolicy.from_rates(
            {"move": 0.05, "redundancy": 0.05},
            gate_passed=True,
        )
        fp = FastPath(
            embed_fn=lambda nodes: {n.node_id: (float(i), 0.5) for i, n in enumerate(nodes)},
            classify_fn=lambda nodes, embs: [_sig(n.node_id, "move", confidence=0.85) for n in nodes],
            redundancy_fn=lambda nodes, embs: [
                _sig(
                    n.node_id,
                    "redundancy",
                    value={"other_node_id": "s-0", "verdict": "repetition", "source": "fast_scorer"},
                    confidence=0.87,
                    method_ref="rd-02-fast-recap-check",
                    layer="provisional",
                )
                for n in nodes
            ],
            reconciler=reconciler,
            flags=_enable_flags("move", "redundancy"),
            visibility=visibility,
        )
        nodes = tuple(
            DirtyNode(node_id=f"s-{i}", text=f"Synthetic sentence {i}.", section_id=f"sec-{i // 5}")
            for i in range(20)
        )
        fp.on_dirty(nodes)
        res = fp.on_dirty(nodes)
        self.assertEqual(len(res.emitted), 40)
        self.assertEqual(len(res.visible), 40)
        self.assertLess(
            res.elapsed_ms,
            100.0,
            f"warm on_dirty with redundancy_fn took {res.elapsed_ms:.2f} ms (limit < 100 ms)",
        )


if __name__ == "__main__":
    unittest.main()
