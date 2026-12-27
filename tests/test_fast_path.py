"""Tests for LY-01 fast-path orchestrator (analysis/fast_path.py)."""

from __future__ import annotations

import time
import unittest
from dataclasses import replace
from hashlib import sha256
from threading import Event, Lock, local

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


WAIT = 5  # seconds; the limit of every wait below


class _OfferHook(LayerReconciler):
    """Calls ``after`` once, right after the first provisional offer is stored."""

    after = None

    def offer(self, signal, content_hash):
        transition = super().offer(signal, content_hash)
        if signal.layer == "provisional" and self.after is not None:
            after, self.after = self.after, None
            after()
        return transition


class FastPathOlderReviewTest(unittest.TestCase):
    """LY-10: a review of older text that ends inside ``on_dirty`` (forced order)."""

    OLD, NEW = "Old sentence.", "New sentence."
    CONTEXT = {"genre": "report"}

    def build(self, *, with_triage):
        """Reviews of OLD wait for ``release``; each gives s1 its text as value."""
        self.started, self.release = Event(), Event()

        def review(text, context):
            if text == self.OLD:
                self.started.set()
                if not self.release.wait(WAIT):
                    raise TimeoutError("review was not released")
            return [_sig("s1", value=text, method_ref="slow/v1")]

        self.store = _OfferHook()
        self.slow = SlowPath(review, reconciler=self.store)
        self.addCleanup(self.slow.shutdown)
        self.addCleanup(self.release.set)
        self.fast = FastPath(
            embed_fn=_fake_embed,
            classify_fn=lambda nodes, embs: [
                _sig(n.node_id, value=n.text, confidence=0.9) for n in nodes
            ],
            reconciler=self.store,
            slow_path=self.slow,
            triage=TriageSession(self.slow, session_id="t", cutoff=0.5) if with_triage else None,
            flags=_enable_flags("move"),
        )

    def edit_while_review_ends(self, identity, edited):
        """Edit s1 to NEW; the review of OLD ends right after the new offer."""
        running = self.slow.submit(identity, self.OLD, self.CONTEXT)
        self.assertTrue(self.started.wait(WAIT))
        outcome = []

        def end_review():
            self.release.set()
            outcome.append(running.result(WAIT))

        self.store.after = end_review
        self.fast.on_dirty([DirtyNode("s1", self.NEW, section_id="sec")],
                           edited_sections=edited)
        self.assertEqual(len(outcome), 1, "no provisional signal was offered")
        return outcome[0]

    def test_older_section_review_does_not_replace_the_newer_result(self):
        self.build(with_triage=False)
        outcome = self.edit_while_review_ends(
            "sec", [EditedSection("sec", self.NEW, self.CONTEXT)])
        kept = self.store.current("s1", "sentence", "move")
        self.assertEqual((kept.value, kept.layer), (self.NEW, "provisional"))
        self.assertEqual(outcome, "stale")

    def test_older_section_review_is_stale_when_only_the_section_id_is_given(self):
        self.build(with_triage=False)
        self.assertEqual(self.edit_while_review_ends("sec", ["sec"]), "stale")
        self.assertEqual(self.store.current("s1", "sentence", "move").value, self.NEW)

    def test_older_sentence_review_does_not_replace_the_newer_result(self):
        self.build(with_triage=False)
        outcome = self.edit_while_review_ends("s1", [])
        kept = self.store.current("s1", "sentence", "move")
        self.assertEqual((kept.value, kept.layer), (self.NEW, "provisional"))
        self.assertEqual(outcome, "stale")

    def test_the_review_triage_submits_is_accepted_and_the_older_one_is_not(self):
        self.build(with_triage=True)
        outcome = self.edit_while_review_ends(
            "sec", [EditedSection("sec", self.NEW, self.CONTEXT)])
        self.slow.shutdown()  # waits for the review triage submitted
        kept = self.store.current("s1", "sentence", "move")
        self.assertEqual((kept.value, kept.layer), (self.NEW, "confirmed"))
        self.assertEqual((outcome, self.slow.discard_count), ("stale", 1))

    def test_edit_stays_reported_when_a_hook_raises(self):
        def fail(*args):
            raise RuntimeError("hook failed")

        for identity in ("sec", "s1"):
            for hook in ("embed_fn", "classify_fn"):
                with self.subTest(identity=identity, hook=hook):
                    self.build(with_triage=False)
                    running = self.slow.submit(identity, self.OLD, self.CONTEXT)
                    self.assertTrue(self.started.wait(WAIT))
                    hooks = {"embed_fn": _fake_embed, "classify_fn": _fake_classify, hook: fail}
                    fast = FastPath(**hooks, reconciler=self.store, slow_path=self.slow,
                                    flags=_enable_flags("move"))
                    with self.assertRaisesRegex(RuntimeError, "hook failed"):
                        fast.on_dirty([DirtyNode("s1", self.NEW, section_id="sec")],
                                      edited_sections=[
                                          EditedSection("sec", self.NEW, self.CONTEXT)])
                    self.release.set()
                    self.assertEqual(running.result(WAIT), "stale")
                    self.assertIsNone(self.store.current("s1", "sentence", "move"))

    def test_older_review_of_a_sentence_in_a_deleted_section_is_stale(self):
        self.build(with_triage=False)
        running = self.slow.submit("s1", self.OLD, self.CONTEXT)
        self.assertTrue(self.started.wait(WAIT))
        outcome = []

        def end_review():
            self.release.set()
            outcome.append(running.result(WAIT))

        self.store.after = end_review
        self.fast.on_dirty([DirtyNode("s1", self.NEW, section_id="sec")],
                           deleted_sections=["sec"])
        self.assertEqual(outcome, ["stale"])
        kept = self.store.current("s1", "sentence", "move")
        self.assertEqual((kept.value, kept.layer), (self.NEW, "provisional"))

    def test_deleted_section_given_as_a_dirty_node_stays_forgotten(self):
        # Reporting it again would let the running review of the same text count.
        for section_id in ("sec", None):
            with self.subTest(section_id=section_id):
                self.build(with_triage=False)
                running = self.slow.submit("sec", self.OLD, {})
                self.assertTrue(self.started.wait(WAIT))
                self.fast.on_dirty(
                    [DirtyNode("sec", self.OLD, level="section", section_id=section_id)],
                    deleted_sections=["sec"])
                self.release.set()
                self.assertEqual(running.result(WAIT), "stale")

    def test_running_review_of_the_reported_text_is_not_made_stale(self):
        # Reported as edited with the text and context under review, or only
        # passed along for its context (edited=False): the review stays good.
        for with_triage in (False, True):
            for section in (EditedSection("sec", self.OLD, self.CONTEXT),
                            EditedSection("sec", "other", {}, edited=False)):
                with self.subTest(with_triage=with_triage, edited=section.edited):
                    self.build(with_triage=with_triage)
                    running = self.slow.submit("sec", self.OLD, self.CONTEXT)
                    self.assertTrue(self.started.wait(WAIT))
                    self.fast.on_dirty([DirtyNode("s1", self.OLD, section_id="sec")],
                                       edited_sections=[section])
                    self.release.set()
                    self.assertEqual(running.result(WAIT), "accepted")


class _RecordingSlowPath(SlowPath):
    """Keeps the Future of every submission, so a test can wait for them all."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.futures = []

    def submit(self, *args, **kwargs):
        future = super().submit(*args, **kwargs)
        self.futures.append(future)
        return future

    def outcomes(self):
        done, self.futures = [f.result(WAIT) for f in self.futures], []
        return done


class FastPathSentenceHashTest(unittest.TestCase):
    """LY-11 (D-154): both layers store a sentence under the sentence's own hash."""

    TEXTS = {"s1": "One.", "s2": "Two."}
    SECTION = "One. Two."
    KEY = ("s1", "sentence", "move")

    def setUp(self):
        self.confidence = 0.9
        self.during_embed = None
        self.extra = []  # signals of the sequence hook

        def review(text, context):
            found = [_sig(node, value="slow", method_ref="slow/v1")
                     for node, own in self.TEXTS.items() if own in text]
            if text == self.SECTION:
                found.append(_sig("sec", level="section", value="slow"))
            return found

        def embed(nodes):
            if self.during_embed is not None:
                self.during_embed()
            return _fake_embed(nodes)

        self.store = LayerReconciler()
        self.slow = _RecordingSlowPath(review, reconciler=self.store)
        self.addCleanup(self.slow.shutdown)
        self.fast = FastPath(
            embed_fn=embed,
            classify_fn=lambda nodes, embs: [
                _sig(n.node_id, level=n.level, value="fast", confidence=self.confidence)
                for n in nodes
            ],
            sequence_fn=lambda nodes, moves: self.extra,
            reconciler=self.store,
            slow_path=self.slow,
            triage=TriageSession(self.slow, session_id="t", cutoff=0.5),
            flags=_enable_flags("move"),
            # G-04 open: a provisional result is hidden, so a lost mark shows.
            visibility=VisibilityPolicy.from_rates({"move": 0.01}, gate_passed=False),
        )

    def node(self, node_id="s1", **kwargs):
        return DirtyNode(node_id, kwargs.pop("text", self.TEXTS.get(node_id)),
                         section_id="sec", **kwargs)

    def section(self, **kwargs):
        return EditedSection("sec", self.SECTION, **kwargs)

    def named(self):
        return {node: sha256(text.encode("utf-8")).hexdigest()
                for node, text in self.TEXTS.items()}

    def edit(self, nodes, sections, expected):
        """One call with its slow reviews ended; ``expected`` are their outcomes."""
        result = self.fast.on_dirty(nodes, edited_sections=sections)
        self.assertEqual(self.slow.outcomes(), expected)
        return result

    def assert_kept(self, node):
        """The unchanged node, offered again, keeps and shows its confirmed result."""
        result = self.fast.on_dirty([node])
        self.slow.outcomes()
        key = (node.node_id, node.level, "move")
        self.assertEqual(result.reconciled[key], "ignored_provisional")
        self.assertEqual([(s.node_id, s.value, s.layer) for s in result.visible],
                         [(node.node_id, "slow", "confirmed")])

    def test_dirty_sentence_keeps_the_result_of_its_section_review(self):
        for outcome in ("accepted", "cached"):
            with self.subTest(outcome=outcome):
                self.edit([self.node("s1"), self.node("s2")], [self.section()], [outcome])
                self.assert_kept(self.node("s1"))
                self.assert_kept(self.node("s2"))

    def test_sentence_named_by_the_section_keeps_its_result(self):
        section = self.section(sentence_hashes=self.named())
        for outcome in ("accepted", "cached"):
            with self.subTest(outcome=outcome):
                self.edit([self.node("s1")], [section], [outcome])
                self.assert_kept(self.node("s2"))

    def test_changed_sentence_is_replaced_and_its_neighbour_is_not(self):
        self.edit([self.node("s1")], [self.section(sentence_hashes=self.named())],
                  ["accepted"])
        result = self.fast.on_dirty([self.node("s1", text="One, changed.")])
        self.assertEqual(result.reconciled[self.KEY], "set_provisional")
        self.assertEqual(result.visible, ())
        self.assertEqual(self.store.current("s2", "sentence", "move").layer, "confirmed")

    def test_both_layers_use_the_hash_a_caller_gives(self):
        node = self.node("s1", content_hash="own hash")
        cases = {"section": (0.9, [self.section()]), "plain id": (0.9, ["sec"]),
                 "field outranked": (0.9, [self.section(sentence_hashes=self.named())]),
                 "uncertain, section not listed": (0.1, []),
                 "uncertain, section not edited": (0.1, [self.section(edited=False)])}
        for name, (confidence, sections) in cases.items():
            with self.subTest(case=name):
                self.setUp()
                self.confidence = confidence
                self.edit([node], sections, ["accepted"])
                self.assertEqual(self.store.current(*self.KEY).layer, "confirmed")
                self.confidence = 0.9
                self.assert_kept(node)

    def test_section_given_as_a_dirty_node_keeps_its_result(self):
        for section_id in ("sec", None):
            with self.subTest(section_id=section_id):
                self.setUp()
                node = DirtyNode("sec", self.SECTION, level="section",
                                 section_id=section_id, content_hash="own hash")
                self.edit([node], [self.section()], ["accepted"])
                self.assert_kept(node)

    def test_hook_signal_about_a_named_sentence_keeps_its_result(self):
        section = self.section(sentence_hashes=self.named())
        self.edit([self.node("s1")], [section], ["accepted"])
        self.extra = [_sig("s2", value="fast")]
        result = self.edit([self.node("s1")], [section], ["cached"])
        self.assertEqual(result.reconciled["s2", "sentence", "move"], "ignored_provisional")

    def test_review_accepted_between_the_notice_and_the_offer_is_kept(self):
        # Forced: the review of the new text starts and ends inside the embed hook,
        # after the notice and before the offer.
        ended = []

        def review_now():
            future = self.slow.submit("sec", self.SECTION, {}, node_hashes=self.named())
            ended.append(future.result(WAIT))

        self.during_embed = review_now
        result = self.edit([self.node("s1")], [self.section(sentence_hashes=self.named())],
                           ["accepted", "cached"])
        self.assertEqual(ended, ["accepted"])
        self.assertEqual(result.reconciled[self.KEY], "ignored_provisional")
        self.assertEqual([s.layer for s in result.visible], ["confirmed"])
        self.assertEqual(self.slow.discard_count, 0)

    def test_hashes_are_checked_and_copied_when_the_section_is_made(self):
        for hashes, error in ((["s1"], TypeError), ({"s1": 1}, TypeError),
                              ({"s1": ""}, ValueError), ({"": "hash"}, ValueError)):
            with self.subTest(hashes=hashes), self.assertRaises(error):
                self.section(sentence_hashes=hashes)
        hashes = {"s1": "hash"}
        section = self.section(sentence_hashes=hashes)
        hashes["s1"] = "later"
        self.assertEqual(section.sentence_hashes, {"s1": "hash"})
        self.assertEqual(self.section().sentence_hashes, {})


class FastPathContextTest(unittest.TestCase):
    """Finding 3 of the review of PR #1688, kept on purpose."""

    def test_context_that_is_not_json_raises_before_any_hook_without_triage(self):
        slow = SlowPath(lambda text, context: [])
        self.addCleanup(slow.shutdown)
        calls = []
        fast = FastPath(embed_fn=calls.append, classify_fn=lambda nodes, embs: calls.append(1),
                        slow_path=slow)
        section = EditedSection("sec", "One.", {"genre": object()})
        for nodes in ([DirtyNode("s1", "One.", section_id="sec")], []):
            with self.subTest(nodes=len(nodes)), self.assertRaises(TypeError):
                fast.on_dirty(nodes, edited_sections=[section])
        self.assertEqual(calls, [])


class FastPathLockOrderTest(unittest.TestCase):
    """LY-10: SlowPath's lock, then the store's; no outside code under the store's."""

    def test_lock_order_and_no_outside_code_under_the_store_lock(self):
        held_by_thread = local()
        nested, outside = set(), {}

        def held():
            return tuple(getattr(held_by_thread, "names", ()))

        class NamedLock:
            def __init__(self, name):
                self.name, self.lock = name, Lock()

            def __enter__(self):
                nested.update((outer, self.name) for outer in held())
                if not self.lock.acquire(timeout=WAIT):
                    raise TimeoutError(f"{self.name} lock was not released")
                held_by_thread.names = held() + (self.name,)

            def __exit__(self, *exc):
                held_by_thread.names = held()[:-1]
                self.lock.release()

        def runs(name, result=None):
            def call(*args):
                outside.setdefault(name, set()).update(held())
                return result(*args) if result is not None else None
            return call

        class Labels:
            append = staticmethod(runs("label store"))

        store = LayerReconciler()
        slow = SlowPath(runs("review", lambda text, context: [_sig("s1", value=text)]),
                        reconciler=store, label_store=Labels(), model_version="t",
                        clock=runs("clock"))
        self.addCleanup(slow.shutdown)
        store._lock, slow._lock = NamedLock("store"), NamedLock("slow")
        provisional = lambda nodes, _: [_sig(n.node_id, confidence=0.1) for n in nodes]
        fast = FastPath(
            embed_fn=runs("embed", _fake_embed),
            classify_fn=runs("classify", provisional),
            sequence_fn=runs("sequence", provisional),
            register_fn=runs("register", provisional),
            redundancy_fn=runs("redundancy", provisional),
            reconciler=store,
            slow_path=slow,
            triage=TriageSession(slow, session_id="t", cutoff=0.5),
            flags=_enable_flags("move"),
        )
        future = slow.submit("sec", "Old.", {})
        future.add_done_callback(runs("callback"))
        self.assertEqual(future.result(WAIT), "accepted")
        fast.on_dirty([DirtyNode("s1", "New.", section_id="sec")],
                      edited_sections=[EditedSection("sec", "New.")],
                      deleted_sections=["gone"])
        slow.current("s1", "sentence", "move")
        slow.forget("sec")
        slow.shutdown()

        self.assertEqual(nested, {("slow", "store")})
        self.assertEqual(set(outside), {"embed", "classify", "sequence", "register",
                                        "redundancy", "review", "label store", "clock",
                                        "callback"})
        for name, locks in outside.items():
            with self.subTest(outside=name):
                self.assertNotIn("store", locks)


class FastPathForgetSectionsTest(unittest.TestCase):
    """LY-11 Residual #3: forget_sections / forget_node clean up staleness state."""

    def _make_fast_and_slow(self):
        store = LayerReconciler()

        def review(text, context):
            out = []
            for token in ("s1", "s2", "s3"):
                if token in text:
                    out.append(_sig(token, value=f"slow-{token}", method_ref="slow/v1"))
            return out

        slow = _RecordingSlowPath(review, reconciler=store)
        self.addCleanup(slow.shutdown)
        fast = FastPath(
            embed_fn=_fake_embed,
            classify_fn=lambda nodes, embs: [
                _sig(n.node_id, value=f"fast-{n.node_id}", confidence=0.85) for n in nodes
            ],
            reconciler=store,
            slow_path=slow,
            triage=TriageSession(slow, session_id="forget-test", cutoff=0.5),
            flags=_enable_flags("move"),
            visibility=VisibilityPolicy.from_rates({"move": 0.05}, gate_passed=True),
        )
        return fast, slow, store

    def test_forget_sections_removes_section_and_sentence_staleness_entries(self):
        fast, slow, store = self._make_fast_and_slow()
        sec1_hashes = {
            "s1": sha256(b"Sentence s1.").hexdigest(),
            "s2": sha256(b"Sentence s2.").hexdigest(),
        }
        sec2_hashes = {"s3": sha256(b"Sentence s3.").hexdigest()}
        fast.on_dirty(
            [
                DirtyNode("s1", "Sentence s1.", section_id="sec-1"),
                DirtyNode("s2", "Sentence s2.", section_id="sec-1"),
                DirtyNode("s3", "Sentence s3.", section_id="sec-2"),
            ],
            edited_sections=[
                EditedSection("sec-1", "Sentence s1. Sentence s2.", sentence_hashes=sec1_hashes),
                EditedSection("sec-2", "Sentence s3.", sentence_hashes=sec2_hashes),
            ],
        )
        self.assertEqual(slow.outcomes(), ["accepted", "accepted"])
        for ident in ("sec-1", "s1", "s2", "sec-2", "s3"):
            self.assertIn(ident, slow._guard._current)

        removed = fast.forget_sections(["sec-1"])
        self.assertEqual(removed, 1)

        for ident in ("sec-1", "s1", "s2"):
            self.assertNotIn(ident, slow._guard._current)
        self.assertNotIn("sec-1", fast._section_nodes)
        self.assertNotIn("s1", fast._node_section)
        self.assertNotIn("s2", fast._node_section)
        self.assertIsNone(slow.current("s1", "sentence", "move"))
        self.assertIsNone(slow.current("s2", "sentence", "move"))

        # Unrelated section sec-2 and its confirmed sentence-hash signal stay intact (LY-11)
        self.assertIn("sec-2", slow._guard._current)
        self.assertIn("s3", slow._guard._current)
        self.assertEqual(store.current("s3", "sentence", "move").layer, "confirmed")
        reoffer = fast.on_dirty([DirtyNode("s3", "Sentence s3.", section_id="sec-2")])
        self.assertEqual(reoffer.reconciled[("s3", "sentence", "move")], "ignored_provisional")

    def test_forget_sections_idempotent_on_unknown_and_already_forgotten_ids(self):
        fast, slow, _store = self._make_fast_and_slow()
        self.assertEqual(fast.forget_sections([]), 0)
        self.assertEqual(fast.forget_sections(["never-seen"]), 0)

        fast.on_dirty(
            [DirtyNode("s1", "Sentence s1.", section_id="sec-1")],
            edited_sections=[EditedSection("sec-1", "Sentence s1.")],
        )
        slow.outcomes()

        self.assertEqual(fast.forget_sections(["sec-1", "sec-1"]), 1)
        self.assertEqual(fast.forget_sections(["sec-1"]), 0)
        self.assertEqual(fast.forget_sections(["unknown-a", "unknown-b"]), 0)

    def test_forget_sections_and_forget_node_reject_invalid_ids(self):
        fast, slow, _store = self._make_fast_and_slow()
        fast.on_dirty(
            [DirtyNode("s1", "Sentence s1.", section_id="sec-1")],
            edited_sections=[EditedSection("sec-1", "Sentence s1.")],
        )
        slow.outcomes()

        for bad in (["sec-1", ""], ["sec-1", None], ["sec-1", 123], [""], [0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fast.forget_sections(bad)
        # Validation must fail atomically before forgetting earlier valid IDs
        self.assertIn("sec-1", fast._section_nodes)
        self.assertIn("s1", slow._guard._current)

        for raw in ("sec-1", b"sec-1"):
            with self.subTest(raw=raw), self.assertRaises(TypeError):
                fast.forget_sections(raw)

        for bad_node in ("", None, 42, ["s1"]):
            with self.subTest(bad_node=bad_node), self.assertRaises(ValueError):
                fast.forget_node(bad_node)

    def test_forget_sections_bounded_memory_after_2000_sections_churn(self):
        store = LayerReconciler()
        slow = SlowPath(lambda text, context: [], reconciler=store)
        self.addCleanup(slow.shutdown)
        fast = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            reconciler=store,
            slow_path=slow,
            flags=_enable_flags("move"),
        )
        section_ids = []
        for idx in range(2000):
            sec_id = f"sec-{idx}"
            section_ids.append(sec_id)
            s_a = DirtyNode(f"s-{idx}-a", f"Alpha sentence {idx}.", section_id=sec_id)
            s_b = DirtyNode(f"s-{idx}-b", f"Beta sentence {idx}.", section_id=sec_id)
            fast.on_dirty([s_a, s_b], edited_sections=[sec_id])

        self.assertEqual(len(fast._section_nodes), 2000)
        self.assertEqual(len(fast._node_section), 4000)
        self.assertEqual(len(slow._guard._current), 6000)

        removed = fast.forget_sections(section_ids[:1500])
        self.assertEqual(removed, 1500)
        res = fast.on_dirty([], deleted_sections=section_ids[1500:])
        self.assertEqual(len(res.forgotten_sections), 500)

        self.assertEqual(len(fast._section_nodes), 0)
        self.assertEqual(len(fast._node_section), 0)
        self.assertEqual(len(slow._guard._current), 0)
        self.assertEqual(len(slow._held), 0)
        self.assertEqual(len(slow._owner), 0)

    def test_forget_node_removes_single_node_and_is_idempotent(self):
        fast, slow, _store = self._make_fast_and_slow()
        fast.on_dirty(
            [
                DirtyNode("s1", "Sentence s1.", section_id="sec-1"),
                DirtyNode("s2", "Sentence s2.", section_id="sec-1"),
            ],
            edited_sections=[EditedSection("sec-1", "Sentence s1. Sentence s2.")],
        )
        slow.outcomes()

        self.assertTrue(fast.forget_node("s1"))
        self.assertFalse(fast.forget_node("s1"))
        self.assertFalse(fast.forget_node("never-seen"))
        self.assertNotIn("s1", slow._guard._current)
        self.assertNotIn("s1", fast._node_section)
        self.assertIn("s2", slow._guard._current)
        self.assertEqual(fast.forget_sections(["sec-1"]), 1)
        self.assertNotIn("s2", slow._guard._current)

    def test_moved_sentence_survives_old_section_forget(self):
        fast, slow, _store = self._make_fast_and_slow()
        fast.on_dirty([DirtyNode("s1", "Moved sentence.", section_id="sec-1")])
        fast.on_dirty([DirtyNode("s1", "Moved sentence.", section_id="sec-2")])

        self.assertEqual(fast.forget_sections(["sec-1"]), 1)
        self.assertNotIn("sec-1", slow._guard._current)
        self.assertIn("s1", slow._guard._current)
        self.assertEqual(fast._node_section.get("s1"), "sec-2")
        self.assertEqual(fast.forget_sections(["sec-2"]), 1)
        self.assertNotIn("s1", slow._guard._current)

    def test_forget_sections_stale_inflight_sentence_review_and_lock_order(self):
        started, release = Event(), Event()

        def review(text, context):
            started.set()
            if not release.wait(WAIT):
                raise TimeoutError("review was not released")
            return [_sig("s1", value="slow", method_ref="slow/v1")]

        store = LayerReconciler()
        slow = SlowPath(review, reconciler=store)
        self.addCleanup(slow.shutdown)
        self.addCleanup(release.set)
        fast = FastPath(
            embed_fn=_fake_embed,
            classify_fn=_fake_classify,
            reconciler=store,
            slow_path=slow,
            flags=_enable_flags("move"),
        )
        fast.on_dirty([DirtyNode("s1", "Old text.", section_id="sec-1")])
        running = slow.submit("s1", "Old text.", {})
        self.assertTrue(started.wait(WAIT))

        self.assertEqual(fast.forget_sections(["sec-1"]), 1)
        release.set()
        self.assertEqual(running.result(WAIT), "stale")
        self.assertEqual(slow.discard_count, 1)


if __name__ == "__main__":
    unittest.main()
