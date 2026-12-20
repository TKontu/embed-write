"""Unit tests for LY-08 rolling fast-vs-slow disagreement monitor.

Offline, stdlib-only tests using synthetic LLM-built Signal objects.
"""

from __future__ import annotations

import json
import threading
import unittest
from dataclasses import FrozenInstanceError, replace

from analysis.disagreement_monitor import (
    DisagreementEvent,
    DisagreementMonitor,
    KindStats,
    observe_before_reconcile,
)
from analysis.reconcile_layers import LayerReconciler
from analysis.signals import BANNED_WORDS, Signal
from analysis.slow_path import SlowPath


def _signal(
    layer: str = "provisional",
    *,
    node_id: str = "s1",
    level: str = "sentence",
    kind: str = "move",
    value: object = "claim",
    confidence: float = 0.85,
) -> Signal:
    return Signal(
        node_id=node_id,
        level=level,
        kind=kind,
        value=value,
        confidence=confidence,
        method_ref="synthetic-test",
        layer=layer,
        computed_at="2026-12-15T00:00:00Z",
    )


class DisagreementMonitorTests(unittest.TestCase):
    def test_empty_monitor_returns_none_rate_and_empty_snapshot(self) -> None:
        monitor = DisagreementMonitor(window_size=10)
        self.assertEqual(monitor.window_size, 10)
        self.assertIsNone(monitor.rate("move"))
        self.assertEqual(monitor.snapshot(), {})
        self.assertEqual(monitor.debug_payload(), {"window_size": 10, "kinds": {}})

    def test_exact_agreement_and_disagreement_rates(self) -> None:
        ticks = iter([10.0, 20.0, 30.0, 40.0])
        monitor = DisagreementMonitor(window_size=10, clock=lambda: next(ticks))

        ev1 = monitor.observe(
            _signal("provisional", value="claim"),
            _signal("confirmed", value="claim"),
            "h1",
        )
        self.assertIsInstance(ev1, DisagreementEvent)
        self.assertTrue(ev1.agreed)
        self.assertEqual(ev1.recorded_at, 10.0)
        self.assertEqual(ev1.node_id, "s1")
        self.assertEqual(ev1.level, "sentence")
        self.assertEqual(ev1.kind, "move")
        self.assertEqual(ev1.content_hash, "h1")
        self.assertEqual(ev1.provisional_value, "claim")
        self.assertEqual(ev1.confirmed_value, "claim")
        self.assertEqual(monitor.rate("move"), 0.0)

        ev2 = monitor.observe(
            _signal("provisional", value="claim"),
            _signal("confirmed", value="evidence"),
            "h2",
        )
        self.assertFalse(ev2.agreed)
        self.assertEqual(ev2.recorded_at, 20.0)
        self.assertAlmostEqual(monitor.rate("move"), 0.5)

        monitor.observe(
            _signal("provisional", value="method"),
            _signal("confirmed", value="method"),
            "h3",
        )
        monitor.observe(
            _signal("provisional", value="claim"),
            _signal("confirmed", value="method"),
            "h4",
        )
        # 2 disagreements out of 4 observations = 0.5
        self.assertAlmostEqual(monitor.rate("move"), 0.5)

        snap = monitor.snapshot()
        self.assertEqual(
            snap["move"],
            KindStats(kind="move", total=4, disagreements=2, rate=0.5, window_size=10),
        )

    def test_dataclasses_are_frozen(self) -> None:
        monitor = DisagreementMonitor(window_size=5, clock=lambda: 1.0)
        ev = monitor.observe(
            _signal("provisional", value="claim"),
            _signal("confirmed", value="claim"),
            "h1",
        )
        stats = monitor.snapshot()["move"]
        with self.assertRaises(FrozenInstanceError):
            ev.agreed = False  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            stats.total = 99  # type: ignore[misc]

    def test_rolling_window_eviction_at_maxlen(self) -> None:
        monitor = DisagreementMonitor(window_size=3, clock=lambda: 1.0)
        # Window after 3 disagreements: [False, False, False] -> 3/3 = 1.0
        for i in range(3):
            monitor.observe(
                _signal("provisional", node_id=f"s{i}", value="a"),
                _signal("confirmed", node_id=f"s{i}", value="b"),
                f"h{i}",
            )
        self.assertAlmostEqual(monitor.rate("move"), 1.0)

        # Push 1 agreement: [False, False, True] -> 2/3
        monitor.observe(
            _signal("provisional", node_id="s3", value="a"),
            _signal("confirmed", node_id="s3", value="a"),
            "h3",
        )
        self.assertAlmostEqual(monitor.rate("move"), 2 / 3)
        self.assertEqual(monitor.snapshot()["move"].total, 3)
        self.assertEqual(monitor.snapshot()["move"].disagreements, 2)

        # Push 2 more agreements: [True, True, True] -> 0/3 = 0.0
        for i in (4, 5):
            monitor.observe(
                _signal("provisional", node_id=f"s{i}", value="a"),
                _signal("confirmed", node_id=f"s{i}", value="a"),
                f"h{i}",
            )
        self.assertEqual(monitor.rate("move"), 0.0)
        self.assertEqual(monitor.snapshot()["move"].total, 3)
        self.assertEqual(monitor.snapshot()["move"].disagreements, 0)

    def test_per_kind_isolation_and_sorted_snapshot(self) -> None:
        monitor = DisagreementMonitor(window_size=5, clock=lambda: 1.0)
        monitor.observe(
            _signal("provisional", kind="support", value=True),
            _signal("confirmed", kind="support", value=False),
            "hs1",
        )
        monitor.observe(
            _signal("provisional", kind="move", value="claim"),
            _signal("confirmed", kind="move", value="claim"),
            "hm1",
        )
        monitor.observe(
            _signal("provisional", kind="redundancy", value=0.2),
            _signal("confirmed", kind="redundancy", value=0.2),
            "hr1",
        )
        monitor.observe(
            _signal("provisional", kind="redundancy", value=0.2),
            _signal("confirmed", kind="redundancy", value=0.9),
            "hr2",
        )

        self.assertEqual(monitor.rate("move"), 0.0)
        self.assertEqual(monitor.rate("support"), 1.0)
        self.assertAlmostEqual(monitor.rate("redundancy"), 0.5)
        self.assertIsNone(monitor.rate("topic"))

        snap = monitor.snapshot()
        self.assertEqual(list(snap.keys()), ["move", "redundancy", "support"])

    def test_window_size_and_clock_validation(self) -> None:
        for bad in (True, False, 1.5, "10", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    DisagreementMonitor(window_size=bad)  # type: ignore[arg-type]
        for bad_int in (0, -1, -100):
            with self.subTest(bad_int=bad_int):
                with self.assertRaises(ValueError):
                    DisagreementMonitor(window_size=bad_int)
        with self.assertRaises(TypeError):
            DisagreementMonitor(window_size=5, clock="not-callable")  # type: ignore[arg-type]

    def test_observe_input_validation(self) -> None:
        monitor = DisagreementMonitor(window_size=5)
        prov = _signal("provisional")
        conf = _signal("confirmed")

        with self.assertRaises(TypeError):
            monitor.observe("not-a-signal", conf, "h1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            monitor.observe(prov, "not-a-signal", "h1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            monitor.observe(conf, conf, "h1")
        with self.assertRaises(ValueError):
            monitor.observe(prov, prov, "h1")
        with self.assertRaises(ValueError):
            monitor.observe(prov, replace(conf, node_id="s2"), "h1")
        with self.assertRaises(ValueError):
            monitor.observe(prov, replace(conf, level="paragraph"), "h1")
        with self.assertRaises(ValueError):
            monitor.observe(prov, replace(conf, kind="support"), "h1")
        with self.assertRaises(TypeError):
            monitor.observe(prov, conf, 123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            monitor.observe(prov, conf, "")
        with self.assertRaises(ValueError):
            monitor.observe(prov, conf, "   ")

    def test_debug_payload_json_roundtrip_and_i8_naming(self) -> None:
        monitor = DisagreementMonitor(window_size=12, clock=lambda: 1.0)
        monitor.observe(
            _signal("provisional", kind="support", value="entails"),
            _signal("confirmed", kind="support", value="neutral"),
            "h1",
        )
        monitor.observe(
            _signal("provisional", kind="move", value="claim"),
            _signal("confirmed", kind="move", value="claim"),
            "h2",
        )

        payload = monitor.debug_payload()
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        self.assertEqual(
            decoded,
            {
                "window_size": 12,
                "kinds": {
                    "move": {"total": 1, "disagreements": 0, "rate": 0.0},
                    "support": {"total": 1, "disagreements": 1, "rate": 1.0},
                },
            },
        )
        # Invariant I8: no banned quality/correctness words in payload keys.
        all_keys: list[str] = list(decoded.keys())
        for kind_name, kind_obj in decoded["kinds"].items():
            all_keys.append(kind_name)
            all_keys.extend(kind_obj.keys())
        for key in all_keys:
            lowered = key.lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, lowered, f"I8 violation in key {key!r}")

    def test_reset_single_kind_and_all(self) -> None:
        monitor = DisagreementMonitor(window_size=5, clock=lambda: 1.0)
        monitor.observe(
            _signal("provisional", kind="move", value="a"),
            _signal("confirmed", kind="move", value="b"),
            "h1",
        )
        monitor.observe(
            _signal("provisional", kind="support", value="a"),
            _signal("confirmed", kind="support", value="b"),
            "h2",
        )

        monitor.reset("move")
        self.assertIsNone(monitor.rate("move"))
        self.assertEqual(monitor.rate("support"), 1.0)
        self.assertEqual(list(monitor.snapshot().keys()), ["support"])

        # Resetting an absent kind is a no-op.
        monitor.reset("topic")
        self.assertEqual(monitor.rate("support"), 1.0)

        # Resetting all clears remaining kinds.
        monitor.reset()
        self.assertIsNone(monitor.rate("support"))
        self.assertEqual(monitor.snapshot(), {})

        with self.assertRaises(TypeError):
            monitor.reset(123)  # type: ignore[arg-type]

    def test_observe_before_reconcile_cases_and_non_mutation(self) -> None:
        reconciler = LayerReconciler()
        monitor = DisagreementMonitor(window_size=10, clock=lambda: 5.0)

        conf = _signal("confirmed", value="evidence")

        # 1. Absent entry -> None
        self.assertIsNone(observe_before_reconcile(reconciler, conf, "h1", monitor))
        self.assertIsNone(monitor.rate("move"))

        # 2. Matching provisional with same content_hash -> records event, never mutates reconciler
        prov = _signal("provisional", value="claim")
        reconciler.offer(prov, "h1")
        ev = observe_before_reconcile(reconciler, conf, "h1", monitor)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertFalse(ev.agreed)
        self.assertEqual(ev.provisional_value, "claim")
        self.assertEqual(ev.confirmed_value, "evidence")
        self.assertEqual(monitor.rate("move"), 1.0)
        # Reconciler still holds the untouched provisional signal.
        self.assertIs(reconciler.current("s1", "sentence", "move"), prov)
        self.assertEqual(reconciler.state("s1", "sentence", "move"), "provisional")

        # 3. Stale hash -> None (provisional stored under h1, confirmed arrives for h2)
        self.assertIsNone(observe_before_reconcile(reconciler, conf, "h2", monitor))
        self.assertEqual(monitor.snapshot()["move"].total, 1)

        # 4. Already-confirmed entry -> None
        reconciler.offer(conf, "h1")
        self.assertEqual(reconciler.state("s1", "sentence", "move"), "confirmed")
        conf2 = _signal("confirmed", value="method")
        self.assertIsNone(observe_before_reconcile(reconciler, conf2, "h1", monitor))
        self.assertEqual(monitor.snapshot()["move"].total, 1)
        self.assertIs(reconciler.current("s1", "sentence", "move"), conf)

    def test_a_sentence_is_paired_with_a_review_of_its_section(self) -> None:
        # LY-11: both layers store the sentence under the sentence's own hash.
        monitor = DisagreementMonitor(window_size=10, clock=lambda: 5.0)
        events = []

        class Observed(LayerReconciler):
            def offer(self, signal, content_hash):
                if signal.layer == "confirmed":
                    events.append(
                        observe_before_reconcile(self, signal, content_hash, monitor)
                    )
                return super().offer(signal, content_hash)

        store = Observed()
        store.offer(_signal("provisional", value="claim"), "hash of s1")
        slow = SlowPath(lambda text, context: [_signal(value="evidence")], reconciler=store)
        self.addCleanup(slow.shutdown)
        future = slow.submit("sec", "One. Two.", {}, node_hashes={"s1": "hash of s1"})
        self.assertEqual(future.result(5), "accepted")
        self.assertEqual(len(events), 1)
        self.assertIsNotNone(events[0])
        self.assertEqual(
            (events[0].provisional_value, events[0].confirmed_value, events[0].content_hash),
            ("claim", "evidence", "hash of s1"),
        )
        self.assertEqual(monitor.rate("move"), 1.0)

    def test_observe_before_reconcile_reads_the_store_only_under_its_lock(self) -> None:
        store = LayerReconciler()
        store.offer(_signal("provisional"), "h1")
        unlocked = []

        class Watched(dict):
            def get(self, *args):
                if not store._lock.locked():
                    unlocked.append(args)
                return super().get(*args)

        store._entries = Watched(store._entries)
        event = observe_before_reconcile(
            store, _signal("confirmed"), "h1", DisagreementMonitor(window_size=5)
        )
        self.assertIsNotNone(event)
        self.assertEqual(unlocked, [])

    def test_observe_before_reconcile_validation(self) -> None:
        reconciler = LayerReconciler()
        monitor = DisagreementMonitor(window_size=5)
        prov = _signal("provisional")
        conf = _signal("confirmed")

        with self.assertRaises(TypeError):
            observe_before_reconcile("bad", conf, "h1", monitor)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            observe_before_reconcile(reconciler, "bad", "h1", monitor)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            observe_before_reconcile(reconciler, prov, "h1", monitor)
        with self.assertRaises(TypeError):
            observe_before_reconcile(reconciler, conf, 42, monitor)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            observe_before_reconcile(reconciler, conf, "", monitor)
        with self.assertRaises(ValueError):
            observe_before_reconcile(reconciler, conf, "   ", monitor)
        with self.assertRaises(TypeError):
            observe_before_reconcile(reconciler, conf, "h1", "bad")  # type: ignore[arg-type]

    def test_concurrent_thread_safety(self) -> None:
        window_size = 50
        num_threads = 8
        per_thread = 40
        monitor = DisagreementMonitor(window_size=window_size)
        barrier = threading.Barrier(num_threads)
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for i in range(per_thread):
                    agree = (tid + i) % 2 == 0
                    monitor.observe(
                        _signal("provisional", node_id=f"t{tid}-{i}", kind="move", value="a"),
                        _signal(
                            "confirmed",
                            node_id=f"t{tid}-{i}",
                            kind="move",
                            value="a" if agree else "b",
                        ),
                        f"h-{tid}-{i}",
                    )
                    _ = monitor.rate("move")
                    _ = monitor.debug_payload()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        snap = monitor.snapshot()
        self.assertIn("move", snap)
        self.assertEqual(snap["move"].total, window_size)
        self.assertGreaterEqual(snap["move"].disagreements, 0)
        self.assertLessEqual(snap["move"].disagreements, window_size)
        assert snap["move"].rate is not None
        self.assertAlmostEqual(
            snap["move"].rate,
            snap["move"].disagreements / snap["move"].total,
        )


if __name__ == "__main__":
    unittest.main()
