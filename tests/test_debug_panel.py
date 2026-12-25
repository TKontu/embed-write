"""Tests for service.debug_panel (AP-05 local read-only debug panel)."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import unittest
from pathlib import Path

from analysis.disagreement_monitor import DisagreementMonitor
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from analysis.slow_cache import CacheStats as SlowCacheStats
from analysis.slow_cache import SlowLayerCache
from experiments.continuous import FlagRegistry
from service.debug_panel import (
    AppDebugPanel,
    CacheSnapshot,
    DebugPanelError,
    LatencySummary,
    LatencyTracker,
    build_debug_panel,
    format_debug_panel,
    panel_to_dict,
    panel_to_json,
    snapshot_cache,
)
from service.segcache import CacheStats as SegCacheStats
from service.segcache import SegmentationCache


def _make_signal(
    *,
    node_id: str = "n1",
    level: str = "paragraph",
    kind: str = "move",
    layer: str = "provisional",
    value: object = 0.25,
) -> Signal:
    return Signal(
        node_id=node_id,
        level=level,
        kind=kind,
        layer=layer,
        value=value,
        confidence=0.8,
        method_ref="test/synthetic",
        computed_at="2026-12-15T00:00:00Z",
    )


class TestCacheSnapshot(unittest.TestCase):
    """Tests for CacheSnapshot and snapshot_cache."""

    def test_segmentation_cache_zero_lookups(self) -> None:
        cache = SegmentationCache(lambda text: text.split("."), max_entries=4)
        snap = snapshot_cache("segcache", cache)
        self.assertIsInstance(snap, CacheSnapshot)
        self.assertEqual(snap.name, "segcache")
        self.assertEqual(snap.hits, 0)
        self.assertEqual(snap.misses, 0)
        self.assertEqual(snap.evictions, 0)
        self.assertEqual(snap.size, 0)
        self.assertEqual(snap.lookups, 0)
        self.assertIsNone(snap.hit_rate)

    def test_segmentation_cache_hits_misses_evictions(self) -> None:
        cache = SegmentationCache(lambda text: [text], max_entries=2)
        cache.get("alpha")  # miss, size 1
        cache.get("alpha")  # hit, size 1
        cache.get("beta")   # miss, size 2
        cache.get("gamma")  # miss, eviction 1, size 2

        snap = snapshot_cache("segmentation", cache)
        self.assertEqual(snap.hits, 1)
        self.assertEqual(snap.misses, 3)
        self.assertEqual(snap.evictions, 1)
        self.assertEqual(snap.size, 2)
        self.assertEqual(snap.lookups, 4)
        self.assertAlmostEqual(snap.hit_rate, 0.25)

    def test_slow_layer_cache_snapshot(self) -> None:
        cache = SlowLayerCache(max_entries=2)
        self.assertIsNone(cache.get("c1", "ctx1"))  # miss
        cache.put("c1", "ctx1", {"v": 1})
        self.assertEqual(cache.get("c1", "ctx1"), {"v": 1})  # hit
        cache.put("c2", "ctx2", {"v": 2})
        cache.put("c3", "ctx3", {"v": 3})  # evicts c1

        snap = snapshot_cache("slow_layer", cache)
        self.assertEqual(snap.name, "slow_layer")
        self.assertEqual(snap.hits, 1)
        self.assertEqual(snap.misses, 1)
        self.assertEqual(snap.evictions, 1)
        self.assertEqual(snap.size, 2)
        self.assertEqual(snap.lookups, 2)
        self.assertAlmostEqual(snap.hit_rate, 0.5)

    def test_direct_cache_stats_objects_supported(self) -> None:
        seg_snap = snapshot_cache("seg_raw", SegCacheStats(hits=3, misses=1, evictions=0, size=2))
        self.assertEqual(seg_snap.lookups, 4)
        self.assertAlmostEqual(seg_snap.hit_rate, 0.75)

        slow_snap = snapshot_cache("slow_raw", SlowCacheStats(hits=0, misses=0, evictions=0, size=0))
        self.assertEqual(slow_snap.lookups, 0)
        self.assertIsNone(slow_snap.hit_rate)

    def test_invalid_name_or_stats_rejected(self) -> None:
        valid = SegCacheStats(hits=1, misses=1, evictions=0, size=1)
        for bad_name in ("", "   ", 123, None):
            with self.assertRaises(DebugPanelError):
                snapshot_cache(bad_name, valid)  # type: ignore[arg-type]

        with self.assertRaises(DebugPanelError):
            snapshot_cache("missing_attrs", object())

        with self.assertRaises(DebugPanelError):
            snapshot_cache("none_source", None)

        class _BoolHits:
            hits = True
            misses = 0
            evictions = 0
            size = 0

        with self.assertRaises(DebugPanelError):
            snapshot_cache("bool_hits", _BoolHits())

        class _NegativeSize:
            hits = 0
            misses = 0
            evictions = 0
            size = -1

        with self.assertRaises(DebugPanelError):
            snapshot_cache("neg_size", _NegativeSize())

        class _FloatMisses:
            hits = 0
            misses = 1.5
            evictions = 0
            size = 0

        with self.assertRaises(DebugPanelError):
            snapshot_cache("float_misses", _FloatMisses())


class TestLatencyTracker(unittest.TestCase):
    """Tests for LatencyTracker rolling window, percentiles, validation, and concurrency."""

    def test_invalid_window_size_rejected(self) -> None:
        for bad in (0, -5, True, False, 1.5, "10"):
            with self.assertRaises(DebugPanelError):
                LatencyTracker(window_size=bad)  # type: ignore[arg-type]

    def test_exact_percentiles_and_summary(self) -> None:
        tracker = LatencyTracker(window_size=10)
        self.assertIsNone(tracker.summary("embed"))
        self.assertEqual(tracker.all_summaries(), ())

        for sample in (40.0, 10.0, 30.0, 20.0):
            tracker.record("embed", sample)

        summary = tracker.summary("embed")
        self.assertIsInstance(summary, LatencySummary)
        assert summary is not None
        self.assertEqual(summary.operation, "embed")
        self.assertEqual(summary.count, 4)
        self.assertEqual(summary.total_recorded, 4)
        self.assertEqual(summary.window_size, 10)
        self.assertAlmostEqual(summary.min_ms, 10.0)
        self.assertAlmostEqual(summary.p50_ms, 25.0)
        self.assertAlmostEqual(summary.p95_ms, 38.5)
        self.assertAlmostEqual(summary.max_ms, 40.0)
        self.assertAlmostEqual(summary.mean_ms, 25.0)

    def test_single_sample_and_zero_duration(self) -> None:
        tracker = LatencyTracker(window_size=5)
        tracker.record("noop", 0.0)
        summary = tracker.summary("noop")
        assert summary is not None
        self.assertEqual(summary.count, 1)
        self.assertEqual(summary.total_recorded, 1)
        self.assertAlmostEqual(summary.min_ms, 0.0)
        self.assertAlmostEqual(summary.p50_ms, 0.0)
        self.assertAlmostEqual(summary.p95_ms, 0.0)
        self.assertAlmostEqual(summary.max_ms, 0.0)
        self.assertAlmostEqual(summary.mean_ms, 0.0)

    def test_bounded_rolling_window_eviction_and_lifetime_total(self) -> None:
        tracker = LatencyTracker(window_size=3)
        for v in (100.0, 200.0, 10.0, 20.0, 30.0):
            tracker.record("slow_llm", v)

        summary = tracker.summary("slow_llm")
        assert summary is not None
        self.assertEqual(summary.count, 3)
        self.assertEqual(summary.total_recorded, 5)
        self.assertEqual(summary.window_size, 3)
        self.assertAlmostEqual(summary.min_ms, 10.0)
        self.assertAlmostEqual(summary.p50_ms, 20.0)
        self.assertAlmostEqual(summary.p95_ms, 29.0)
        self.assertAlmostEqual(summary.max_ms, 30.0)
        self.assertAlmostEqual(summary.mean_ms, 20.0)

    def test_sorted_all_summaries_and_reset(self) -> None:
        tracker = LatencyTracker(window_size=5)
        tracker.record("zeta", 5.0)
        tracker.record("alpha", 2.0)
        tracker.record("mid", 3.0)

        names = [s.operation for s in tracker.all_summaries()]
        self.assertEqual(names, ["alpha", "mid", "zeta"])

        tracker.reset("mid")
        self.assertIsNone(tracker.summary("mid"))
        self.assertEqual([s.operation for s in tracker.all_summaries()], ["alpha", "zeta"])

        tracker.reset()
        self.assertEqual(tracker.all_summaries(), ())

    def test_invalid_record_inputs_rejected(self) -> None:
        tracker = LatencyTracker(window_size=5)
        for bad_op in ("", "   ", 42, None):
            with self.assertRaises(DebugPanelError):
                tracker.record(bad_op, 1.0)  # type: ignore[arg-type]

        for bad_dur in (-0.1, math.nan, math.inf, -math.inf, True, False, "1.0", None):
            with self.assertRaises(DebugPanelError):
                tracker.record("embed", bad_dur)  # type: ignore[arg-type]

        with self.assertRaises(DebugPanelError):
            tracker.summary("")
        with self.assertRaises(DebugPanelError):
            tracker.reset("   ")

    def test_thread_safe_concurrent_writes(self) -> None:
        tracker = LatencyTracker(window_size=50)
        num_threads = 8
        per_thread = 100
        errors: list[Exception] = []

        def worker(tid: int) -> None:
            try:
                for i in range(per_thread):
                    tracker.record("concurrent_op", float(tid * 10 + (i % 10)))
            except Exception as exc:  # pragma: no cover - assertion below checks empty
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        summary = tracker.summary("concurrent_op")
        assert summary is not None
        self.assertEqual(summary.total_recorded, num_threads * per_thread)
        self.assertEqual(summary.count, 50)
        self.assertEqual(summary.window_size, 50)


class TestAppDebugPanel(unittest.TestCase):
    """Tests for build_debug_panel, serialization, formatting, and invariants I5/I6/I8/I9."""

    def test_disagreement_monitor_integration_and_i8_no_aggregate(self) -> None:
        monitor = DisagreementMonitor(window_size=10)
        # Kind 'move': 1 agreement, 1 disagreement -> rate 0.5
        monitor.observe(
            _make_signal(kind="move", layer="provisional", value=1),
            _make_signal(kind="move", layer="confirmed", value=1),
            "h1",
        )
        monitor.observe(
            _make_signal(kind="move", layer="provisional", value=1),
            _make_signal(kind="move", layer="confirmed", value=2),
            "h2",
        )
        # Kind 'support': 1 disagreement -> rate 1.0
        monitor.observe(
            _make_signal(kind="support", layer="provisional", value="x"),
            _make_signal(kind="support", layer="confirmed", value="y"),
            "h3",
        )

        panel = build_debug_panel(disagreement=monitor)
        self.assertEqual([d.kind for d in panel.disagreement], ["move", "support"])
        self.assertEqual(panel.disagreement[0].total, 2)
        self.assertEqual(panel.disagreement[0].disagreements, 1)
        self.assertAlmostEqual(panel.disagreement[0].rate, 0.5)
        self.assertEqual(panel.disagreement[0].window_size, 10)
        self.assertAlmostEqual(panel.disagreement[1].rate, 1.0)

        payload = panel_to_dict(panel)
        # I8: no combined/overall quality or aggregate disagreement score anywhere in keys
        forbidden = {"overall_score", "quality_score", "combined_score", "overall_rate", "score"}
        self.assertTrue(forbidden.isdisjoint(payload.keys()))
        for entry in payload["disagreement"]:
            self.assertTrue(forbidden.isdisjoint(entry.keys()))

    def test_empty_and_none_disagreement_monitor(self) -> None:
        panel_none = build_debug_panel(disagreement=None)
        self.assertEqual(panel_none.disagreement, ())

        empty_monitor = DisagreementMonitor(window_size=5)
        panel_empty = build_debug_panel(disagreement=empty_monitor)
        self.assertEqual(panel_empty.disagreement, ())

    def test_gate_integration_default_results_dir_g03_and_g04_passed(self) -> None:
        panel = build_debug_panel()
        self.assertEqual(panel.gates.passed_count, 2)
        by_gate = {g.gate: g for g in panel.gates.gates}
        self.assertTrue(by_gate["G-03"].passed)
        self.assertTrue(by_gate["G-04"].passed)
        self.assertEqual(panel.gates.violations, ())

    def test_gate_integration_temp_results_dir_passed_and_violation_i6(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            (results_dir / "G-01.md").write_text(
                "# G-01\n\n## Verdict\n\npassed\n",
                encoding="utf-8",
            )
            (results_dir / "G-02.md").write_text(
                "# G-02\n\n## Verdict\n\nnot passed\n",
                encoding="utf-8",
            )
            registry = FlagRegistry.from_dict(
                {
                    "feat_ok": {"gate": "G-01", "enabled": True, "reason": "G-01 passed"},
                    "feat_bad": {"gate": "G-02", "enabled": True, "reason": "premature enable"},
                }
            )

            flags = default_flags()
            flags["register_fit"] = SignalFlag(kind="register_fit", gates=("G-06",), enabled=True)
            panel = build_debug_panel(
                results_dir=results_dir,
                flags=flags,
                registry=registry,
            )
            self.assertEqual(panel.gates.passed_count, 1)
            by_gate = {g.gate: g for g in panel.gates.gates}
            self.assertTrue(by_gate["G-01"].passed)
            self.assertFalse(by_gate["G-02"].passed)
            # Both the premature registry flag and the premature signal flag are reported as I6 violations
            self.assertGreaterEqual(len(panel.gates.violations), 2)
            self.assertTrue(any("feat_bad" in v for v in panel.gates.violations))
            self.assertTrue(any("register_fit" in v for v in panel.gates.violations))

    def test_read_only_non_mutation_i5(self) -> None:
        seg = SegmentationCache(lambda s: [s], max_entries=4)
        seg.get("hello")
        slow = SlowLayerCache(max_entries=4)
        slow.put("h1", "ctx1", 42)
        tracker = LatencyTracker(window_size=10)
        tracker.record("embed", 12.5)
        monitor = DisagreementMonitor(window_size=10)
        monitor.observe(
            _make_signal(kind="move", layer="provisional", value=1),
            _make_signal(kind="move", layer="confirmed", value=2),
            "h1",
        )
        registry = FlagRegistry.from_dict(
            {"f1": {"gate": "G-01", "enabled": True, "reason": "violation test"}}
        )

        before_seg = seg.stats()
        before_slow = slow.stats()
        before_lat = tracker.all_summaries()
        before_dis = monitor.snapshot()
        before_reg = registry.to_dict()

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            before_files = sorted(p.name for p in results_dir.iterdir())
            panel = build_debug_panel(
                caches={"z_slow": slow, "a_seg": seg},
                latency=tracker,
                disagreement=monitor,
                results_dir=results_dir,
                registry=registry,
            )
            after_files = sorted(p.name for p in results_dir.iterdir())

        self.assertEqual(seg.stats(), before_seg)
        self.assertEqual(slow.stats(), before_slow)
        self.assertEqual(tracker.all_summaries(), before_lat)
        self.assertEqual(monitor.snapshot(), before_dis)
        self.assertEqual(registry.to_dict(), before_reg)
        self.assertEqual(before_files, after_files)
        # Deterministic sorted cache order
        self.assertEqual([c.name for c in panel.caches], ["a_seg", "z_slow"])

    def test_deterministic_json_and_format_all_four_sections(self) -> None:
        seg = SegmentationCache(lambda s: [s], max_entries=4)
        seg.get("doc1")
        seg.get("doc1")
        tracker = LatencyTracker(window_size=10)
        tracker.record("fast_pass", 3.5)
        monitor = DisagreementMonitor(window_size=10)
        monitor.observe(
            _make_signal(kind="register_fit", layer="provisional", value="a"),
            _make_signal(kind="register_fit", layer="confirmed", value="b"),
            "h9",
        )

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            (results_dir / "G-01.md").write_text("# G-01\n\n## Verdict\n\npassed\n", encoding="utf-8")
            registry = FlagRegistry.from_dict(
                {"bad_flag": {"gate": "G-02", "enabled": True, "reason": "testing"}}
            )

            panel = build_debug_panel(
                caches={"seg": seg},
                latency=tracker,
                disagreement=monitor,
                results_dir=results_dir,
                registry=registry,
            )

        self.assertIsInstance(panel, AppDebugPanel)
        j1 = panel.to_json()
        j2 = panel_to_json(panel)
        self.assertEqual(j1, j2)
        parsed = json.loads(j1)
        self.assertEqual(set(parsed.keys()), {"caches", "disagreement", "gates", "latency"})
        self.assertEqual(parsed["caches"][0]["name"], "seg")
        self.assertEqual(parsed["latency"][0]["operation"], "fast_pass")
        self.assertEqual(parsed["disagreement"][0]["kind"], "register_fit")
        self.assertEqual(parsed["gates"]["passed_count"], 1)

        text = format_debug_panel(panel)
        self.assertIn("Caches:", text)
        self.assertIn("seg", text)
        self.assertIn("Latency:", text)
        self.assertIn("fast_pass", text)
        self.assertIn("Layer Disagreement:", text)
        self.assertIn("register_fit", text)
        self.assertIn("Gates:", text)
        self.assertIn("G-01", text)
        self.assertIn("Violations:", text)
        self.assertIn("bad_flag", text)

    def test_empty_panel_formatting_and_json(self) -> None:
        panel = build_debug_panel()
        as_dict = panel.to_dict()
        self.assertEqual(as_dict["caches"], [])
        self.assertEqual(as_dict["latency"], [])
        self.assertEqual(as_dict["disagreement"], [])
        text = format_debug_panel(panel)
        self.assertIn("Caches:\n  (none)", text)
        self.assertIn("Latency:\n  (none)", text)
        self.assertIn("Layer Disagreement:\n  (none)", text)
        self.assertIn("Gates:", text)

    def test_invalid_builder_arguments_rejected(self) -> None:
        with self.assertRaises(DebugPanelError):
            build_debug_panel(caches=[("a", object())])  # type: ignore[arg-type]
        with self.assertRaises(DebugPanelError):
            build_debug_panel(latency="not_a_tracker")  # type: ignore[arg-type]
        with self.assertRaises(DebugPanelError):
            build_debug_panel(disagreement="not_a_monitor")  # type: ignore[arg-type]
        with self.assertRaises(DebugPanelError):
            panel_to_dict("not_a_panel")  # type: ignore[arg-type]
        with self.assertRaises(DebugPanelError):
            format_debug_panel("not_a_panel")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
