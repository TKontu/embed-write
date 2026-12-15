"""Unit tests for DS-03 retraining regression gate and DS-04 drift report.

Offline, stdlib-only tests using synthetic LLM-built records and signals.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import FrozenInstanceError

from analysis.disagreement_monitor import DisagreementMonitor, KindStats
from analysis.retrain_gate import (
    AdoptionDecision,
    DriftEntry,
    DriftReport,
    EvaluationMetrics,
    build_drift_report,
    compute_macro_f1,
    evaluate_retrain,
)
from analysis.signals import BANNED_WORDS, Signal


def _signal(
    layer: str,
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


def _walk_strings(obj: object) -> list[str]:
    strings: list[str] = []
    if isinstance(obj, str):
        strings.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            strings.extend(_walk_strings(k))
            strings.extend(_walk_strings(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            strings.extend(_walk_strings(item))
    return strings


class ComputeMacroF1Tests(unittest.TestCase):
    def test_perfect_predictions_return_macro_f1_one(self) -> None:
        truth = {"n1": "claim", "n2": "evidence", "n3": "method"}
        preds = {"n1": "claim", "n2": "evidence", "n3": "method", "extra": "claim"}

        metrics = compute_macro_f1(truth, preds)
        self.assertIsInstance(metrics, EvaluationMetrics)
        self.assertAlmostEqual(metrics.macro_f1, 1.0)
        self.assertEqual(
            metrics.per_class_f1,
            {"claim": 1.0, "evidence": 1.0, "method": 1.0},
        )
        self.assertEqual(list(metrics.per_class_f1.keys()), ["claim", "evidence", "method"])
        self.assertEqual(metrics.evaluated_count, 3)
        self.assertEqual(metrics.expert_count, 3)

    def test_partial_predictions_exact_macro_f1(self) -> None:
        # claim: tp=1, fp=1, fn=1 -> f1 = 2 / 4 = 0.5
        # evidence: tp=1, fp=1, fn=1 -> f1 = 2 / 4 = 0.5
        # macro_f1 = 0.5
        truth = {"n1": "claim", "n2": "claim", "n3": "evidence", "n4": "evidence"}
        preds = {"n1": "claim", "n2": "evidence", "n3": "evidence", "n4": "claim"}

        metrics = compute_macro_f1(truth, preds)
        self.assertAlmostEqual(metrics.per_class_f1["claim"], 0.5)
        self.assertAlmostEqual(metrics.per_class_f1["evidence"], 0.5)
        self.assertAlmostEqual(metrics.macro_f1, 0.5)
        self.assertEqual(metrics.evaluated_count, 4)
        self.assertEqual(metrics.expert_count, 4)

    def test_zero_recall_and_zero_support_classes_handled_without_division_error(self) -> None:
        # truth has "claim" and "evidence"; preds only predicts "claim" and "method" (0-support)
        # claim: tp=1, fp=0, fn=0 -> f1 = 1.0
        # evidence (0-recall): tp=0, fp=0, fn=1 -> f1 = 0.0
        # method (0-support): tp=0, fp=1, fn=0 -> f1 = 0.0
        # macro_f1 = 1/3
        truth = {"n1": "claim", "n2": "evidence"}
        preds = {"n1": "claim", "n2": "method"}

        metrics = compute_macro_f1(truth, preds)
        self.assertAlmostEqual(metrics.per_class_f1["claim"], 1.0)
        self.assertAlmostEqual(metrics.per_class_f1["evidence"], 0.0)
        self.assertAlmostEqual(metrics.per_class_f1["method"], 0.0)
        self.assertAlmostEqual(metrics.macro_f1, 1.0 / 3.0)

    def test_missing_prediction_raises_value_error(self) -> None:
        truth = {"n1": "claim", "n2": "evidence"}
        preds = {"n1": "claim"}
        with self.assertRaises(ValueError):
            compute_macro_f1(truth, preds)

    def test_empty_truth_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_macro_f1({}, {"n1": "claim"})


class EvaluateRetrainTests(unittest.TestCase):
    def test_expert_precedence_excludes_slow_layer_only_and_overrides_slow_layer(self) -> None:
        # n1: slow_layer says "method" (newer ts), expert says "claim" -> expert wins ("claim")
        # n2: slow_layer only -> excluded from expert regression gate
        # n3: two expert records -> latest timestamp wins ("evidence")
        records = (
            r
            for r in [
                {
                    "node_id": "n1",
                    "label": "method",
                    "source": "slow_layer",
                    "model_version": "v1",
                    "timestamp": 200.0,
                },
                {
                    "node_id": "n1",
                    "label": "claim",
                    "source": "expert",
                    "timestamp": 100.0,
                },
                {
                    "node_id": "n2",
                    "label": "method",
                    "source": "slow_layer",
                    "model_version": "v1",
                    "timestamp": 300.0,
                },
                {
                    "node_id": "n3",
                    "label": "claim",
                    "source": "expert",
                    "timestamp": 50.0,
                },
                {
                    "node_id": "n3",
                    "label": "evidence",
                    "source": "expert",
                    "timestamp": 150.0,
                },
            ]
        )
        # Note: n2 is intentionally omitted from predictions to prove it is excluded.
        baseline = {"n1": "claim", "n3": "claim"}
        candidate = {"n1": "claim", "n3": "evidence"}

        decision = evaluate_retrain(records, baseline, candidate, min_expert_samples=2)
        self.assertIsInstance(decision, AdoptionDecision)
        self.assertTrue(decision.adopted)
        self.assertEqual(decision.baseline.expert_count, 2)
        self.assertEqual(decision.baseline.evaluated_count, 2)
        self.assertEqual(decision.candidate.expert_count, 2)
        self.assertEqual(decision.candidate.evaluated_count, 2)
        self.assertAlmostEqual(decision.baseline.macro_f1, 1.0 / 3.0)
        self.assertAlmostEqual(decision.candidate.macro_f1, 1.0)
        self.assertAlmostEqual(decision.f1_delta, 2.0 / 3.0)
        self.assertEqual(decision.min_expert_samples, 2)

    def test_adopts_on_equal_f1(self) -> None:
        records = [
            {"node_id": "n1", "label": "claim", "source": "expert", "timestamp": 1.0},
            {"node_id": "n2", "label": "evidence", "source": "expert", "timestamp": 2.0},
        ]
        preds = {"n1": "claim", "n2": "claim"}

        decision = evaluate_retrain(records, preds, preds, min_expert_samples=2)
        self.assertTrue(decision.adopted)
        self.assertAlmostEqual(decision.f1_delta, 0.0)
        self.assertAlmostEqual(decision.candidate.macro_f1, decision.baseline.macro_f1)

    def test_rejects_on_f1_drop(self) -> None:
        records = [
            {"node_id": "n1", "label": "claim", "source": "expert", "timestamp": 1.0},
            {"node_id": "n2", "label": "evidence", "source": "expert", "timestamp": 2.0},
        ]
        baseline = {"n1": "claim", "n2": "evidence"}
        candidate = {"n1": "claim", "n2": "claim"}

        decision = evaluate_retrain(records, baseline, candidate, min_expert_samples=2)
        self.assertFalse(decision.adopted)
        self.assertLess(decision.f1_delta, 0.0)
        self.assertAlmostEqual(decision.baseline.macro_f1, 1.0)
        self.assertAlmostEqual(decision.candidate.macro_f1, 1.0 / 3.0)
        self.assertIn("rejected", decision.reason.lower())

    def test_rejects_when_expert_count_below_min_expert_samples(self) -> None:
        # Case 1: zero expert records (only slow_layer)
        slow_only = [
            {
                "node_id": "n1",
                "label": "claim",
                "source": "slow_layer",
                "model_version": "v1",
                "timestamp": 1.0,
            }
        ]
        d0 = evaluate_retrain(slow_only, {"n1": "claim"}, {"n1": "claim"}, min_expert_samples=1)
        self.assertFalse(d0.adopted)
        self.assertEqual(d0.baseline.expert_count, 0)
        self.assertEqual(d0.baseline.evaluated_count, 0)
        self.assertEqual(d0.f1_delta, 0.0)
        self.assertEqual(d0.min_expert_samples, 1)

        # Case 2: 1 expert record when min_expert_samples=3
        one_expert = [
            {"node_id": "n1", "label": "claim", "source": "expert", "timestamp": 1.0}
        ]
        d1 = evaluate_retrain(one_expert, {"n1": "claim"}, {"n1": "claim"}, min_expert_samples=3)
        self.assertFalse(d1.adopted)
        self.assertEqual(d1.baseline.expert_count, 1)
        self.assertEqual(d1.baseline.evaluated_count, 0)
        self.assertEqual(d1.f1_delta, 0.0)
        self.assertEqual(d1.min_expert_samples, 3)

    def test_min_expert_samples_validation(self) -> None:
        records = [{"node_id": "n1", "label": "claim", "source": "expert", "timestamp": 1.0}]
        preds = {"n1": "claim"}

        for bad_value in (0, -1, -10):
            with self.assertRaises(ValueError):
                evaluate_retrain(records, preds, preds, min_expert_samples=bad_value)

        for bad_type in (True, False, 1.5, "1", None):
            with self.assertRaises(TypeError):
                evaluate_retrain(records, preds, preds, min_expert_samples=bad_type)  # type: ignore[arg-type]


class DriftReportTests(unittest.TestCase):
    def test_build_drift_report_improved_regressed_and_missing_kinds(self) -> None:
        before = {
            "move": KindStats(kind="move", total=10, disagreements=4, rate=0.4, window_size=50),
            "support": KindStats(kind="support", total=5, disagreements=1, rate=0.2, window_size=50),
            "redundancy": KindStats(kind="redundancy", total=4, disagreements=2, rate=0.5, window_size=50),
        }
        after = {
            "move": KindStats(kind="move", total=10, disagreements=1, rate=0.1, window_size=50),
            "support": KindStats(kind="support", total=5, disagreements=3, rate=0.6, window_size=50),
            "register_fit": KindStats(kind="register_fit", total=8, disagreements=2, rate=0.25, window_size=50),
        }

        report = build_drift_report("retrain-001", True, before, after)
        self.assertIsInstance(report, DriftReport)
        self.assertEqual(report.retrain_id, "retrain-001")
        self.assertTrue(report.adopted)
        self.assertEqual(
            list(report.entries.keys()),
            ["move", "redundancy", "register_fit", "support"],
        )

        # Improved (rate decreased: 0.4 -> 0.1, delta = -0.3)
        move = report.entries["move"]
        self.assertIsInstance(move, DriftEntry)
        self.assertAlmostEqual(move.before_rate, 0.4)
        self.assertAlmostEqual(move.after_rate, 0.1)
        self.assertAlmostEqual(move.delta, -0.3)
        self.assertEqual(move.before_total, 10)
        self.assertEqual(move.after_total, 10)

        # Regressed (rate increased: 0.2 -> 0.6, delta = +0.4)
        support = report.entries["support"]
        self.assertAlmostEqual(support.before_rate, 0.2)
        self.assertAlmostEqual(support.after_rate, 0.6)
        self.assertAlmostEqual(support.delta, 0.4)
        self.assertEqual(support.before_total, 5)
        self.assertEqual(support.after_total, 5)

        # Missing after
        redundancy = report.entries["redundancy"]
        self.assertAlmostEqual(redundancy.before_rate, 0.5)
        self.assertIsNone(redundancy.after_rate)
        self.assertIsNone(redundancy.delta)
        self.assertEqual(redundancy.before_total, 4)
        self.assertEqual(redundancy.after_total, 0)

        # Missing before
        reg = report.entries["register_fit"]
        self.assertIsNone(reg.before_rate)
        self.assertAlmostEqual(reg.after_rate, 0.25)
        self.assertIsNone(reg.delta)
        self.assertEqual(reg.before_total, 0)
        self.assertEqual(reg.after_total, 8)

    def test_build_drift_report_validates_retrain_id_and_adopted(self) -> None:
        with self.assertRaises(ValueError):
            build_drift_report("", True, {}, {})
        with self.assertRaises(ValueError):
            build_drift_report("   ", False, {}, {})
        with self.assertRaises(TypeError):
            build_drift_report(123, True, {}, {})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_drift_report("retrain-1", "yes", {}, {})  # type: ignore[arg-type]

    def test_drift_report_to_payload_json_roundtrip_and_i8_banned_words(self) -> None:
        before = {
            "move": KindStats(kind="move", total=4, disagreements=2, rate=0.5, window_size=10),
        }
        after = {
            "move": KindStats(kind="move", total=4, disagreements=1, rate=0.25, window_size=10),
        }
        report = build_drift_report("retrain-2026-12-15", True, before, after)
        payload = report.to_payload()

        encoded = json.dumps(payload, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded, payload)
        self.assertEqual(decoded["retrain_id"], "retrain-2026-12-15")
        self.assertTrue(decoded["adopted"])
        self.assertAlmostEqual(decoded["kinds"]["move"]["before_rate"], 0.5)
        self.assertAlmostEqual(decoded["kinds"]["move"]["after_rate"], 0.25)
        self.assertAlmostEqual(decoded["kinds"]["move"]["delta"], -0.25)
        self.assertEqual(decoded["kinds"]["move"]["before_total"], 4)
        self.assertEqual(decoded["kinds"]["move"]["after_total"], 4)

        for text in _walk_strings(payload):
            lowered = text.lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, lowered)

    def test_dataclasses_are_frozen(self) -> None:
        metrics = compute_macro_f1({"n1": "claim"}, {"n1": "claim"})
        decision = evaluate_retrain(
            [{"node_id": "n1", "label": "claim", "source": "expert", "timestamp": 1.0}],
            {"n1": "claim"},
            {"n1": "claim"},
        )
        report = build_drift_report(
            "retrain-frozen",
            True,
            {"move": KindStats(kind="move", total=2, disagreements=1, rate=0.5, window_size=10)},
            {"move": KindStats(kind="move", total=2, disagreements=0, rate=0.0, window_size=10)},
        )
        entry = report.entries["move"]

        with self.assertRaises(FrozenInstanceError):
            metrics.macro_f1 = 0.0  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            decision.adopted = False  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            report.adopted = False  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            entry.delta = 1.0  # type: ignore[misc]

    def test_end_to_end_integration_with_disagreement_monitor(self) -> None:
        monitor = DisagreementMonitor(window_size=20, clock=lambda: 1.0)
        # Before retraining: 2 disagreements out of 4 on "move" -> 0.5
        monitor.observe(_signal("provisional", node_id="s1", value="claim"), _signal("confirmed", node_id="s1", value="claim"), "h1")
        monitor.observe(_signal("provisional", node_id="s2", value="claim"), _signal("confirmed", node_id="s2", value="evidence"), "h2")
        monitor.observe(_signal("provisional", node_id="s3", value="method"), _signal("confirmed", node_id="s3", value="method"), "h3")
        monitor.observe(_signal("provisional", node_id="s4", value="claim"), _signal("confirmed", node_id="s4", value="method"), "h4")
        before_snap = monitor.snapshot()

        # Retraining gate evaluates candidate against expert labels
        held_out = [
            {"node_id": "s1", "label": "claim", "source": "expert", "timestamp": 10.0},
            {"node_id": "s2", "label": "evidence", "source": "expert", "timestamp": 11.0},
            {"node_id": "s3", "label": "method", "source": "expert", "timestamp": 12.0},
        ]
        decision = evaluate_retrain(
            held_out,
            baseline_predictions={"s1": "claim", "s2": "claim", "s3": "method"},
            candidate_predictions={"s1": "claim", "s2": "evidence", "s3": "method"},
            min_expert_samples=3,
        )
        self.assertTrue(decision.adopted)

        # After retraining: reset monitor and record post-retrain observations (1/4 -> 0.25)
        monitor.reset()
        monitor.observe(_signal("provisional", node_id="s1", value="claim"), _signal("confirmed", node_id="s1", value="claim"), "h1")
        monitor.observe(_signal("provisional", node_id="s2", value="evidence"), _signal("confirmed", node_id="s2", value="evidence"), "h2")
        monitor.observe(_signal("provisional", node_id="s3", value="method"), _signal("confirmed", node_id="s3", value="method"), "h3")
        monitor.observe(_signal("provisional", node_id="s4", value="claim"), _signal("confirmed", node_id="s4", value="method"), "h4")
        after_snap = monitor.snapshot()

        report = build_drift_report("retrain-e2e-1", decision.adopted, before_snap, after_snap)
        self.assertTrue(report.adopted)
        self.assertAlmostEqual(report.entries["move"].before_rate, 0.5)
        self.assertAlmostEqual(report.entries["move"].after_rate, 0.25)
        self.assertAlmostEqual(report.entries["move"].delta, -0.25)

        payload = report.to_payload()
        self.assertEqual(json.loads(json.dumps(payload)), payload)


if __name__ == "__main__":
    unittest.main()
