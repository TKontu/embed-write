"""Unit tests for DS-03 retraining regression gate (D-170) and DS-04 drift report.

Offline, stdlib-only tests using synthetic LLM-built records and signals.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
import unittest
from dataclasses import FrozenInstanceError

from analysis.disagreement_monitor import DisagreementMonitor, KindStats
from analysis.retrain_gate import (
    DEFAULT_REFERENCE_SOURCES,
    REFERENCE_PRECEDENCE_SOURCES,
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
        self.assertEqual(metrics.consensus_count, 0)
        self.assertEqual(metrics.expert_count, 0)
        self.assertEqual(metrics.reference_provenance, "unspecified")

    def test_partial_predictions_exact_macro_f1_with_explicit_provenance(self) -> None:
        # claim: tp=1, fp=1, fn=1 -> f1 = 2 / 4 = 0.5
        # evidence: tp=1, fp=1, fn=1 -> f1 = 2 / 4 = 0.5
        # macro_f1 = 0.5
        truth = {"n1": "claim", "n2": "claim", "n3": "evidence", "n4": "evidence"}
        preds = {"n1": "claim", "n2": "evidence", "n3": "evidence", "n4": "claim"}

        metrics = compute_macro_f1(truth, preds, consensus_count=4, expert_count=0)
        self.assertAlmostEqual(metrics.per_class_f1["claim"], 0.5)
        self.assertAlmostEqual(metrics.per_class_f1["evidence"], 0.5)
        self.assertAlmostEqual(metrics.macro_f1, 0.5)
        self.assertEqual(metrics.evaluated_count, 4)
        self.assertEqual(metrics.consensus_count, 4)
        self.assertEqual(metrics.expert_count, 0)
        self.assertEqual(metrics.reference_provenance, "llm_built")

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

    def test_provenance_count_validation(self) -> None:
        truth = {"n1": "claim"}
        preds = {"n1": "claim"}
        with self.assertRaises(ValueError):
            compute_macro_f1(truth, preds, consensus_count=2)
        with self.assertRaises(ValueError):
            compute_macro_f1(truth, preds, expert_count=-1)
        with self.assertRaises(TypeError):
            compute_macro_f1(truth, preds, consensus_count=True)  # type: ignore[arg-type]


class EvaluateRetrainTests(unittest.TestCase):
    def test_default_constants(self) -> None:
        self.assertEqual(
            REFERENCE_PRECEDENCE_SOURCES,
            ("expert", "llm_consensus", "slow_layer"),
        )
        self.assertEqual(DEFAULT_REFERENCE_SOURCES, ("llm_consensus", "expert"))

    def test_adopts_on_pure_llm_consensus_without_expert_labels(self) -> None:
        records = [
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": "consensus-qwen-gemma-v1",
                "timestamp": 10.0,
            },
            {
                "node_id": "n2",
                "label": "evidence",
                "source": "llm_consensus",
                "model_version": "consensus-qwen-gemma-v1",
                "timestamp": 20.0,
            },
        ]
        snapshot = copy.deepcopy(records)
        baseline = {"n1": "claim", "n2": "claim"}
        candidate = {"n1": "claim", "n2": "evidence"}

        decision = evaluate_retrain(records, baseline, candidate, min_reference_samples=2)
        self.assertEqual(records, snapshot)
        self.assertIsInstance(decision, AdoptionDecision)
        self.assertTrue(decision.adopted)
        self.assertEqual(decision.reference_provenance, "llm_built")
        self.assertEqual(decision.evaluated_count, 2)
        self.assertEqual(decision.consensus_count, 2)
        self.assertEqual(decision.expert_count, 0)
        self.assertEqual(decision.baseline.reference_provenance, "llm_built")
        self.assertEqual(decision.baseline.evaluated_count, 2)
        self.assertEqual(decision.baseline.consensus_count, 2)
        self.assertEqual(decision.baseline.expert_count, 0)
        self.assertEqual(decision.candidate.reference_provenance, "llm_built")
        self.assertEqual(decision.candidate.consensus_count, 2)
        self.assertEqual(decision.candidate.expert_count, 0)
        self.assertAlmostEqual(decision.baseline.macro_f1, 1.0 / 3.0)
        self.assertAlmostEqual(decision.candidate.macro_f1, 1.0)
        self.assertAlmostEqual(decision.f1_delta, 2.0 / 3.0)
        self.assertEqual(decision.min_reference_samples, 2)
        self.assertIn("provenance=llm_built", decision.reason)
        self.assertIn("llm_consensus=2", decision.reason)
        self.assertIn("expert=0", decision.reason)

    def test_rejects_on_f1_drop_with_pure_llm_consensus(self) -> None:
        records = [
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 1.0,
            },
            {
                "node_id": "n2",
                "label": "evidence",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 2.0,
            },
        ]
        baseline = {"n1": "claim", "n2": "evidence"}
        candidate = {"n1": "claim", "n2": "claim"}

        decision = evaluate_retrain(records, baseline, candidate, min_reference_samples=2)
        self.assertFalse(decision.adopted)
        self.assertLess(decision.f1_delta, 0.0)
        self.assertAlmostEqual(decision.baseline.macro_f1, 1.0)
        self.assertAlmostEqual(decision.candidate.macro_f1, 1.0 / 3.0)
        self.assertEqual(decision.reference_provenance, "llm_built")
        self.assertEqual(decision.consensus_count, 2)
        self.assertEqual(decision.expert_count, 0)
        self.assertIn("rejected", decision.reason.lower())
        self.assertIn("provenance=llm_built", decision.reason)

    def test_adopts_on_equal_f1_with_pure_llm_consensus(self) -> None:
        records = [
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 1.0,
            },
            {
                "node_id": "n2",
                "label": "evidence",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 2.0,
            },
        ]
        preds = {"n1": "claim", "n2": "claim"}

        decision = evaluate_retrain(records, preds, preds, min_reference_samples=2)
        self.assertTrue(decision.adopted)
        self.assertAlmostEqual(decision.f1_delta, 0.0)
        self.assertEqual(decision.reference_provenance, "llm_built")
        self.assertEqual(decision.expert_count, 0)

    def test_mixed_precedence_expert_over_consensus_over_slow_layer_streamed(self) -> None:
        # n1: slow_layer (ts=300), llm_consensus (ts=200), expert (ts=100) -> expert wins ("claim")
        # n2: slow_layer (ts=300), llm_consensus (ts=50) -> llm_consensus wins ("evidence")
        # n3: slow_layer only -> excluded by default reference_sources
        # n4: two llm_consensus records with same ts -> later position wins ("method")
        records = (
            r
            for r in [
                {
                    "node_id": "n1",
                    "label": "method",
                    "source": "slow_layer",
                    "model_version": "slow-v1",
                    "timestamp": 300.0,
                },
                {
                    "node_id": "n1",
                    "label": "evidence",
                    "source": "llm_consensus",
                    "model_version": "consensus-v1",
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
                    "label": "claim",
                    "source": "slow_layer",
                    "model_version": "slow-v1",
                    "timestamp": 300.0,
                },
                {
                    "node_id": "n2",
                    "label": "evidence",
                    "source": "llm_consensus",
                    "model_version": "consensus-v1",
                    "timestamp": 50.0,
                },
                {
                    "node_id": "n3",
                    "label": "method",
                    "source": "slow_layer",
                    "model_version": "slow-v1",
                    "timestamp": 400.0,
                },
                {
                    "node_id": "n4",
                    "label": "claim",
                    "source": "llm_consensus",
                    "model_version": "consensus-v1",
                    "timestamp": 150.0,
                },
                {
                    "node_id": "n4",
                    "label": "method",
                    "source": "llm_consensus",
                    "model_version": "consensus-v2",
                    "timestamp": 150.0,
                },
            ]
        )
        # Note: n3 is intentionally omitted from predictions to prove slow_layer-only is excluded.
        baseline = {"n1": "claim", "n2": "claim", "n4": "claim"}
        candidate = {"n1": "claim", "n2": "evidence", "n4": "method"}

        decision = evaluate_retrain(records, baseline, candidate, min_reference_samples=3)
        self.assertTrue(decision.adopted)
        self.assertEqual(decision.reference_provenance, "mixed_llm_built")
        self.assertEqual(decision.evaluated_count, 3)
        self.assertEqual(decision.consensus_count, 2)
        self.assertEqual(decision.expert_count, 1)
        self.assertEqual(decision.candidate.reference_provenance, "mixed_llm_built")
        self.assertEqual(decision.candidate.consensus_count, 2)
        self.assertEqual(decision.candidate.expert_count, 1)
        self.assertAlmostEqual(decision.candidate.macro_f1, 1.0)
        self.assertGreater(decision.f1_delta, 0.0)
        self.assertIn("provenance=mixed_llm_built", decision.reason)
        self.assertIn("llm_consensus=2", decision.reason)
        self.assertIn("expert=1", decision.reason)

    def test_pure_expert_held_out_sets_expert_provenance(self) -> None:
        records = [
            {"node_id": "n1", "label": "claim", "source": "expert", "timestamp": 1.0},
            {"node_id": "n2", "label": "evidence", "source": "expert", "timestamp": 2.0},
        ]
        preds = {"n1": "claim", "n2": "evidence"}

        decision = evaluate_retrain(records, preds, preds, min_reference_samples=2)
        self.assertTrue(decision.adopted)
        self.assertEqual(decision.reference_provenance, "expert")
        self.assertEqual(decision.evaluated_count, 2)
        self.assertEqual(decision.consensus_count, 0)
        self.assertEqual(decision.expert_count, 2)
        self.assertIn("provenance=expert", decision.reason)

    def test_rejects_llm_consensus_missing_or_blank_model_version(self) -> None:
        bad_records = [
            {"node_id": "n1", "label": "claim", "source": "llm_consensus", "timestamp": 1.0},
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": None,
                "timestamp": 1.0,
            },
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": "",
                "timestamp": 1.0,
            },
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": "   ",
                "timestamp": 1.0,
            },
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": 42,
                "timestamp": 1.0,
            },
        ]
        for bad in bad_records:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "model_version"):
                    evaluate_retrain([bad], {"n1": "claim"}, {"n1": "claim"})

    def test_excludes_slow_layer_by_default_and_rejects_insufficient_reference_samples(self) -> None:
        # Case 1: slow_layer only -> 0 eligible reference records
        slow_only = [
            {
                "node_id": "n1",
                "label": "claim",
                "source": "slow_layer",
                "model_version": "slow-v1",
                "timestamp": 1.0,
            }
        ]
        d0 = evaluate_retrain(
            slow_only,
            {"n1": "claim"},
            {"n1": "claim"},
            min_reference_samples=1,
        )
        self.assertFalse(d0.adopted)
        self.assertEqual(d0.evaluated_count, 0)
        self.assertEqual(d0.consensus_count, 0)
        self.assertEqual(d0.expert_count, 0)
        self.assertEqual(d0.reference_provenance, "none")
        self.assertEqual(d0.f1_delta, 0.0)
        self.assertEqual(d0.min_reference_samples, 1)
        self.assertIn("insufficient reference labels", d0.reason)

        # Case 2: 1 llm_consensus record when min_reference_samples=3
        one_consensus = [
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 1.0,
            }
        ]
        d1 = evaluate_retrain(
            one_consensus,
            {"n1": "claim"},
            {"n1": "claim"},
            min_reference_samples=3,
        )
        self.assertFalse(d1.adopted)
        self.assertEqual(d1.evaluated_count, 0)
        self.assertEqual(d1.consensus_count, 1)
        self.assertEqual(d1.expert_count, 0)
        self.assertEqual(d1.reference_provenance, "llm_built")
        self.assertEqual(d1.f1_delta, 0.0)
        self.assertEqual(d1.min_reference_samples, 3)

    def test_min_reference_samples_and_reference_sources_validation(self) -> None:
        records = [
            {
                "node_id": "n1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 1.0,
            }
        ]
        preds = {"n1": "claim"}

        for bad_value in (0, -1, -10):
            with self.assertRaises(ValueError):
                evaluate_retrain(records, preds, preds, min_reference_samples=bad_value)

        for bad_type in (True, False, 1.5, "1", None):
            with self.assertRaises(TypeError):
                evaluate_retrain(records, preds, preds, min_reference_samples=bad_type)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            evaluate_retrain(records, preds, preds, reference_sources="llm_consensus")
        with self.assertRaises(ValueError):
            evaluate_retrain(records, preds, preds, reference_sources=())
        with self.assertRaises(ValueError):
            evaluate_retrain(records, preds, preds, reference_sources=("crowd",))

    def test_i9_import_hygiene_subprocess(self) -> None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = (
            "import sys, analysis.retrain_gate; "
            "assert not ({'numpy', 'torch', 'transformers', 'onnxruntime'} & set(sys.modules))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_bare_str_and_bytes_held_out_records_rejected(self) -> None:
        for bad in ("not-records", "", b"not-records", b""):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    evaluate_retrain(bad, {}, {})  # type: ignore[arg-type]

    def test_100k_record_single_pass_streaming_scale(self) -> None:
        labels = ("claim", "evidence", "method")
        n_nodes = 40_000
        n_consensus = 30_000  # 40k slow_layer + 30k old consensus + 30k updated consensus = 100k records

        def record_stream():
            for i in range(n_nodes):
                yield {
                    "node_id": f"n{i}",
                    "label": labels[(i + 1) % 3],
                    "source": "slow_layer",
                    "model_version": "slow-v1",
                    "timestamp": 100.0,
                }
            for i in range(n_consensus):
                yield {
                    "node_id": f"n{i}",
                    "label": labels[(i + 2) % 3],
                    "source": "llm_consensus",
                    "model_version": "consensus-v1",
                    "timestamp": 200.0,
                }
            for i in range(n_consensus):
                yield {
                    "node_id": f"n{i}",
                    "label": labels[i % 3],
                    "source": "llm_consensus",
                    "model_version": "consensus-v2",
                    "timestamp": 300.0,
                }

        baseline = {
            f"n{i}": labels[i % 3] if i % 2 == 0 else labels[(i + 1) % 3]
            for i in range(n_consensus)
        }
        candidate = {f"n{i}": labels[i % 3] for i in range(n_consensus)}

        t0 = time.perf_counter()
        decision = evaluate_retrain(
            record_stream(),
            baseline,
            candidate,
            min_reference_samples=n_consensus,
        )
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 10.0, f"100k streaming evaluate_retrain took {elapsed:.3f}s")
        self.assertTrue(decision.adopted)
        self.assertEqual(decision.evaluated_count, n_consensus)
        self.assertEqual(decision.consensus_count, n_consensus)
        self.assertEqual(decision.expert_count, 0)
        self.assertEqual(decision.reference_provenance, "llm_built")
        self.assertAlmostEqual(decision.candidate.macro_f1, 1.0)
        self.assertGreater(decision.f1_delta, 0.0)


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
            [
                {
                    "node_id": "n1",
                    "label": "claim",
                    "source": "llm_consensus",
                    "model_version": "consensus-v1",
                    "timestamp": 1.0,
                }
            ],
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

        # Retraining gate evaluates candidate against multi-model LLM consensus labels (D-170)
        held_out = [
            {
                "node_id": "s1",
                "label": "claim",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 10.0,
            },
            {
                "node_id": "s2",
                "label": "evidence",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 11.0,
            },
            {
                "node_id": "s3",
                "label": "method",
                "source": "llm_consensus",
                "model_version": "consensus-v1",
                "timestamp": 12.0,
            },
        ]
        decision = evaluate_retrain(
            held_out,
            baseline_predictions={"s1": "claim", "s2": "claim", "s3": "method"},
            candidate_predictions={"s1": "claim", "s2": "evidence", "s3": "method"},
            min_reference_samples=3,
        )
        self.assertTrue(decision.adopted)
        self.assertEqual(decision.reference_provenance, "llm_built")
        self.assertEqual(decision.consensus_count, 3)
        self.assertEqual(decision.expert_count, 0)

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
