"""DS-03 retraining regression gate and DS-04 post-retraining drift report.

Provides a deterministic, stdlib-only retraining regression gate that evaluates
candidate classifier predictions against expert-precedence held-out labels
(resolved via ``analysis.label_precedence.resolve_labels``), adopting a
candidate head only when ``candidate.macro_f1 >= baseline.macro_f1`` and at
least ``min_expert_samples`` expert-labelled held-out nodes are present.

Also provides ``build_drift_report`` and ``DriftReport`` to compare rolling
fast-vs-slow disagreement snapshots (``analysis.disagreement_monitor.KindStats``)
before and after retraining, with an I8-compliant JSON payload.

Unwired in a live scheduler or editor by design until real classifier heads and
gate G-04 pass.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from analysis.disagreement_monitor import KindStats
from analysis.label_precedence import resolve_labels


@dataclass(frozen=True)
class EvaluationMetrics:
    """Macro-F1 and per-class F1 summary over evaluated held-out nodes."""

    macro_f1: float
    per_class_f1: dict[str, float]
    evaluated_count: int
    expert_count: int


@dataclass(frozen=True)
class AdoptionDecision:
    """Result of the DS-03 retraining regression gate."""

    adopted: bool
    reason: str
    baseline: EvaluationMetrics
    candidate: EvaluationMetrics
    f1_delta: float
    min_expert_samples: int


@dataclass(frozen=True)
class DriftEntry:
    """Before-and-after disagreement comparison for one signal kind."""

    kind: str
    before_rate: float | None
    after_rate: float | None
    delta: float | None
    before_total: int
    after_total: int


@dataclass(frozen=True)
class DriftReport:
    """Post-retraining disagreement drift report across observed signal kinds."""

    retrain_id: str
    adopted: bool
    entries: dict[str, DriftEntry]

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable, I8-compliant payload."""
        return {
            "retrain_id": self.retrain_id,
            "adopted": self.adopted,
            "kinds": {
                kind: {
                    "before_rate": entry.before_rate,
                    "after_rate": entry.after_rate,
                    "delta": entry.delta,
                    "before_total": entry.before_total,
                    "after_total": entry.after_total,
                }
                for kind, entry in self.entries.items()
            },
        }


def compute_macro_f1(
    truth: Mapping[str, str],
    predictions: Mapping[str, str],
) -> EvaluationMetrics:
    """Compute deterministic macro-F1 over ``truth`` keys against ``predictions``.

    Raises ``ValueError`` if ``truth`` is empty or if any key in ``truth`` is
    missing from ``predictions``. Extra keys in ``predictions`` are ignored.
    Zero-support and zero-recall classes yield ``0.0`` without division errors.
    """
    if not isinstance(truth, Mapping):
        raise TypeError(f"truth must be a Mapping, got {type(truth).__name__}")
    if not isinstance(predictions, Mapping):
        raise TypeError(
            f"predictions must be a Mapping, got {type(predictions).__name__}"
        )
    if not truth:
        raise ValueError("truth must not be empty")

    missing = sorted(node_id for node_id in truth if node_id not in predictions)
    if missing:
        raise ValueError(f"missing predictions for truth node(s): {missing!r}")

    tp_counts: dict[str, int] = {}
    fp_counts: dict[str, int] = {}
    fn_counts: dict[str, int] = {}
    classes: set[str] = set()

    for node_id, true_label in truth.items():
        pred_label = predictions[node_id]
        classes.add(true_label)
        classes.add(pred_label)
        if true_label == pred_label:
            tp_counts[true_label] = tp_counts.get(true_label, 0) + 1
        else:
            fp_counts[pred_label] = fp_counts.get(pred_label, 0) + 1
            fn_counts[true_label] = fn_counts.get(true_label, 0) + 1

    per_class_f1: dict[str, float] = {}
    for cls in sorted(classes):
        tp = tp_counts.get(cls, 0)
        fp = fp_counts.get(cls, 0)
        fn = fn_counts.get(cls, 0)
        denom = 2 * tp + fp + fn
        per_class_f1[cls] = (2.0 * tp / denom) if denom > 0 else 0.0

    macro_f1 = sum(per_class_f1.values()) / len(per_class_f1)
    count = len(truth)
    return EvaluationMetrics(
        macro_f1=macro_f1,
        per_class_f1=per_class_f1,
        evaluated_count=count,
        expert_count=count,
    )


def evaluate_retrain(
    held_out_records: Iterable[Mapping[str, Any]],
    baseline_predictions: Mapping[str, str],
    candidate_predictions: Mapping[str, str],
    *,
    min_expert_samples: int = 1,
) -> AdoptionDecision:
    """Evaluate a candidate head against expert-precedence held-out labels.

    Resolves ``held_out_records`` in a single streaming pass via
    ``analysis.label_precedence.resolve_labels`` and filters strictly to nodes
    whose winning record has ``source == "expert"``. Refuses adoption if fewer
    than ``min_expert_samples`` expert-labelled nodes exist or if candidate
    macro-F1 drops below baseline macro-F1.
    """
    if isinstance(min_expert_samples, bool) or not isinstance(min_expert_samples, int):
        raise TypeError("min_expert_samples must be an int >= 1")
    if min_expert_samples < 1:
        raise ValueError("min_expert_samples must be >= 1")
    if not isinstance(baseline_predictions, Mapping):
        raise TypeError(
            f"baseline_predictions must be a Mapping, got {type(baseline_predictions).__name__}"
        )
    if not isinstance(candidate_predictions, Mapping):
        raise TypeError(
            f"candidate_predictions must be a Mapping, got {type(candidate_predictions).__name__}"
        )

    resolved = resolve_labels(held_out_records)
    expert_truth = {
        node_id: record["label"]
        for node_id, record in resolved.items()
        if record["source"] == "expert"
    }
    expert_count = len(expert_truth)

    if expert_count < min_expert_samples:
        empty_metrics = EvaluationMetrics(
            macro_f1=0.0,
            per_class_f1={},
            evaluated_count=0,
            expert_count=expert_count,
        )
        return AdoptionDecision(
            adopted=False,
            reason=(
                f"rejected: insufficient expert labels "
                f"({expert_count} < min_expert_samples={min_expert_samples})"
            ),
            baseline=empty_metrics,
            candidate=empty_metrics,
            f1_delta=0.0,
            min_expert_samples=min_expert_samples,
        )

    baseline_metrics = compute_macro_f1(expert_truth, baseline_predictions)
    candidate_metrics = compute_macro_f1(expert_truth, candidate_predictions)
    f1_delta = candidate_metrics.macro_f1 - baseline_metrics.macro_f1
    adopted = candidate_metrics.macro_f1 >= baseline_metrics.macro_f1

    if adopted:
        if f1_delta > 0.0:
            reason = (
                f"adopted: candidate macro_f1 ({candidate_metrics.macro_f1:.6f}) "
                f"improved over baseline ({baseline_metrics.macro_f1:.6f}) by +{f1_delta:.6f}"
            )
        else:
            reason = (
                f"adopted: candidate macro_f1 ({candidate_metrics.macro_f1:.6f}) "
                f"matched baseline ({baseline_metrics.macro_f1:.6f})"
            )
    else:
        reason = (
            f"rejected: candidate macro_f1 ({candidate_metrics.macro_f1:.6f}) "
            f"dropped below baseline ({baseline_metrics.macro_f1:.6f}) by {f1_delta:.6f}"
        )

    return AdoptionDecision(
        adopted=adopted,
        reason=reason,
        baseline=baseline_metrics,
        candidate=candidate_metrics,
        f1_delta=f1_delta,
        min_expert_samples=min_expert_samples,
    )


def build_drift_report(
    retrain_id: str,
    adopted: bool,
    before_snapshot: Mapping[str, KindStats],
    after_snapshot: Mapping[str, KindStats],
) -> DriftReport:
    """Compare ``DisagreementMonitor.snapshot()`` before and after retraining."""
    if not isinstance(retrain_id, str):
        raise TypeError(f"retrain_id must be a str, got {type(retrain_id).__name__}")
    if not retrain_id.strip():
        raise ValueError("retrain_id must be a non-empty string")
    if not isinstance(adopted, bool):
        raise TypeError(f"adopted must be a bool, got {type(adopted).__name__}")
    if not isinstance(before_snapshot, Mapping):
        raise TypeError(
            f"before_snapshot must be a Mapping, got {type(before_snapshot).__name__}"
        )
    if not isinstance(after_snapshot, Mapping):
        raise TypeError(
            f"after_snapshot must be a Mapping, got {type(after_snapshot).__name__}"
        )

    all_kinds = sorted(set(before_snapshot.keys()) | set(after_snapshot.keys()))
    entries: dict[str, DriftEntry] = {}
    for kind in all_kinds:
        before = before_snapshot.get(kind)
        after = after_snapshot.get(kind)
        if before is not None and not isinstance(before, KindStats):
            raise TypeError(
                f"before_snapshot[{kind!r}] must be KindStats, got {type(before).__name__}"
            )
        if after is not None and not isinstance(after, KindStats):
            raise TypeError(
                f"after_snapshot[{kind!r}] must be KindStats, got {type(after).__name__}"
            )

        before_rate = before.rate if before is not None else None
        after_rate = after.rate if after is not None else None
        before_total = before.total if before is not None else 0
        after_total = after.total if after is not None else 0
        delta = (
            (after_rate - before_rate)
            if (before_rate is not None and after_rate is not None)
            else None
        )
        entries[kind] = DriftEntry(
            kind=kind,
            before_rate=before_rate,
            after_rate=after_rate,
            delta=delta,
            before_total=before_total,
            after_total=after_total,
        )

    return DriftReport(
        retrain_id=retrain_id,
        adopted=adopted,
        entries=entries,
    )
