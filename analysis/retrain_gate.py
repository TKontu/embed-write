"""DS-03 retraining regression gate and DS-04 post-retraining drift report.

Provides a deterministic, stdlib-only, offline retraining regression gate aligned
with D-170: multi-model LLM consensus (``source == "llm_consensus"``, requiring a
non-empty ``model_version``) is the primary held-out reference and does not wait
for or gate on expert corrections. When multiple records exist for a node,
precedence is ``expert > llm_consensus > slow_layer`` (latest timestamp then
later input position within a source, streamed in a single pass without mutating
inputs, consistent with ``analysis.label_precedence``).

Strict provenance rules (D-170 item 3): ``llm_consensus`` records are never
labelled or counted as ``"expert"``. ``EvaluationMetrics`` and
``AdoptionDecision`` expose ``evaluated_count``, ``consensus_count``,
``expert_count``, and ``reference_provenance`` (``"llm_built"``,
``"mixed_llm_built"``, ``"expert"``, or ``"none"``).

Also provides ``build_drift_report`` and ``DriftReport`` to compare rolling
fast-vs-slow disagreement snapshots (``analysis.disagreement_monitor.KindStats``)
before and after retraining, with an I8-compliant JSON payload.

Production callers: ``analysis/distill_scheduler.py`` and ``analysis/live_distill.py``.
Scale: ``evaluate_retrain()`` resolves ``held_out_records`` in a single streaming pass
keeping only the winning record per unique ``node_id``; verified on 100,000 synthetic
streamed records (< 10 s).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from analysis.disagreement_monitor import KindStats

# Ranked highest first: expert corrections outrank multi-model LLM consensus,
# which outranks single-model slow-layer labels.
REFERENCE_PRECEDENCE_SOURCES: tuple[str, ...] = (
    "expert",
    "llm_consensus",
    "slow_layer",
)
_SOURCE_RANK: dict[str, int] = {
    source: rank for rank, source in enumerate(REFERENCE_PRECEDENCE_SOURCES)
}

# Default held-out reference sources under D-170: multi-model LLM consensus is
# primary; expert labels are included when present; single-model slow_layer
# labels are excluded by default.
DEFAULT_REFERENCE_SOURCES: tuple[str, ...] = ("llm_consensus", "expert")


@dataclass(frozen=True)
class EvaluationMetrics:
    """Macro-F1 and per-class F1 summary over evaluated held-out nodes."""

    macro_f1: float
    per_class_f1: dict[str, float]
    evaluated_count: int
    consensus_count: int = 0
    expert_count: int = 0
    reference_provenance: str = "unspecified"


@dataclass(frozen=True)
class AdoptionDecision:
    """Result of the DS-03 retraining regression gate."""

    adopted: bool
    reason: str
    baseline: EvaluationMetrics
    candidate: EvaluationMetrics
    f1_delta: float
    min_reference_samples: int
    reference_provenance: str
    evaluated_count: int
    consensus_count: int
    expert_count: int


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


def _record_timestamp(candidate: Mapping[str, Any], index: int) -> float:
    ts = candidate.get("timestamp")
    if ts is None:
        return -math.inf
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or math.isnan(ts):
        raise ValueError(f"candidate {index}: timestamp must be int or float")
    return float(ts)


def _validate_record(candidate: Any, index: int) -> None:
    if not isinstance(candidate, Mapping):
        raise ValueError(f"candidate {index}: must be a mapping")
    for key in ("node_id", "label"):
        if candidate.get(key) is None:
            raise ValueError(f"candidate {index}: missing {key}")
    source = candidate.get("source")
    if source not in _SOURCE_RANK:
        raise ValueError(f"candidate {index}: unknown source {source!r}")
    if source in ("llm_consensus", "slow_layer"):
        mv = candidate.get("model_version")
        if not isinstance(mv, str) or not mv.strip():
            raise ValueError(
                f"candidate {index}: {source} label needs a non-empty model_version"
            )


def _resolve_reference_labels(
    candidates: Iterable[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Resolve winning record per node_id in a single streaming pass.

    Precedence: ``expert > llm_consensus > slow_layer``; within a source the
    latest timestamp wins (a missing timestamp sorts earliest); ties go to the
    later input position. Inputs are not mutated and winners are returned as
    given.
    """
    if isinstance(candidates, (str, bytes)):
        raise TypeError(
            "held_out_records must be an iterable of record mappings, not str/bytes"
        )
    best: dict[str, tuple[tuple[int, float, int], Mapping[str, Any]]] = {}
    for index, candidate in enumerate(candidates):
        _validate_record(candidate, index)
        key = (
            -_SOURCE_RANK[candidate["source"]],
            _record_timestamp(candidate, index),
            index,
        )
        node_id = candidate["node_id"]
        current = best.get(node_id)
        if current is None or key > current[0]:
            best[node_id] = (key, candidate)
    return {node_id: record for node_id, (_, record) in best.items()}


def _classify_provenance(
    consensus_count: int,
    expert_count: int,
    other_count: int = 0,
) -> str:
    """Return strict D-170 provenance tag; never labels LLM-built records 'expert'."""
    non_expert_count = consensus_count + other_count
    if expert_count == 0 and non_expert_count == 0:
        return "none"
    if expert_count > 0 and non_expert_count == 0:
        return "expert"
    if expert_count == 0:
        return "llm_built"
    return "mixed_llm_built"


def _validate_reference_sources(reference_sources: Iterable[str]) -> frozenset[str]:
    if isinstance(reference_sources, (str, bytes)):
        raise TypeError("reference_sources must be an iterable of source names, not str/bytes")
    if not isinstance(reference_sources, Iterable):
        raise TypeError(
            f"reference_sources must be an Iterable, got {type(reference_sources).__name__}"
        )
    allowed: set[str] = set()
    for src in reference_sources:
        if not isinstance(src, str):
            raise TypeError(f"reference source must be a str, got {type(src).__name__}")
        if src not in _SOURCE_RANK:
            raise ValueError(f"unknown reference source: {src!r}")
        allowed.add(src)
    if not allowed:
        raise ValueError("reference_sources must not be empty")
    return frozenset(allowed)


def compute_macro_f1(
    truth: Mapping[str, str],
    predictions: Mapping[str, str],
    *,
    consensus_count: int = 0,
    expert_count: int = 0,
    reference_provenance: str | None = None,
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
    if isinstance(consensus_count, bool) or not isinstance(consensus_count, int):
        raise TypeError("consensus_count must be an int >= 0")
    if isinstance(expert_count, bool) or not isinstance(expert_count, int):
        raise TypeError("expert_count must be an int >= 0")
    if consensus_count < 0 or expert_count < 0:
        raise ValueError("consensus_count and expert_count must be >= 0")

    count = len(truth)
    if consensus_count + expert_count > count:
        raise ValueError(
            f"consensus_count ({consensus_count}) + expert_count ({expert_count}) "
            f"cannot exceed evaluated_count ({count})"
        )

    if reference_provenance is None:
        if consensus_count == 0 and expert_count == 0:
            provenance = "unspecified"
        else:
            provenance = _classify_provenance(
                consensus_count,
                expert_count,
                count - consensus_count - expert_count,
            )
    else:
        if not isinstance(reference_provenance, str) or not reference_provenance.strip():
            raise ValueError("reference_provenance must be a non-empty string")
        provenance = reference_provenance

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
    return EvaluationMetrics(
        macro_f1=macro_f1,
        per_class_f1=per_class_f1,
        evaluated_count=count,
        consensus_count=consensus_count,
        expert_count=expert_count,
        reference_provenance=provenance,
    )


def evaluate_retrain(
    held_out_records: Iterable[Mapping[str, Any]],
    baseline_predictions: Mapping[str, str],
    candidate_predictions: Mapping[str, str],
    *,
    min_reference_samples: int = 1,
    reference_sources: Iterable[str] = DEFAULT_REFERENCE_SOURCES,
) -> AdoptionDecision:
    """Evaluate a candidate head against held-out reference labels (D-170).

    Resolves ``held_out_records`` in a single streaming pass with precedence
    ``expert > llm_consensus > slow_layer`` and retains nodes whose winning
    record has ``source`` in ``reference_sources`` (default:
    ``("llm_consensus", "expert")``). Refuses adoption if fewer than
    ``min_reference_samples`` reference-labelled nodes exist or if candidate
    macro-F1 drops below baseline macro-F1.
    """
    if isinstance(held_out_records, (str, bytes)):
        raise TypeError(
            "held_out_records must be an iterable of record mappings, not str/bytes"
        )
    if isinstance(min_reference_samples, bool) or not isinstance(min_reference_samples, int):
        raise TypeError("min_reference_samples must be an int >= 1")
    if min_reference_samples < 1:
        raise ValueError("min_reference_samples must be >= 1")
    allowed_sources = _validate_reference_sources(reference_sources)
    if not isinstance(baseline_predictions, Mapping):
        raise TypeError(
            f"baseline_predictions must be a Mapping, got {type(baseline_predictions).__name__}"
        )
    if not isinstance(candidate_predictions, Mapping):
        raise TypeError(
            f"candidate_predictions must be a Mapping, got {type(candidate_predictions).__name__}"
        )

    resolved = _resolve_reference_labels(held_out_records)
    reference_truth: dict[str, str] = {}
    consensus_count = 0
    expert_count = 0
    other_count = 0

    for node_id, record in resolved.items():
        source = record["source"]
        if source not in allowed_sources:
            continue
        reference_truth[node_id] = record["label"]
        if source == "llm_consensus":
            consensus_count += 1
        elif source == "expert":
            expert_count += 1
        else:
            other_count += 1

    reference_count = len(reference_truth)
    provenance = _classify_provenance(consensus_count, expert_count, other_count)

    if reference_count < min_reference_samples:
        empty_metrics = EvaluationMetrics(
            macro_f1=0.0,
            per_class_f1={},
            evaluated_count=0,
            consensus_count=consensus_count,
            expert_count=expert_count,
            reference_provenance=provenance,
        )
        return AdoptionDecision(
            adopted=False,
            reason=(
                f"rejected: insufficient reference labels "
                f"({reference_count} < min_reference_samples={min_reference_samples}; "
                f"provenance={provenance}, llm_consensus={consensus_count}, "
                f"expert={expert_count})"
            ),
            baseline=empty_metrics,
            candidate=empty_metrics,
            f1_delta=0.0,
            min_reference_samples=min_reference_samples,
            reference_provenance=provenance,
            evaluated_count=0,
            consensus_count=consensus_count,
            expert_count=expert_count,
        )

    baseline_metrics = compute_macro_f1(
        reference_truth,
        baseline_predictions,
        consensus_count=consensus_count,
        expert_count=expert_count,
        reference_provenance=provenance,
    )
    candidate_metrics = compute_macro_f1(
        reference_truth,
        candidate_predictions,
        consensus_count=consensus_count,
        expert_count=expert_count,
        reference_provenance=provenance,
    )
    f1_delta = candidate_metrics.macro_f1 - baseline_metrics.macro_f1
    adopted = candidate_metrics.macro_f1 >= baseline_metrics.macro_f1
    provenance_summary = (
        f"(provenance={provenance}, evaluated={reference_count}, "
        f"llm_consensus={consensus_count}, expert={expert_count})"
    )

    if adopted:
        if f1_delta > 0.0:
            reason = (
                f"adopted: candidate macro_f1 ({candidate_metrics.macro_f1:.6f}) "
                f"improved over baseline ({baseline_metrics.macro_f1:.6f}) "
                f"by +{f1_delta:.6f} {provenance_summary}"
            )
        else:
            reason = (
                f"adopted: candidate macro_f1 ({candidate_metrics.macro_f1:.6f}) "
                f"matched baseline ({baseline_metrics.macro_f1:.6f}) "
                f"{provenance_summary}"
            )
    else:
        reason = (
            f"rejected: candidate macro_f1 ({candidate_metrics.macro_f1:.6f}) "
            f"dropped below baseline ({baseline_metrics.macro_f1:.6f}) "
            f"by {f1_delta:.6f} {provenance_summary}"
        )

    return AdoptionDecision(
        adopted=adopted,
        reason=reason,
        baseline=baseline_metrics,
        candidate=candidate_metrics,
        f1_delta=f1_delta,
        min_reference_samples=min_reference_samples,
        reference_provenance=provenance,
        evaluated_count=reference_count,
        consensus_count=consensus_count,
        expert_count=expert_count,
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
