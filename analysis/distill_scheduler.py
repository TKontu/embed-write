"""DS-03 / DS-04 scheduled distillation runner (D-170, D-191).

Runs an offline, deterministic distillation cycle:
1. Streams candidate labels from ``CandidateLabelStore`` (DS-01) and/or an iterable
   of label records using D-170 precedence (``expert > llm_consensus > slow_layer``).
2. Builds a document-level train/held-out split via ``analysis.training_set.build_training_set``
   (PT-01), preserving strict D-170 source provenance (never labelling ``llm_consensus`` as
   ``"expert"``).
3. Trains a PT-02 classifier head (``LogisticRegression`` or ``MLP``) on the training split's
   sentence embeddings and optionally fits PT-04 ``TemperatureScaling``.
4. Evaluates baseline (existing ``OnnxClassifier`` / PT-02 model, or ``None`` for initial
   bootstrap) vs candidate on the held-out split via ``analysis.retrain_gate.evaluate_retrain``
   (DS-03, enforcing D-170 provenance and ``max_f1_drop``).
5. Atomically exports the adopted head via ``analysis.onnx_export.export_onnx`` (PT-05) ONLY
   when adopted and verifies it loads cleanly with ``OnnxClassifier`` (``CPUExecutionProvider``).
   When rejected, writes no ONNX file and leaves any existing active model untouched.
6. Builds the DS-04 ``DriftReport`` via ``analysis.retrain_gate.build_drift_report`` and writes
   an atomic JSON run record (``<retrain_id>.json``) to ``out_dir`` (CLI refuses tracked repo
   paths outside ``output/``).

Invariants upheld:
- D-170: multi-model LLM consensus (``source == "llm_consensus"``, non-empty ``model_version``)
  is the primary held-out reference and is never counted or labelled as ``"expert"``.
- I6: no signal flag or gate is changed or enabled by distillation.
- I8: no aggregate quality/coherence score in any output payload or log.
- I9: strictly offline; zero network calls; CPU-only ONNX runtime verification.

Connections / scale:
- Production caller: ``analysis/live_distill.py`` (offline/scheduled distillation runner);
  unwired in the live editor shell by design until gate G-04 passes. Consumes DS-01, DS-02,
  PT-01, PT-02, PT-04, PT-05, DS-03/DS-04, and LY-08.
- Streams candidate labels in a single pass; ``_resolve_d170_winners`` is verified at
  100,000-record single-pass streaming scale. Memory holds one winning label per node plus
  the node->document map and vectors for split nodes.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from analysis.calibration import TemperatureScaling
from analysis.classifier_head import (
    MODELS,
    LogisticRegression,
    MLP,
    load_model,
    load_vectors,
    make_model,
)
from analysis.disagreement_monitor import DisagreementMonitor, KindStats
from analysis.label_store import CandidateLabelStore
from analysis.onnx_export import OnnxClassifier, export_onnx
from analysis.retrain_gate import (
    DEFAULT_REFERENCE_SOURCES,
    REFERENCE_PRECEDENCE_SOURCES,
    build_drift_report,
    evaluate_retrain,
)
from analysis.training_set import build_training_set, load_document_map
from service.vectors import CrossLevelError, Level, LevelVector

_SOURCE_RANK: dict[str, int] = {
    source: rank for rank, source in enumerate(REFERENCE_PRECEDENCE_SOURCES)
}
_NO_BASELINE_SENTINEL = "__no_baseline__"
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _validate_positive_int(name: str, value: Any) -> None:
    if _is_bool(value) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int >= 1, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")


def _validate_non_negative_float(name: str, value: Any) -> None:
    if _is_bool(value) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number >= 0, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")


def _validate_positive_float(name: str, value: Any) -> None:
    if _is_bool(value) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number > 0, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")


@dataclass(frozen=True)
class DistillConfig:
    """Configuration for one scheduled distillation cycle."""

    retrain_id: str
    model_type: str = "logreg"
    seed: int = 0
    held_out_fraction: float = 0.2
    min_reference_samples: int = 1
    max_f1_drop: float = 0.0
    calibrate_temperature: bool = True
    export_onnx_on_adopt: bool = True
    hidden_size: int = 16
    epochs: int = 200
    lr: float = 0.5
    l2: float = 1e-4

    def __post_init__(self) -> None:
        if not isinstance(self.retrain_id, str):
            raise TypeError(f"retrain_id must be a str, got {type(self.retrain_id).__name__}")
        if (
            not self.retrain_id.strip()
            or "/" in self.retrain_id
            or "\\" in self.retrain_id
            or ".." in self.retrain_id
            or Path(self.retrain_id).name != self.retrain_id
        ):
            raise ValueError(
                f"retrain_id must be a non-empty single path segment, got {self.retrain_id!r}"
            )
        if self.model_type not in MODELS:
            raise ValueError(
                f"unknown model_type {self.model_type!r}; choose from {sorted(MODELS)}"
            )
        if _is_bool(self.seed) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an int, got {type(self.seed).__name__}")
        if _is_bool(self.held_out_fraction) or not isinstance(self.held_out_fraction, (int, float)):
            raise TypeError("held_out_fraction must be a float in [0.0, 1.0]")
        if not math.isfinite(self.held_out_fraction) or not 0.0 <= float(self.held_out_fraction) <= 1.0:
            raise ValueError(
                f"held_out_fraction must be within [0.0, 1.0], got {self.held_out_fraction!r}"
            )
        _validate_positive_int("min_reference_samples", self.min_reference_samples)
        _validate_non_negative_float("max_f1_drop", self.max_f1_drop)
        if not isinstance(self.calibrate_temperature, bool):
            raise TypeError("calibrate_temperature must be a bool")
        if not isinstance(self.export_onnx_on_adopt, bool):
            raise TypeError("export_onnx_on_adopt must be a bool")
        _validate_positive_int("hidden_size", self.hidden_size)
        _validate_positive_int("epochs", self.epochs)
        _validate_positive_float("lr", self.lr)
        _validate_non_negative_float("l2", self.l2)


@dataclass(frozen=True)
class DistillRunRecord:
    """Immutable result record of a scheduled distillation cycle."""

    retrain_id: str
    adopted: bool
    reason: str
    reference_provenance: str
    evaluated_count: int
    consensus_count: int
    expert_count: int
    baseline_macro_f1: float
    candidate_macro_f1: float
    f1_delta: float
    onnx_path: str | None
    onnx_sha256: str | None
    drift_report: dict[str, Any]
    train_examples: int
    held_out_examples: int
    train_documents: int
    held_out_documents: int

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable, I8-compliant payload."""
        return {
            "retrain_id": self.retrain_id,
            "adopted": self.adopted,
            "reason": self.reason,
            "reference_provenance": self.reference_provenance,
            "evaluated_count": self.evaluated_count,
            "consensus_count": self.consensus_count,
            "expert_count": self.expert_count,
            "baseline_macro_f1": self.baseline_macro_f1,
            "candidate_macro_f1": self.candidate_macro_f1,
            "f1_delta": self.f1_delta,
            "onnx_path": self.onnx_path,
            "onnx_sha256": self.onnx_sha256,
            "drift_report": self.drift_report,
            "train_examples": self.train_examples,
            "held_out_examples": self.held_out_examples,
            "train_documents": self.train_documents,
            "held_out_documents": self.held_out_documents,
        }


def _record_timestamp(candidate: Mapping[str, Any], index: int) -> float:
    ts = candidate.get("timestamp")
    if ts is None:
        return -math.inf
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or math.isnan(ts):
        raise ValueError(f"candidate {index}: timestamp must be int or float")
    return float(ts)


def _validate_candidate(candidate: Any, index: int) -> None:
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


def _iter_candidates(
    label_store: CandidateLabelStore | None,
    candidates: Iterable[Mapping[str, Any]] | None,
) -> Iterable[Mapping[str, Any]]:
    if label_store is None and candidates is None:
        raise ValueError("at least one of label_store or candidates must be provided")
    if label_store is not None and not isinstance(label_store, CandidateLabelStore):
        raise TypeError(
            f"label_store must be a CandidateLabelStore, got {type(label_store).__name__}"
        )
    if isinstance(candidates, (str, bytes, bytearray)):
        raise TypeError(
            f"candidates must be an iterable of mappings, not bare {type(candidates).__name__}"
        )

    def _stream() -> Iterable[Mapping[str, Any]]:
        if label_store is not None:
            yield from label_store.iter_candidates()
        if candidates is not None:
            yield from candidates

    return _stream()


def _resolve_d170_winners(
    stream: Iterable[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    """Resolve one winning record per node_id in a single pass.

    Precedence: ``expert > llm_consensus > slow_layer``; within a source the
    latest timestamp wins; ties go to the later input position.
    """
    best: dict[str, tuple[tuple[int, float, int], Mapping[str, Any]]] = {}
    for index, candidate in enumerate(stream):
        _validate_candidate(candidate, index)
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


def _adapt_for_pt01_split(winners: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Prepare already-resolved winners for ``analysis.training_set.build_training_set``.

    ``analysis.label_precedence`` accepts only ``("expert", "slow_layer")``; because
    D-170 precedence has already selected one unique winner per ``node_id``, we pass
    ``llm_consensus`` winners as ``slow_layer`` solely for PT-01's deterministic
    document-level split and immediately restore each node's true winning ``source``.
    """
    adapted: list[dict[str, Any]] = []
    for node_id in sorted(winners):
        rec = winners[node_id]
        src = rec["source"]
        item: dict[str, Any] = {
            "node_id": node_id,
            "label": rec["label"],
            "source": "slow_layer" if src == "llm_consensus" else src,
        }
        if "model_version" in rec:
            item["model_version"] = rec["model_version"]
        if "timestamp" in rec:
            item["timestamp"] = rec["timestamp"]
        adapted.append(item)
    return adapted


def _lookup_vector(
    vectors: (
        Mapping[str, Sequence[float] | LevelVector]
        | Callable[[str], Sequence[float] | LevelVector]
    ),
    node_id: str,
) -> list[float]:
    if callable(vectors):
        vec = vectors(node_id)
    else:
        vec = vectors.get(node_id)
    if vec is None:
        raise ValueError(f"node {node_id!r} has no vector")
    if isinstance(vec, LevelVector):
        if vec.level is not Level.SENTENCE:
            raise CrossLevelError(
                f"node {node_id!r} requires {Level.SENTENCE.name} vector, got {vec.level.name}"
            )
        raw_values: Iterable[Any] = vec.values
    elif isinstance(vec, (str, bytes, bytearray)):
        raise TypeError(
            f"node {node_id!r} vector must be a numeric sequence, not {type(vec).__name__}"
        )
    else:
        raw_values = vec
    result: list[float] = []
    for idx, x in enumerate(raw_values):
        if _is_bool(x):
            raise ValueError(f"node {node_id!r} vector element {idx} must not be bool")
        fval = float(x)
        if not math.isfinite(fval):
            raise ValueError(
                f"node {node_id!r} vector element {idx} must be finite, got {x!r}"
            )
        result.append(fval)
    return result


def _snapshot_from(
    monitor_or_snapshot: DisagreementMonitor | Mapping[str, KindStats] | None,
) -> Mapping[str, KindStats]:
    if monitor_or_snapshot is None:
        return {}
    if isinstance(monitor_or_snapshot, DisagreementMonitor):
        return monitor_or_snapshot.snapshot()
    if isinstance(monitor_or_snapshot, Mapping):
        return monitor_or_snapshot
    raise TypeError(
        "monitor must be a DisagreementMonitor, Mapping[str, KindStats], or None; "
        f"got {type(monitor_or_snapshot).__name__}"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".distill_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _classify_provenance(consensus_count: int, expert_count: int, other_count: int = 0) -> str:
    non_expert = consensus_count + other_count
    if expert_count == 0 and non_expert == 0:
        return "none"
    if expert_count > 0 and non_expert == 0:
        return "expert"
    if expert_count == 0:
        return "llm_built"
    return "mixed_llm_built"


def _predict_baseline(
    baseline_model: OnnxClassifier | LogisticRegression | MLP | None,
    held_out_rows: Sequence[tuple[str, str, str, str]],
    vectors: (
        Mapping[str, Sequence[float] | LevelVector]
        | Callable[[str], Sequence[float] | LevelVector]
    ),
) -> dict[str, str]:
    if baseline_model is None:
        return {row[0]: _NO_BASELINE_SENTINEL for row in held_out_rows}
    if isinstance(baseline_model, OnnxClassifier):
        held_out_vecs = [_lookup_vector(vectors, row[0]) for row in held_out_rows]
        preds = baseline_model.predict(held_out_vecs, level="sentence")
        return {row[0]: pred for row, pred in zip(held_out_rows, preds)}
    if isinstance(baseline_model, (LogisticRegression, MLP)):
        preds = baseline_model.predict(
            held_out_rows,
            lambda node_id: _lookup_vector(vectors, node_id),
        )
        return {row[0]: pred for row, pred in zip(held_out_rows, preds)}
    raise TypeError(
        "baseline_model must be OnnxClassifier, LogisticRegression, MLP, or None; "
        f"got {type(baseline_model).__name__}"
    )


def _fit_temperature_calibrator(
    model: LogisticRegression | MLP,
    train_rows: Sequence[tuple[str, str, str, str]],
    held_out_rows: Sequence[tuple[str, str, str, str]],
    vectors: (
        Mapping[str, Sequence[float] | LevelVector]
        | Callable[[str], Sequence[float] | LevelVector]
    ),
) -> TemperatureScaling:
    label_to_idx = {label: i for i, label in enumerate(model.labels)}
    cal_rows = [r for r in held_out_rows if r[2] in label_to_idx]
    if not cal_rows:
        cal_rows = list(train_rows)
    probs = model.predict_proba(
        cal_rows,
        lambda node_id: _lookup_vector(vectors, node_id),
    )
    targets = [label_to_idx[r[2]] for r in cal_rows]
    return TemperatureScaling().fit(probs, targets)


def run_distillation_cycle(
    *,
    config: DistillConfig,
    document_of: Mapping[str, str],
    vectors: (
        Mapping[str, Sequence[float] | LevelVector]
        | Callable[[str], Sequence[float] | LevelVector]
    ),
    label_store: CandidateLabelStore | None = None,
    candidates: Iterable[Mapping[str, Any]] | None = None,
    baseline_model: OnnxClassifier | LogisticRegression | MLP | None = None,
    out_dir: str | os.PathLike[str] | None = None,
    before_monitor: DisagreementMonitor | Mapping[str, KindStats] | None = None,
    after_monitor: DisagreementMonitor | Mapping[str, KindStats] | None = None,
    reference_sources: Iterable[str] = DEFAULT_REFERENCE_SOURCES,
    batch_size: int = 32,
) -> DistillRunRecord:
    """Execute one full DS-03/DS-04 distillation cycle and return its run record."""
    if not isinstance(config, DistillConfig):
        raise TypeError(f"config must be DistillConfig, got {type(config).__name__}")
    _validate_positive_int("batch_size", batch_size)
    before_snap = _snapshot_from(before_monitor)
    after_snap = _snapshot_from(after_monitor)
    if isinstance(reference_sources, (str, bytes, bytearray)):
        raise TypeError(
            "reference_sources must be an iterable of source names, not str/bytes/bytearray"
        )
    ref_sources_tuple = tuple(reference_sources)
    if not ref_sources_tuple:
        raise ValueError("reference_sources must not be empty")
    for src in ref_sources_tuple:
        if not isinstance(src, str):
            raise TypeError(f"reference source must be a str, got {type(src).__name__}")
        if src not in _SOURCE_RANK:
            raise ValueError(f"unknown reference source: {src!r}")

    # 1. Stream candidates and resolve D-170 precedence (expert > llm_consensus > slow_layer).
    winners = _resolve_d170_winners(_iter_candidates(label_store, candidates))

    # 2. Build deterministic document-level split via PT-01 build_training_set.
    split = build_training_set(
        _adapt_for_pt01_split(winners),
        document_of,
        held_out_fraction=config.held_out_fraction,
        seed=config.seed,
    )
    train_rows = [
        (node_id, doc_id, label, str(winners[node_id]["source"]))
        for node_id, doc_id, label, _ in split["train"]
    ]
    held_out_rows = [
        (node_id, doc_id, label, str(winners[node_id]["source"]))
        for node_id, doc_id, label, _ in split["held_out"]
    ]
    held_out_records = [winners[row[0]] for row in held_out_rows]

    train_examples = split["counts"]["train"]["examples"]
    held_out_examples = split["counts"]["held_out"]["examples"]
    train_documents = split["counts"]["train"]["documents"]
    held_out_documents = split["counts"]["held_out"]["documents"]

    # Check eligible held-out reference count before training.
    ref_source_set = set(ref_sources_tuple)
    eligible_refs = [rec for rec in held_out_records if rec["source"] in ref_source_set]

    onnx_path: str | None = None
    onnx_sha256: str | None = None

    if len(eligible_refs) < config.min_reference_samples:
        decision = evaluate_retrain(
            held_out_records,
            {},
            {},
            min_reference_samples=config.min_reference_samples,
            reference_sources=ref_sources_tuple,
        )
        adopted = False
        reason = decision.reason
        reference_provenance = decision.reference_provenance
        evaluated_count = decision.evaluated_count
        consensus_count = decision.consensus_count
        expert_count = decision.expert_count
        baseline_macro_f1 = decision.baseline.macro_f1
        candidate_macro_f1 = decision.candidate.macro_f1
        f1_delta = decision.f1_delta
    elif not train_rows:
        consensus_count = sum(1 for r in eligible_refs if r["source"] == "llm_consensus")
        expert_count = sum(1 for r in eligible_refs if r["source"] == "expert")
        other_count = len(eligible_refs) - consensus_count - expert_count
        reference_provenance = _classify_provenance(consensus_count, expert_count, other_count)
        adopted = False
        reason = (
            "rejected: empty training split "
            f"(provenance={reference_provenance}, llm_consensus={consensus_count}, "
            f"expert={expert_count})"
        )
        evaluated_count = 0
        baseline_macro_f1 = 0.0
        candidate_macro_f1 = 0.0
        f1_delta = 0.0
    else:
        def _validated_vectors(node_id: str) -> list[float]:
            return _lookup_vector(vectors, node_id)

        # 3. Train PT-02 classifier head and optional PT-04 TemperatureScaling.
        model = make_model(
            config.model_type,
            seed=config.seed,
            epochs=config.epochs,
            learning_rate=config.lr,
            l2=config.l2,
            batch_size=batch_size,
            hidden=config.hidden_size,
        ).fit(train_rows, _validated_vectors)

        calibrator: TemperatureScaling | None = None
        if config.calibrate_temperature:
            calibrator = _fit_temperature_calibrator(model, train_rows, held_out_rows, vectors)

        # 4. Evaluate baseline vs candidate via DS-03 evaluate_retrain.
        candidate_preds_list = model.predict(held_out_rows, _validated_vectors)
        candidate_predictions = {
            row[0]: pred for row, pred in zip(held_out_rows, candidate_preds_list)
        }
        baseline_predictions = _predict_baseline(baseline_model, held_out_rows, vectors)

        decision = evaluate_retrain(
            held_out_records,
            baseline_predictions,
            candidate_predictions,
            min_reference_samples=config.min_reference_samples,
            reference_sources=ref_sources_tuple,
        )

        reference_provenance = decision.reference_provenance
        evaluated_count = decision.evaluated_count
        consensus_count = decision.consensus_count
        expert_count = decision.expert_count
        baseline_macro_f1 = decision.baseline.macro_f1
        candidate_macro_f1 = decision.candidate.macro_f1
        f1_delta = decision.f1_delta

        if decision.adopted:
            adopted = True
            reason = decision.reason
        elif (
            config.max_f1_drop > 0.0
            and decision.evaluated_count >= config.min_reference_samples
            and decision.f1_delta >= -config.max_f1_drop
        ):
            adopted = True
            reason = (
                f"adopted: candidate macro_f1 ({candidate_macro_f1:.6f}) within "
                f"max_f1_drop ({config.max_f1_drop:.6f}) of baseline ({baseline_macro_f1:.6f}; "
                f"delta={f1_delta:.6f}, provenance={reference_provenance}, "
                f"evaluated={evaluated_count}, llm_consensus={consensus_count}, "
                f"expert={expert_count})"
            )
        else:
            adopted = False
            reason = decision.reason

        # 5. Atomic adoption: export ONNX and verify with OnnxClassifier (CPUExecutionProvider).
        if adopted and config.export_onnx_on_adopt and out_dir is not None:
            out_path = Path(out_dir)
            onnx_dest = out_path / f"{config.retrain_id}.onnx"
            export_onnx(model, onnx_dest, calibrator=calibrator)
            clf = OnnxClassifier.load(onnx_dest, intra_op_num_threads=1)
            probe_row = held_out_rows[0] if held_out_rows else train_rows[0]
            onnx_label, _, _ = clf.predict_one(_lookup_vector(vectors, probe_row[0]), level="sentence")
            expected_label = model.predict([probe_row], _validated_vectors)[0]
            if onnx_label != expected_label:
                raise RuntimeError(
                    f"exported ONNX prediction {onnx_label!r} disagrees with candidate "
                    f"model prediction {expected_label!r} on probe node {probe_row[0]!r}"
                )
            onnx_path = str(onnx_dest)
            onnx_sha256 = _sha256_file(onnx_dest)

    # 6. Build DS-04 DriftReport and atomically write JSON run record.
    drift_report = build_drift_report(
        config.retrain_id,
        adopted,
        before_snap,
        after_snap,
    ).to_payload()

    record = DistillRunRecord(
        retrain_id=config.retrain_id,
        adopted=adopted,
        reason=reason,
        reference_provenance=reference_provenance,
        evaluated_count=evaluated_count,
        consensus_count=consensus_count,
        expert_count=expert_count,
        baseline_macro_f1=baseline_macro_f1,
        candidate_macro_f1=candidate_macro_f1,
        f1_delta=f1_delta,
        onnx_path=onnx_path,
        onnx_sha256=onnx_sha256,
        drift_report=drift_report,
        train_examples=train_examples,
        held_out_examples=held_out_examples,
        train_documents=train_documents,
        held_out_documents=held_out_documents,
    )

    if out_dir is not None:
        _write_json_atomic(Path(out_dir) / f"{config.retrain_id}.json", record.to_payload())

    return record


def _ensure_safe_cli_out_dir(out_dir: Path) -> None:
    """Refuse CLI writes into tracked repository paths outside ``output/``."""
    resolved = out_dir.resolve()
    repo_root = _REPO_ROOT.resolve()
    if resolved == repo_root or resolved.is_relative_to(repo_root):
        output_root = (repo_root / "output").resolve()
        if not (resolved == output_root or resolved.is_relative_to(output_root)):
            raise ValueError(
                f"refusing to write distillation artifacts inside tracked repo path {out_dir}; "
                "use a directory under output/ or outside the repository"
            )


def _load_baseline_model(path: str) -> OnnxClassifier | LogisticRegression | MLP:
    model_path = Path(path)
    if model_path.suffix.lower() == ".onnx":
        return OnnxClassifier.load(model_path, intra_op_num_threads=1)
    return load_model(str(model_path))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.distill_scheduler")
    parser.add_argument("--labels", required=True, help="Path to candidate labels JSONL")
    parser.add_argument("--documents", required=True, help="Path to node->document JSONL")
    parser.add_argument("--vectors", required=True, help="Path to node->vector JSONL")
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory (must be under output/ or outside the git repository)",
    )
    parser.add_argument(
        "--baseline-model",
        help="Optional path to baseline .onnx or PT-02 .json model",
    )
    parser.add_argument("--retrain-id", default="distill-run", help="Run identifier")
    parser.add_argument("--model", choices=sorted(MODELS), default="logreg")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--held-out", type=float, default=0.2)
    parser.add_argument("--min-reference-samples", type=int, default=1)
    parser.add_argument("--max-f1-drop", type=float, default=0.0)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--l2", type=float, default=1e-4)
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    try:
        _ensure_safe_cli_out_dir(out_dir)
        config = DistillConfig(
            retrain_id=args.retrain_id,
            model_type=args.model,
            seed=args.seed,
            held_out_fraction=args.held_out,
            min_reference_samples=args.min_reference_samples,
            max_f1_drop=args.max_f1_drop,
            calibrate_temperature=not args.no_calibrate,
            hidden_size=args.hidden_size,
            epochs=args.epochs,
            lr=args.lr,
            l2=args.l2,
        )
        document_of = load_document_map(args.documents)
        label_store = CandidateLabelStore(args.labels)
        wanted = set(document_of.keys())
        vectors = load_vectors(args.vectors, wanted)
        baseline = _load_baseline_model(args.baseline_model) if args.baseline_model else None
        record = run_distillation_cycle(
            config=config,
            label_store=label_store,
            document_of=document_of,
            vectors=vectors,
            baseline_model=baseline,
            out_dir=out_dir,
        )
    except (ValueError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    json.dump(record.to_payload(), sys.stdout, sort_keys=True, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
