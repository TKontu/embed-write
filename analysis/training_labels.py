"""LB-04: Expert-overturned label precedence and LLM-form exclusion for classifier training.

Combines active expert labels (from ``service.annotation_store.AnnotationStore`` or raw
expert label iterables) with LLM pre-label records (``experiments/prelabel.py`` shape),
delegating precedence resolution to ``analysis.label_precedence.resolve_labels`` and
document-level splitting to ``analysis.training_set.build_training_set``.

Strict LB-04 guarantee:
  Whenever an active (non-retracted, current-version) expert label exists for a
  ``sentence_id``, every current-version LLM label for that ``sentence_id`` is excluded
  from classifier training candidates and splits; only the winning expert record
  (``source="expert"``) is emitted.

Invariants:
  - I6: ``build_classifier_training_set`` refuses unless gate ``G-01`` reads ``passed``
    via ``analysis.signal_gates.gate_passed`` (when ``require_gate=True``, the default).
  - I8: No aggregate quality score is computed or emitted.
  - I9: Pure stdlib + local modules only; offline, zero outbound network.

Scale/memory:
  ``llm_records`` is streamed once into ``resolve_labels``; memory holds one winning
  candidate per node plus the active expert label map and distinct LLM labels seen for
  expert-labelled sentences.

Unwired by design:
  Unwired in live product code by design until gate ``G-01`` passes and ``PT-02``
  (``analysis/classifier_head.py``) consumes ``build_classifier_training_set``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from analysis.label_precedence import resolve_labels
from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from analysis.training_set import build_training_set, load_document_map
from service.annotation_store import AnnotationStore, AnnotationStoreError
from service.genre import OTHER, GenreFileError, load_genre, validate_genre, version_key


class TrainingLabelError(ValueError):
    """Malformed input record, invalid label, missing required field, or unsafe path."""


class GateNotPassedError(RuntimeError):
    """Raised when gated training-set construction is invoked before G-01 passes."""


@dataclass(frozen=True)
class ResolvedTrainingLabels:
    candidates: tuple[dict, ...]
    overturned_ids: tuple[str, ...]
    confirmed_ids: tuple[str, ...]
    excluded_llm_count: int
    excluded_stale_llm_count: int
    excluded_invalid_llm_count: int
    expert_only_count: int
    llm_only_count: int
    genre_version: int | str
    genre_hash: str


@dataclass(frozen=True)
class OverturnedLeakViolation:
    sentence_id: str
    source: str
    llm_label: str
    expert_label: str


def _require_non_empty_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TrainingLabelError(f"{field} must be a non-empty string")
    return value


def _coerce_timestamp(value: object) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TrainingLabelError("timestamp must not be bool")
    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            raise TrainingLabelError("timestamp must be finite")
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
            return datetime.fromisoformat(normalized).timestamp()
        except ValueError:
            return None
    raise TrainingLabelError(f"unsupported timestamp type: {type(value).__name__}")


def _validate_safe_file(path: str | os.PathLike, *, root: str | os.PathLike | None = None) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        raise TrainingLabelError("path must be a string or PathLike")
    raw = Path(path)
    if not str(raw).strip():
        raise TrainingLabelError("path must not be empty")

    if root is not None:
        if ".." in raw.parts:
            raise TrainingLabelError(f"path traversal refused: {path}")
        root_resolved = Path(root).resolve()
        target = raw if raw.is_absolute() else (root_resolved / raw)
        # Check intermediate components under root for symlinks.
        probe = target
        while probe != probe.parent:
            if probe.is_symlink():
                raise TrainingLabelError(f"symlink path refused: {path}")
            if probe == root_resolved:
                break
            probe = probe.parent
        resolved = target.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise TrainingLabelError(f"path escapes root {root_resolved}: {path}")
    else:
        target = raw
        if target.is_symlink():
            raise TrainingLabelError(f"symlink path refused: {path}")

    if not target.exists() or not target.is_file():
        raise TrainingLabelError(f"not a readable regular file: {path}")
    return target


def _stream_jsonl_dicts(path: Path) -> Iterator[dict]:
    try:
        fh = path.open(encoding="utf-8")
    except OSError as exc:
        raise TrainingLabelError(f"cannot open {path}: {exc}") from None
    with fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise TrainingLabelError(
                    f"{path}: line {lineno}: malformed JSON: {exc}"
                ) from None
            if not isinstance(obj, dict):
                raise TrainingLabelError(
                    f"{path}: line {lineno}: expected JSON object"
                )
            yield obj


def iter_llm_prelabel_records(
    path: str | os.PathLike,
    *,
    root: str | os.PathLike | None = None,
) -> Iterator[dict]:
    """Stream a JSONL file of LLM prelabel dicts, validating path and JSON objects."""
    validated = _validate_safe_file(path, root=root)
    return _stream_jsonl_dicts(validated)


def _load_active_experts(
    genre: dict,
    expert_records: AnnotationStore | Iterable[dict],
    *,
    genre_version: int | str,
    genre_hash: str,
    allowed_labels: frozenset[str],
) -> dict[str, dict]:
    active: dict[str, dict] = {}
    if isinstance(expert_records, AnnotationStore):
        try:
            records = expert_records.read(genre)
        except AnnotationStoreError as exc:
            raise TrainingLabelError(f"annotation store error: {exc}") from None
        for rec in records:
            sid = _require_non_empty_str(rec.get("sentence_id"), "expert.sentence_id")
            label = rec.get("label")
            if not isinstance(label, str) or label not in allowed_labels:
                raise TrainingLabelError(f"expert label {label!r} not in genre inventory")
            cand = {
                "node_id": sid,
                "label": label,
                "source": "expert",
                "genre_version": genre_version,
                "genre_hash": genre_hash,
            }
            ts = _coerce_timestamp(rec.get("timestamp"))
            if ts is not None:
                cand["timestamp"] = ts
            active[sid] = cand
        return active

    genre_name = genre["genre"]
    for idx, rec in enumerate(expert_records):
        if not isinstance(rec, dict):
            raise TrainingLabelError(f"expert record {idx} must be a dict")
        sid = _require_non_empty_str(rec.get("sentence_id"), f"expert[{idx}].sentence_id")
        if "genre" in rec and rec["genre"] != genre_name:
            continue
        if "genre_version" in rec or "genre_hash" in rec:
            if rec.get("genre_version") != genre_version or rec.get("genre_hash") != genre_hash:
                continue
        if "retracted" in rec:
            if rec["retracted"] is True:
                active.pop(sid, None)
                continue
            if rec["retracted"] is not False:
                raise TrainingLabelError(f"expert[{idx}].retracted must be bool")
        label = rec.get("label")
        if not isinstance(label, str) or label not in allowed_labels:
            raise TrainingLabelError(f"expert[{idx}].label {label!r} not in genre inventory")
        cand = {
            "node_id": sid,
            "label": label,
            "source": "expert",
            "genre_version": genre_version,
            "genre_hash": genre_hash,
        }
        ts = _coerce_timestamp(rec.get("timestamp"))
        if ts is not None:
            cand["timestamp"] = ts
        active[sid] = cand
    return active


def _resolve_with_audit(
    genre: dict,
    expert_records: AnnotationStore | Iterable[dict],
    llm_records: Iterable[dict],
) -> tuple[ResolvedTrainingLabels, dict[str, str], list[dict]]:
    try:
        validate_genre(genre)
    except GenreFileError as exc:
        raise TrainingLabelError(f"invalid genre: {exc}") from None

    vkey = version_key(genre)
    genre_version = vkey["genre_version"]
    genre_hash = vkey["genre_hash"]
    allowed_labels = frozenset([m["id"] for m in genre["moves"]] + [OTHER])

    active_expert = _load_active_experts(
        genre,
        expert_records,
        genre_version=genre_version,
        genre_hash=genre_hash,
        allowed_labels=allowed_labels,
    )

    excluded_stale_llm_count = 0
    excluded_invalid_llm_count = 0
    excluded_llm_count = 0
    llm_labels_by_expert_sid: dict[str, set[str]] = {}
    overturned_llm_evidence: list[dict] = []

    def _candidate_stream() -> Iterator[dict]:
        nonlocal excluded_stale_llm_count, excluded_invalid_llm_count, excluded_llm_count
        for cand in active_expert.values():
            yield cand

        for idx, rec in enumerate(llm_records):
            if not isinstance(rec, dict):
                raise TrainingLabelError(f"llm record {idx} must be a dict")
            sid = _require_non_empty_str(rec.get("sentence_id"), f"llm[{idx}].sentence_id")
            if rec.get("genre_version") != genre_version or rec.get("genre_hash") != genre_hash:
                excluded_stale_llm_count += 1
                continue
            invalid = rec.get("invalid_reply", False)
            if not isinstance(invalid, bool):
                raise TrainingLabelError(f"llm[{idx}].invalid_reply must be bool")
            if invalid:
                excluded_invalid_llm_count += 1
                continue
            model = _require_non_empty_str(rec.get("model"), f"llm[{idx}].model")
            label = rec.get("label")
            if not isinstance(label, str) or label not in allowed_labels:
                raise TrainingLabelError(f"llm[{idx}].label {label!r} not in genre inventory")
            ts = _coerce_timestamp(rec.get("timestamp"))

            if sid in active_expert:
                excluded_llm_count += 1
                llm_labels_by_expert_sid.setdefault(sid, set()).add(label)
                if label != active_expert[sid]["label"]:
                    overturned_llm_evidence.append({"sentence_id": sid, "label": label})

            cand = {
                "node_id": sid,
                "label": label,
                "source": "slow_layer",
                "model_version": model,
                "genre_version": genre_version,
                "genre_hash": genre_hash,
            }
            if ts is not None:
                cand["timestamp"] = ts
            yield cand

    try:
        winners = resolve_labels(_candidate_stream())
    except ValueError as exc:
        raise TrainingLabelError(f"label precedence error: {exc}") from None

    # Defense-in-depth LB-04 check: active expert always wins over any LLM candidate.
    for sid, exp_cand in active_expert.items():
        winner = winners.get(sid)
        if winner is None or winner.get("source") != "expert" or winner.get("label") != exp_cand["label"]:
            raise TrainingLabelError(f"precedence invariant violated for {sid!r}")

    overturned_ids = tuple(
        sorted(
            sid
            for sid, llm_labs in llm_labels_by_expert_sid.items()
            if any(lab != active_expert[sid]["label"] for lab in llm_labs)
        )
    )
    confirmed_ids = tuple(
        sorted(
            sid
            for sid, llm_labs in llm_labels_by_expert_sid.items()
            if llm_labs and all(lab == active_expert[sid]["label"] for lab in llm_labs)
        )
    )
    expert_only_count = sum(1 for sid in active_expert if sid not in llm_labels_by_expert_sid)
    llm_only_count = sum(1 for cand in winners.values() if cand["source"] == "slow_layer")
    candidates = tuple(winners[sid] for sid in sorted(winners))

    resolved = ResolvedTrainingLabels(
        candidates=candidates,
        overturned_ids=overturned_ids,
        confirmed_ids=confirmed_ids,
        excluded_llm_count=excluded_llm_count,
        excluded_stale_llm_count=excluded_stale_llm_count,
        excluded_invalid_llm_count=excluded_invalid_llm_count,
        expert_only_count=expert_only_count,
        llm_only_count=llm_only_count,
        genre_version=genre_version,
        genre_hash=genre_hash,
    )
    expert_labels = {sid: cand["label"] for sid, cand in active_expert.items()}
    return resolved, expert_labels, overturned_llm_evidence


def resolve_training_labels(
    genre: dict,
    expert_records: AnnotationStore | Iterable[dict],
    llm_records: Iterable[dict],
) -> ResolvedTrainingLabels:
    """Resolve expert and LLM pre-labels with strict LB-04 overturned-label exclusion."""
    resolved, _, _ = _resolve_with_audit(genre, expert_records, llm_records)
    return resolved


def find_overturned_llm_leaks(
    training_rows: Iterable[tuple | dict],
    expert_labels: Mapping[str, str],
    llm_records: Iterable[dict],
) -> tuple[OverturnedLeakViolation, ...]:
    """Flag any non-expert training row whose sentence_id had an LLM label overturned by an expert."""
    overturned_sids: set[str] = set()
    for rec in llm_records:
        if not isinstance(rec, dict):
            continue
        if rec.get("invalid_reply") is True:
            continue
        sid = rec.get("sentence_id")
        llm_lab = rec.get("label")
        if sid in expert_labels and llm_lab is not None and llm_lab != expert_labels[sid]:
            overturned_sids.add(sid)

    violations: list[OverturnedLeakViolation] = []
    for row in training_rows:
        if isinstance(row, dict):
            sid = row.get("node_id") if "node_id" in row else row.get("sentence_id")
            row_label = row.get("label")
            source = row.get("source")
        elif isinstance(row, (tuple, list)) and len(row) >= 4:
            sid, _doc_id, row_label, source = row[0], row[1], row[2], row[3]
        else:
            raise TrainingLabelError(f"unsupported training row shape: {type(row).__name__}")
        if sid in overturned_sids and source != "expert":
            violations.append(
                OverturnedLeakViolation(
                    sentence_id=str(sid),
                    source=str(source),
                    llm_label=str(row_label),
                    expert_label=str(expert_labels[sid]),
                )
            )
    violations.sort(key=lambda v: (v.sentence_id, v.source, v.llm_label, v.expert_label))
    return tuple(violations)


def build_classifier_training_set(
    genre: dict,
    expert_records: AnnotationStore | Iterable[dict],
    llm_records: Iterable[dict],
    document_of: Mapping[str, str],
    *,
    held_out_fraction: float = 0.2,
    seed: int = 0,
    require_gate: bool = True,
    results_dir: str | os.PathLike | None = None,
) -> dict:
    """Build document-split classifier training data with G-01 gate and LB-04 leak audit."""
    if require_gate:
        base_dir = DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir)
        if not gate_passed(base_dir / "G-01.md"):
            raise GateNotPassedError(
                f"Gate G-01 has not passed in {base_dir}; "
                "refusing corpus-wide LLM training set construction (invariant I6)"
            )

    resolved, expert_labels, overturned_llm_evidence = _resolve_with_audit(
        genre, expert_records, llm_records
    )
    built = build_training_set(
        resolved.candidates,
        document_of,
        held_out_fraction=held_out_fraction,
        seed=seed,
    )

    for split_name in ("train", "held_out"):
        leaks = find_overturned_llm_leaks(
            built[split_name], expert_labels, overturned_llm_evidence
        )
        if leaks:
            raise TrainingLabelError(
                f"overturned LLM leak detected in {split_name} split: {leaks[0].sentence_id}"
            )

    return {
        "train": built["train"],
        "held_out": built["held_out"],
        "counts": built["counts"],
        "summary": {
            "overturned_count": len(resolved.overturned_ids),
            "confirmed_count": len(resolved.confirmed_ids),
            "excluded_llm_count": resolved.excluded_llm_count,
            "excluded_stale_llm_count": resolved.excluded_stale_llm_count,
            "excluded_invalid_llm_count": resolved.excluded_invalid_llm_count,
            "expert_only_count": resolved.expert_only_count,
            "llm_only_count": resolved.llm_only_count,
            "genre_version": resolved.genre_version,
            "genre_hash": resolved.genre_hash,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.training_labels")
    parser.add_argument("--genre", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--llm", required=True)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--held-out", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--allow-ungated", action="store_true")
    args = parser.parse_args(argv)

    try:
        require_gate = not args.allow_ungated
        if require_gate:
            base_dir = DEFAULT_RESULTS_DIR if args.results_dir is None else Path(args.results_dir)
            if not gate_passed(base_dir / "G-01.md"):
                raise GateNotPassedError(
                    f"Gate G-01 has not passed in {base_dir}; "
                    "pass --allow-ungated only for offline verification"
                )
        genre = load_genre(args.genre)
        store = AnnotationStore(args.annotations)
        llm_iter = iter_llm_prelabel_records(args.llm)
        document_of = load_document_map(args.documents)
        result = build_classifier_training_set(
            genre,
            store,
            llm_iter,
            document_of,
            held_out_fraction=args.held_out,
            seed=args.seed,
            require_gate=require_gate,
            results_dir=args.results_dir,
        )
    except (
        TrainingLabelError,
        GateNotPassedError,
        GenreFileError,
        AnnotationStoreError,
        OSError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output = {"counts": result["counts"], "summary": result["summary"]}
    json.dump(output, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
