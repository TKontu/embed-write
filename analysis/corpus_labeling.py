"""Corpus-wide sentence labeling (LB-02) and order-consistency pass (LB-03).

Gated on G-01 passing (invariant I6) via ``analysis.signal_gates.gate_passed``.
Pure stdlib plus local modules (invariant I9, zero network calls) and zero
aggregate quality scores (invariant I8).

Production caller of ``service.genre.validate_genre``/``version_key``,
``experiments.prelabel.build_prompt``/``valid_labels``/``PROMPT_VERSION``, and
``analysis.signal_gates.gate_passed``. Unwired in live corpus scheduling by
design until gate G-01 passes (LB-02/LB-03).

Streams JSONL line-by-line on read and write; never persists raw sentence text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from experiments.prelabel import PROMPT_VERSION, build_prompt, valid_labels
from service.genre import GenreFileError, load_genre, validate_genre, version_key

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_VALID_STRATEGIES = ("reverse", "seeded_shuffle")


class CorpusLabelingError(ValueError):
    """Raised for malformed inputs, invalid labels/confidences, unsafe paths, or corrupt JSONL."""


class GateNotPassedError(RuntimeError):
    """Raised when corpus labeling is invoked before gate G-01 reads ``passed`` (invariant I6)."""


@dataclass(frozen=True)
class CorpusLabelRecord:
    sentence_id: str
    doc_id: str
    section_type: str
    label: str
    confidence: float
    model_version: str
    genre_version: int
    genre_hash: str
    prompt_version: int
    prompt_hash: str
    pass_name: str
    order_index: int


@dataclass(frozen=True)
class CoverageReport:
    total_items: int
    labelled_count: int
    missing_ids: tuple[str, ...]
    invalid_label_ids: tuple[str, ...]
    invalid_confidence_ids: tuple[str, ...]
    coverage_ratio: float
    complete: bool
    all_in_inventory: bool


@dataclass(frozen=True)
class DisagreementRecord:
    sentence_id: str
    doc_id: str
    label_a: str
    confidence_a: float
    order_index_a: int
    label_b: str
    confidence_b: float
    order_index_b: int


@dataclass(frozen=True)
class ConsistencyReport:
    total_items: int
    agreed_count: int
    disagreed_count: int
    agreement_rate: float
    pass_a_order: tuple[int, ...]
    pass_b_order: tuple[int, ...]
    disagreements: tuple[DisagreementRecord, ...]
    model_version: str
    genre_version: int
    genre_hash: str


def _reject_json_constant(token: str) -> Any:
    raise CorpusLabelingError(f"non-finite JSON constant not allowed: {token!r}")


def _is_valid_confidence(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return math.isfinite(fval) and 0.0 <= fval <= 1.0


def _validate_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CorpusLabelingError(f"{name} must be a non-empty string")
    return value.strip()


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CorpusLabelingError(f"{name} must be a positive integer")
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CorpusLabelingError(f"{name} must be a non-negative integer")
    return value


def _validate_safe_path(
    path: str | os.PathLike[str],
    *,
    name: str = "path",
    must_exist: bool = False,
    allow_dir: bool = False,
) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        raise CorpusLabelingError(f"{name} must be a filesystem path")
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip():
        raise CorpusLabelingError(f"{name} must be a non-empty filesystem path")
    if "\x00" in raw:
        raise CorpusLabelingError(f"{name} contains a null byte")
    if _URL_SCHEME_RE.match(raw.strip()):
        raise CorpusLabelingError(f"{name} must be a local path, not a URL")
    p = Path(raw)
    if p.is_symlink():
        raise CorpusLabelingError(f"{name} must not be a symlink")
    if allow_dir:
        if p.exists() and not p.is_dir():
            raise CorpusLabelingError(f"{name} must be a directory")
        if must_exist and not p.is_dir():
            raise CorpusLabelingError(f"{name} directory does not exist")
    else:
        if p.is_dir():
            raise CorpusLabelingError(f"{name} must not be a directory")
        if must_exist and not p.is_file():
            raise CorpusLabelingError(f"{name} file does not exist")
    return p


def _require_g01_gate(results_dir: str | os.PathLike[str]) -> None:
    rdir = _validate_safe_path(results_dir, name="results_dir", must_exist=False, allow_dir=True)
    gate_path = rdir / "G-01.md"
    if gate_path.is_symlink():
        raise CorpusLabelingError("G-01 gate file must not be a symlink")
    try:
        passed = gate_passed(gate_path)
    except (OSError, UnicodeDecodeError) as exc:
        raise CorpusLabelingError(f"failed to read G-01 gate file: {type(exc).__name__}") from exc
    if not passed:
        raise GateNotPassedError(
            "Gate G-01 has not passed; corpus-wide labeling is blocked by invariant I6"
        )


def _validate_genre_or_raise(genre: Any) -> dict[str, Any]:
    try:
        return validate_genre(genre)
    except GenreFileError as exc:
        raise CorpusLabelingError(f"invalid genre: {exc.field or 'unknown'}") from exc


def _validate_items(items: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    if items is None or isinstance(items, (str, bytes, Mapping)):
        raise CorpusLabelingError("items must be an iterable of item mappings")
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise CorpusLabelingError(f"items[{idx}] must be a mapping")
        sid = _validate_non_empty_str(item.get("sentence_id"), f"items[{idx}].sentence_id")
        if sid in seen_ids:
            raise CorpusLabelingError(f"duplicate sentence_id: {sid!r}")
        seen_ids.add(sid)
        doc_id = _validate_non_empty_str(item.get("doc_id"), f"items[{idx}].doc_id")
        text = item.get("text")
        if not isinstance(text, str):
            raise CorpusLabelingError(f"items[{idx}].text must be a string")
        raw_section = item.get("section_type")
        if raw_section is None or raw_section == "":
            section_type = "unknown"
        elif isinstance(raw_section, str):
            section_type = raw_section
        else:
            raise CorpusLabelingError(f"items[{idx}].section_type must be a string")
        normalized = dict(item)
        normalized["sentence_id"] = sid
        normalized["doc_id"] = doc_id
        normalized["section_type"] = section_type
        normalized["text"] = text
        validated.append(normalized)
    return tuple(validated)


def parse_label_and_confidence(
    raw: Mapping[str, Any] | str,
    allowed_labels: Iterable[str],
) -> tuple[str, float]:
    """Parse and validate a ``(label, confidence)`` pair from a mapping or JSON string."""
    if allowed_labels is None or isinstance(allowed_labels, (str, bytes)):
        raise CorpusLabelingError("allowed_labels must be an iterable of label strings")
    allowed = set()
    for lbl in allowed_labels:
        if not isinstance(lbl, str) or not lbl.strip():
            raise CorpusLabelingError("allowed_labels must contain non-empty strings")
        allowed.add(lbl)
    if not allowed:
        raise CorpusLabelingError("allowed_labels must not be empty")

    if isinstance(raw, str):
        try:
            parsed = json.loads(raw, parse_constant=_reject_json_constant)
        except CorpusLabelingError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise CorpusLabelingError("raw labeler output is not valid JSON") from exc
        if not isinstance(parsed, Mapping):
            raise CorpusLabelingError("raw labeler JSON must be an object")
        data: Mapping[str, Any] = parsed
    elif isinstance(raw, Mapping):
        data = raw
    else:
        raise CorpusLabelingError("raw labeler output must be a mapping or JSON object string")

    if "label" not in data or "confidence" not in data:
        raise CorpusLabelingError("labeler output must contain 'label' and 'confidence'")

    label = data["label"]
    if not isinstance(label, str) or label not in allowed:
        raise CorpusLabelingError("label is not in the allowed genre inventory")

    confidence = data["confidence"]
    if not _is_valid_confidence(confidence):
        raise CorpusLabelingError("confidence must be a finite float in [0.0, 1.0]")

    return label, float(confidence)


def _record_to_dict(rec: CorpusLabelRecord) -> dict[str, Any]:
    return {
        "confidence": rec.confidence,
        "doc_id": rec.doc_id,
        "genre_hash": rec.genre_hash,
        "genre_version": rec.genre_version,
        "label": rec.label,
        "model_version": rec.model_version,
        "order_index": rec.order_index,
        "pass_name": rec.pass_name,
        "prompt_hash": rec.prompt_hash,
        "prompt_version": rec.prompt_version,
        "section_type": rec.section_type,
        "sentence_id": rec.sentence_id,
    }


def _disagreement_to_dict(rec: DisagreementRecord) -> dict[str, Any]:
    return {
        "confidence_a": rec.confidence_a,
        "confidence_b": rec.confidence_b,
        "doc_id": rec.doc_id,
        "label_a": rec.label_a,
        "label_b": rec.label_b,
        "order_index_a": rec.order_index_a,
        "order_index_b": rec.order_index_b,
        "sentence_id": rec.sentence_id,
    }


def _ensure_trailing_newline(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb+") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                fh.write(b"\n")


def _record_from_dict(obj: Any, line_no: int) -> CorpusLabelRecord:
    if not isinstance(obj, Mapping):
        raise CorpusLabelingError(f"JSONL line {line_no} must be a JSON object")
    sid = _validate_non_empty_str(obj.get("sentence_id"), f"line {line_no}.sentence_id")
    doc_id = _validate_non_empty_str(obj.get("doc_id"), f"line {line_no}.doc_id")
    section_type = obj.get("section_type")
    if not isinstance(section_type, str):
        raise CorpusLabelingError(f"line {line_no}.section_type must be a string")
    label = _validate_non_empty_str(obj.get("label"), f"line {line_no}.label")
    conf = obj.get("confidence")
    if not _is_valid_confidence(conf):
        raise CorpusLabelingError(f"line {line_no}.confidence must be finite in [0.0, 1.0]")
    model_version = _validate_non_empty_str(
        obj.get("model_version"), f"line {line_no}.model_version"
    )
    genre_version = _validate_positive_int(
        obj.get("genre_version"), f"line {line_no}.genre_version"
    )
    genre_hash = _validate_non_empty_str(obj.get("genre_hash"), f"line {line_no}.genre_hash")
    prompt_version = _validate_positive_int(
        obj.get("prompt_version"), f"line {line_no}.prompt_version"
    )
    prompt_hash = _validate_non_empty_str(obj.get("prompt_hash"), f"line {line_no}.prompt_hash")
    pass_name = _validate_non_empty_str(obj.get("pass_name"), f"line {line_no}.pass_name")
    order_index = _validate_non_negative_int(
        obj.get("order_index"), f"line {line_no}.order_index"
    )
    return CorpusLabelRecord(
        sentence_id=sid,
        doc_id=doc_id,
        section_type=section_type,
        label=label,
        confidence=float(conf),
        model_version=model_version,
        genre_version=genre_version,
        genre_hash=genre_hash,
        prompt_version=prompt_version,
        prompt_hash=prompt_hash,
        pass_name=pass_name,
        order_index=order_index,
    )


def _iter_corpus_labels_stream(path: Path) -> Iterator[CorpusLabelRecord]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line, parse_constant=_reject_json_constant)
                except CorpusLabelingError:
                    raise
                except (ValueError, TypeError, RecursionError) as exc:
                    raise CorpusLabelingError(f"corrupt JSONL at line {line_no}") from exc
                yield _record_from_dict(parsed, line_no)
    except (OSError, UnicodeDecodeError) as exc:
        raise CorpusLabelingError(f"failed reading JSONL: {type(exc).__name__}") from exc


def iter_corpus_labels(path: str | os.PathLike[str]) -> Iterator[CorpusLabelRecord]:
    """Stream validated ``CorpusLabelRecord`` items line-by-line with O(1) memory."""
    safe_path = _validate_safe_path(path, name="labels_path", must_exist=True, allow_dir=False)
    return _iter_corpus_labels_stream(safe_path)


def verify_coverage(
    items: Iterable[Mapping[str, Any]],
    records: Iterable[CorpusLabelRecord],
    genre: Mapping[str, Any],
) -> CoverageReport:
    """Verify 100 % item coverage, in-inventory labels, and valid finite confidences."""
    valid_genre = _validate_genre_or_raise(genre)
    allowed = set(valid_labels(valid_genre))
    validated_items = _validate_items(items)
    item_ids = [it["sentence_id"] for it in validated_items]

    record_by_id: dict[str, CorpusLabelRecord] = {}
    invalid_label_ids: list[str] = []
    invalid_confidence_ids: list[str] = []

    for rec in records:
        if not isinstance(rec, CorpusLabelRecord):
            raise CorpusLabelingError("records must contain CorpusLabelRecord instances")
        sid = _validate_non_empty_str(rec.sentence_id, "record.sentence_id")
        if sid in record_by_id:
            raise CorpusLabelingError(f"duplicate sentence_id in records: {sid!r}")
        record_by_id[sid] = rec
        if not isinstance(rec.label, str) or rec.label not in allowed:
            invalid_label_ids.append(sid)
        if not _is_valid_confidence(rec.confidence):
            invalid_confidence_ids.append(sid)

    missing_ids = tuple(sid for sid in item_ids if sid not in record_by_id)
    total_items = len(item_ids)
    labelled_count = total_items - len(missing_ids)
    coverage_ratio = (labelled_count / total_items) if total_items > 0 else 1.0

    return CoverageReport(
        total_items=total_items,
        labelled_count=labelled_count,
        missing_ids=missing_ids,
        invalid_label_ids=tuple(invalid_label_ids),
        invalid_confidence_ids=tuple(invalid_confidence_ids),
        coverage_ratio=coverage_ratio,
        complete=len(missing_ids) == 0,
        all_in_inventory=len(invalid_label_ids) == 0,
    )


def label_corpus(
    items: Iterable[Mapping[str, Any]],
    genre: Mapping[str, Any],
    out_path: str | os.PathLike[str],
    *,
    labeler: Callable[[str], Mapping[str, Any] | str],
    model_version: str,
    pass_name: str = "pass_1",
    prompt_version: int = PROMPT_VERSION,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
    require_gate: bool = True,
) -> tuple[tuple[CorpusLabelRecord, ...], CoverageReport]:
    """Label every corpus sentence and stream privacy-safe JSONL records to ``out_path``."""
    if not isinstance(require_gate, bool):
        raise CorpusLabelingError("require_gate must be a bool")
    if require_gate:
        _require_g01_gate(results_dir)

    valid_genre = _validate_genre_or_raise(genre)
    vkey = version_key(valid_genre)
    allowed = tuple(valid_labels(valid_genre))
    clean_model = _validate_non_empty_str(model_version, "model_version")
    clean_pass = _validate_non_empty_str(pass_name, "pass_name")
    clean_prompt_version = _validate_positive_int(prompt_version, "prompt_version")
    if not callable(labeler):
        raise CorpusLabelingError("labeler must be callable")
    safe_out = _validate_safe_path(out_path, name="out_path", must_exist=False, allow_dir=False)
    validated_items = _validate_items(items)

    safe_out.parent.mkdir(parents=True, exist_ok=True)
    _ensure_trailing_newline(safe_out)

    records: list[CorpusLabelRecord] = []
    with open(safe_out, "a", encoding="utf-8") as fh:
        for order_index, item in enumerate(validated_items):
            prompt = build_prompt(item, valid_genre)
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            raw_reply = labeler(prompt)
            label, confidence = parse_label_and_confidence(raw_reply, allowed)
            rec = CorpusLabelRecord(
                sentence_id=item["sentence_id"],
                doc_id=item["doc_id"],
                section_type=item["section_type"],
                label=label,
                confidence=confidence,
                model_version=clean_model,
                genre_version=vkey["genre_version"],
                genre_hash=vkey["genre_hash"],
                prompt_version=clean_prompt_version,
                prompt_hash=prompt_hash,
                pass_name=clean_pass,
                order_index=order_index,
            )
            fh.write(
                json.dumps(
                    _record_to_dict(rec),
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            fh.flush()
            records.append(rec)

    records_tuple = tuple(records)
    coverage = verify_coverage(validated_items, records_tuple, valid_genre)
    return records_tuple, coverage


def different_order_indices(
    n: int,
    *,
    strategy: str = "reverse",
    seed: int = 0,
) -> tuple[int, ...]:
    """Return a deterministic permutation of ``0..n-1`` differing from identity for ``n >= 2``."""
    count = _validate_non_negative_int(n, "n")
    if strategy not in _VALID_STRATEGIES:
        raise CorpusLabelingError(f"unknown ordering strategy: {strategy!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise CorpusLabelingError("seed must be an integer (bool rejected)")

    if count == 0:
        return ()
    if count == 1:
        return (0,)
    if strategy == "reverse":
        return tuple(reversed(range(count)))

    indices = list(range(count))
    rng = random.Random(seed)
    rng.shuffle(indices)
    if indices == list(range(count)):
        indices[0], indices[1] = indices[1], indices[0]
    return tuple(indices)


def _build_consistency_report(
    validated_items: tuple[dict[str, Any], ...],
    pass_a_records: Iterable[CorpusLabelRecord],
    pass_b_records: Iterable[CorpusLabelRecord],
    genre: Mapping[str, Any],
    *,
    pass_a_order: tuple[int, ...] | None = None,
    pass_b_order: tuple[int, ...] | None = None,
    model_version: str | None = None,
) -> ConsistencyReport:
    vkey = version_key(genre)
    index_by_id = {it["sentence_id"]: idx for idx, it in enumerate(validated_items)}
    a_by_id: dict[str, CorpusLabelRecord] = {}
    for rec in pass_a_records:
        if rec.sentence_id in a_by_id:
            raise CorpusLabelingError(f"duplicate sentence_id in pass_a: {rec.sentence_id!r}")
        a_by_id[rec.sentence_id] = rec
    b_by_id: dict[str, CorpusLabelRecord] = {}
    for rec in pass_b_records:
        if rec.sentence_id in b_by_id:
            raise CorpusLabelingError(f"duplicate sentence_id in pass_b: {rec.sentence_id!r}")
        b_by_id[rec.sentence_id] = rec

    disagreements: list[DisagreementRecord] = []
    for item in validated_items:
        sid = item["sentence_id"]
        if sid not in a_by_id or sid not in b_by_id:
            raise CorpusLabelingError(f"missing sentence_id across passes: {sid!r}")
        ra = a_by_id[sid]
        rb = b_by_id[sid]
        if ra.label != rb.label:
            disagreements.append(
                DisagreementRecord(
                    sentence_id=sid,
                    doc_id=ra.doc_id,
                    label_a=ra.label,
                    confidence_a=ra.confidence,
                    order_index_a=ra.order_index,
                    label_b=rb.label,
                    confidence_b=rb.confidence,
                    order_index_b=rb.order_index,
                )
            )

    if pass_a_order is None:
        ordered_a = sorted(
            (a_by_id[it["sentence_id"]] for it in validated_items),
            key=lambda r: r.order_index,
        )
        pass_a_order = tuple(index_by_id[r.sentence_id] for r in ordered_a)
    if pass_b_order is None:
        ordered_b = sorted(
            (b_by_id[it["sentence_id"]] for it in validated_items),
            key=lambda r: r.order_index,
        )
        pass_b_order = tuple(index_by_id[r.sentence_id] for r in ordered_b)

    if model_version is None:
        first_a = next(iter(a_by_id.values()), None)
        model_version = first_a.model_version if first_a is not None else "unknown"

    total_items = len(validated_items)
    disagreed_count = len(disagreements)
    agreed_count = total_items - disagreed_count
    agreement_rate = (agreed_count / total_items) if total_items > 0 else 1.0

    return ConsistencyReport(
        total_items=total_items,
        agreed_count=agreed_count,
        disagreed_count=disagreed_count,
        agreement_rate=agreement_rate,
        pass_a_order=pass_a_order,
        pass_b_order=pass_b_order,
        disagreements=tuple(disagreements),
        model_version=model_version,
        genre_version=vkey["genre_version"],
        genre_hash=vkey["genre_hash"],
    )


def run_consistency_pass(
    items: Iterable[Mapping[str, Any]],
    genre: Mapping[str, Any],
    *,
    labeler: Callable[[str], Mapping[str, Any] | str],
    model_version: str,
    out_dir: str | os.PathLike[str],
    strategy: str = "reverse",
    seed: int = 0,
    prompt_version: int = PROMPT_VERSION,
    results_dir: str | os.PathLike[str] = DEFAULT_RESULTS_DIR,
    require_gate: bool = True,
) -> ConsistencyReport:
    """Label items in two deterministic orders and write per-sentence disagreements JSONL."""
    if not isinstance(require_gate, bool):
        raise CorpusLabelingError("require_gate must be a bool")
    if require_gate:
        _require_g01_gate(results_dir)

    valid_genre = _validate_genre_or_raise(genre)
    clean_model = _validate_non_empty_str(model_version, "model_version")
    clean_prompt_version = _validate_positive_int(prompt_version, "prompt_version")
    if not callable(labeler):
        raise CorpusLabelingError("labeler must be callable")
    safe_dir = _validate_safe_path(out_dir, name="out_dir", must_exist=False, allow_dir=True)
    validated_items = _validate_items(items)

    pass_a_order = tuple(range(len(validated_items)))
    pass_b_order = different_order_indices(len(validated_items), strategy=strategy, seed=seed)
    pass_b_items = tuple(validated_items[i] for i in pass_b_order)

    safe_dir.mkdir(parents=True, exist_ok=True)
    pass_a_path = _validate_safe_path(safe_dir / "pass_a.jsonl", name="pass_a_path")
    pass_b_path = _validate_safe_path(safe_dir / "pass_b.jsonl", name="pass_b_path")
    disagreements_path = _validate_safe_path(
        safe_dir / "disagreements.jsonl", name="disagreements_path"
    )

    pass_a_records, _ = label_corpus(
        validated_items,
        valid_genre,
        pass_a_path,
        labeler=labeler,
        model_version=clean_model,
        pass_name="pass_a",
        prompt_version=clean_prompt_version,
        results_dir=results_dir,
        require_gate=False,
    )
    pass_b_records, _ = label_corpus(
        pass_b_items,
        valid_genre,
        pass_b_path,
        labeler=labeler,
        model_version=clean_model,
        pass_name="pass_b",
        prompt_version=clean_prompt_version,
        results_dir=results_dir,
        require_gate=False,
    )

    report = _build_consistency_report(
        validated_items,
        pass_a_records,
        pass_b_records,
        valid_genre,
        pass_a_order=pass_a_order,
        pass_b_order=pass_b_order,
        model_version=clean_model,
    )

    with open(disagreements_path, "w", encoding="utf-8") as fh:
        for rec in report.disagreements:
            fh.write(
                json.dumps(
                    _disagreement_to_dict(rec),
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            fh.flush()

    return report


def coverage_to_dict(report: CoverageReport) -> dict[str, Any]:
    """Serialize ``CoverageReport`` to a deterministic, privacy-safe dict."""
    if not isinstance(report, CoverageReport):
        raise CorpusLabelingError("report must be a CoverageReport")
    return {
        "all_in_inventory": report.all_in_inventory,
        "complete": report.complete,
        "coverage_ratio": report.coverage_ratio,
        "invalid_confidence_ids": list(report.invalid_confidence_ids),
        "invalid_label_ids": list(report.invalid_label_ids),
        "labelled_count": report.labelled_count,
        "missing_ids": list(report.missing_ids),
        "total_items": report.total_items,
    }


def consistency_to_dict(report: ConsistencyReport) -> dict[str, Any]:
    """Serialize ``ConsistencyReport`` to a deterministic, privacy-safe dict."""
    if not isinstance(report, ConsistencyReport):
        raise CorpusLabelingError("report must be a ConsistencyReport")
    return {
        "agreed_count": report.agreed_count,
        "agreement_rate": report.agreement_rate,
        "disagreed_count": report.disagreed_count,
        "disagreements": [_disagreement_to_dict(d) for d in report.disagreements],
        "genre_hash": report.genre_hash,
        "genre_version": report.genre_version,
        "model_version": report.model_version,
        "pass_a_order": list(report.pass_a_order),
        "pass_b_order": list(report.pass_b_order),
        "total_items": report.total_items,
    }


def _read_items_jsonl(path: str | os.PathLike[str]) -> tuple[dict[str, Any], ...]:
    safe_path = _validate_safe_path(path, name="items_path", must_exist=True, allow_dir=False)
    raw_items: list[dict[str, Any]] = []
    try:
        with open(safe_path, "r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line, parse_constant=_reject_json_constant)
                except CorpusLabelingError:
                    raise
                except (ValueError, TypeError, RecursionError) as exc:
                    raise CorpusLabelingError(f"corrupt items JSONL at line {line_no}") from exc
                if not isinstance(parsed, dict):
                    raise CorpusLabelingError(f"items JSONL line {line_no} must be a JSON object")
                raw_items.append(parsed)
    except (OSError, UnicodeDecodeError) as exc:
        raise CorpusLabelingError(f"failed reading items JSONL: {type(exc).__name__}") from exc
    return _validate_items(raw_items)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.corpus_labeling")
    parser.add_argument("--genre", required=True, help="path to genre JSON file")
    parser.add_argument("--items", required=True, help="path to corpus items JSONL")
    parser.add_argument("--labels", required=True, help="path to corpus labels JSONL")
    parser.add_argument("--pass-b", dest="pass_b", help="optional pass B labels JSONL")
    parser.add_argument("--json", dest="as_json", action="store_true", help="emit JSON output")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    try:
        genre_path = _validate_safe_path(
            args.genre, name="genre_path", must_exist=True, allow_dir=False
        )
        genre = load_genre(genre_path)
        items = _read_items_jsonl(args.items)
        labels = tuple(iter_corpus_labels(args.labels))
        coverage = verify_coverage(items, labels, genre)

        payload: dict[str, Any] = {"coverage": coverage_to_dict(coverage)}
        pass_b_ok = True
        consistency: ConsistencyReport | None = None
        if args.pass_b is not None:
            pass_b_labels = tuple(iter_corpus_labels(args.pass_b))
            cov_b = verify_coverage(items, pass_b_labels, genre)
            pass_b_ok = (
                cov_b.complete
                and cov_b.all_in_inventory
                and not cov_b.invalid_confidence_ids
            )
            if coverage.complete and cov_b.complete:
                consistency = _build_consistency_report(items, labels, pass_b_labels, genre)
                payload["consistency"] = consistency_to_dict(consistency)
            else:
                payload["pass_b_coverage"] = coverage_to_dict(cov_b)
    except (CorpusLabelingError, GenreFileError, OSError, UnicodeDecodeError) as exc:
        print(f"error: {type(exc).__name__}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False))
    else:
        print(
            f"coverage: {coverage.labelled_count}/{coverage.total_items} "
            f"({coverage.coverage_ratio:.4f}), complete={coverage.complete}, "
            f"all_in_inventory={coverage.all_in_inventory}"
        )
        if consistency is not None:
            print(
                f"consistency: agreed={consistency.agreed_count}/{consistency.total_items} "
                f"({consistency.agreement_rate:.4f}), disagreed={consistency.disagreed_count}"
            )

    ok = (
        coverage.complete
        and coverage.all_in_inventory
        and not coverage.invalid_confidence_ids
        and pass_b_ok
    )
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
