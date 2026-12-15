"""Deterministic document-level fine-tuning dataset builder (FT-01).

Builds ``train.jsonl``, ``eval.jsonl``, and ``manifest.json`` from corpus
examples plus ``EditLogStore`` training pairs (``editlog.pairs.iter_training_pairs``),
strictly excluding rejections (``editlog.pairs.iter_negatives``, EL-05) and
enforcing zero document overlap between train and eval splits.

Design invariants:
- I5: expert actions only; edit-log pairs reflect accepted/edited text only.
- I6: gated behind ``G-10`` by default (``require_gate=True``) via
  ``analysis.signal_gates.gate_passed``; refuses before touching disk.
- I8: zero aggregate or combined quality scores anywhere.
- I9: stdlib + local modules only; zero network calls.

Connections / scale:
- Consumes ``editlog.pairs.iter_training_pairs`` / ``iter_negatives``
  (EL-04/EL-05) and ``analysis.signal_gates.gate_passed`` (SF-04).
- Unwired in live product code by design until FT-02 (LoRA training job),
  FT-03 (leakage test), and gate G-10 pass.
- Streams edit-log entries and corpus examples; holds only unique document IDs
  in memory for split assignment (bounded by document count, not corpus text).
  Single-use corpus iterators are staged to a private ``0o600`` temp file and
  removed before return.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from editlog.pairs import TrainingPair, iter_negatives, iter_training_pairs

G10_GATE = "G-10"
SPLIT_TRAIN = "train"
SPLIT_EVAL = "eval"
VALID_SPLITS = (SPLIT_TRAIN, SPLIT_EVAL)
SOURCE_CORPUS = "corpus"
SOURCE_EDIT_LOG = "edit_log"


class GateNotPassedError(RuntimeError):
    """Raised when ``require_gate=True`` and gate ``G-10`` has not passed."""


@dataclass(frozen=True)
class CorpusExample:
    document_id: str
    genre: str
    section_type: str
    move: str
    prompt: str
    completion: str
    source_id: str = ""

    def __post_init__(self) -> None:
        _validate_document_id(self.document_id, label="CorpusExample.document_id")
        for field_name in ("genre", "section_type", "move", "prompt", "completion", "source_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise TypeError(f"CorpusExample.{field_name} must be a str")


@dataclass(frozen=True)
class DatasetRecord:
    split: str
    source: str
    document_id: str
    genre: str
    section_type: str
    move: str
    prompt: str
    completion: str
    metadata: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "source": self.source,
            "document_id": self.document_id,
            "genre": self.genre,
            "section_type": self.section_type,
            "move": self.move,
            "prompt": self.prompt,
            "completion": self.completion,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class SplitSummary:
    train_documents: tuple[str, ...]
    eval_documents: tuple[str, ...]
    train_corpus_count: int
    eval_corpus_count: int
    train_edit_log_count: int
    eval_edit_log_count: int
    excluded_rejects: int
    seed: int
    eval_fraction: float
    train_sha256: str
    eval_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_documents": list(self.train_documents),
            "eval_documents": list(self.eval_documents),
            "train_corpus_count": self.train_corpus_count,
            "eval_corpus_count": self.eval_corpus_count,
            "train_edit_log_count": self.train_edit_log_count,
            "eval_edit_log_count": self.eval_edit_log_count,
            "excluded_rejects": self.excluded_rejects,
            "seed": self.seed,
            "eval_fraction": self.eval_fraction,
            "train_sha256": self.train_sha256,
            "eval_sha256": self.eval_sha256,
        }


def _validate_document_id(value: Any, *, label: str = "document_id") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str")
    if not value.strip():
        raise ValueError(f"{label} must be a non-empty str")
    return value


def _validate_eval_fraction(eval_fraction: Any) -> float:
    if isinstance(eval_fraction, bool) or not isinstance(eval_fraction, (int, float)):
        raise TypeError("eval_fraction must be a float or int (not bool)")
    fraction = float(eval_fraction)
    if not math.isfinite(fraction) or not (0.0 <= fraction < 1.0):
        raise ValueError("eval_fraction must be finite and in [0.0, 1.0)")
    return fraction


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int (not bool)")
    return seed


def _validate_existing_splits(existing_splits: Mapping[str, str] | None) -> dict[str, str]:
    if existing_splits is None:
        return {}
    if not isinstance(existing_splits, Mapping):
        raise TypeError("existing_splits must be a Mapping or None")
    validated: dict[str, str] = {}
    for doc_id, split in existing_splits.items():
        _validate_document_id(doc_id, label="existing_splits key")
        if not isinstance(split, str):
            raise TypeError(f"existing_splits[{doc_id!r}] must be a str")
        if split not in VALID_SPLITS:
            raise ValueError(
                f"existing_splits[{doc_id!r}] must be one of {VALID_SPLITS}, got {split!r}"
            )
        validated[doc_id] = split
    return validated


def assign_document_splits(
    document_ids: Iterable[str],
    *,
    eval_fraction: float = 0.2,
    seed: int = 0,
    existing_splits: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Deterministically assign each unique document_id to ``train`` or ``eval``.

    Preserves ``existing_splits`` verbatim and splits remaining sorted unique
    document IDs using ``random.Random(seed)`` so no document appears in both
    splits.
    """
    fraction = _validate_eval_fraction(eval_fraction)
    validated_seed = _validate_seed(seed)
    splits = _validate_existing_splits(existing_splits)

    remaining_set: set[str] = set()
    for doc_id in document_ids:
        _validate_document_id(doc_id)
        if doc_id not in splits:
            remaining_set.add(doc_id)

    remaining = sorted(remaining_set)
    rng = random.Random(validated_seed)
    rng.shuffle(remaining)

    if fraction == 0.0 or len(remaining) <= 1:
        eval_count = 0
    else:
        eval_count = min(len(remaining) - 1, round(len(remaining) * fraction))

    for idx, doc_id in enumerate(remaining):
        splits[doc_id] = SPLIT_EVAL if idx < eval_count else SPLIT_TRAIN

    return splits


def _resolve_pair_document_id(
    pair: TrainingPair,
    entry_document_ids: Mapping[int, str] | Callable[[TrainingPair], str] | None,
) -> str:
    if entry_document_ids is None:
        raise ValueError(
            f"missing document_id for edit-log entry {pair.entry_id}: "
            "entry_document_ids is required when edit_log_store contains training pairs"
        )
    if callable(entry_document_ids):
        raw_doc_id = entry_document_ids(pair)
    elif isinstance(entry_document_ids, Mapping):
        raw_doc_id = entry_document_ids.get(pair.entry_id)
    else:
        raise TypeError("entry_document_ids must be a Mapping, callable, or None")

    if not isinstance(raw_doc_id, str) or not raw_doc_id.strip():
        raise ValueError(
            f"edit-log entry {pair.entry_id} resolved to missing/empty document_id: {raw_doc_id!r}"
        )
    return raw_doc_id


def _corpus_to_record(example: CorpusExample, split: str) -> DatasetRecord:
    return DatasetRecord(
        split=split,
        source=SOURCE_CORPUS,
        document_id=example.document_id,
        genre=example.genre,
        section_type=example.section_type,
        move=example.move,
        prompt=example.prompt,
        completion=example.completion,
        metadata={"source_id": example.source_id},
    )


def _pair_to_record(pair: TrainingPair, document_id: str, split: str) -> DatasetRecord:
    return DatasetRecord(
        split=split,
        source=SOURCE_EDIT_LOG,
        document_id=document_id,
        genre=pair.genre,
        section_type=pair.section_type,
        move=pair.move,
        prompt=pair.original_text,
        completion=pair.after,
        metadata={
            "entry_id": pair.entry_id,
            "action": pair.action,
            "before": pair.before,
            "generation_run_id": pair.generation_run_id,
            "panel_values": pair.panel_values,
        },
    )


def _stage_corpus_iterator(
    corpus_examples: Iterable[CorpusExample],
) -> tuple[set[str], str]:
    """Validate and stage a single-use corpus iterator to a 0o600 temp JSONL file."""
    doc_ids: set[str] = set()
    fd, tmp_path = tempfile.mkstemp(prefix=".ft01-corpus-stage-", suffix=".jsonl")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            for item in corpus_examples:
                if not isinstance(item, CorpusExample):
                    raise TypeError(f"expected CorpusExample, got {type(item).__name__}")
                doc_ids.add(item.document_id)
                payload = {
                    "document_id": item.document_id,
                    "genre": item.genre,
                    "section_type": item.section_type,
                    "move": item.move,
                    "prompt": item.prompt,
                    "completion": item.completion,
                    "source_id": item.source_id,
                }
                fh.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    except BaseException:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise
    return doc_ids, tmp_path


def _iter_staged_corpus(stage_path: str) -> Iterable[CorpusExample]:
    with open(stage_path, encoding="utf-8") as fh:
        for line in fh:
            yield CorpusExample(**json.loads(line))


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    fd, tmp_path = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(
                json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
                + "\n"
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise


def build_finetune_dataset(
    *,
    corpus_examples: Iterable[CorpusExample],
    out_dir: Path,
    edit_log_store: Any | None = None,
    entry_document_ids: Mapping[int, str] | Callable[[TrainingPair], str] | None = None,
    eval_fraction: float = 0.2,
    seed: int = 0,
    existing_splits: Mapping[str, str] | None = None,
    results_dir: Path | None = None,
    require_gate: bool = True,
) -> SplitSummary:
    """Build deterministic document-split train/eval JSONL files and manifest.

    Refuses before creating or writing any file when ``require_gate=True`` and
    gate ``G-10`` does not read ``passed`` in ``results_dir``.
    """
    if not isinstance(require_gate, bool):
        raise TypeError("require_gate must be a bool")

    resolved_results_dir = DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir)
    if require_gate and not gate_passed(resolved_results_dir / f"{G10_GATE}.md"):
        raise GateNotPassedError(
            f"gate {G10_GATE} has not passed in {resolved_results_dir}; "
            "fine-tuning dataset build is gated off (invariant I6)"
        )

    fraction = _validate_eval_fraction(eval_fraction)
    validated_seed = _validate_seed(seed)
    _validate_existing_splits(existing_splits)
    if (
        entry_document_ids is not None
        and not callable(entry_document_ids)
        and not isinstance(entry_document_ids, Mapping)
    ):
        raise TypeError("entry_document_ids must be a Mapping, callable, or None")

    stage_path: str | None = None
    tmp_train_path: str | None = None
    tmp_eval_path: str | None = None
    try:
        # Pass 1: collect unique document IDs across corpus and edit-log pairs.
        observed_doc_ids: set[str] = set()
        if isinstance(corpus_examples, Sequence):
            for item in corpus_examples:
                if not isinstance(item, CorpusExample):
                    raise TypeError(f"expected CorpusExample, got {type(item).__name__}")
                observed_doc_ids.add(item.document_id)
        else:
            corpus_doc_ids, stage_path = _stage_corpus_iterator(corpus_examples)
            observed_doc_ids.update(corpus_doc_ids)

        excluded_rejects = 0
        if edit_log_store is not None:
            for pair in iter_training_pairs(edit_log_store):
                doc_id = _resolve_pair_document_id(pair, entry_document_ids)
                observed_doc_ids.add(doc_id)
            for _ in iter_negatives(edit_log_store):
                excluded_rejects += 1

        splits = assign_document_splits(
            observed_doc_ids,
            eval_fraction=fraction,
            seed=validated_seed,
            existing_splits=existing_splits,
        )

        # Pass 2: stream records into atomic 0o600 temp files.
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        train_fd, tmp_train_path = tempfile.mkstemp(prefix=".train-", suffix=".tmp", dir=out_path)
        try:
            os.fchmod(train_fd, 0o600)
            train_ctx = os.fdopen(train_fd, "w", encoding="utf-8", newline="\n")
        except BaseException:
            os.close(train_fd)
            raise

        with train_ctx as train_fh:
            eval_fd, tmp_eval_path = tempfile.mkstemp(prefix=".eval-", suffix=".tmp", dir=out_path)
            try:
                os.fchmod(eval_fd, 0o600)
                eval_ctx = os.fdopen(eval_fd, "w", encoding="utf-8", newline="\n")
            except BaseException:
                os.close(eval_fd)
                raise

            train_hasher = hashlib.sha256()
            eval_hasher = hashlib.sha256()
            train_corpus_count = 0
            eval_corpus_count = 0
            train_edit_log_count = 0
            eval_edit_log_count = 0

            with eval_ctx as eval_fh:
                def _emit(record: DatasetRecord) -> None:
                    line = (
                        json.dumps(
                            record.to_dict(),
                            ensure_ascii=False,
                            allow_nan=False,
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    encoded = line.encode("utf-8")
                    if record.split == SPLIT_TRAIN:
                        train_fh.write(line)
                        train_hasher.update(encoded)
                    else:
                        eval_fh.write(line)
                        eval_hasher.update(encoded)

                corpus_iter: Iterable[CorpusExample] = (
                    _iter_staged_corpus(stage_path) if stage_path is not None else corpus_examples
                )
                for item in corpus_iter:
                    split = splits[item.document_id]
                    _emit(_corpus_to_record(item, split))
                    if split == SPLIT_TRAIN:
                        train_corpus_count += 1
                    else:
                        eval_corpus_count += 1

                if edit_log_store is not None:
                    for pair in iter_training_pairs(edit_log_store):
                        doc_id = _resolve_pair_document_id(pair, entry_document_ids)
                        split = splits[doc_id]
                        _emit(_pair_to_record(pair, doc_id, split))
                        if split == SPLIT_TRAIN:
                            train_edit_log_count += 1
                        else:
                            eval_edit_log_count += 1

                train_fh.flush()
                os.fsync(train_fh.fileno())
                eval_fh.flush()
                os.fsync(eval_fh.fileno())

        train_docs = tuple(sorted(d for d in observed_doc_ids if splits[d] == SPLIT_TRAIN))
        eval_docs = tuple(sorted(d for d in observed_doc_ids if splits[d] == SPLIT_EVAL))

        summary = SplitSummary(
            train_documents=train_docs,
            eval_documents=eval_docs,
            train_corpus_count=train_corpus_count,
            eval_corpus_count=eval_corpus_count,
            train_edit_log_count=train_edit_log_count,
            eval_edit_log_count=eval_edit_log_count,
            excluded_rejects=excluded_rejects,
            seed=validated_seed,
            eval_fraction=fraction,
            train_sha256=train_hasher.hexdigest(),
            eval_sha256=eval_hasher.hexdigest(),
        )

        os.replace(tmp_train_path, out_path / "train.jsonl")
        tmp_train_path = None
        os.replace(tmp_eval_path, out_path / "eval.jsonl")
        tmp_eval_path = None
        _write_atomic_json(out_path / "manifest.json", summary.to_dict())
        return summary
    except BaseException:
        for leftover in (tmp_train_path, tmp_eval_path):
            if leftover is not None:
                try:
                    os.unlink(leftover)
                except FileNotFoundError:
                    pass
        raise
    finally:
        if stage_path is not None:
            try:
                os.unlink(stage_path)
            except FileNotFoundError:
                pass
