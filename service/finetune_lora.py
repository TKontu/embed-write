"""Pinned-configuration local LoRA fine-tuning job runner (FT-02, gate G-10).

Orchestrates Stage 2 LoRA fine-tuning over an FT-01 dataset manifest
(``service/finetune_dataset.py``) with pinned local base-model digests,
pluggable local trainer backends, atomic ``0o600`` run artifacts, and an
optional post-training FT-03 verbatim-leakage audit hook
(``service/finetune_leakage.py``).

Design invariants:
- I5: training produces adapter artifacts and manifests only; no edit or draft
  is ever applied or finalized automatically.
- I6: gated behind ``G-10`` by default (``require_gate=True``) via
  ``analysis.signal_gates.gate_passed``; refuses before creating any output
  directory, writing any file, or invoking any trainer backend.
- I8: records per-epoch losses, counts, and digests only; zero aggregate or
  combined quality scores anywhere.
- I9: 100% stdlib + local project modules at import time; rejects remote/URL
  paths; zero network calls.

Connections / scale:
- Consumes ``service/finetune_dataset.py`` manifest format (``FT-01``),
  ``service/finetune_leakage.py`` verbatim-overlap detector (``FT-03``), and
  ``analysis/signal_gates.py`` (``SF-04``).
- Unwired in live product/editor/CLI paths by design until ``FT-04`` (adapter
  versioning & rollback) and gate ``G-10`` pass.
- Streams files in fixed 64 KiB chunks when hashing ``train.jsonl``,
  ``eval.jsonl``, local base model weights, and generated adapter artifacts
  (O(1) memory per file).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from service.finetune_dataset import G10_GATE, GateNotPassedError
from service.finetune_leakage import (
    LeakageConfig,
    audit_candidates,
    build_training_index_from_jsonl,
)

CHUNK_SIZE = 65536
CONFIG_FILENAME = "lora_config.json"
MANIFEST_FILENAME = "run_manifest.json"
OPTIONAL_TRAINER_MODULES = ("torch", "transformers", "peft")

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


class DigestMismatchError(ValueError):
    """Raised when a pinned SHA-256 digest does not match the local file or directory."""


class TrainerUnavailableError(RuntimeError):
    """Raised when ``backend=None`` and ``dry_run=False`` without an available local ML trainer."""


def _validate_local_path(value: Path | str, *, label: str) -> Path:
    if isinstance(value, Path):
        raw = str(value)
    elif isinstance(value, str):
        raw = value
    else:
        raise TypeError(f"{label} must be a Path or str, got {type(value).__name__}")
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{label} must be a non-empty local path")
    if _URI_SCHEME_RE.match(stripped) or stripped.startswith("//"):
        raise ValueError(
            f"{label} must be a local filesystem path, not a URL or remote path: {raw!r} (invariant I9)"
        )
    return Path(raw)


def _validate_sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ValueError(f"{label} must be a 64-character hex SHA-256 digest, got {value!r}")
    return value.lower()


def _validate_positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int (not bool), got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{label} must be >= 1, got {value!r}")
    return value


def _validate_non_negative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int (not bool), got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be >= 0, got {value!r}")
    return value


def _validate_positive_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a float or int (not bool), got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{label} must be finite and > 0, got {value!r}")
    return fval


def _validate_finite_float(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a float or int (not bool), got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return fval


def _validate_bool(value: Any, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{label} must be a bool, got {type(value).__name__}")
    return value


def _validate_non_empty_str(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{label} must be a non-empty str")
    return value


def _validate_target_modules(value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("target_modules must be a non-empty sequence of str (not a bare str)")
    modules = tuple(value)
    if not modules:
        raise ValueError("target_modules must not be empty")
    seen: set[str] = set()
    for mod in modules:
        _validate_non_empty_str(mod, label="target_modules entry")
        if mod in seen:
            raise ValueError(f"target_modules contains duplicate entry: {mod!r}")
        seen.add(mod)
    return modules


def sha256_file(path: Path, *, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute lowercase SHA-256 hex digest of a file by streaming fixed chunks."""
    _validate_positive_int(chunk_size, label="chunk_size")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def hash_model_path(path: Path | str, *, chunk_size: int = CHUNK_SIZE) -> str:
    """Compute a deterministic streaming SHA-256 digest for a local model file or directory.

    For a single regular file, returns its raw SHA-256 digest. For a directory,
    walks all regular files sorted by POSIX relative path, stream-hashes each
    file, and returns the SHA-256 of the canonical ``relative_path\\0digest\\n``
    manifest. Rejects empty directories and symlinks escaping the root.
    """
    local_path = _validate_local_path(path, label="base_model_path")
    if not local_path.exists():
        raise FileNotFoundError(f"base_model_path does not exist: {local_path}")
    if local_path.is_file():
        return sha256_file(local_path, chunk_size=chunk_size)
    if not local_path.is_dir():
        raise ValueError(f"base_model_path must be a regular file or directory: {local_path}")

    root_resolved = local_path.resolve()
    rel_files: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(local_path):
        dirnames.sort()
        filenames.sort()
        cur_dir = Path(dirpath)
        for name in filenames:
            candidate = cur_dir / name
            resolved = candidate.resolve()
            try:
                resolved.relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(
                    f"model directory entry escapes root via symlink: {candidate}"
                ) from exc
            if candidate.is_file():
                rel_posix = candidate.relative_to(local_path).as_posix()
                rel_files.append((rel_posix, candidate))

    if not rel_files:
        raise ValueError(f"base_model_path directory contains no regular files: {local_path}")

    rel_files.sort(key=lambda item: item[0])
    outer = hashlib.sha256()
    for rel_posix, file_path in rel_files:
        file_digest = sha256_file(file_path, chunk_size=chunk_size)
        outer.update(f"{rel_posix}\0{file_digest}\n".encode("utf-8"))
    return outer.hexdigest()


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


@dataclass(frozen=True)
class LoRAConfig:
    """Frozen, validated pinned configuration for an FT-02 LoRA training job."""

    base_model_id: str
    base_model_path: Path | str
    base_model_sha256: str
    dataset_manifest_path: Path | str
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_len: int = 2048
    seed: int = 0
    bf16: bool = True
    fp16: bool = False
    require_gate: bool = True
    results_dir: Path | str = DEFAULT_RESULTS_DIR
    run_leakage_check: bool = True

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.base_model_id, label="base_model_id")
        model_path = _validate_local_path(self.base_model_path, label="base_model_path")
        object.__setattr__(self, "base_model_path", model_path)

        normalized_sha = _validate_sha256(self.base_model_sha256, label="base_model_sha256")
        object.__setattr__(self, "base_model_sha256", normalized_sha)

        manifest_path = _validate_local_path(
            self.dataset_manifest_path, label="dataset_manifest_path"
        )
        object.__setattr__(self, "dataset_manifest_path", manifest_path)

        _validate_positive_int(self.rank, label="rank")
        alpha_val = _validate_positive_float(self.alpha, label="alpha")
        object.__setattr__(self, "alpha", alpha_val)

        dropout_val = _validate_finite_float(self.dropout, label="dropout")
        if not (0.0 <= dropout_val < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout!r}")
        object.__setattr__(self, "dropout", dropout_val)

        modules = _validate_target_modules(self.target_modules)
        object.__setattr__(self, "target_modules", modules)

        lr_val = _validate_positive_float(self.learning_rate, label="learning_rate")
        object.__setattr__(self, "learning_rate", lr_val)

        _validate_positive_int(self.num_epochs, label="num_epochs")
        _validate_positive_int(self.batch_size, label="batch_size")
        _validate_positive_int(
            self.gradient_accumulation_steps, label="gradient_accumulation_steps"
        )
        _validate_positive_int(self.max_seq_len, label="max_seq_len")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an int (not bool), got {type(self.seed).__name__}")

        _validate_bool(self.bf16, label="bf16")
        _validate_bool(self.fp16, label="fp16")
        if self.bf16 and self.fp16:
            raise ValueError("bf16 and fp16 cannot both be True simultaneously")

        _validate_bool(self.require_gate, label="require_gate")
        res_dir = _validate_local_path(self.results_dir, label="results_dir")
        object.__setattr__(self, "results_dir", res_dir)
        _validate_bool(self.run_leakage_check, label="run_leakage_check")

    def pinned_dict(self) -> dict[str, Any]:
        """Canonical hyperparameter dictionary used for deterministic ``config_sha256``."""
        return {
            "base_model_id": self.base_model_id,
            "base_model_sha256": self.base_model_sha256,
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "target_modules": list(self.target_modules),
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "max_seq_len": self.max_seq_len,
            "seed": self.seed,
            "bf16": self.bf16,
            "fp16": self.fp16,
            "run_leakage_check": self.run_leakage_check,
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.pinned_dict()
        data.update(
            {
                "base_model_path": str(self.base_model_path),
                "dataset_manifest_path": str(self.dataset_manifest_path),
                "require_gate": self.require_gate,
                "results_dir": str(self.results_dir),
            }
        )
        return data


def compute_config_sha256(config: LoRAConfig) -> str:
    """Return deterministic SHA-256 hex digest of ``config.pinned_dict()``."""
    if not isinstance(config, LoRAConfig):
        raise TypeError(f"config must be LoRAConfig, got {type(config).__name__}")
    canonical = json.dumps(
        config.pinned_dict(),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class DatasetManifestSummary:
    """Validated, privacy-safe summary of an FT-01 dataset manifest."""

    manifest_path: Path
    train_path: Path
    eval_path: Path
    train_sha256: str
    eval_sha256: str
    train_record_count: int
    eval_record_count: int
    train_document_count: int
    eval_document_count: int
    excluded_rejects: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_path": str(self.manifest_path),
            "train_path": str(self.train_path),
            "eval_path": str(self.eval_path),
            "train_sha256": self.train_sha256,
            "eval_sha256": self.eval_sha256,
            "train_record_count": self.train_record_count,
            "eval_record_count": self.eval_record_count,
            "train_document_count": self.train_document_count,
            "eval_document_count": self.eval_document_count,
            "excluded_rejects": self.excluded_rejects,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class EpochMetric:
    """Per-epoch training/evaluation loss record (no combined quality score, I8)."""

    epoch: int
    train_loss: float
    eval_loss: float | None = None
    steps: int | None = None

    def __post_init__(self) -> None:
        _validate_positive_int(self.epoch, label="EpochMetric.epoch")
        tl = _validate_finite_float(self.train_loss, label="EpochMetric.train_loss")
        object.__setattr__(self, "train_loss", tl)
        if self.eval_loss is not None:
            el = _validate_finite_float(self.eval_loss, label="EpochMetric.eval_loss")
            object.__setattr__(self, "eval_loss", el)
        if self.steps is not None:
            _validate_positive_int(self.steps, label="EpochMetric.steps")

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "eval_loss": self.eval_loss,
            "steps": self.steps,
        }


@dataclass(frozen=True)
class AdapterArtifact:
    """Digest and size of a single persisted adapter file."""

    relative_path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.relative_path, label="AdapterArtifact.relative_path")
        if self.relative_path.startswith("/") or ".." in Path(self.relative_path).parts:
            raise ValueError(f"invalid adapter relative_path: {self.relative_path!r}")
        normalized = _validate_sha256(self.sha256, label="AdapterArtifact.sha256")
        object.__setattr__(self, "sha256", normalized)
        _validate_non_negative_int(self.size_bytes, label="AdapterArtifact.size_bytes")

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class TrainerResult:
    """Structured result returned by a local ``LoraTrainerBackend``."""

    adapter_dir: Path | str
    epoch_metrics: tuple[EpochMetric, ...]
    backend_name: str
    backend_version: str = ""

    def __post_init__(self) -> None:
        adapter_path = _validate_local_path(self.adapter_dir, label="TrainerResult.adapter_dir")
        object.__setattr__(self, "adapter_dir", adapter_path)
        _validate_non_empty_str(self.backend_name, label="TrainerResult.backend_name")
        if not isinstance(self.backend_version, str):
            raise TypeError("TrainerResult.backend_version must be a str")
        if not isinstance(self.epoch_metrics, Sequence) or isinstance(
            self.epoch_metrics, (str, bytes)
        ):
            raise TypeError("TrainerResult.epoch_metrics must be a sequence of EpochMetric")
        metrics_tuple = tuple(self.epoch_metrics)
        for m in metrics_tuple:
            if not isinstance(m, EpochMetric):
                raise TypeError(
                    f"TrainerResult.epoch_metrics entries must be EpochMetric, got {type(m).__name__}"
                )
        object.__setattr__(self, "epoch_metrics", metrics_tuple)


@dataclass(frozen=True)
class LoRAJobPlan:
    """Immutable, pre-validated execution plan produced by ``prepare_lora_job``."""

    job_id: str
    config: LoRAConfig
    config_sha256: str
    output_dir: Path
    dataset: DatasetManifestSummary
    base_model_sha256: str
    gate_id: str
    gate_checked: bool
    gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "config_sha256": self.config_sha256,
            "output_dir": str(self.output_dir),
            "base_model_sha256": self.base_model_sha256,
            "gate_id": self.gate_id,
            "gate_checked": self.gate_checked,
            "gate_passed": self.gate_passed,
            "dataset": self.dataset.to_dict(),
            "pinned_config": self.config.pinned_dict(),
        }


@dataclass(frozen=True)
class LoRARunManifest:
    """Privacy-safe run manifest persisted to ``run_manifest.json`` (no raw text)."""

    job_id: str
    status: str
    dry_run: bool
    config_sha256: str
    base_model_id: str
    base_model_sha256: str
    dataset_train_sha256: str
    dataset_eval_sha256: str
    train_record_count: int
    eval_record_count: int
    excluded_rejects: int
    gate_id: str
    gate_checked: bool
    gate_passed: bool
    backend_name: str
    backend_version: str
    epoch_metrics: tuple[EpochMetric, ...]
    adapter_artifacts: tuple[AdapterArtifact, ...]
    leakage_checked: bool
    leakage_report: dict[str, Any] | None
    config_file: str = CONFIG_FILENAME
    manifest_file: str = MANIFEST_FILENAME

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "dry_run": self.dry_run,
            "config_sha256": self.config_sha256,
            "base_model_id": self.base_model_id,
            "base_model_sha256": self.base_model_sha256,
            "dataset_train_sha256": self.dataset_train_sha256,
            "dataset_eval_sha256": self.dataset_eval_sha256,
            "train_record_count": self.train_record_count,
            "eval_record_count": self.eval_record_count,
            "excluded_rejects": self.excluded_rejects,
            "gate_id": self.gate_id,
            "gate_checked": self.gate_checked,
            "gate_passed": self.gate_passed,
            "backend_name": self.backend_name,
            "backend_version": self.backend_version,
            "epoch_metrics": [m.to_dict() for m in self.epoch_metrics],
            "adapter_artifacts": [a.to_dict() for a in self.adapter_artifacts],
            "leakage_checked": self.leakage_checked,
            "leakage_report": self.leakage_report,
            "config_file": self.config_file,
            "manifest_file": self.manifest_file,
        }


@runtime_checkable
class LoraTrainerBackend(Protocol):
    """Protocol for pluggable local LoRA trainer backends."""

    def train(self, plan: LoRAJobPlan) -> TrainerResult:
        """Execute LoRA fine-tuning for ``plan`` and return adapter directory + epoch metrics."""


def _validate_ft01_manifest(manifest_path: Path) -> DatasetManifestSummary:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"FT-01 dataset manifest not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"corrupt FT-01 dataset manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"FT-01 dataset manifest must be a JSON object: {manifest_path}")

    expected_train_sha = _validate_sha256(
        raw.get("train_sha256"), label="manifest.train_sha256"
    )
    expected_eval_sha = _validate_sha256(
        raw.get("eval_sha256"), label="manifest.eval_sha256"
    )

    train_docs_raw = raw.get("train_documents")
    eval_docs_raw = raw.get("eval_documents")
    if not isinstance(train_docs_raw, list) or not all(
        isinstance(d, str) and d.strip() for d in train_docs_raw
    ):
        raise ValueError("manifest.train_documents must be a list of non-empty strings")
    if not isinstance(eval_docs_raw, list) or not all(
        isinstance(d, str) and d.strip() for d in eval_docs_raw
    ):
        raise ValueError("manifest.eval_documents must be a list of non-empty strings")

    overlap = set(train_docs_raw) & set(eval_docs_raw)
    if overlap:
        raise ValueError(
            f"FT-01 manifest has train/eval document overlap ({len(overlap)} document(s))"
        )

    train_corpus = _validate_non_negative_int(
        raw.get("train_corpus_count"), label="manifest.train_corpus_count"
    )
    eval_corpus = _validate_non_negative_int(
        raw.get("eval_corpus_count"), label="manifest.eval_corpus_count"
    )
    train_edit = _validate_non_negative_int(
        raw.get("train_edit_log_count"), label="manifest.train_edit_log_count"
    )
    eval_edit = _validate_non_negative_int(
        raw.get("eval_edit_log_count"), label="manifest.eval_edit_log_count"
    )
    excluded_rejects = _validate_non_negative_int(
        raw.get("excluded_rejects"), label="manifest.excluded_rejects"
    )
    seed_raw = raw.get("seed")
    if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
        raise ValueError("manifest.seed must be an int")

    train_total = train_corpus + train_edit
    eval_total = eval_corpus + eval_edit
    if train_total < 1:
        raise ValueError("FT-01 manifest must contain at least one training record")

    dataset_dir = manifest_path.parent
    train_path = dataset_dir / "train.jsonl"
    eval_path = dataset_dir / "eval.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(f"FT-01 train split not found: {train_path}")
    if not eval_path.is_file():
        raise FileNotFoundError(f"FT-01 eval split not found: {eval_path}")

    actual_train_sha = sha256_file(train_path)
    if actual_train_sha != expected_train_sha:
        raise DigestMismatchError(
            f"train.jsonl SHA-256 mismatch: expected {expected_train_sha}, got {actual_train_sha}"
        )

    actual_eval_sha = sha256_file(eval_path)
    if actual_eval_sha != expected_eval_sha:
        raise DigestMismatchError(
            f"eval.jsonl SHA-256 mismatch: expected {expected_eval_sha}, got {actual_eval_sha}"
        )

    return DatasetManifestSummary(
        manifest_path=manifest_path,
        train_path=train_path,
        eval_path=eval_path,
        train_sha256=actual_train_sha,
        eval_sha256=actual_eval_sha,
        train_record_count=train_total,
        eval_record_count=eval_total,
        train_document_count=len(train_docs_raw),
        eval_document_count=len(eval_docs_raw),
        excluded_rejects=excluded_rejects,
        seed=seed_raw,
    )


def _collect_adapter_artifacts(adapter_dir: Path) -> tuple[AdapterArtifact, ...]:
    if not adapter_dir.exists():
        raise FileNotFoundError(f"trainer adapter_dir does not exist: {adapter_dir}")
    if not adapter_dir.is_dir():
        raise ValueError(f"trainer adapter_dir must be a directory: {adapter_dir}")

    root_resolved = adapter_dir.resolve()
    artifacts: list[AdapterArtifact] = []
    for dirpath, dirnames, filenames in os.walk(adapter_dir):
        dirnames.sort()
        filenames.sort()
        cur_dir = Path(dirpath)
        for name in filenames:
            file_path = cur_dir / name
            resolved = file_path.resolve()
            try:
                resolved.relative_to(root_resolved)
            except ValueError as exc:
                raise ValueError(
                    f"adapter artifact escapes adapter_dir via symlink: {file_path}"
                ) from exc
            if file_path.is_file():
                rel_posix = file_path.relative_to(adapter_dir).as_posix()
                artifacts.append(
                    AdapterArtifact(
                        relative_path=rel_posix,
                        sha256=sha256_file(file_path),
                        size_bytes=file_path.stat().st_size,
                    )
                )

    if not artifacts:
        raise ValueError(f"trainer adapter_dir contains no regular files: {adapter_dir}")
    artifacts.sort(key=lambda item: item.relative_path)
    return tuple(artifacts)


def _check_default_trainer_runtime() -> None:
    missing = [mod for mod in OPTIONAL_TRAINER_MODULES if importlib.util.find_spec(mod) is None]
    if missing:
        raise TrainerUnavailableError(
            "no local LoRA trainer backend supplied and optional local ML runtime "
            f"packages are not installed ({', '.join(missing)}); supply an explicit "
            "backend or run with dry_run=True"
        )
    raise TrainerUnavailableError(
        "no default local LoRA trainer backend is wired yet; supply an explicit "
        "LoraTrainerBackend or run with dry_run=True"
    )


def prepare_lora_job(config: LoRAConfig, output_dir: Path | str) -> LoRAJobPlan:
    """Validate gate ``G-10``, FT-01 dataset digests, and local base model without mutating disk."""
    if not isinstance(config, LoRAConfig):
        raise TypeError(f"config must be LoRAConfig, got {type(config).__name__}")
    resolved_output = _validate_local_path(output_dir, label="output_dir")

    # Invariant I6: enforce gate G-10 before touching any paths or disk.
    g10_path = Path(config.results_dir) / f"{G10_GATE}.md"
    g10_ok = gate_passed(g10_path)
    if config.require_gate and not g10_ok:
        raise GateNotPassedError(
            f"gate {G10_GATE} has not passed at {g10_path}; "
            "LoRA training job is gated off (invariant I6)"
        )

    dataset = _validate_ft01_manifest(Path(config.dataset_manifest_path))

    actual_model_sha = hash_model_path(Path(config.base_model_path))
    if actual_model_sha != config.base_model_sha256:
        raise DigestMismatchError(
            f"base_model_path SHA-256 mismatch: expected {config.base_model_sha256}, "
            f"got {actual_model_sha}"
        )

    config_sha = compute_config_sha256(config)
    job_seed = f"{config_sha}:{dataset.train_sha256}:{dataset.eval_sha256}".encode("utf-8")
    job_id = f"lora-{hashlib.sha256(job_seed).hexdigest()[:16]}"

    return LoRAJobPlan(
        job_id=job_id,
        config=config,
        config_sha256=config_sha,
        output_dir=resolved_output,
        dataset=dataset,
        base_model_sha256=actual_model_sha,
        gate_id=G10_GATE,
        gate_checked=config.require_gate,
        gate_passed=g10_ok,
    )


def run_lora_job(
    config: LoRAConfig,
    output_dir: Path | str,
    *,
    backend: LoraTrainerBackend | Callable[[LoRAJobPlan], TrainerResult] | None = None,
    dry_run: bool = False,
    leakage_candidates: Iterable[str] | None = None,
    leakage_config: LeakageConfig | None = None,
) -> LoRARunManifest:
    """Execute a pinned local LoRA training job (or dry-run) with optional FT-03 leakage audit.

    Persists ``lora_config.json`` and ``run_manifest.json`` atomically with mode
    ``0o600`` and guarantees zero raw corpus, training, or candidate text is
    written to either JSON artifact.
    """
    _validate_bool(dry_run, label="dry_run")
    if leakage_config is not None and not isinstance(leakage_config, LeakageConfig):
        raise TypeError(
            f"leakage_config must be LeakageConfig or None, got {type(leakage_config).__name__}"
        )

    plan = prepare_lora_job(config, output_dir)

    if not dry_run and backend is None:
        _check_default_trainer_runtime()

    if dry_run:
        status = "dry_run"
        backend_name = "dry_run"
        backend_version = ""
        epoch_metrics: tuple[EpochMetric, ...] = ()
        adapter_artifacts: tuple[AdapterArtifact, ...] = ()
    else:
        plan.output_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(backend, "train") and callable(backend.train):
            result = backend.train(plan)
        elif callable(backend):
            result = backend(plan)
        else:
            raise TypeError(
                "backend must implement LoraTrainerBackend.train(plan) or be a callable(plan)"
            )
        if not isinstance(result, TrainerResult):
            raise TypeError(
                f"backend must return TrainerResult, got {type(result).__name__}"
            )
        adapter_artifacts = _collect_adapter_artifacts(Path(result.adapter_dir))
        epoch_metrics = result.epoch_metrics
        backend_name = result.backend_name
        backend_version = result.backend_version
        status = "completed"

    leakage_checked = False
    leakage_report_dict: dict[str, Any] | None = None
    if config.run_leakage_check and leakage_candidates is not None:
        lcfg = leakage_config if leakage_config is not None else LeakageConfig()
        index = build_training_index_from_jsonl(
            plan.dataset.train_path,
            text_fields=("prompt", "completion"),
            ngram_words=lcfg.ngram_words,
            min_sentence_words=lcfg.min_sentence_words,
            max_ngrams=lcfg.max_ngrams,
            max_sentences=lcfg.max_sentences,
            on_limit=lcfg.on_limit,
        )
        audit = audit_candidates(
            leakage_candidates,
            index,
            config=lcfg,
            results_dir=Path(config.results_dir),
            require_gate=config.require_gate,
        )
        leakage_checked = True
        leakage_report_dict = audit.to_dict()

    manifest = LoRARunManifest(
        job_id=plan.job_id,
        status=status,
        dry_run=dry_run,
        config_sha256=plan.config_sha256,
        base_model_id=config.base_model_id,
        base_model_sha256=plan.base_model_sha256,
        dataset_train_sha256=plan.dataset.train_sha256,
        dataset_eval_sha256=plan.dataset.eval_sha256,
        train_record_count=plan.dataset.train_record_count,
        eval_record_count=plan.dataset.eval_record_count,
        excluded_rejects=plan.dataset.excluded_rejects,
        gate_id=plan.gate_id,
        gate_checked=plan.gate_checked,
        gate_passed=plan.gate_passed,
        backend_name=backend_name,
        backend_version=backend_version,
        epoch_metrics=epoch_metrics,
        adapter_artifacts=adapter_artifacts,
        leakage_checked=leakage_checked,
        leakage_report=leakage_report_dict,
    )

    plan.output_dir.mkdir(parents=True, exist_ok=True)
    config_payload = {
        "job_id": plan.job_id,
        "config_sha256": plan.config_sha256,
        "dataset_train_sha256": plan.dataset.train_sha256,
        "dataset_eval_sha256": plan.dataset.eval_sha256,
        "gate_id": plan.gate_id,
        "gate_checked": plan.gate_checked,
        "gate_passed": plan.gate_passed,
        "pinned_config": config.pinned_dict(),
    }
    _write_atomic_json(plan.output_dir / CONFIG_FILENAME, config_payload)
    _write_atomic_json(plan.output_dir / MANIFEST_FILENAME, manifest.to_dict())
    return manifest
