"""Local LoRA adapter version registry, integrity check, and rollback (FT-04, gate G-10).

Manages versioned local LoRA adapters produced by ``FT-02``
(``service/finetune_lora.py`` ``run_manifest.json``) with pinned per-file
SHA-256 verification, atomic ``0o600`` registry persistence, append-only
transition history, strict ``G-10`` gate enforcement on activation, and
unconditional rollback to the ``exemplars_critic`` baseline.

Design invariants:
- I5: manages backend selection metadata only; never applies edits or marks
  drafts final.
- I6: adapter activation and rollback-to-version require ``G-10`` to read
  ``passed`` via ``analysis.signal_gates.gate_passed`` by default
  (``require_gate=True``) before mutating disk. Rollback to
  ``exemplars_critic`` is always allowed regardless of ``G-10`` status or
  adapter file state.
- I8: records digests, version metadata, and transition history only; zero
  aggregate or combined quality scores anywhere.
- I9: 100% stdlib + local project modules; rejects remote/URL paths and
  path traversal; zero network calls.

Connections / scale:
- Consumes ``service/finetune_lora.py`` (``FT-02``) ``run_manifest.json``
  and ``analysis/signal_gates.py`` (``SF-04``).
- Unwired in live product/editor/CLI paths by design until gate ``G-10``
  passes.
- Streams adapter artifact files in fixed 64 KiB chunks when computing
  SHA-256 digests (bounded O(1) memory per file).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from service.finetune_dataset import G10_GATE, GateNotPassedError
from service.finetune_lora import CHUNK_SIZE, sha256_file

MODE_EXEMPLARS_CRITIC = "exemplars_critic"
MODE_LORA_ADAPTER = "lora_adapter"
VALID_MODES = (MODE_EXEMPLARS_CRITIC, MODE_LORA_ADAPTER)

HISTORY_EVENT_REGISTER = "register"
HISTORY_EVENT_ACTIVATE = "activate"
HISTORY_EVENT_ROLLBACK = "rollback"
VALID_HISTORY_EVENTS = (
    HISTORY_EVENT_REGISTER,
    HISTORY_EVENT_ACTIVATE,
    HISTORY_EVENT_ROLLBACK,
)

DEFAULT_REGISTRY_FILENAME = "adapter_registry.json"
REGISTRY_SCHEMA_VERSION = 1
MAX_NOTES_LENGTH = 256
MAX_REASON_LENGTH = 256

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class AdapterRegistryError(ValueError):
    """Raised on invalid adapter registry operations, manifests, or state."""


class AdapterIntegrityError(AdapterRegistryError):
    """Raised when adapter artifacts fail on-disk existence, symlink, or SHA-256 checks."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_local_path(value: Path | str, *, label: str) -> Path:
    if isinstance(value, Path):
        raw = str(value)
    elif isinstance(value, str):
        raw = value
    else:
        raise AdapterRegistryError(
            f"{label} must be a Path or str, got {type(value).__name__}"
        )
    stripped = raw.strip()
    if not stripped:
        raise AdapterRegistryError(f"{label} must be a non-empty local path")
    if _URI_SCHEME_RE.match(stripped) or stripped.startswith("//"):
        raise AdapterRegistryError(
            f"{label} must be a local filesystem path, not a URL or remote path: "
            f"{raw!r} (invariant I9)"
        )
    path = Path(raw)
    if ".." in path.parts:
        raise AdapterRegistryError(
            f"{label} must not contain parent-directory traversal ('..'): {raw!r}"
        )
    return path


def _validate_sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise AdapterRegistryError(
            f"{label} must be a 64-character hex SHA-256 digest, got {value!r}"
        )
    return value.lower()


def _validate_non_empty_str(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AdapterRegistryError(f"{label} must be a non-empty string")
    return value


def _validate_safe_version_id(value: Any, *, label: str = "version_id") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value) or ".." in value:
        raise AdapterRegistryError(
            f"{label} must match {_SAFE_ID_RE.pattern!r} without '..', got {value!r}"
        )
    return value


def _validate_short_text(value: Any, *, label: str, max_len: int) -> str:
    if not isinstance(value, str):
        raise AdapterRegistryError(f"{label} must be a str, got {type(value).__name__}")
    if len(value) > max_len:
        raise AdapterRegistryError(
            f"{label} exceeds maximum length of {max_len} characters"
        )
    if "\n" in value or "\r" in value:
        raise AdapterRegistryError(f"{label} must be a single-line string")
    return value


def _validate_bool(value: Any, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise AdapterRegistryError(f"{label} must be a bool, got {type(value).__name__}")
    return value


def _validate_iso_timestamp(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AdapterRegistryError(f"{label} must be a non-empty ISO-8601 UTC timestamp")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise AdapterRegistryError(f"{label} is not a valid ISO-8601 timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise AdapterRegistryError(f"{label} must include timezone offset (UTC): {value!r}")
    return value


def _validate_relative_artifact_path(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AdapterRegistryError(f"{label} must be a non-empty relative path")
    if (
        value.startswith("/")
        or value.startswith("\\")
        or _URI_SCHEME_RE.match(value)
        or ".." in Path(value).parts
    ):
        raise AdapterRegistryError(f"invalid adapter artifact relative path: {value!r}")
    return value


def _validate_artifact_sha256s(value: Any) -> Mapping[str, str]:
    if not isinstance(value, Mapping) or not value:
        raise AdapterRegistryError("artifact_sha256s must be a non-empty mapping")
    cleaned: dict[str, str] = {}
    for rel_path, digest in value.items():
        clean_rel = _validate_relative_artifact_path(
            rel_path, label="artifact_sha256s key"
        )
        clean_sha = _validate_sha256(digest, label=f"artifact_sha256s[{clean_rel!r}]")
        cleaned[clean_rel] = clean_sha
    return MappingProxyType(dict(sorted(cleaned.items())))


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                    indent=2,
                )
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
class AdapterVersion:
    """Immutable metadata record for a registered local LoRA adapter version."""

    version_id: str
    job_id: str
    base_model_id: str
    base_model_sha256: str
    config_sha256: str
    adapter_path: Path
    artifact_sha256s: Mapping[str, str]
    run_manifest_path: Path
    registered_at: str
    leakage_checked: bool
    leakage_clean: bool | None
    notes: str = ""

    def __post_init__(self) -> None:
        _validate_safe_version_id(self.version_id, label="AdapterVersion.version_id")
        _validate_non_empty_str(self.job_id, label="AdapterVersion.job_id")
        _validate_non_empty_str(self.base_model_id, label="AdapterVersion.base_model_id")
        object.__setattr__(
            self,
            "base_model_sha256",
            _validate_sha256(
                self.base_model_sha256, label="AdapterVersion.base_model_sha256"
            ),
        )
        object.__setattr__(
            self,
            "config_sha256",
            _validate_sha256(self.config_sha256, label="AdapterVersion.config_sha256"),
        )
        object.__setattr__(
            self,
            "adapter_path",
            _validate_local_path(self.adapter_path, label="AdapterVersion.adapter_path"),
        )
        object.__setattr__(
            self,
            "artifact_sha256s",
            _validate_artifact_sha256s(self.artifact_sha256s),
        )
        object.__setattr__(
            self,
            "run_manifest_path",
            _validate_local_path(
                self.run_manifest_path, label="AdapterVersion.run_manifest_path"
            ),
        )
        _validate_iso_timestamp(self.registered_at, label="AdapterVersion.registered_at")
        _validate_bool(self.leakage_checked, label="AdapterVersion.leakage_checked")
        if self.leakage_clean is not None:
            _validate_bool(self.leakage_clean, label="AdapterVersion.leakage_clean")
        _validate_short_text(
            self.notes, label="AdapterVersion.notes", max_len=MAX_NOTES_LENGTH
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "job_id": self.job_id,
            "base_model_id": self.base_model_id,
            "base_model_sha256": self.base_model_sha256,
            "config_sha256": self.config_sha256,
            "adapter_path": str(self.adapter_path),
            "artifact_sha256s": dict(self.artifact_sha256s),
            "run_manifest_path": str(self.run_manifest_path),
            "registered_at": self.registered_at,
            "leakage_checked": self.leakage_checked,
            "leakage_clean": self.leakage_clean,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdapterVersion:
        if not isinstance(data, Mapping):
            raise AdapterRegistryError("AdapterVersion entry must be a JSON object")
        return cls(
            version_id=data.get("version_id"),  # type: ignore[arg-type]
            job_id=data.get("job_id"),  # type: ignore[arg-type]
            base_model_id=data.get("base_model_id"),  # type: ignore[arg-type]
            base_model_sha256=data.get("base_model_sha256"),  # type: ignore[arg-type]
            config_sha256=data.get("config_sha256"),  # type: ignore[arg-type]
            adapter_path=data.get("adapter_path"),  # type: ignore[arg-type]
            artifact_sha256s=data.get("artifact_sha256s"),  # type: ignore[arg-type]
            run_manifest_path=data.get("run_manifest_path"),  # type: ignore[arg-type]
            registered_at=data.get("registered_at"),  # type: ignore[arg-type]
            leakage_checked=data.get("leakage_checked"),  # type: ignore[arg-type]
            leakage_clean=data.get("leakage_clean"),
            notes=data.get("notes", ""),
        )


@dataclass(frozen=True)
class RegistryTransition:
    """Append-only history record for a registry register/activate/rollback event."""

    event: str
    timestamp: str
    version_id: str | None
    mode: str
    reason: str = ""

    def __post_init__(self) -> None:
        if self.event not in VALID_HISTORY_EVENTS:
            raise AdapterRegistryError(
                f"RegistryTransition.event must be one of {VALID_HISTORY_EVENTS}, "
                f"got {self.event!r}"
            )
        _validate_iso_timestamp(self.timestamp, label="RegistryTransition.timestamp")
        if self.version_id is not None:
            _validate_safe_version_id(
                self.version_id, label="RegistryTransition.version_id"
            )
        if self.mode not in VALID_MODES:
            raise AdapterRegistryError(
                f"RegistryTransition.mode must be one of {VALID_MODES}, got {self.mode!r}"
            )
        _validate_short_text(
            self.reason, label="RegistryTransition.reason", max_len=MAX_REASON_LENGTH
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event,
            "timestamp": self.timestamp,
            "version_id": self.version_id,
            "mode": self.mode,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegistryTransition:
        if not isinstance(data, Mapping):
            raise AdapterRegistryError("RegistryTransition entry must be a JSON object")
        return cls(
            event=data.get("event"),  # type: ignore[arg-type]
            timestamp=data.get("timestamp"),  # type: ignore[arg-type]
            version_id=data.get("version_id"),
            mode=data.get("mode"),  # type: ignore[arg-type]
            reason=data.get("reason", ""),
        )


@dataclass(frozen=True)
class AdapterRegistryState:
    """Frozen snapshot of the local adapter version registry."""

    mode: str = MODE_EXEMPLARS_CRITIC
    active_version_id: str | None = None
    versions: tuple[AdapterVersion, ...] = ()
    history: tuple[RegistryTransition, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise AdapterRegistryError(
                f"AdapterRegistryState.mode must be one of {VALID_MODES}, got {self.mode!r}"
            )
        if not isinstance(self.versions, Sequence) or isinstance(
            self.versions, (str, bytes)
        ):
            raise AdapterRegistryError("versions must be a sequence of AdapterVersion")
        versions_tuple = tuple(self.versions)
        seen_ids: set[str] = set()
        for item in versions_tuple:
            if not isinstance(item, AdapterVersion):
                raise AdapterRegistryError(
                    f"versions entries must be AdapterVersion, got {type(item).__name__}"
                )
            if item.version_id in seen_ids:
                raise AdapterRegistryError(
                    f"duplicate adapter version_id in registry: {item.version_id!r}"
                )
            seen_ids.add(item.version_id)
        object.__setattr__(self, "versions", versions_tuple)

        if not isinstance(self.history, Sequence) or isinstance(
            self.history, (str, bytes)
        ):
            raise AdapterRegistryError(
                "history must be a sequence of RegistryTransition"
            )
        history_tuple = tuple(self.history)
        for entry in history_tuple:
            if not isinstance(entry, RegistryTransition):
                raise AdapterRegistryError(
                    f"history entries must be RegistryTransition, got {type(entry).__name__}"
                )
        object.__setattr__(self, "history", history_tuple)

        if self.mode == MODE_EXEMPLARS_CRITIC:
            if self.active_version_id is not None:
                raise AdapterRegistryError(
                    "active_version_id must be None when mode is 'exemplars_critic'"
                )
        else:
            if self.active_version_id is None:
                raise AdapterRegistryError(
                    "active_version_id must be set when mode is 'lora_adapter'"
                )
            if self.active_version_id not in seen_ids:
                raise AdapterRegistryError(
                    f"active_version_id {self.active_version_id!r} is not registered"
                )

    def get_version(self, version_id: str) -> AdapterVersion | None:
        for item in self.versions:
            if item.version_id == version_id:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "mode": self.mode,
            "active_version_id": self.active_version_id,
            "versions": [v.to_dict() for v in self.versions],
            "history": [h.to_dict() for h in self.history],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AdapterRegistryState:
        if not isinstance(data, Mapping):
            raise AdapterRegistryError("adapter registry JSON must be an object")
        schema_version = data.get("schema_version", REGISTRY_SCHEMA_VERSION)
        if schema_version != REGISTRY_SCHEMA_VERSION:
            raise AdapterRegistryError(
                f"unsupported adapter registry schema_version: {schema_version!r}"
            )
        raw_versions = data.get("versions")
        raw_history = data.get("history")
        if not isinstance(raw_versions, list):
            raise AdapterRegistryError("registry 'versions' must be a list")
        if not isinstance(raw_history, list):
            raise AdapterRegistryError("registry 'history' must be a list")
        return cls(
            mode=data.get("mode"),  # type: ignore[arg-type]
            active_version_id=data.get("active_version_id"),
            versions=tuple(AdapterVersion.from_dict(v) for v in raw_versions),
            history=tuple(RegistryTransition.from_dict(h) for h in raw_history),
        )


@dataclass(frozen=True)
class ActiveBackend:
    """Resolved backend selection returned by activation, rollback, or resolution."""

    mode: str
    version: AdapterVersion | None = None
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise AdapterRegistryError(
                f"ActiveBackend.mode must be one of {VALID_MODES}, got {self.mode!r}"
            )
        if self.mode == MODE_EXEMPLARS_CRITIC:
            if self.version is not None:
                raise AdapterRegistryError(
                    "ActiveBackend.version must be None when mode is 'exemplars_critic'"
                )
        else:
            if not isinstance(self.version, AdapterVersion):
                raise AdapterRegistryError(
                    "ActiveBackend.version must be an AdapterVersion when mode is 'lora_adapter'"
                )
            if self.fallback_reason is not None:
                raise AdapterRegistryError(
                    "ActiveBackend.fallback_reason must be None when mode is 'lora_adapter'"
                )
        if self.fallback_reason is not None and not isinstance(self.fallback_reason, str):
            raise AdapterRegistryError("ActiveBackend.fallback_reason must be a str or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "version": self.version.to_dict() if self.version is not None else None,
            "fallback_reason": self.fallback_reason,
        }


def load_registry(registry_path: Path | str) -> AdapterRegistryState:
    """Read-only load of the adapter registry; returns default state if file is absent."""
    path = _validate_local_path(registry_path, label="registry_path")
    if not path.exists():
        return AdapterRegistryState()
    if not path.is_file():
        raise AdapterRegistryError(f"registry_path is not a regular file: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise AdapterRegistryError(
            f"failed to read adapter registry {path}: {exc}"
        ) from exc
    return AdapterRegistryState.from_dict(raw)


def _check_adapter_dir_symlinks(adapter_dir: Path, root_resolved: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(adapter_dir, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur = Path(dirpath)
        for name in (*dirnames, *filenames):
            entry = cur / name
            if entry.is_symlink():
                if not entry.exists():
                    raise AdapterIntegrityError(
                        f"broken symlink inside adapter directory: {entry}"
                    )
                resolved = entry.resolve()
                try:
                    resolved.relative_to(root_resolved)
                except ValueError as exc:
                    raise AdapterIntegrityError(
                        f"symlink escapes adapter directory: {entry}"
                    ) from exc


def verify_adapter_integrity(
    version: AdapterVersion, *, chunk_size: int = CHUNK_SIZE
) -> bool:
    """Verify all pinned adapter artifacts on disk via streaming SHA-256 in O(1) memory.

    Raises ``AdapterIntegrityError`` on missing directory/file, broken or
    escaping symlinks inside ``version.adapter_path``, or SHA-256 digest
    mismatch.
    """
    if not isinstance(version, AdapterVersion):
        raise TypeError(f"version must be AdapterVersion, got {type(version).__name__}")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}")

    adapter_dir = version.adapter_path
    if adapter_dir.is_symlink() and not adapter_dir.exists():
        raise AdapterIntegrityError(
            f"adapter_path is a broken symlink: {adapter_dir}"
        )
    if not adapter_dir.exists():
        raise AdapterIntegrityError(f"adapter_path does not exist: {adapter_dir}")
    if not adapter_dir.is_dir():
        raise AdapterIntegrityError(f"adapter_path is not a directory: {adapter_dir}")

    root_resolved = adapter_dir.resolve()
    _check_adapter_dir_symlinks(adapter_dir, root_resolved)

    for rel_path, expected_sha in version.artifact_sha256s.items():
        candidate = adapter_dir / rel_path
        if candidate.is_symlink() and not candidate.exists():
            raise AdapterIntegrityError(
                f"adapter artifact is a broken symlink: {candidate}"
            )
        if not candidate.exists():
            raise AdapterIntegrityError(
                f"missing pinned adapter artifact: {candidate}"
            )
        if not candidate.is_file():
            raise AdapterIntegrityError(
                f"pinned adapter artifact is not a regular file: {candidate}"
            )
        try:
            candidate.resolve().relative_to(root_resolved)
        except ValueError as exc:
            raise AdapterIntegrityError(
                f"adapter artifact escapes adapter_path via symlink: {candidate}"
            ) from exc

        actual_sha = sha256_file(candidate, chunk_size=chunk_size)
        if actual_sha != expected_sha:
            raise AdapterIntegrityError(
                f"adapter artifact SHA-256 mismatch for {rel_path!r}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
    return True


def _extract_leakage_clean(
    leakage_checked: bool, leakage_report: Any
) -> bool | None:
    if not leakage_checked:
        return None
    if not isinstance(leakage_report, Mapping):
        raise AdapterRegistryError(
            "run_manifest has leakage_checked=True but missing/invalid leakage_report"
        )
    passed = leakage_report.get("passed")
    if isinstance(passed, bool):
        return passed
    leaked_count = leakage_report.get("leaked_count")
    if isinstance(leaked_count, int) and not isinstance(leaked_count, bool):
        return leaked_count == 0
    raise AdapterRegistryError(
        "run_manifest.leakage_report must contain boolean 'passed' or integer 'leaked_count'"
    )


def _resolve_adapter_dir_from_manifest(
    manifest_path: Path,
    raw_manifest: Mapping[str, Any],
    explicit_adapter_path: Path | str | None,
) -> Path:
    if explicit_adapter_path is not None:
        return _validate_local_path(explicit_adapter_path, label="adapter_path")

    manifest_adapter_raw = raw_manifest.get("adapter_path")
    if manifest_adapter_raw is None:
        manifest_adapter_raw = raw_manifest.get("adapter_dir")
    if manifest_adapter_raw is not None:
        parsed = _validate_local_path(manifest_adapter_raw, label="manifest.adapter_path")
        if not parsed.is_absolute():
            return manifest_path.parent / parsed
        return parsed

    default_subdir = manifest_path.parent / "adapter"
    if default_subdir.is_dir():
        return default_subdir
    return manifest_path.parent


def _deterministic_version_id(
    job_id: str, config_sha256: str, artifact_sha256s: Mapping[str, str]
) -> str:
    canonical = json.dumps(
        {
            "job_id": job_id,
            "config_sha256": config_sha256,
            "artifact_sha256s": dict(sorted(artifact_sha256s.items())),
        },
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    suffix = hashlib.sha256(canonical).hexdigest()[:12]
    safe_job = re.sub(r"[^A-Za-z0-9._-]+", "-", job_id).strip("-")[:48] or "adapter"
    return f"{safe_job}-{suffix}"


def _enforce_g10_gate(*, require_gate: bool, results_dir: Path) -> None:
    g10_path = results_dir / f"{G10_GATE}.md"
    if require_gate and not gate_passed(g10_path):
        raise GateNotPassedError(
            f"gate {G10_GATE} has not passed at {g10_path}; "
            "LoRA adapter activation is gated off (invariant I6)"
        )


def register_adapter(
    registry_path: Path | str,
    run_manifest_path: Path | str,
    *,
    version_id: str | None = None,
    notes: str = "",
    adapter_path: Path | str | None = None,
) -> AdapterVersion:
    """Ingest an ``FT-02`` ``run_manifest.json``, verify all adapter artifacts, and persist."""
    reg_path = _validate_local_path(registry_path, label="registry_path")
    manifest_path = _validate_local_path(run_manifest_path, label="run_manifest_path")
    clean_notes = _validate_short_text(notes, label="notes", max_len=MAX_NOTES_LENGTH)

    if not manifest_path.is_file():
        raise AdapterRegistryError(f"FT-02 run_manifest.json not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise AdapterRegistryError(
            f"failed to parse FT-02 run_manifest.json {manifest_path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise AdapterRegistryError(
            f"FT-02 run_manifest.json must be a JSON object: {manifest_path}"
        )

    dry_run = _validate_bool(raw.get("dry_run"), label="run_manifest.dry_run")
    if dry_run:
        raise AdapterRegistryError(
            "cannot register a dry_run FT-02 manifest (no trained adapter artifacts)"
        )
    status = _validate_non_empty_str(raw.get("status"), label="run_manifest.status")
    if status != "completed":
        raise AdapterRegistryError(
            f"cannot register FT-02 manifest with status={status!r}; expected 'completed'"
        )

    job_id = _validate_non_empty_str(raw.get("job_id"), label="run_manifest.job_id")
    base_model_id = _validate_non_empty_str(
        raw.get("base_model_id"), label="run_manifest.base_model_id"
    )
    base_model_sha256 = _validate_sha256(
        raw.get("base_model_sha256"), label="run_manifest.base_model_sha256"
    )
    config_sha256 = _validate_sha256(
        raw.get("config_sha256"), label="run_manifest.config_sha256"
    )

    raw_artifacts = raw.get("adapter_artifacts")
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        raise AdapterRegistryError(
            "run_manifest.adapter_artifacts must be a non-empty list"
        )
    artifact_map: dict[str, str] = {}
    for idx, entry in enumerate(raw_artifacts):
        if not isinstance(entry, Mapping):
            raise AdapterRegistryError(
                f"run_manifest.adapter_artifacts[{idx}] must be an object"
            )
        rel = _validate_relative_artifact_path(
            entry.get("relative_path"),
            label=f"run_manifest.adapter_artifacts[{idx}].relative_path",
        )
        if rel in artifact_map:
            raise AdapterRegistryError(
                f"duplicate relative_path in run_manifest.adapter_artifacts: {rel!r}"
            )
        digest = _validate_sha256(
            entry.get("sha256"),
            label=f"run_manifest.adapter_artifacts[{idx}].sha256",
        )
        artifact_map[rel] = digest

    leakage_checked = _validate_bool(
        raw.get("leakage_checked"), label="run_manifest.leakage_checked"
    )
    leakage_clean = _extract_leakage_clean(leakage_checked, raw.get("leakage_report"))

    resolved_adapter_dir = _resolve_adapter_dir_from_manifest(
        manifest_path, raw, adapter_path
    )

    if version_id is None:
        assigned_version_id = _deterministic_version_id(
            job_id, config_sha256, artifact_map
        )
    else:
        assigned_version_id = _validate_safe_version_id(version_id, label="version_id")

    state = load_registry(reg_path)
    if state.get_version(assigned_version_id) is not None:
        raise AdapterRegistryError(
            f"adapter version_id already registered: {assigned_version_id!r}"
        )

    registered_at = _utc_now_iso()
    version = AdapterVersion(
        version_id=assigned_version_id,
        job_id=job_id,
        base_model_id=base_model_id,
        base_model_sha256=base_model_sha256,
        config_sha256=config_sha256,
        adapter_path=resolved_adapter_dir,
        artifact_sha256s=artifact_map,
        run_manifest_path=manifest_path,
        registered_at=registered_at,
        leakage_checked=leakage_checked,
        leakage_clean=leakage_clean,
        notes=clean_notes,
    )

    # Verify all pinned artifacts on disk before mutating the registry.
    verify_adapter_integrity(version)

    transition = RegistryTransition(
        event=HISTORY_EVENT_REGISTER,
        timestamp=registered_at,
        version_id=version.version_id,
        mode=state.mode,
        reason=clean_notes or HISTORY_EVENT_REGISTER,
    )
    new_state = AdapterRegistryState(
        mode=state.mode,
        active_version_id=state.active_version_id,
        versions=(*state.versions, version),
        history=(*state.history, transition),
    )
    _write_atomic_json(reg_path, new_state.to_dict())
    return version


def activate_adapter(
    registry_path: Path | str,
    version_id: str,
    *,
    require_gate: bool = True,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    reason: str = "",
) -> ActiveBackend:
    """Activate a registered adapter version after enforcing ``G-10`` and disk integrity."""
    reg_path = _validate_local_path(registry_path, label="registry_path")
    res_dir = _validate_local_path(results_dir, label="results_dir")
    target_id = _validate_safe_version_id(version_id, label="version_id")
    _validate_bool(require_gate, label="require_gate")
    clean_reason = _validate_short_text(reason, label="reason", max_len=MAX_REASON_LENGTH)

    # Invariant I6: enforce gate G-10 FIRST before mutating disk.
    _enforce_g10_gate(require_gate=require_gate, results_dir=res_dir)

    state = load_registry(reg_path)
    version = state.get_version(target_id)
    if version is None:
        raise AdapterRegistryError(f"adapter version_id not found: {target_id!r}")

    verify_adapter_integrity(version)

    transition = RegistryTransition(
        event=HISTORY_EVENT_ACTIVATE,
        timestamp=_utc_now_iso(),
        version_id=version.version_id,
        mode=MODE_LORA_ADAPTER,
        reason=clean_reason or HISTORY_EVENT_ACTIVATE,
    )
    new_state = AdapterRegistryState(
        mode=MODE_LORA_ADAPTER,
        active_version_id=version.version_id,
        versions=state.versions,
        history=(*state.history, transition),
    )
    _write_atomic_json(reg_path, new_state.to_dict())
    return ActiveBackend(mode=MODE_LORA_ADAPTER, version=version, fallback_reason=None)


def rollback_to_exemplars_critic(
    registry_path: Path | str,
    *,
    reason: str = "rollback",
) -> ActiveBackend:
    """Unconditionally roll back to ``exemplars_critic`` (never gated, never blocked by disk)."""
    reg_path = _validate_local_path(registry_path, label="registry_path")
    clean_reason = _validate_short_text(reason, label="reason", max_len=MAX_REASON_LENGTH)

    state = load_registry(reg_path)
    transition = RegistryTransition(
        event=HISTORY_EVENT_ROLLBACK,
        timestamp=_utc_now_iso(),
        version_id=None,
        mode=MODE_EXEMPLARS_CRITIC,
        reason=clean_reason or HISTORY_EVENT_ROLLBACK,
    )
    new_state = AdapterRegistryState(
        mode=MODE_EXEMPLARS_CRITIC,
        active_version_id=None,
        versions=state.versions,
        history=(*state.history, transition),
    )
    _write_atomic_json(reg_path, new_state.to_dict())
    return ActiveBackend(mode=MODE_EXEMPLARS_CRITIC, version=None, fallback_reason=None)


def rollback_to_version(
    registry_path: Path | str,
    version_id: str,
    *,
    require_gate: bool = True,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    reason: str = "rollback",
) -> ActiveBackend:
    """Switch back to a previously registered adapter version after checking ``G-10`` and integrity."""
    reg_path = _validate_local_path(registry_path, label="registry_path")
    res_dir = _validate_local_path(results_dir, label="results_dir")
    target_id = _validate_safe_version_id(version_id, label="version_id")
    _validate_bool(require_gate, label="require_gate")
    clean_reason = _validate_short_text(reason, label="reason", max_len=MAX_REASON_LENGTH)

    # Invariant I6: enforce gate G-10 FIRST before mutating disk.
    _enforce_g10_gate(require_gate=require_gate, results_dir=res_dir)

    state = load_registry(reg_path)
    version = state.get_version(target_id)
    if version is None:
        raise AdapterRegistryError(f"adapter version_id not found: {target_id!r}")

    verify_adapter_integrity(version)

    transition = RegistryTransition(
        event=HISTORY_EVENT_ROLLBACK,
        timestamp=_utc_now_iso(),
        version_id=version.version_id,
        mode=MODE_LORA_ADAPTER,
        reason=clean_reason or HISTORY_EVENT_ROLLBACK,
    )
    new_state = AdapterRegistryState(
        mode=MODE_LORA_ADAPTER,
        active_version_id=version.version_id,
        versions=state.versions,
        history=(*state.history, transition),
    )
    _write_atomic_json(reg_path, new_state.to_dict())
    return ActiveBackend(mode=MODE_LORA_ADAPTER, version=version, fallback_reason=None)


def resolve_active_backend(
    registry_path: Path | str,
    *,
    require_gate: bool = True,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
) -> ActiveBackend:
    """Read-only backend resolver with safe fallback to ``exemplars_critic``."""
    reg_path = _validate_local_path(registry_path, label="registry_path")
    res_dir = _validate_local_path(results_dir, label="results_dir")
    _validate_bool(require_gate, label="require_gate")

    if not reg_path.exists():
        return ActiveBackend(
            mode=MODE_EXEMPLARS_CRITIC, version=None, fallback_reason=None
        )

    state = load_registry(reg_path)
    if state.mode == MODE_EXEMPLARS_CRITIC or state.active_version_id is None:
        return ActiveBackend(
            mode=MODE_EXEMPLARS_CRITIC, version=None, fallback_reason=None
        )

    version = state.get_version(state.active_version_id)
    if version is None:
        return ActiveBackend(
            mode=MODE_EXEMPLARS_CRITIC,
            version=None,
            fallback_reason=f"active_version_missing:{state.active_version_id}",
        )

    if require_gate and not gate_passed(res_dir / f"{G10_GATE}.md"):
        return ActiveBackend(
            mode=MODE_EXEMPLARS_CRITIC,
            version=None,
            fallback_reason=f"gate_not_passed:{G10_GATE}",
        )

    try:
        verify_adapter_integrity(version)
    except (AdapterIntegrityError, OSError) as exc:
        return ActiveBackend(
            mode=MODE_EXEMPLARS_CRITIC,
            version=None,
            fallback_reason=f"integrity_failed:{exc}",
        )

    return ActiveBackend(mode=MODE_LORA_ADAPTER, version=version, fallback_reason=None)
