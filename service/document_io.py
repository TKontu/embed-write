"""Local app-shell document I/O, atomic save, external-change detection, and recent-files store (AP-02).

Provides stdlib-only, offline local-only (invariant I9) document persistence with:
- Verbatim UTF-8 open with SHA-256 digest and sibling ``<doc>.stw.json`` sidecar inspection
- Crash-safe atomic writes (same-directory temp, flush, fsync, os.replace, best-effort dir fsync; ED-05)
- External-change guard on save (ETag/SHA-256 check mirroring AP-11/AP-12) and optional ``.bad-N``
  quarantine of corrupt sidecars (mirroring AP-07)
- Read-only external-change detection (``unchanged`` / ``changed`` / ``missing`` / ``unreadable``)
- Atomic schema-v1 recent-files store with newest-first deduplication and bounded eviction

Strictly enforces:
- Invariant I8: zero aggregate or combined quality score keys.
- Invariant I9: stdlib-only, zero network calls.

Unwired by design: production caller is the future ``AP-01`` Tauri app-shell backend bridge.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from types import MappingProxyType
from typing import Any

SIDECAR_SUFFIX = ".stw.json"
RECENT_FILES_SCHEMA_VERSION = 1

SIDECAR_STATUS_ABSENT = "absent"
SIDECAR_STATUS_OK = "ok"
SIDECAR_STATUS_CORRUPT = "corrupt"

CHANGE_STATUS_UNCHANGED = "unchanged"
CHANGE_STATUS_CHANGED = "changed"
CHANGE_STATUS_MISSING = "missing"
CHANGE_STATUS_UNREADABLE = "unreadable"


class DocumentIOError(ValueError):
    """Base typed error for local document I/O operations."""


class ExternalChangeError(DocumentIOError):
    """Raised when saving over a document whose on-disk state diverged from expected SHA-256."""

    def __init__(
        self,
        path: Path,
        *,
        expected_sha256: str,
        actual_sha256: str | None,
        message: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256
        if message is None:
            if actual_sha256 is None:
                message = (
                    f"external change detected for {self.path}: "
                    f"file was deleted on disk (expected sha256 {expected_sha256})"
                )
            else:
                message = (
                    f"external change detected for {self.path}: "
                    f"expected sha256 {expected_sha256}, found {actual_sha256}"
                )
        super().__init__(message)


class SidecarError(DocumentIOError):
    """Raised on invalid, symlinked, or unpersisted document sidecar files."""


class RecentFilesError(DocumentIOError):
    """Raised on invalid, corrupt, wrong-version, or symlinked recent-files store operations."""


def _coerce_path(
    raw: Path | str,
    *,
    error_cls: type[DocumentIOError] = DocumentIOError,
    label: str = "path",
) -> Path:
    if isinstance(raw, Path):
        text = os.fspath(raw)
    elif isinstance(raw, str):
        text = raw
    else:
        raise error_cls(f"{label} must be a str or Path, got {type(raw).__name__}")
    if not text or not text.strip():
        raise error_cls(f"{label} must be non-empty")
    if "\x00" in text:
        raise error_cls(f"{label} must not contain NUL bytes")
    return Path(text)


def _freeze_json_value(value: Any) -> Any:
    """Recursively freeze parsed JSON containers so callers cannot mutate internal state."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): _freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json_value(item) for item in value)
    return value


def _thaw_json_value(value: Any) -> Any:
    """Recursively unwrap Mapping/tuple containers for JSON serialization."""
    if isinstance(value, Mapping):
        return {k: _thaw_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json_value(item) for item in value]
    return value


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fsync_directory_best_effort(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def _lstat_regular_existing(
    path: Path,
    *,
    error_cls: type[DocumentIOError] = DocumentIOError,
    label: str = "file",
) -> os.stat_result:
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise error_cls(f"{label} does not exist: {path}") from exc
    except OSError as exc:
        raise error_cls(f"failed to stat {label} {path}: {exc.strerror or exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise error_cls(f"refusing symlink {label}: {path}")
    if stat.S_ISDIR(st.st_mode):
        raise error_cls(f"refusing directory as {label}: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise error_cls(f"refusing non-regular {label}: {path}")
    return st


def _check_writable_target(
    path: Path,
    *,
    error_cls: type[DocumentIOError] = DocumentIOError,
    label: str = "target",
) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise error_cls(f"failed to stat {label} {path}: {exc.strerror or exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise error_cls(f"refusing symlink {label}: {path}")
    if stat.S_ISDIR(st.st_mode):
        raise error_cls(f"refusing directory as {label}: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise error_cls(f"refusing non-regular {label}: {path}")


def _read_regular_bytes(
    path: Path,
    *,
    error_cls: type[DocumentIOError] = DocumentIOError,
    label: str = "file",
) -> tuple[bytes, os.stat_result]:
    st = _lstat_regular_existing(path, error_cls=error_cls, label=label)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise error_cls(f"failed to read {label} {path}: {exc.strerror or exc}") from exc
    return data, st


def _decode_utf8_strict(
    data: bytes,
    path: Path,
    *,
    error_cls: type[DocumentIOError] = DocumentIOError,
    label: str = "file",
) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise error_cls(
            f"invalid UTF-8 in {label} {path}: {exc.reason} at byte {exc.start}"
        ) from exc


def _encode_utf8_strict(
    text: str,
    path: Path,
    *,
    error_cls: type[DocumentIOError] = DocumentIOError,
    label: str = "file",
) -> bytes:
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise error_cls(
            f"invalid UTF-8 text for {label} {path}: {exc.reason} at position {exc.start}"
        ) from exc


def sidecar_path(doc_path: Path | str) -> Path:
    """Return the sibling sidecar path ``<doc_path>.stw.json``."""
    coerced = _coerce_path(doc_path, error_cls=DocumentIOError, label="doc_path")
    return Path(f"{os.fspath(coerced)}{SIDECAR_SUFFIX}")


@dataclass(frozen=True)
class OpenedDocument:
    """Immutable snapshot of an opened local UTF-8 Markdown document and its sibling sidecar."""

    path: Path
    content: str
    content_sha256: str
    size_bytes: int
    mtime_ns: int
    sidecar_path: Path
    sidecar_status: str
    sidecar_raw: Mapping[str, Any] | None
    sidecar_error: str | None

    def __post_init__(self) -> None:
        if self.sidecar_raw is not None:
            object.__setattr__(self, "sidecar_raw", _freeze_json_value(self.sidecar_raw))


def _inspect_sidecar_readonly(
    sc_path: Path,
) -> tuple[str, Mapping[str, Any] | None, str | None]:
    try:
        st = os.lstat(sc_path)
    except FileNotFoundError:
        return SIDECAR_STATUS_ABSENT, None, None
    except OSError as exc:
        return SIDECAR_STATUS_CORRUPT, None, f"failed to stat sidecar {sc_path}: {exc.strerror or exc}"

    if stat.S_ISLNK(st.st_mode):
        raise SidecarError(f"refusing symlink sidecar: {sc_path}")
    if stat.S_ISDIR(st.st_mode):
        return SIDECAR_STATUS_CORRUPT, None, f"sidecar path is a directory: {sc_path}"
    if not stat.S_ISREG(st.st_mode):
        return SIDECAR_STATUS_CORRUPT, None, f"sidecar path is not a regular file: {sc_path}"

    try:
        raw_bytes = sc_path.read_bytes()
    except OSError as exc:
        return SIDECAR_STATUS_CORRUPT, None, f"failed to read sidecar {sc_path}: {exc.strerror or exc}"

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return (
            SIDECAR_STATUS_CORRUPT,
            None,
            f"invalid UTF-8 in sidecar {sc_path}: {exc.reason} at byte {exc.start}",
        )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return (
            SIDECAR_STATUS_CORRUPT,
            None,
            f"malformed JSON in sidecar {sc_path}: {exc.msg} (line {exc.lineno}, col {exc.colno})",
        )

    if not isinstance(parsed, dict):
        return (
            SIDECAR_STATUS_CORRUPT,
            None,
            f"sidecar root must be a JSON object in {sc_path}, got {type(parsed).__name__}",
        )

    return SIDECAR_STATUS_OK, _freeze_json_value(parsed), None


def open_document(path: Path | str) -> OpenedDocument:
    """Open a local UTF-8 Markdown file verbatim and inspect its sibling sidecar read-only."""
    doc_path = _coerce_path(path, error_cls=DocumentIOError, label="path")
    raw_bytes, st = _read_regular_bytes(doc_path, error_cls=DocumentIOError, label="document")
    content = _decode_utf8_strict(raw_bytes, doc_path, error_cls=DocumentIOError, label="document")
    digest = _sha256_bytes(raw_bytes)

    sc_path = sidecar_path(doc_path)
    sc_status, sc_raw, sc_error = _inspect_sidecar_readonly(sc_path)

    return OpenedDocument(
        path=doc_path,
        content=content,
        content_sha256=digest,
        size_bytes=len(raw_bytes),
        mtime_ns=st.st_mtime_ns,
        sidecar_path=sc_path,
        sidecar_status=sc_status,
        sidecar_raw=sc_raw,
        sidecar_error=sc_error,
    )


def atomic_write_bytes(
    target: Path | str,
    data: bytes,
    *,
    error_cls: type[DocumentIOError] = DocumentIOError,
) -> os.stat_result:
    """Atomically write ``data`` to ``target`` via same-directory temp, fsync, and os.replace."""
    target_path = _coerce_path(target, error_cls=error_cls, label="target")
    if not isinstance(data, (bytes, bytearray)):
        raise error_cls(f"data must be bytes, got {type(data).__name__}")
    _check_writable_target(target_path, error_cls=error_cls, label="target")

    tmp_name: str | None = None
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target_path)
        tmp_name = None
        _fsync_directory_best_effort(target_path.parent)
        return os.lstat(target_path)
    except OSError as exc:
        raise error_cls(f"failed to atomically write {target_path}: {exc.strerror or exc}") from exc
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def atomic_write_text(
    target: Path | str,
    text: str,
    *,
    error_cls: type[DocumentIOError] = DocumentIOError,
) -> os.stat_result:
    """Atomically write UTF-8 ``text`` verbatim to ``target``."""
    target_path = _coerce_path(target, error_cls=error_cls, label="target")
    if not isinstance(text, str):
        raise error_cls(f"text must be a str, got {type(text).__name__}")
    encoded = _encode_utf8_strict(text, target_path, error_cls=error_cls, label="target")
    return atomic_write_bytes(target_path, encoded, error_cls=error_cls)


def _serialize_sidecar(sidecar: Mapping[str, Any]) -> str:
    if not isinstance(sidecar, Mapping):
        raise SidecarError(f"sidecar must be a mapping, got {type(sidecar).__name__}")
    try:
        return json.dumps(
            _thaw_json_value(sidecar),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    except (TypeError, ValueError) as exc:
        raise SidecarError(f"failed to serialize sidecar JSON: {exc}") from exc


def _is_existing_sidecar_corrupt(sc_path: Path) -> tuple[bool, bytes | None]:
    """Return ``(is_corrupt, raw_bytes)`` for an existing regular sidecar file."""
    try:
        st = os.lstat(sc_path)
    except FileNotFoundError:
        return False, None
    except OSError as exc:
        raise SidecarError(f"failed to stat sidecar {sc_path}: {exc.strerror or exc}") from exc

    if stat.S_ISLNK(st.st_mode):
        raise SidecarError(f"refusing symlink sidecar: {sc_path}")
    if not stat.S_ISREG(st.st_mode):
        raise SidecarError(f"refusing non-regular sidecar: {sc_path}")

    try:
        raw_bytes = sc_path.read_bytes()
    except OSError as exc:
        raise SidecarError(f"failed to read sidecar {sc_path}: {exc.strerror or exc}") from exc

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return True, raw_bytes

    if not isinstance(parsed, dict):
        return True, raw_bytes
    return False, None


def _quarantine_corrupt_sidecar_bytes(sc_path: Path, raw_bytes: bytes) -> Path:
    """Write ``raw_bytes`` to the next unused ``<sc_path>.bad-N`` without overwriting."""
    base = os.fspath(sc_path)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    idx = 1
    while True:
        candidate = Path(f"{base}.bad-{idx}")
        try:
            fd = os.open(candidate, flags, 0o600)
        except FileExistsError:
            idx += 1
            continue
        except OSError as exc:
            raise SidecarError(
                f"failed to quarantine corrupt sidecar to {candidate}: {exc.strerror or exc}"
            ) from exc
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            _fsync_directory_best_effort(candidate.parent)
            return candidate
        except OSError as exc:
            try:
                os.unlink(candidate)
            except OSError:
                pass
            raise SidecarError(
                f"failed to write quarantined sidecar {candidate}: {exc.strerror or exc}"
            ) from exc


@dataclass(frozen=True)
class SaveResult:
    """Result of an atomic local document save."""

    path: Path
    content_sha256: str
    size_bytes: int
    mtime_ns: int
    sidecar_written: bool
    quarantined_sidecar: Path | None


def save_document(
    path: Path | str,
    content: str,
    *,
    expected_sha256: str | None = None,
    overwrite_external: bool = False,
    sidecar: Mapping[str, Any] | None = None,
    quarantine_corrupt_sidecar: bool = False,
) -> SaveResult:
    """Atomically save UTF-8 ``content`` with optional external-change guard and sidecar write."""
    doc_path = _coerce_path(path, error_cls=DocumentIOError, label="path")
    if not isinstance(content, str):
        raise DocumentIOError(f"content must be a str, got {type(content).__name__}")
    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not expected_sha256.strip():
            raise DocumentIOError("expected_sha256 must be a non-empty string when provided")

    _check_writable_target(doc_path, error_cls=DocumentIOError, label="document")

    sc_path = sidecar_path(doc_path)
    sidecar_text: str | None = None
    if sidecar is not None:
        sidecar_text = _serialize_sidecar(sidecar)
        _check_writable_target(sc_path, error_cls=SidecarError, label="sidecar")

    if expected_sha256 is not None and not overwrite_external:
        try:
            current_bytes, _ = _read_regular_bytes(
                doc_path, error_cls=DocumentIOError, label="document"
            )
        except DocumentIOError:
            if not doc_path.exists() and not doc_path.is_symlink():
                raise ExternalChangeError(
                    doc_path,
                    expected_sha256=expected_sha256,
                    actual_sha256=None,
                )
            raise
        actual_sha256 = _sha256_bytes(current_bytes)
        if actual_sha256 != expected_sha256:
            raise ExternalChangeError(
                doc_path,
                expected_sha256=expected_sha256,
                actual_sha256=actual_sha256,
            )

    content_bytes = _encode_utf8_strict(
        content, doc_path, error_cls=DocumentIOError, label="document"
    )
    new_sha256 = _sha256_bytes(content_bytes)
    st = atomic_write_bytes(doc_path, content_bytes, error_cls=DocumentIOError)

    sidecar_written = False
    quarantined_sidecar: Path | None = None
    if sidecar_text is not None:
        if quarantine_corrupt_sidecar:
            is_corrupt, corrupt_bytes = _is_existing_sidecar_corrupt(sc_path)
            if is_corrupt and corrupt_bytes is not None:
                quarantined_sidecar = _quarantine_corrupt_sidecar_bytes(sc_path, corrupt_bytes)
        atomic_write_text(sc_path, sidecar_text, error_cls=SidecarError)
        sidecar_written = True

    return SaveResult(
        path=doc_path,
        content_sha256=new_sha256,
        size_bytes=len(content_bytes),
        mtime_ns=st.st_mtime_ns,
        sidecar_written=sidecar_written,
        quarantined_sidecar=quarantined_sidecar,
    )


@dataclass(frozen=True)
class ExternalChangeStatus:
    """Read-only comparison of an on-disk document against an expected SHA-256 digest."""

    path: Path
    status: str
    expected_sha256: str
    current_sha256: str | None
    size_bytes: int | None
    mtime_ns: int | None
    reason: str | None = None


def check_external_change(path: Path | str, expected_sha256: str) -> ExternalChangeStatus:
    """Check read-only whether ``path`` on disk is unchanged, changed, missing, or unreadable."""
    try:
        doc_path = _coerce_path(path, error_cls=DocumentIOError, label="path")
    except DocumentIOError as exc:
        return ExternalChangeStatus(
            path=Path(str(path)) if isinstance(path, (str, Path)) else Path(""),
            status=CHANGE_STATUS_UNREADABLE,
            expected_sha256=expected_sha256,
            current_sha256=None,
            size_bytes=None,
            mtime_ns=None,
            reason=str(exc),
        )

    try:
        st = os.lstat(doc_path)
    except FileNotFoundError:
        return ExternalChangeStatus(
            path=doc_path,
            status=CHANGE_STATUS_MISSING,
            expected_sha256=expected_sha256,
            current_sha256=None,
            size_bytes=None,
            mtime_ns=None,
            reason="file does not exist",
        )
    except OSError as exc:
        return ExternalChangeStatus(
            path=doc_path,
            status=CHANGE_STATUS_UNREADABLE,
            expected_sha256=expected_sha256,
            current_sha256=None,
            size_bytes=None,
            mtime_ns=None,
            reason=f"failed to stat file: {exc.strerror or exc}",
        )

    if stat.S_ISLNK(st.st_mode):
        return ExternalChangeStatus(
            path=doc_path,
            status=CHANGE_STATUS_UNREADABLE,
            expected_sha256=expected_sha256,
            current_sha256=None,
            size_bytes=None,
            mtime_ns=None,
            reason="refusing symlink",
        )
    if stat.S_ISDIR(st.st_mode):
        return ExternalChangeStatus(
            path=doc_path,
            status=CHANGE_STATUS_UNREADABLE,
            expected_sha256=expected_sha256,
            current_sha256=None,
            size_bytes=None,
            mtime_ns=None,
            reason="path is a directory",
        )
    if not stat.S_ISREG(st.st_mode):
        return ExternalChangeStatus(
            path=doc_path,
            status=CHANGE_STATUS_UNREADABLE,
            expected_sha256=expected_sha256,
            current_sha256=None,
            size_bytes=None,
            mtime_ns=None,
            reason="path is not a regular file",
        )

    try:
        raw_bytes = doc_path.read_bytes()
    except OSError as exc:
        return ExternalChangeStatus(
            path=doc_path,
            status=CHANGE_STATUS_UNREADABLE,
            expected_sha256=expected_sha256,
            current_sha256=None,
            size_bytes=None,
            mtime_ns=None,
            reason=f"failed to read file: {exc.strerror or exc}",
        )

    current_sha256 = _sha256_bytes(raw_bytes)
    status = (
        CHANGE_STATUS_UNCHANGED
        if current_sha256 == expected_sha256
        else CHANGE_STATUS_CHANGED
    )
    return ExternalChangeStatus(
        path=doc_path,
        status=status,
        expected_sha256=expected_sha256,
        current_sha256=current_sha256,
        size_bytes=len(raw_bytes),
        mtime_ns=st.st_mtime_ns,
        reason=None,
    )


@dataclass(frozen=True)
class RecentFileEntry:
    """Single entry in the persisted recent-files store."""

    path: str
    opened_at: str
    content_sha256: str | None = None


def _is_existing_regular_non_symlink(path_str: str) -> bool:
    try:
        st = os.lstat(path_str)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode)


class RecentFilesStore:
    """Atomic local schema-v1 JSON store of recently opened documents."""

    def __init__(self, store_path: Path | str, *, max_entries: int = 10) -> None:
        self._path = _coerce_path(store_path, error_cls=RecentFilesError, label="store_path")
        if type(max_entries) is not int or max_entries < 1:
            raise RecentFilesError(
                f"max_entries must be a positive integer, got {max_entries!r}"
            )
        self._max_entries = max_entries

    @property
    def path(self) -> Path:
        return self._path

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def _normalize_doc_path(self, raw: Path | str, *, refuse_symlink: bool) -> str:
        coerced = _coerce_path(raw, error_cls=RecentFilesError, label="path")
        if refuse_symlink and coerced.is_symlink():
            raise RecentFilesError(f"refusing symlink document path: {coerced}")
        try:
            resolved = coerced.resolve(strict=False)
        except OSError as exc:
            raise RecentFilesError(
                f"failed to resolve path {coerced}: {exc.strerror or exc}"
            ) from exc
        return os.fspath(resolved)

    def _read_entries(self) -> list[RecentFileEntry]:
        try:
            st = os.lstat(self._path)
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise RecentFilesError(
                f"failed to stat recent-files store {self._path}: {exc.strerror or exc}"
            ) from exc

        if stat.S_ISLNK(st.st_mode):
            raise RecentFilesError(f"recent-files store must not be a symlink: {self._path}")
        if stat.S_ISDIR(st.st_mode):
            raise RecentFilesError(f"recent-files store path is a directory: {self._path}")
        if not stat.S_ISREG(st.st_mode):
            raise RecentFilesError(f"recent-files store is not a regular file: {self._path}")

        try:
            raw_bytes = self._path.read_bytes()
        except OSError as exc:
            raise RecentFilesError(
                f"failed to read recent-files store {self._path}: {exc.strerror or exc}"
            ) from exc

        raw_text = _decode_utf8_strict(
            raw_bytes, self._path, error_cls=RecentFilesError, label="recent-files store"
        )
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RecentFilesError(
                f"corrupt JSON in recent-files store {self._path}: "
                f"{exc.msg} (line {exc.lineno}, col {exc.colno})"
            ) from exc

        if not isinstance(payload, dict):
            raise RecentFilesError(
                f"corrupt recent-files store {self._path}: root must be a JSON object"
            )

        schema_version = payload.get("schema_version")
        if type(schema_version) is not int or schema_version != RECENT_FILES_SCHEMA_VERSION:
            raise RecentFilesError(
                f"unsupported schema_version {schema_version!r} in {self._path}"
            )

        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, list):
            raise RecentFilesError(
                f"corrupt recent-files store {self._path}: 'entries' must be a list"
            )

        entries: list[RecentFileEntry] = []
        for idx, item in enumerate(raw_entries):
            if not isinstance(item, dict):
                raise RecentFilesError(
                    f"corrupt recent-files store {self._path}: entry {idx} must be an object"
                )
            raw_path = item.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
                raise RecentFilesError(
                    f"corrupt recent-files store {self._path}: entry {idx} has invalid 'path'"
                )
            raw_opened_at = item.get("opened_at")
            if not isinstance(raw_opened_at, str) or not raw_opened_at.strip():
                raise RecentFilesError(
                    f"corrupt recent-files store {self._path}: entry {idx} has invalid 'opened_at'"
                )
            raw_sha = item.get("content_sha256")
            if raw_sha is not None and (not isinstance(raw_sha, str) or not raw_sha.strip()):
                raise RecentFilesError(
                    f"corrupt recent-files store {self._path}: entry {idx} has invalid 'content_sha256'"
                )
            entries.append(
                RecentFileEntry(
                    path=raw_path,
                    opened_at=raw_opened_at,
                    content_sha256=raw_sha,
                )
            )
        return entries

    def _write_entries(self, entries: list[RecentFileEntry]) -> None:
        _check_writable_target(self._path, error_cls=RecentFilesError, label="recent-files store")
        payload = {
            "schema_version": RECENT_FILES_SCHEMA_VERSION,
            "entries": [
                {
                    "path": entry.path,
                    "opened_at": entry.opened_at,
                    "content_sha256": entry.content_sha256,
                }
                for entry in entries[: self._max_entries]
            ],
        }
        serialized = (
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n"
        )
        atomic_write_text(self._path, serialized, error_cls=RecentFilesError)

    def record_open(
        self,
        path: Path | str,
        *,
        content_sha256: str | None = None,
        opened_at: str | None = None,
    ) -> RecentFileEntry:
        """Record an opened document newest-first (deduplicated, capped) and persist atomically."""
        norm_path = self._normalize_doc_path(path, refuse_symlink=True)
        if content_sha256 is not None and (
            not isinstance(content_sha256, str) or not content_sha256.strip()
        ):
            raise RecentFilesError("content_sha256 must be a non-empty string when provided")
        timestamp = _utc_now_iso() if opened_at is None else opened_at
        if not isinstance(timestamp, str) or not timestamp.strip():
            raise RecentFilesError("opened_at must be a non-empty string")

        entries = self._read_entries()
        entry = RecentFileEntry(
            path=norm_path,
            opened_at=timestamp,
            content_sha256=content_sha256,
        )
        updated = [entry, *(e for e in entries if e.path != norm_path)][: self._max_entries]
        self._write_entries(updated)
        return entry

    def list_recent(self, *, existing_only: bool = False) -> tuple[RecentFileEntry, ...]:
        """Return recent entries as an immutable tuple, optionally filtered to existing files."""
        entries = self._read_entries()
        if existing_only:
            entries = [e for e in entries if _is_existing_regular_non_symlink(e.path)]
        return tuple(entries)

    def prune_missing(self) -> tuple[RecentFileEntry, ...]:
        """Remove entries whose target files no longer exist as regular non-symlink files."""
        entries = self._read_entries()
        kept = [e for e in entries if _is_existing_regular_non_symlink(e.path)]
        if len(kept) != len(entries):
            self._write_entries(kept)
        return tuple(kept)

    def remove(self, path: Path | str) -> bool:
        """Remove ``path`` from the recent-files store atomically; returns True if removed."""
        norm_path = self._normalize_doc_path(path, refuse_symlink=False)
        entries = self._read_entries()
        kept = [e for e in entries if e.path != norm_path]
        if len(kept) == len(entries):
            return False
        self._write_entries(kept)
        return True

    def clear(self) -> None:
        """Atomically clear all entries from the recent-files store."""
        self._write_entries([])
