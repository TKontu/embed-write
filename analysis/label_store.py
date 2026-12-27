"""DS-01 candidate label store: slow-layer verdicts and IN-05 expert corrections as candidate training labels.

Append-only JSON Lines (UTF-8, one object per line). Records match the
analysis.label_precedence.resolve_labels and analysis.distill_scheduler candidate contracts
with source "slow_layer" or "expert".

Writer hardening:
- Both append() and append_expert() share a single hardened writer that refuses symlinks
  and non-regular files (lstat + O_NOFOLLOW + fstat), creates missing parent directories,
  and enforces 0o600 file permissions.
- Concurrent writers are serialized within a process via a per-instance threading.Lock and
  across processes via POSIX advisory file locking (fcntl.flock LOCK_EX when available).

Connections:
- Production callers: editor/demo/server.js (--candidate-labels) and ingest_demo_corrections()
  feed expert corrections; analysis/slow_path.py feeds slow-layer verdicts;
  analysis/distill_scheduler.py (DS-03) consumes CandidateLabelStore.
Residual: no log rotation.
"""

import json
import math
import os
import stat
import threading

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None

_CORRECTIONS_SUFFIX = ".corrections.json"
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _require_str(name, value):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty str")


def _require_timestamp(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("timestamp must be a finite int or float")


def _refuse_symlink_or_nonregular(path, *, allow_missing=True):
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        if allow_missing:
            return
        raise
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError("refusing symlink or non-regular file")


class CandidateLabelStore:
    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        # Keep a name-mangled alias so subclasses defining their own self._lock
        # (e.g. _RestrictedCandidateLabelStore) cannot self-deadlock around super().append().
        self.__write_lock = self._lock

    def _append_line(self, line: str) -> None:
        """Refuse symlinks/non-regular files, lock in-process and cross-process, enforce 0o600, and append."""
        _refuse_symlink_or_nonregular(self.path, allow_missing=True)
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_NOFOLLOW
        data = line.encode("utf-8")
        with self.__write_lock:
            _refuse_symlink_or_nonregular(self.path, allow_missing=True)
            fd = os.open(self.path, flags, 0o600)
            locked = False
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("refusing symlink or non-regular file")
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    locked = True
                os.chmod(fd, 0o600)
                view = memoryview(data)
                written = 0
                while written < len(data):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("short write while appending candidate label")
                    written += n
            finally:
                if locked and fcntl is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                os.close(fd)

    def append(self, node_id, label, model_version, timestamp):
        """Validate, refuse symlinks, and append one slow_layer JSONL line with 0o600 mode."""
        _require_str("node_id", node_id)
        _require_str("label", label)
        _require_str("model_version", model_version)
        _require_timestamp(timestamp)
        record = {
            "node_id": node_id,
            "label": label,
            "source": "slow_layer",
            "model_version": model_version,
            "timestamp": timestamp,
        }
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        self._append_line(line)

    def append_expert(self, node_id, label, timestamp):
        """Validate, refuse symlinks, and append one canonical expert JSONL line with 0o600 mode."""
        _require_str("node_id", node_id)
        _require_str("label", label)
        _require_timestamp(timestamp)
        record = {
            "node_id": node_id,
            "label": label,
            "source": "expert",
            "timestamp": timestamp,
        }
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        self._append_line(line)

    def iter_candidates(self):
        """Yield stored records in file order, streaming line by line."""
        _refuse_symlink_or_nonregular(self.path, allow_missing=True)
        try:
            fd = os.open(self.path, os.O_RDONLY | _O_NOFOLLOW)
        except FileNotFoundError:
            return
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("refusing symlink or non-regular file")
            fh = os.fdopen(fd, "r", encoding="utf-8")
            fd = -1
        finally:
            if fd >= 0:
                os.close(fd)
        with fh:
            for lineno, line in enumerate(fh, start=1):
                try:
                    if not line.endswith("\n"):
                        raise ValueError("truncated (no newline)")
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("not a JSON object")
                except ValueError as exc:
                    raise ValueError(f"{self.path}: line {lineno}: malformed record: {exc}") from None
                yield record


def ingest_demo_corrections(corrections_dir, store):
    """Stream *.corrections.json files in sorted order into CandidateLabelStore idempotently.

    Refuses symlinks and malformed records fail-closed. Returns counts without aggregate keys.
    """
    if not isinstance(store, CandidateLabelStore):
        raise TypeError(f"store must be a CandidateLabelStore, got {type(store).__name__}")
    corr_dir = os.fspath(corrections_dir)
    try:
        dir_st = os.lstat(corr_dir)
    except FileNotFoundError:
        return {"files_read": 0, "ingested": 0, "skipped_existing": 0}
    if stat.S_ISLNK(dir_st.st_mode) or not stat.S_ISDIR(dir_st.st_mode):
        raise ValueError("refusing symlink or non-directory corrections_dir")

    _refuse_symlink_or_nonregular(store.path, allow_missing=True)

    existing = {
        (rec.get("node_id"), rec.get("label"), rec.get("source"), rec.get("timestamp"))
        for rec in store.iter_candidates()
    }

    files_read = 0
    ingested = 0
    skipped_existing = 0

    for filename in sorted(os.listdir(corr_dir)):
        if not filename.endswith(_CORRECTIONS_SUFFIX):
            continue
        stem = filename[: -len(_CORRECTIONS_SUFFIX)]
        if not stem:
            raise ValueError("corrections filename must have a non-empty stem")
        file_path = os.path.join(corr_dir, filename)
        _refuse_symlink_or_nonregular(file_path, allow_missing=False)

        fd = os.open(file_path, os.O_RDONLY | _O_NOFOLLOW)
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            try:
                raw_records = json.load(fh)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{filename}: invalid JSON: {exc.msg}") from None

        if not isinstance(raw_records, list):
            raise ValueError(f"{filename}: corrections file must contain a JSON array")

        validated = []
        for idx, rec in enumerate(raw_records):
            if not isinstance(rec, dict):
                raise ValueError(f"{filename}[{idx}]: record must be a JSON object")
            block = rec.get("block")
            if isinstance(block, bool) or not isinstance(block, int) or block < 0:
                raise ValueError(f"{filename}[{idx}]: block must be a non-negative int")
            label = rec.get("label")
            _require_str("label", label)
            if rec.get("source") != "expert":
                raise ValueError(f"{filename}[{idx}]: source must be 'expert'")
            timestamp = rec.get("timestamp")
            _require_timestamp(timestamp)
            node_id = f"{stem}#block-{block}"
            validated.append((node_id, label, timestamp))

        files_read += 1
        for node_id, label, timestamp in validated:
            key = (node_id, label, "expert", timestamp)
            if key in existing:
                skipped_existing += 1
            else:
                store.append_expert(node_id, label, timestamp)
                existing.add(key)
                ingested += 1

    return {
        "files_read": files_read,
        "ingested": ingested,
        "skipped_existing": skipped_existing,
    }
