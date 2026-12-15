"""LB-05: Automatic inventory-version relabel trigger for LLM pre-label stores.

Detects when a genre move inventory changes (version bump or content hash change),
when the prompt version changes, or when a different model is requested against an
existing append-only JSONL pre-label store (``experiments/prelabel.py`` shape), and
plans or runs targeted relabelling for stale or unlabelled items behind gate ``G-01``.

Invariants:
  - I6: ``run_relabel`` refuses when ``require_gate=True`` (default) and ``dry_run=False``
    unless gate ``G-01`` reads ``passed`` via ``analysis.signal_gates.gate_passed``.
  - I8: No aggregate quality score is computed or emitted.
  - I9: Pure stdlib + local modules only; offline, zero outbound network, remote URLs
    refused for local store paths.

Scale / memory:
  Streams ``labels_path`` line-by-line; memory is ``O(items + distinct labelled ids)``
  plus distinct version tuples seen.

Unwired by design:
  Production caller of ``service.genre.validate_genre`` / ``version_key``,
  ``experiments.prelabel.prelabel`` / ``PROMPT_VERSION``,
  ``service.annotation_store.AnnotationStore``, and
  ``analysis.signal_gates.gate_passed``. Live corpus scheduling remains unwired by
  design until gate ``G-01`` passes (``LB-02`` / ``LB-05``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from experiments.prelabel import PROMPT_VERSION, prelabel
from service.annotation_store import AnnotationStore, AnnotationStoreError
from service.genre import GenreFileError, load_genre, validate_genre, version_key

_REMOTE_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")


class RelabelTriggerError(ValueError):
    """Malformed input, unsafe path, invalid genre, duplicate id, or corrupt JSONL."""


class GateNotPassedError(RuntimeError):
    """Raised when gated relabelling is invoked while G-01 has not passed (I6)."""


@dataclass(frozen=True)
class InventoryVersionStatus:
    genre_version: int | str
    genre_hash: str
    prompt_version: int
    model_id: str
    total_items: int
    current_count: int
    stale_count: int
    unlabelled_count: int
    expert_protected_count: int
    pending_ids: tuple[str, ...]
    needs_relabel: bool
    seen_versions: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class RelabelRunResult:
    status: InventoryVersionStatus
    relabelled_count: int
    invalid_reply_count: int
    skipped_current_count: int
    skipped_expert_count: int
    out_path: str
    genre_version: int | str
    genre_hash: str
    prompt_version: int
    model_id: str
    dry_run: bool


class _ModelWithId:
    """Thin forwarding wrapper ensuring ``prelabel`` records the requested ``model_id``."""

    def __init__(self, wrapped, model_id: str) -> None:
        self._wrapped = wrapped
        self.model_id = model_id

    def __call__(self, prompt: str) -> str:
        return self._wrapped(prompt)

    def __getattr__(self, name: str):
        return getattr(self._wrapped, name)


def _require_non_empty_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RelabelTriggerError(f"{field} must be a non-empty string")
    return value


def _require_prompt_version(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RelabelTriggerError("prompt_version must be an integer >= 1 (bool rejected)")
    return value


def _require_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise RelabelTriggerError(f"{field} must be a bool")
    return value


def _validate_local_path(
    path: str | os.PathLike,
    *,
    field: str,
    must_exist: bool,
) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        raise RelabelTriggerError(f"{field} must be a string or PathLike")
    raw_str = os.fspath(path)
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise RelabelTriggerError(f"{field} must not be empty")
    if _REMOTE_SCHEME_RE.match(raw_str.strip()):
        raise RelabelTriggerError(f"{field} must be a local filesystem path, not a URL")

    target = Path(raw_str)
    if target.is_symlink():
        raise RelabelTriggerError(f"{field} symlink path refused")
    if target.exists():
        if target.is_dir() or not target.is_file():
            raise RelabelTriggerError(f"{field} must be a regular file, not a directory or special file")
    elif must_exist:
        raise RelabelTriggerError(f"{field} does not exist")
    return target


def _collect_items(items: Iterable[Mapping[str, object]]) -> tuple[list[dict], list[str], set[str]]:
    collected: list[dict] = []
    ordered_ids: list[str] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise RelabelTriggerError(f"items[{idx}] must be a mapping")
        sid = _require_non_empty_str(item.get("sentence_id"), f"items[{idx}].sentence_id")
        if sid in seen_ids:
            raise RelabelTriggerError(f"duplicate sentence_id in items: {sid!r}")
        seen_ids.add(sid)
        ordered_ids.append(sid)
        collected.append(dict(item))
    return collected, ordered_ids, seen_ids


def _record_is_current(
    record: dict,
    *,
    genre_version: int | str,
    genre_hash: str,
    model_id: str,
    prompt_version: int,
) -> bool:
    rec_gv = record.get("genre_version")
    rec_pv = record.get("prompt_version", 1)
    if isinstance(rec_gv, bool) or isinstance(rec_pv, bool):
        return False
    return (
        rec_gv == genre_version
        and record.get("genre_hash") == genre_hash
        and record.get("model") == model_id
        and rec_pv == prompt_version
    )


def _scan_labels_store(
    labels_path: Path,
    *,
    item_ids: set[str],
    genre_version: int | str,
    genre_hash: str,
    model_id: str,
    prompt_version: int,
) -> tuple[set[str], set[str], tuple[dict[str, object], ...]]:
    current_ids: set[str] = set()
    stale_ids: set[str] = set()
    seen_keys: set[tuple[object, object, object, object]] = set()

    if not labels_path.exists():
        return current_ids, stale_ids, ()

    try:
        fh = labels_path.open("r", encoding="utf-8")
    except OSError as exc:
        raise RelabelTriggerError(f"cannot open labels_path: {exc.strerror or type(exc).__name__}") from None

    try:
        with fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                has_newline = line.endswith("\n")
                try:
                    obj = json.loads(line)
                except ValueError:
                    if not has_newline:
                        # Tolerate a torn final line without trailing newline (experiments.prelabel semantics).
                        continue
                    raise RelabelTriggerError(
                        f"labels_path line {lineno}: malformed JSON record"
                    ) from None
                if not isinstance(obj, dict):
                    raise RelabelTriggerError(
                        f"labels_path line {lineno}: expected JSON object"
                    )
                sid = obj.get("sentence_id")
                if not isinstance(sid, str) or not sid.strip():
                    continue

                rec_gv = obj.get("genre_version")
                rec_gh = obj.get("genre_hash")
                rec_pv = obj.get("prompt_version", 1)
                rec_model = obj.get("model")
                seen_keys.add((rec_gv, rec_gh, rec_pv, rec_model))

                if sid in item_ids:
                    if _record_is_current(
                        obj,
                        genre_version=genre_version,
                        genre_hash=genre_hash,
                        model_id=model_id,
                        prompt_version=prompt_version,
                    ):
                        current_ids.add(sid)
                    else:
                        stale_ids.add(sid)
    except UnicodeDecodeError:
        raise RelabelTriggerError("labels_path is not valid UTF-8") from None
    except OSError as exc:
        raise RelabelTriggerError(f"error reading labels_path: {exc.strerror or type(exc).__name__}") from None

    seen_versions = tuple(
        {
            "genre_version": gv,
            "genre_hash": gh,
            "prompt_version": pv,
            "model": m,
        }
        for gv, gh, pv, m in sorted(
            seen_keys,
            key=lambda t: (
                "" if t[0] is None else str(t[0]),
                "" if t[1] is None else str(t[1]),
                "" if t[2] is None else str(t[2]),
                "" if t[3] is None else str(t[3]),
            ),
        )
    )
    return current_ids, stale_ids, seen_versions


def _load_active_expert_ids(annotation_store: AnnotationStore, genre: dict) -> set[str]:
    if not isinstance(annotation_store, AnnotationStore):
        raise RelabelTriggerError("annotation_store must be an AnnotationStore instance")
    _validate_local_path(annotation_store.path, field="annotation_store.path", must_exist=False)
    try:
        records = annotation_store.read(genre)
    except (AnnotationStoreError, OSError, UnicodeDecodeError) as exc:
        raise RelabelTriggerError(f"cannot read annotation store: {type(exc).__name__}") from None
    return {
        rec["sentence_id"]
        for rec in records
        if isinstance(rec, dict) and isinstance(rec.get("sentence_id"), str) and rec["sentence_id"].strip()
    }


def plan_relabel(
    items: Iterable[Mapping[str, object]],
    genre: dict,
    labels_path: str | os.PathLike,
    *,
    model_id: str,
    prompt_version: int = PROMPT_VERSION,
    annotation_store: AnnotationStore | None = None,
    skip_expert_labelled: bool = False,
) -> InventoryVersionStatus:
    """Inspect ``labels_path`` against ``genre`` and plan relabelling without mutating disk."""
    try:
        validate_genre(genre)
    except GenreFileError as exc:
        field = exc.field or "schema"
        raise RelabelTriggerError(f"invalid genre ({field})") from None

    checked_model_id = _require_non_empty_str(model_id, "model_id")
    checked_prompt_version = _require_prompt_version(prompt_version)
    checked_skip_expert = _require_bool(skip_expert_labelled, "skip_expert_labelled")
    checked_labels_path = _validate_local_path(labels_path, field="labels_path", must_exist=False)

    _, ordered_ids, item_ids = _collect_items(items)
    vkey = version_key(genre)
    genre_version = vkey["genre_version"]
    genre_hash = vkey["genre_hash"]

    current_ids, stale_ids, seen_versions = _scan_labels_store(
        checked_labels_path,
        item_ids=item_ids,
        genre_version=genre_version,
        genre_hash=genre_hash,
        model_id=checked_model_id,
        prompt_version=checked_prompt_version,
    )

    expert_active_ids: set[str] = set()
    if checked_skip_expert and annotation_store is not None:
        expert_active_ids = _load_active_expert_ids(annotation_store, genre)

    current_count = 0
    stale_count = 0
    unlabelled_count = 0
    expert_protected_count = 0
    pending_ids: list[str] = []

    for sid in ordered_ids:
        if sid in current_ids:
            current_count += 1
            continue
        if sid in stale_ids:
            stale_count += 1
        else:
            unlabelled_count += 1
        if sid in expert_active_ids:
            expert_protected_count += 1
            continue
        pending_ids.append(sid)

    pending_tuple = tuple(pending_ids)
    return InventoryVersionStatus(
        genre_version=genre_version,
        genre_hash=genre_hash,
        prompt_version=checked_prompt_version,
        model_id=checked_model_id,
        total_items=len(ordered_ids),
        current_count=current_count,
        stale_count=stale_count,
        unlabelled_count=unlabelled_count,
        expert_protected_count=expert_protected_count,
        pending_ids=pending_tuple,
        needs_relabel=bool(pending_tuple),
        seen_versions=seen_versions,
    )


def run_relabel(
    items: Iterable[Mapping[str, object]],
    genre: dict,
    labels_path: str | os.PathLike,
    *,
    model,
    model_id: str | None = None,
    prompt_version: int = PROMPT_VERSION,
    annotation_store: AnnotationStore | None = None,
    skip_expert_labelled: bool = False,
    results_dir: str | os.PathLike | None = DEFAULT_RESULTS_DIR,
    require_gate: bool = True,
    dry_run: bool = False,
    max_retries: int = 2,
) -> RelabelRunResult:
    """Plan and optionally execute append-only relabelling behind gate G-01 (I6)."""
    checked_require_gate = _require_bool(require_gate, "require_gate")
    checked_dry_run = _require_bool(dry_run, "dry_run")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise RelabelTriggerError("max_retries must be a non-negative integer")

    # Invariant I6: enforce gate G-01 before touching disk or calling model.
    if checked_require_gate and not checked_dry_run:
        base_dir = DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir)
        if not gate_passed(base_dir / "G-01.md"):
            raise GateNotPassedError(
                f"Gate G-01 has not passed in {base_dir}; "
                "refusing automatic LLM relabelling (invariant I6)"
            )

    resolved_model_id = (
        model_id if model_id is not None else getattr(model, "model_id", "unknown")
    )
    checked_model_id = _require_non_empty_str(resolved_model_id, "model_id")
    checked_prompt_version = _require_prompt_version(prompt_version)

    collected_items, _, _ = _collect_items(items)
    status = plan_relabel(
        collected_items,
        genre,
        labels_path,
        model_id=checked_model_id,
        prompt_version=checked_prompt_version,
        annotation_store=annotation_store,
        skip_expert_labelled=skip_expert_labelled,
    )

    out_path_str = os.fspath(labels_path)
    if checked_dry_run or not status.needs_relabel:
        return RelabelRunResult(
            status=status,
            relabelled_count=0,
            invalid_reply_count=0,
            skipped_current_count=status.current_count,
            skipped_expert_count=status.expert_protected_count,
            out_path=out_path_str,
            genre_version=status.genre_version,
            genre_hash=status.genre_hash,
            prompt_version=status.prompt_version,
            model_id=status.model_id,
            dry_run=checked_dry_run,
        )

    if not callable(model):
        raise RelabelTriggerError("model must be callable when dry_run=False")
    if checked_prompt_version != PROMPT_VERSION:
        raise RelabelTriggerError(
            f"cannot execute prelabel for prompt_version={checked_prompt_version}; "
            f"current experiments.prelabel.PROMPT_VERSION is {PROMPT_VERSION}"
        )

    pending_set = set(status.pending_ids)
    pending_items = [it for it in collected_items if it["sentence_id"] in pending_set]
    effective_model = (
        model
        if getattr(model, "model_id", "unknown") == checked_model_id
        else _ModelWithId(model, checked_model_id)
    )
    records = prelabel(
        pending_items,
        genre,
        effective_model,
        out_path=out_path_str,
        max_retries=max_retries,
    )
    invalid_count = sum(1 for rec in records if rec.get("invalid_reply") is True)
    return RelabelRunResult(
        status=status,
        relabelled_count=len(records),
        invalid_reply_count=invalid_count,
        skipped_current_count=status.current_count,
        skipped_expert_count=status.expert_protected_count,
        out_path=out_path_str,
        genre_version=status.genre_version,
        genre_hash=status.genre_hash,
        prompt_version=status.prompt_version,
        model_id=status.model_id,
        dry_run=False,
    )


def status_to_dict(status: InventoryVersionStatus) -> dict[str, object]:
    """Deterministic, JSON-serializable, privacy-safe status summary (no raw text, no I8 scores)."""
    return {
        "genre_version": status.genre_version,
        "genre_hash": status.genre_hash,
        "prompt_version": status.prompt_version,
        "model_id": status.model_id,
        "total_items": status.total_items,
        "current_count": status.current_count,
        "stale_count": status.stale_count,
        "unlabelled_count": status.unlabelled_count,
        "expert_protected_count": status.expert_protected_count,
        "pending_ids": list(status.pending_ids),
        "needs_relabel": status.needs_relabel,
        "seen_versions": [dict(v) for v in status.seen_versions],
    }


def result_to_dict(result: RelabelRunResult) -> dict[str, object]:
    """Deterministic, JSON-serializable, privacy-safe run result summary (no raw text, no I8 scores)."""
    return {
        "status": status_to_dict(result.status),
        "relabelled_count": result.relabelled_count,
        "invalid_reply_count": result.invalid_reply_count,
        "skipped_current_count": result.skipped_current_count,
        "skipped_expert_count": result.skipped_expert_count,
        "out_path": result.out_path,
        "genre_version": result.genre_version,
        "genre_hash": result.genre_hash,
        "prompt_version": result.prompt_version,
        "model_id": result.model_id,
        "dry_run": result.dry_run,
    }


def _read_items_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    raise RelabelTriggerError(f"items line {lineno}: malformed JSON") from None
                if not isinstance(obj, dict):
                    raise RelabelTriggerError(f"items line {lineno}: expected JSON object")
                items.append(obj)
    except UnicodeDecodeError:
        raise RelabelTriggerError("items file is not valid UTF-8") from None
    except OSError as exc:
        raise RelabelTriggerError(f"cannot read items file: {exc.strerror or type(exc).__name__}") from None
    return items


def main(argv: list[str] | None = None) -> int:
    """Read-only planning CLI for inventory-version relabel detection."""
    parser = argparse.ArgumentParser(prog="python3 -m analysis.relabel_trigger")
    parser.add_argument("--genre", required=True, help="Path to genre JSON file")
    parser.add_argument("--items", required=True, help="Path to items JSONL file")
    parser.add_argument("--labels", required=True, help="Path to LLM pre-labels JSONL file")
    parser.add_argument("--model-id", required=True, help="Target model id")
    parser.add_argument("--annotations", default=None, help="Optional AnnotationStore JSONL path")
    parser.add_argument("--skip-expert", action="store_true", help="Exclude active current-version expert labels")
    parser.add_argument("--check", action="store_true", help="Exit 3 when relabelling is needed")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON status to stdout")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    try:
        genre_path = _validate_local_path(args.genre, field="--genre", must_exist=True)
        items_path = _validate_local_path(args.items, field="--items", must_exist=True)
        labels_path = _validate_local_path(args.labels, field="--labels", must_exist=False)
        genre = load_genre(genre_path)
        items = _read_items_jsonl(items_path)
        store = None
        if args.annotations is not None:
            ann_path = _validate_local_path(args.annotations, field="--annotations", must_exist=False)
            store = AnnotationStore(str(ann_path))
        status = plan_relabel(
            items,
            genre,
            labels_path,
            model_id=args.model_id,
            annotation_store=store,
            skip_expert_labelled=bool(args.skip_expert),
        )
    except GenreFileError as exc:
        field = exc.field or "schema"
        print(f"error: invalid genre ({field})", file=sys.stderr)
        return 2
    except RelabelTriggerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        json.dump(status_to_dict(status), sys.stdout, sort_keys=True)
        sys.stdout.write("\n")
    else:
        print(
            f"relabel_trigger: v{status.genre_version} ({status.genre_hash[:12]}) "
            f"total={status.total_items} current={status.current_count} "
            f"stale={status.stale_count} unlabelled={status.unlabelled_count} "
            f"expert_protected={status.expert_protected_count} "
            f"pending={len(status.pending_ids)} needs_relabel={status.needs_relabel}"
        )

    if args.check and status.needs_relabel:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
