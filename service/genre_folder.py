"""Local genre folder catalog and per-document genre selection store (AP-03).

Loads and validates versioned genre JSON files from a local folder using
``service.genre.load_genre`` and ``service.genre.content_hash`` (invariant I3:
fixed legend per genre; invariant I9: offline local-only; invariant I8: no
combined quality scores). Persists per-document genre selections atomically in
a single local JSON file without mutating document files.

Unwired by design: production caller is the app shell (AP-01) when connecting
document open and per-document genre selection.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Callable

from service.genre import GenreFileError, content_hash, load_genre

STORE_SCHEMA_VERSION = 1

STATUS_UNASSIGNED = "unassigned"
STATUS_OK = "ok"
STATUS_VERSION_CHANGED = "version_changed"
STATUS_MISSING_GENRE = "missing_genre"

_PATH_SEP_RE = re.compile(r"[/\\]")


class GenreFolderError(ValueError):
    """Raised on invalid genre folder, genre file, doc key, or selection store."""


@dataclass(frozen=True)
class GenreEntry:
    """Validated genre entry loaded from a local genre folder."""

    genre_id: str
    display_name: str
    version: int
    content_hash: str
    path: Path
    genre: dict

    def __post_init__(self) -> None:
        object.__setattr__(self, "genre", copy.deepcopy(self.genre))

    def copy(self) -> GenreEntry:
        """Return a defensively copied entry so callers cannot mutate cached dicts."""
        return GenreEntry(
            genre_id=self.genre_id,
            display_name=self.display_name,
            version=self.version,
            content_hash=self.content_hash,
            path=self.path,
            genre=self.genre,
        )


class GenreCatalog:
    """Immutable-view catalog of validated genres loaded from a local folder."""

    def __init__(self, folder: Path, entries: tuple[GenreEntry, ...]) -> None:
        self._folder = Path(folder)
        self._entries = tuple(entry.copy() for entry in entries)
        self._by_id = {entry.genre_id: entry for entry in self._entries}

    @property
    def folder(self) -> Path:
        return self._folder

    def list_genres(self) -> tuple[GenreEntry, ...]:
        return tuple(entry.copy() for entry in self._entries)

    def genre_ids(self) -> tuple[str, ...]:
        return tuple(entry.genre_id for entry in self._entries)

    def get(self, genre_id: str) -> GenreEntry | None:
        entry = self._by_id.get(genre_id)
        return entry.copy() if entry is not None else None

    def require(self, genre_id: str) -> GenreEntry:
        entry = self.get(genre_id)
        if entry is None:
            raise GenreFolderError(
                f"genre {genre_id!r} not found in catalog folder {self._folder}"
            )
        return entry

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, genre_id: object) -> bool:
        return isinstance(genre_id, str) and genre_id in self._by_id


def load_genre_folder(folder: Path | str) -> GenreCatalog:
    """Load and validate all immediate ``*.json`` genre files from ``folder``."""
    folder_path = Path(folder)
    if folder_path.is_symlink():
        raise GenreFolderError(f"genre folder must not be a symlink: {folder_path}")
    if not folder_path.exists():
        raise GenreFolderError(f"genre folder does not exist: {folder_path}")
    if not folder_path.is_dir():
        raise GenreFolderError(f"genre folder is not a directory: {folder_path}")

    try:
        resolved_folder = folder_path.resolve(strict=True)
        children = sorted(folder_path.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        raise GenreFolderError(
            f"failed to scan genre folder {folder_path}: {exc}"
        ) from exc

    entries: list[GenreEntry] = []
    seen_ids: dict[str, Path] = {}

    for child in children:
        name = child.name
        if name.startswith(".") or not name.endswith(".json"):
            continue
        if child.is_symlink():
            raise GenreFolderError(
                f"refusing symlinked genre file {name!r} in {folder_path}"
            )
        if child.is_dir():
            continue
        if not child.is_file():
            raise GenreFolderError(
                f"refusing non-regular genre file {name!r} in {folder_path}"
            )

        try:
            resolved_child = child.resolve(strict=True)
        except OSError as exc:
            raise GenreFolderError(
                f"failed to resolve genre file {name!r} in {folder_path}: {exc}"
            ) from exc

        if resolved_child.parent != resolved_folder:
            raise GenreFolderError(
                f"refusing genre file {name!r} resolving outside {folder_path}"
            )

        try:
            genre_obj = load_genre(child)
        except (GenreFileError, OSError, ValueError) as exc:
            raise GenreFolderError(
                f"invalid genre file {name!r} in {folder_path}: {exc}"
            ) from exc

        genre_id = genre_obj["genre"]
        if genre_id in seen_ids:
            first = seen_ids[genre_id]
            raise GenreFolderError(
                f"duplicate genre id {genre_id!r} in {folder_path}: "
                f"{first.name!r} and {name!r}"
            )
        seen_ids[genre_id] = child

        display_name = genre_obj.get("display_name") or genre_id
        entries.append(
            GenreEntry(
                genre_id=genre_id,
                display_name=display_name,
                version=genre_obj["version"],
                content_hash=content_hash(genre_obj),
                path=child,
                genre=genre_obj,
            )
        )

    return GenreCatalog(folder=folder_path, entries=tuple(entries))


@dataclass(frozen=True)
class DocumentGenreSelection:
    """Persisted genre selection for a single document."""

    doc_key: str
    genre_id: str
    version: int
    content_hash: str
    selected_at: str


@dataclass(frozen=True)
class ResolvedDocumentGenre:
    """Resolution of a document's stored genre selection against a loaded catalog."""

    doc_key: str
    selection: DocumentGenreSelection | None
    entry: GenreEntry | None
    status: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_doc_key(doc_key: object) -> str:
    if not isinstance(doc_key, str) or not doc_key.strip():
        raise GenreFolderError(f"invalid doc_key {doc_key!r}: must be a non-empty string")
    if "\x00" in doc_key:
        raise GenreFolderError(f"invalid doc_key {doc_key!r}: must not contain NUL bytes")
    if any(part == ".." for part in _PATH_SEP_RE.split(doc_key)):
        raise GenreFolderError(
            f"invalid doc_key {doc_key!r}: path traversal segments are not allowed"
        )
    return doc_key


def _require_non_empty_str(value: object, *, field: str, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GenreFolderError(
            f"{context}: field {field!r} must be a non-empty string"
        )
    return value


class DocumentGenreStore:
    """Atomic local JSON store mapping document keys to genre selections."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def _read_selections(self) -> dict[str, DocumentGenreSelection]:
        if self._path.is_symlink():
            raise GenreFolderError(
                f"genre selection store must not be a symlink: {self._path}"
            )
        if not self._path.exists():
            return {}
        if self._path.is_dir():
            raise GenreFolderError(
                f"genre selection store path is a directory: {self._path}"
            )

        try:
            raw_text = self._path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise GenreFolderError(
                f"corrupt genre selection store {self._path}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise GenreFolderError(
                f"corrupt genre selection store {self._path}: root must be a JSON object"
            )

        schema_version = payload.get("schema_version")
        if isinstance(schema_version, bool) or schema_version != STORE_SCHEMA_VERSION:
            raise GenreFolderError(
                f"unsupported schema_version {schema_version!r} in {self._path}"
            )

        raw_selections = payload.get("selections")
        if not isinstance(raw_selections, dict):
            raise GenreFolderError(
                f"corrupt genre selection store {self._path}: 'selections' must be an object"
            )

        result: dict[str, DocumentGenreSelection] = {}
        for raw_key, record in raw_selections.items():
            doc_key = _validate_doc_key(raw_key)
            ctx = f"corrupt selection for {doc_key!r} in {self._path}"
            if not isinstance(record, dict):
                raise GenreFolderError(f"{ctx}: entry must be an object")
            genre_id = _require_non_empty_str(
                record.get("genre_id"), field="genre_id", context=ctx
            )
            version = record.get("version")
            if isinstance(version, bool) or not isinstance(version, int) or version < 1:
                raise GenreFolderError(
                    f"{ctx}: field 'version' must be an integer >= 1"
                )
            c_hash = _require_non_empty_str(
                record.get("content_hash"), field="content_hash", context=ctx
            )
            selected_at = _require_non_empty_str(
                record.get("selected_at"), field="selected_at", context=ctx
            )
            result[doc_key] = DocumentGenreSelection(
                doc_key=doc_key,
                genre_id=genre_id,
                version=version,
                content_hash=c_hash,
                selected_at=selected_at,
            )
        return result

    def _write_selections(
        self, selections: dict[str, DocumentGenreSelection]
    ) -> None:
        if self._path.is_symlink():
            raise GenreFolderError(
                f"genre selection store must not be a symlink: {self._path}"
            )
        payload = {
            "schema_version": STORE_SCHEMA_VERSION,
            "selections": {
                key: {
                    "genre_id": sel.genre_id,
                    "version": sel.version,
                    "content_hash": sel.content_hash,
                    "selected_at": sel.selected_at,
                }
                for key, sel in sorted(selections.items())
            },
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

        tmp_name: str | None = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                prefix=f".{self._path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_name = fh.name
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self._path)
            tmp_name = None
        except OSError as exc:
            raise GenreFolderError(
                f"failed to persist genre selection store {self._path}: {exc}"
            ) from exc
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def select(
        self,
        doc_key: str,
        genre_id: str,
        catalog: GenreCatalog,
        *,
        now: Callable[[], str] | None = None,
    ) -> DocumentGenreSelection:
        """Select a genre from ``catalog`` for ``doc_key`` and persist atomically."""
        key = _validate_doc_key(doc_key)
        entry = catalog.require(genre_id)
        selections = self._read_selections()
        selected_at = now() if now is not None else _utc_now_iso()
        _require_non_empty_str(
            selected_at,
            field="selected_at",
            context=f"select({key!r}, {genre_id!r})",
        )
        selection = DocumentGenreSelection(
            doc_key=key,
            genre_id=entry.genre_id,
            version=entry.version,
            content_hash=entry.content_hash,
            selected_at=selected_at,
        )
        selections[key] = selection
        self._write_selections(selections)
        return selection

    def get(self, doc_key: str) -> DocumentGenreSelection | None:
        key = _validate_doc_key(doc_key)
        return self._read_selections().get(key)

    def clear(self, doc_key: str) -> bool:
        key = _validate_doc_key(doc_key)
        selections = self._read_selections()
        if key not in selections:
            return False
        del selections[key]
        self._write_selections(selections)
        return True

    def all_selections(self) -> dict[str, DocumentGenreSelection]:
        return dict(self._read_selections())

    def resolve(
        self, doc_key: str, catalog: GenreCatalog
    ) -> ResolvedDocumentGenre:
        """Resolve ``doc_key``'s stored genre selection against ``catalog``."""
        key = _validate_doc_key(doc_key)
        selection = self._read_selections().get(key)
        if selection is None:
            return ResolvedDocumentGenre(
                doc_key=key,
                selection=None,
                entry=None,
                status=STATUS_UNASSIGNED,
            )
        entry = catalog.get(selection.genre_id)
        if entry is None:
            return ResolvedDocumentGenre(
                doc_key=key,
                selection=selection,
                entry=None,
                status=STATUS_MISSING_GENRE,
            )
        if (
            entry.version == selection.version
            and entry.content_hash == selection.content_hash
        ):
            return ResolvedDocumentGenre(
                doc_key=key,
                selection=selection,
                entry=entry,
                status=STATUS_OK,
            )
        return ResolvedDocumentGenre(
            doc_key=key,
            selection=selection,
            entry=entry,
            status=STATUS_VERSION_CHANGED,
        )
