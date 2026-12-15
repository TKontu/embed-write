"""Edit-log capture and invariant-I7 provenance enforcement (EL-02).

Wires ``EditLogEntry`` (EL-01), ``EditLogStore`` (EL-03), and
``VerificationPanel`` (VF-07) so that every proposal accept, reject,
edit-then-accept, and subsequent manual edit of ``"machine"``-provenance text
is logged locally (invariants I5, I7, I8, I9).

Unwired in the live Tauri/Milkdown editor UI by design until the app shell
wires UX-02/UX-03 and gates G-02/G-05 pass. Stdlib only plus local
``editlog`` and ``service.verify_panel`` modules; no network calls.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from editlog.schema import EditLogEntry
from editlog.store import EditLogStore
from service.verify_panel import VerificationPanel

PROVENANCE_HUMAN = "human"
PROVENANCE_MACHINE = "machine"
PROVENANCE_EDITED = "edited"
PROVENANCES = frozenset({PROVENANCE_HUMAN, PROVENANCE_MACHINE, PROVENANCE_EDITED})


class UnloggedProvenanceChangeError(ValueError):
    """Raised when a machine-provenance block changes without a logged edit (I7)."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _check_string_keys(value: object) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("panel_values: keys must be strings")
            _check_string_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_string_keys(item)


def panel_to_values(panel: VerificationPanel | Mapping[str, object]) -> dict[str, object]:
    """Convert a VerificationPanel or Mapping into a JSON-safe plain dict (I8)."""
    if isinstance(panel, VerificationPanel):
        raw: object = panel.to_dict()
    elif isinstance(panel, Mapping):
        raw = panel
    else:
        raise TypeError("panel_values: expected VerificationPanel or Mapping")

    _check_string_keys(raw)
    try:
        serialized = json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"panel_values: not JSON-serializable ({exc})") from None
    result = json.loads(serialized)
    if not isinstance(result, dict):
        raise ValueError("panel_values: must serialize to a JSON object")
    return result


@dataclass(frozen=True)
class TrackedBlock:
    """One document block tracked for invariant-I7 provenance enforcement."""

    block_id: str
    text: str
    provenance: str
    genre: str
    section_type: str
    move: str
    original_text: str
    candidate: str
    generation_run_id: str
    panel_values: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str):
            raise TypeError("block_id: must be a string")
        if not self.block_id.strip():
            raise ValueError("block_id: must be non-empty")
        if not isinstance(self.text, str):
            raise TypeError("text: must be a string")
        if self.provenance not in PROVENANCES:
            raise ValueError(f"provenance: must be one of {sorted(PROVENANCES)}")
        for field_name in (
            "genre",
            "section_type",
            "move",
            "original_text",
            "candidate",
            "generation_run_id",
        ):
            if not isinstance(getattr(self, field_name), str):
                raise TypeError(f"{field_name}: must be a string")
        if not isinstance(self.panel_values, Mapping):
            raise TypeError("panel_values: must be a mapping")
        panel_to_values(self.panel_values)


@dataclass(frozen=True)
class CaptureResult:
    """Outcome of a logged accept, reject, or manual-edit capture."""

    entry_id: int
    entry: EditLogEntry
    block: TrackedBlock | None


class EditLogCapture:
    """Capture proposal decisions and manual edits into an EditLogStore (I7)."""

    def __init__(
        self,
        store: EditLogStore,
        *,
        clock: Callable[[], str] | None = None,
    ) -> None:
        if not isinstance(store, EditLogStore):
            raise TypeError("store: expected EditLogStore")
        if clock is not None and not callable(clock):
            raise TypeError("clock: expected callable or None")
        self._store = store
        self._clock = _utc_now if clock is None else clock
        self._blocks: dict[str, TrackedBlock] = {}

    def capture_accept(
        self,
        block_id: str,
        *,
        genre: str,
        section_type: str,
        move: str,
        original_text: str,
        candidate: str,
        generation_run_id: str,
        panel_values: VerificationPanel | Mapping[str, object],
        final_text: str | None = None,
        timestamp: str | None = None,
    ) -> CaptureResult:
        """Log an accept or edit-then-accept and track the resulting block."""
        if not isinstance(block_id, str):
            raise TypeError("block_id: must be a string")
        if not block_id.strip():
            raise ValueError("block_id: must be non-empty")
        if final_text is not None and not isinstance(final_text, str):
            raise TypeError("final_text: must be a string or None")

        values = panel_to_values(panel_values)
        ts = self._clock() if timestamp is None else timestamp
        if final_text is None or final_text == candidate:
            resolved_final = candidate
            action = "accept"
            provenance = PROVENANCE_MACHINE
        else:
            resolved_final = final_text
            action = "edit"
            provenance = PROVENANCE_EDITED

        entry = EditLogEntry(
            genre=genre,
            section_type=section_type,
            move=move,
            original_text=original_text,
            candidate=candidate,
            final_text=resolved_final,
            action=action,
            panel_values=values,
            generation_run_id=generation_run_id,
            timestamp=ts,
        )
        block = TrackedBlock(
            block_id=block_id,
            text=resolved_final,
            provenance=provenance,
            genre=genre,
            section_type=section_type,
            move=move,
            original_text=original_text,
            candidate=candidate,
            generation_run_id=generation_run_id,
            panel_values=values,
        )
        entry_id = self._store.append(entry)
        self._blocks[block_id] = block
        return CaptureResult(entry_id=entry_id, entry=entry, block=block)

    def capture_reject(
        self,
        *,
        genre: str,
        section_type: str,
        move: str,
        original_text: str,
        candidate: str,
        generation_run_id: str,
        panel_values: VerificationPanel | Mapping[str, object],
        timestamp: str | None = None,
    ) -> CaptureResult:
        """Log a proposal rejection (negative example) without mutating tracked blocks."""
        values = panel_to_values(panel_values)
        ts = self._clock() if timestamp is None else timestamp
        entry = EditLogEntry(
            genre=genre,
            section_type=section_type,
            move=move,
            original_text=original_text,
            candidate=candidate,
            final_text=original_text,
            action="reject",
            panel_values=values,
            generation_run_id=generation_run_id,
            timestamp=ts,
        )
        entry_id = self._store.append(entry)
        return CaptureResult(entry_id=entry_id, entry=entry, block=None)

    def register_block(self, block: TrackedBlock) -> None:
        """Register an existing TrackedBlock (e.g. from an assembled draft)."""
        if not isinstance(block, TrackedBlock):
            raise TypeError("block: expected TrackedBlock")
        self._blocks[block.block_id] = block

    def get_block(self, block_id: str) -> TrackedBlock | None:
        """Return the tracked block for block_id, or None if not tracked."""
        if not isinstance(block_id, str):
            raise TypeError("block_id: must be a string")
        return self._blocks.get(block_id)

    def capture_manual_edit(
        self,
        block_id: str,
        new_text: str,
        *,
        timestamp: str | None = None,
    ) -> CaptureResult | None:
        """Log a manual edit to a machine or edited block and update its state."""
        if not isinstance(block_id, str):
            raise TypeError("block_id: must be a string")
        if not isinstance(new_text, str):
            raise TypeError("new_text: must be a string")

        block = self._blocks.get(block_id)
        if block is None or block.provenance == PROVENANCE_HUMAN:
            return None
        if new_text == block.text:
            return None

        ts = self._clock() if timestamp is None else timestamp
        values = panel_to_values(block.panel_values)
        entry = EditLogEntry(
            genre=block.genre,
            section_type=block.section_type,
            move=block.move,
            original_text=block.original_text,
            candidate=block.candidate,
            final_text=new_text,
            action="edit",
            panel_values=values,
            generation_run_id=block.generation_run_id,
            timestamp=ts,
        )
        updated_block = TrackedBlock(
            block_id=block.block_id,
            text=new_text,
            provenance=PROVENANCE_EDITED,
            genre=block.genre,
            section_type=block.section_type,
            move=block.move,
            original_text=block.original_text,
            candidate=block.candidate,
            generation_run_id=block.generation_run_id,
            panel_values=values,
        )
        entry_id = self._store.append(entry)
        self._blocks[block_id] = updated_block
        return CaptureResult(entry_id=entry_id, entry=entry, block=updated_block)

    def assert_provenance_logged(
        self,
        before: Sequence[TrackedBlock],
        after: Sequence[TrackedBlock],
    ) -> None:
        """Verify invariant I7: every changed machine block has a matching edit entry."""
        after_by_id: dict[str, TrackedBlock] = {}
        for block in after:
            if not isinstance(block, TrackedBlock):
                raise TypeError("after: every item must be a TrackedBlock")
            after_by_id[block.block_id] = block

        pending: list[tuple[str, tuple[str, str, str]]] = []
        needed_keys: set[tuple[str, str, str]] = set()
        for before_block in before:
            if not isinstance(before_block, TrackedBlock):
                raise TypeError("before: every item must be a TrackedBlock")
            if before_block.provenance != PROVENANCE_MACHINE:
                continue
            after_block = after_by_id.get(before_block.block_id)
            if (
                after_block is None
                or after_block.provenance != PROVENANCE_MACHINE
                or after_block.text != before_block.text
            ):
                expected_final = "" if after_block is None else after_block.text
                key = (
                    before_block.generation_run_id,
                    before_block.candidate,
                    expected_final,
                )
                pending.append((before_block.block_id, key))
                needed_keys.add(key)

        if not pending:
            return

        for _entry_id, entry in self._store.iter_entries():
            if entry.action != "edit":
                continue
            key = (entry.generation_run_id, entry.candidate, entry.final_text)
            if key in needed_keys:
                needed_keys.discard(key)
                if not needed_keys:
                    return

        violating = [block_id for block_id, key in pending if key in needed_keys]
        if violating:
            raise UnloggedProvenanceChangeError(
                "unlogged provenance or text change on machine block(s): "
                + ", ".join(violating)
            )
