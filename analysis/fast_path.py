"""LY-01 fast-path dirty-set orchestrator.

Wires caller-supplied fast-layer hooks (``embed_fn``, ``classify_fn``, optional
``sequence_fn``, ``register_fn``, and ``redundancy_fn``) together with:
- ``analysis.signal_gates.default_flags()`` (I6: every unpassed gate defaults off)
- ``analysis.reconcile_layers.LayerReconciler`` (LY-04)
- ``analysis.slow_path.SlowPath.forget`` for deleted sections (LY-09)
- ``analysis.triage.TriageSession`` for edited sections and low-confidence units (LY-03)
- ``analysis.visibility.filter_visible`` (LY-07)

Unwired in the editor by design until the app shell and G-04 pass. Memory is
O(len(dirty_nodes) + len(emitted)) per call; ``on_dirty`` never awaits slow-path
futures.

LY-10: the reconciler may be the one ``slow_path`` publishes to from its own
threads. ``on_dirty`` reports the edit to ``slow_path`` before it offers anything,
so a review of the older text ends stale instead of replacing the newer result.
It holds no lock while it calls the hooks, the store or ``slow_path``. A section
review is known by its section: pass each section whose text changed in
``edited_sections``, as a dirty node alone reports only itself. ``triage`` must
submit to the same ``slow_path``.

LY-11 (D-154): both layers store a sentence under the sentence's own hash, so an
unchanged sentence that is offered again keeps the confirmed result of a section
review. Dirty nodes are named to a section review when they share its
``section_id`` or are listed in ``EditedSection.sentence_hashes``; name the other
sentences of the section in ``EditedSection.sentence_hashes``, else their results
are stored under the hash of the section and lost at the next offer. A host that
submits section reviews itself passes the same hashes to ``SlowPath.submit``.
This adds O(sentences named for the edited sections) time and memory per call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from threading import Lock
import time
from typing import Any, Callable, Iterable, Mapping

from analysis.reconcile_layers import LayerReconciler
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from analysis.slow_path import SlowPath, copy_node_hashes
from analysis.triage import Sentence, TriageSession
from analysis.visibility import VisibilityPolicy, filter_visible, load_visibility_policy


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DirtyNode:
    """A changed document unit submitted to the fast path."""

    node_id: str
    text: str
    level: str = "sentence"
    section_id: str | None = None
    content_hash: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id:
            raise ValueError("node_id must be a nonempty string")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if not isinstance(self.level, str) or not self.level:
            raise ValueError("level must be a nonempty string")
        if self.section_id is not None and (
            not isinstance(self.section_id, str) or not self.section_id
        ):
            raise ValueError("section_id must be None or a nonempty string")
        if self.content_hash is not None and (
            not isinstance(self.content_hash, str) or not self.content_hash
        ):
            raise ValueError("content_hash must be None or a nonempty string")

    def resolved_hash(self) -> str:
        return self.content_hash if self.content_hash is not None else _sha256_text(self.text)


@dataclass(frozen=True)
class EditedSection:
    """Section context forwarded to TriageSession when a section is edited.

    ``sentence_hashes`` maps the id of every sentence of the section, changed or
    not, to the content hash it is offered under (``DirtyNode.resolved_hash``);
    it is checked and copied here. The hash of a dirty node outranks it.
    """

    section_id: str
    text: str
    context: dict[str, Any] = field(default_factory=dict)
    edited: bool = True
    sentence_hashes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.section_id, str) or not self.section_id:
            raise ValueError("section_id must be a nonempty string")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        object.__setattr__(self, "sentence_hashes", copy_node_hashes(self.sentence_hashes))


@dataclass(frozen=True)
class FastPathResult:
    """Outcome of a single ``FastPath.on_dirty`` pass."""

    emitted: tuple[Signal, ...]
    visible: tuple[Signal, ...]
    reconciled: dict[tuple[str, str, str], str]
    triaged_count: int
    forgotten_sections: tuple[str, ...]
    elapsed_ms: float


class FastPath:
    """Fast-path dirty-set orchestrator (LY-01).

    Defaults ``flags`` to ``default_flags()`` (all off, invariant I6) and
    ``visibility`` to ``load_visibility_policy()`` (hides provisional while
    G-04 is unpassed).
    """

    def __init__(
        self,
        embed_fn: Callable[[tuple[DirtyNode, ...]], Any],
        classify_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]],
        *,
        sequence_fn: Callable[[tuple[DirtyNode, ...], tuple[Signal, ...]], Iterable[Signal]] | None = None,
        register_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]] | None = None,
        redundancy_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]] | None = None,
        reconciler: LayerReconciler | None = None,
        slow_path: SlowPath | None = None,
        triage: TriageSession | None = None,
        flags: Mapping[str, SignalFlag] | None = None,
        visibility: VisibilityPolicy | None = None,
        show_cautious: bool = False,
    ) -> None:
        if not callable(embed_fn):
            raise TypeError("embed_fn must be callable")
        if not callable(classify_fn):
            raise TypeError("classify_fn must be callable")
        if sequence_fn is not None and not callable(sequence_fn):
            raise TypeError("sequence_fn must be callable or None")
        if register_fn is not None and not callable(register_fn):
            raise TypeError("register_fn must be callable or None")
        if redundancy_fn is not None and not callable(redundancy_fn):
            raise TypeError("redundancy_fn must be callable or None")
        if reconciler is not None and not isinstance(reconciler, LayerReconciler):
            raise TypeError("reconciler must be a LayerReconciler")
        if slow_path is not None and not isinstance(slow_path, SlowPath):
            raise TypeError("slow_path must be a SlowPath")
        if triage is not None and not isinstance(triage, TriageSession):
            raise TypeError("triage must be a TriageSession")
        if visibility is not None and not isinstance(visibility, VisibilityPolicy):
            raise TypeError("visibility must be a VisibilityPolicy")

        self._embed_fn = embed_fn
        self._classify_fn = classify_fn
        self._sequence_fn = sequence_fn
        self._register_fn = register_fn
        self._redundancy_fn = redundancy_fn
        self._reconciler = reconciler if reconciler is not None else LayerReconciler()
        self._slow_path = slow_path
        self._triage = triage
        self._flags: dict[str, SignalFlag] = (
            default_flags() if flags is None else dict(flags)
        )
        self._visibility = (
            load_visibility_policy() if visibility is None else visibility
        )
        self._show_cautious = bool(show_cautious)
        self._state_lock = Lock()
        self._section_nodes: dict[str, set[str]] = {}
        self._node_section: dict[str, str] = {}

    def _track_node_locked(self, section_id: str, node_id: str | None = None) -> None:
        members = self._section_nodes.setdefault(section_id, set())
        if node_id is None or node_id == section_id:
            return
        prev = self._node_section.get(node_id)
        if prev is not None and prev != section_id:
            prev_members = self._section_nodes.get(prev)
            if prev_members is not None:
                prev_members.discard(node_id)
        members.add(node_id)
        self._node_section[node_id] = section_id

    def forget_sections(self, section_ids: Iterable[str]) -> int:
        """Drop deleted sections and their tracked sentence staleness entries (LY-11 Residual #3).

        Production callers: ``FastPath.on_dirty(..., deleted_sections=...)`` and
        ``service/analysis_handler.py`` when ``LY-09`` wires deleted sections.
        Validates all IDs before mutating state; idempotent on unknown IDs; never
        holds any lock while calling ``SlowPath.forget`` (preserves LY-10 lock order).
        """
        if isinstance(section_ids, (str, bytes)):
            raise TypeError("section_ids must be an iterable of nonempty section_id strings")
        validated: list[str] = []
        seen: set[str] = set()
        for section_id in section_ids:
            if not isinstance(section_id, str) or not section_id:
                raise ValueError("section_ids must contain nonempty strings")
            if section_id not in seen:
                seen.add(section_id)
                validated.append(section_id)
        if not validated:
            return 0

        forgotten_count = 0
        nodes_to_forget: list[str] = []
        with self._state_lock:
            for section_id in validated:
                members = self._section_nodes.pop(section_id, None)
                if members is not None:
                    forgotten_count += 1
                    for node_id in members:
                        if self._node_section.get(node_id) == section_id:
                            del self._node_section[node_id]
                        nodes_to_forget.append(node_id)

        if self._slow_path is not None:
            for node_id in nodes_to_forget:
                self._slow_path.forget(node_id)
            for section_id in validated:
                self._slow_path.forget(section_id)
        return forgotten_count

    def forget_node(self, node_id: str) -> bool:
        """Drop a single tracked node's staleness entry (LY-11 Residual #3).

        Intended/production callers: ``service/analysis_handler.py`` (for
        single-node eviction alongside ``FastPath.forget_sections``).
        Idempotent on unknown IDs; never holds any lock while calling
        ``SlowPath.forget`` (preserves LY-10 lock order).
        """
        if not isinstance(node_id, str) or not node_id:
            raise ValueError("node_id must be a nonempty string")
        with self._state_lock:
            section_id = self._node_section.pop(node_id, None)
            if section_id is not None:
                members = self._section_nodes.get(section_id)
                if members is not None:
                    members.discard(node_id)
                tracked = True
            else:
                tracked = False
        if self._slow_path is not None:
            self._slow_path.forget(node_id)
        return tracked

    def _is_enabled(self, kind: str) -> bool:
        flag = self._flags.get(kind)
        return bool(flag is not None and flag.enabled)

    @staticmethod
    def _validate_provisional(signals: Iterable[Signal]) -> tuple[Signal, ...]:
        validated: list[Signal] = []
        for sig in signals:
            if not isinstance(sig, Signal):
                raise TypeError(f"fast-path hook must emit Signal, got {type(sig).__name__}")
            if sig.layer != "provisional":
                raise ValueError(
                    f"fast-path hook emitted layer={sig.layer!r}; expected 'provisional'"
                )
            validated.append(sig)
        return tuple(validated)

    def on_dirty(
        self,
        dirty_nodes: Iterable[DirtyNode],
        *,
        deleted_sections: Iterable[str] = (),
        edited_sections: Iterable[EditedSection | str] = (),
    ) -> FastPathResult:
        """Forget deleted sections, report the edit, then reconcile, filter and triage.

        The edit stays reported if a hook raises: the text has changed all the same.

        A section given as a plain id stands for the text of its dirty nodes only,
        with an empty context. Without ``triage`` that is what ``slow_path`` is told,
        so a running review of the full text ends stale: a caller that submits
        section reviews itself passes an ``EditedSection`` with the text and context
        it submits.

        With a ``slow_path``, the context of an edited section must be JSON data;
        else this raises before any hook runs, with or without ``triage``.
        """
        t0 = time.perf_counter()

        nodes = tuple(dirty_nodes)
        for node in nodes:
            if not isinstance(node, DirtyNode):
                raise TypeError(f"dirty_nodes must contain DirtyNode, got {type(node).__name__}")

        # 1. Drop deleted sections and their tracked sentence entries cleanly
        #    via forget_sections (LY-09, LY-11 Residual #3).
        deleted_list: list[str] = []
        for section_id in deleted_sections:
            if not isinstance(section_id, str) or not section_id:
                raise ValueError("deleted_sections must contain nonempty strings")
            deleted_list.append(section_id)
        deleted_set = set(deleted_list)
        if deleted_list:
            self.forget_sections(deleted_list)
        forgotten_sections = tuple(deleted_list) if self._slow_path is not None else ()

        # 2. Normalize edited_sections for section hash fallback and triage.
        normalized_edited: list[EditedSection] = []
        edited_by_id: dict[str, EditedSection] = {}
        for item in edited_sections:
            if isinstance(item, EditedSection):
                sec = item
            elif isinstance(item, str) and item:
                joined = " ".join(n.text for n in nodes if n.section_id == item)
                sec = EditedSection(section_id=item, text=joined, context={}, edited=True)
            else:
                raise TypeError(
                    "edited_sections must contain EditedSection or nonempty section_id str"
                )
            if sec.section_id not in deleted_set:
                normalized_edited.append(sec)
                edited_by_id[sec.section_id] = sec

        #    One hash per node for both layers (LY-11): step 6 offers under it and
        #    step 8 names it to the reviews. A dirty node's own hash comes first.
        node_hashes: dict[str, str] = {}
        for sec in normalized_edited:
            node_hashes.update(sec.sentence_hashes)
        node_hashes.update((node.node_id, node.resolved_hash()) for node in nodes)

        # 3. Tell SlowPath about the edit before anything is offered (LY-05, LY-10):
        #    a review of the older text must not be accepted after step 6 stored a
        #    newer result. Sections get the text and context that step 8 submits, so
        #    a review of that very text stays good; they go last, as in step 8.
        #    A sentence of a deleted section is offered, so it is reported too; a
        #    node that is itself a deleted section stays forgotten.
        if self._slow_path is not None:
            for node in nodes:
                if node.node_id in deleted_set:
                    continue
                sec = edited_by_id.get(node.section_id) if node.section_id is not None else None
                self._slow_path.note_edit(
                    node.node_id,
                    node.text,
                    sec.context if sec is not None else {},
                )
            for sec in normalized_edited:
                if sec.edited:
                    self._slow_path.note_edit(sec.section_id, sec.text, sec.context)

        with self._state_lock:
            for sec in normalized_edited:
                self._track_node_locked(sec.section_id)
                for nid in sec.sentence_hashes:
                    self._track_node_locked(sec.section_id, nid)
            for node in nodes:
                if node.section_id is not None and node.section_id not in deleted_set:
                    self._track_node_locked(node.section_id, node.node_id)

        # 4. Run fast-path hooks: embed -> classify -> optional sequence, register & redundancy.
        raw_signals: list[Signal] = []
        if nodes:
            embeddings = self._embed_fn(nodes)
            classified = self._validate_provisional(self._classify_fn(nodes, embeddings))
            raw_signals.extend(classified)
            if self._sequence_fn is not None:
                raw_signals.extend(
                    self._validate_provisional(self._sequence_fn(nodes, classified))
                )
            if self._register_fn is not None:
                raw_signals.extend(
                    self._validate_provisional(self._register_fn(nodes, embeddings))
                )
            if self._redundancy_fn is not None:
                raw_signals.extend(
                    self._validate_provisional(self._redundancy_fn(nodes, embeddings))
                )

        # 5. Enforce I6 flags: only enabled signal kinds are emitted or offered.
        emitted = tuple(sig for sig in raw_signals if self._is_enabled(sig.kind))

        # 6. Offer enabled provisional signals to LayerReconciler (LY-04).
        reconciled: dict[tuple[str, str, str], str] = {}
        for sig in emitted:
            content_hash = node_hashes.get(sig.node_id)
            if content_hash is None:
                sec = edited_by_id.get(sig.node_id)
                content_hash = (
                    _sha256_text(sec.text) if sec is not None else _sha256_text(sig.node_id)
                )
            transition = self._reconciler.offer(sig, content_hash)
            reconciled[(sig.node_id, sig.level, sig.kind)] = transition

        # 7. Collect reconciled current signals for dirty nodes (enabled kinds only)
        #    and apply LY-07 visibility policy.
        seen_keys: set[tuple[str, str, str]] = set()
        current_signals: list[Signal] = []
        enabled_kinds = tuple(k for k, f in self._flags.items() if f.enabled)
        for key in reconciled:
            if key not in seen_keys:
                seen_keys.add(key)
                cur = self._reconciler.current(*key)
                if cur is not None:
                    current_signals.append(cur)
        for node in nodes:
            for kind in enabled_kinds:
                key = (node.node_id, node.level, kind)
                if key not in seen_keys:
                    seen_keys.add(key)
                    cur = self._reconciler.current(*key)
                    if cur is not None:
                        current_signals.append(cur)
        visible = filter_visible(
            current_signals, self._visibility, show_cautious=self._show_cautious
        )

        # 8. Forward edited sections + low-confidence provisional units to
        #    TriageSession without blocking on returned slow-path futures (LY-03).
        triaged_count = 0
        if self._triage is not None:
            min_conf: dict[str, float] = {}
            for sig in emitted:
                prev = min_conf.get(sig.node_id)
                min_conf[sig.node_id] = (
                    sig.confidence if prev is None else min(prev, sig.confidence)
                )
            sentences_by_section: dict[str, list[Sentence]] = {}
            for node in nodes:
                if (
                    node.section_id is not None
                    and node.section_id not in deleted_set
                    and node.node_id != node.section_id
                    and node.node_id in min_conf
                ):
                    sentences_by_section.setdefault(node.section_id, []).append(
                        Sentence(node.node_id, node.text, min_conf[node.node_id])
                    )

            dirty_by_section: dict[str, list[str]] = {}
            for node in nodes:
                if node.section_id is not None:
                    dirty_by_section.setdefault(node.section_id, []).append(node.node_id)

            def hashes_in(section_id: str, named: Iterable[str] = ()) -> dict[str, str]:
                ids = (section_id, *named, *dirty_by_section.get(section_id, ()))
                return {i: node_hashes[i] for i in ids if i in node_hashes}

            submitted_sections: set[str] = set()
            for sec in normalized_edited:
                submitted_sections.add(sec.section_id)
                futures = self._triage.submit_section(
                    sec.section_id,
                    sec.text,
                    sentences_by_section.get(sec.section_id, ()),
                    edited_section_id=sec.section_id if sec.edited else None,
                    context=sec.context,
                    node_hashes=hashes_in(sec.section_id, sec.sentence_hashes),
                )
                triaged_count += len(futures)

            for sec_id, sentences in sentences_by_section.items():
                if sec_id in submitted_sections or sec_id in deleted_set:
                    continue
                sec_text = " ".join(s.text for s in sentences)
                futures = self._triage.submit_section(
                    sec_id,
                    sec_text,
                    sentences,
                    edited_section_id=None,
                    context={},
                    node_hashes=hashes_in(sec_id),
                )
                triaged_count += len(futures)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FastPathResult(
            emitted=emitted,
            visible=visible,
            reconciled=reconciled,
            triaged_count=triaged_count,
            forgotten_sections=forgotten_sections,
            elapsed_ms=elapsed_ms,
        )
