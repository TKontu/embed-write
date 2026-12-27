"""Live two-layer analysis service handler (LY-01..LY-08, D-191, D-194).

Production caller of:
- ``analysis.fast_path.FastPath`` (LY-01)
- ``analysis.slow_path.SlowPath`` (LY-02, LY-09)
- ``analysis.triage.TriageSession`` (LY-03)
- ``analysis.reconcile_layers.LayerReconciler`` (LY-04, LY-10, LY-11)
- ``analysis.visibility.load_visibility_policy`` (LY-07)
- ``analysis.disagreement_monitor.DisagreementMonitor`` & ``observe_before_reconcile`` (LY-08)
- ``analysis.signal_gates.default_flags`` / ``passed_gates`` / ``check`` (I6)
- ``analysis.label_store.CandidateLabelStore`` (DS-01, optional)
- ``service.server.AnalysisService`` (SV-01, I9)

``create_analysis_service`` itself is unwired in the Tauri desktop app shell by design until
AP-01 launches the local sidecar.

Invariants:
- I4: every serialized ``Signal`` preserves ``confidence``, ``method_ref``, and ``layer``.
- I6: signal flags default off until all of their declared gates have passed.
- I8: zero aggregate quality or coherence scores anywhere in handler or debug payloads.
- I9: strictly stdlib + local ``analysis.*`` / ``service.*`` imports at module load (zero
  top-level ``torch``, ``transformers``, ``onnxruntime``, or ``lmdb``); loopback-only binding
  enforced by ``AnalysisService`` and ``NetworkPolicy``.

Scale: batch memory is bounded by ``max_batch``; slow-path work is bounded by ``max_workers``,
``max_pending``, and ``cache_entries``; disagreement history is bounded at
``O(kinds * disagreement_window)``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

from analysis.disagreement_monitor import DisagreementMonitor, observe_before_reconcile
from analysis.fast_path import DirtyNode, EditedSection, FastPath
from analysis.reconcile_layers import LayerReconciler
from analysis.signal_gates import (
    DEFAULT_RESULTS_DIR,
    SignalFlag,
    check as check_signal_gates,
    default_flags,
    passed_gates,
)
from analysis.signals import Signal, registered_kinds
from analysis.slow_path import SlowPath
from analysis.triage import TriageSession
from analysis.visibility import VisibilityPolicy, load_visibility_policy
from service.contract import DEFAULT_MAX_NODE_CHARS, node_hash
from service.network_guard import NetworkPolicy
from service.server import AnalysisService

LATENCY_OPERATION = "analysis_on_dirty"
DEFAULT_TRIAGE_CUTOFF = 0.7302


class AnalysisHandlerError(RuntimeError):
    """Raised on invalid analysis handler configuration, lifecycle state, or batch inputs."""


def serialize_signal(signal: Signal) -> dict[str, Any]:
    """Convert a ``Signal`` into a JSON-serializable dict preserving I4 provenance fields."""
    if not isinstance(signal, Signal):
        raise AnalysisHandlerError(f"expected Signal, got {type(signal).__name__}")
    return {
        "node_id": signal.node_id,
        "level": signal.level,
        "kind": signal.kind,
        "value": signal.value,
        "confidence": signal.confidence,
        "method_ref": signal.method_ref,
        "layer": signal.layer,
        "computed_at": signal.computed_at,
    }


def _validate_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise AnalysisHandlerError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AnalysisHandlerError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _validate_deleted_sections(deleted_sections: Iterable[str]) -> tuple[str, ...]:
    if isinstance(deleted_sections, (str, bytes, bytearray)) or not isinstance(
        deleted_sections, Iterable
    ):
        raise AnalysisHandlerError("deleted_sections must be an iterable of non-empty strings")
    validated: list[str] = []
    seen: set[str] = set()
    for idx, section_id in enumerate(deleted_sections):
        if not isinstance(section_id, str) or not section_id.strip():
            raise AnalysisHandlerError(
                f"deleted_sections[{idx}] must be a non-empty string, got {section_id!r}"
            )
        if section_id not in seen:
            seen.add(section_id)
            validated.append(section_id)
    return tuple(validated)


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise AnalysisHandlerError(f"{name} must be a bool, got {value!r}")
    return value


def _validate_cutoff(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnalysisHandlerError(f"triage_cutoff must be a float in [0, 1], got {value!r}")
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise AnalysisHandlerError(f"triage_cutoff must be in [0, 1], got {value!r}")
    return val


def _resolve_signal_flags(
    signal_flags: Mapping[str, SignalFlag] | None,
    *,
    results_dir: Path,
    enforce_gates: bool,
) -> dict[str, SignalFlag]:
    kinds = registered_kinds()
    all_gates = sorted({g for k in kinds for g in k.gate})
    passed = passed_gates(all_gates, results_dir)
    resolved = default_flags(kinds)

    if signal_flags is None:
        for kind_name, flag in list(resolved.items()):
            if all(g in passed for g in flag.gates):
                resolved[kind_name] = replace(flag, enabled=True)
        return resolved

    if not isinstance(signal_flags, Mapping):
        raise AnalysisHandlerError("signal_flags must be a mapping of kind -> SignalFlag")

    for kind_name, flag in signal_flags.items():
        if kind_name not in resolved:
            raise AnalysisHandlerError(f"unregistered signal kind in signal_flags: {kind_name!r}")
        if not isinstance(flag, SignalFlag):
            raise AnalysisHandlerError(
                f"signal_flags[{kind_name!r}] must be a SignalFlag, got {type(flag).__name__}"
            )
        if flag.kind != kind_name:
            raise AnalysisHandlerError(
                f"signal_flags[{kind_name!r}] has mismatched flag.kind={flag.kind!r}"
            )
        if not isinstance(flag.enabled, bool):
            raise AnalysisHandlerError(
                f"signal_flags[{kind_name!r}].enabled must be a bool, got {flag.enabled!r}"
            )
        expected_gates = resolved[kind_name].gates
        if tuple(flag.gates) != expected_gates:
            raise AnalysisHandlerError(
                f"signal_flags[{kind_name!r}].gates {flag.gates!r} != declared {expected_gates!r}"
            )
        resolved[kind_name] = flag

    if enforce_gates:
        violations = check_signal_gates(resolved, passed, kinds)
        if violations:
            raise AnalysisHandlerError("; ".join(violations))
    return resolved


class _MonitoringReconciler(LayerReconciler):
    """LayerReconciler that records LY-08 provisional-vs-confirmed comparisons on offer."""

    def __init__(self, monitor: DisagreementMonitor) -> None:
        super().__init__()
        self._monitor = monitor

    def offer(self, signal: Signal, content_hash: str) -> str:
        if isinstance(signal, Signal) and signal.layer == "confirmed":
            observe_before_reconcile(self, signal, content_hash, self._monitor)
        return super().offer(signal, content_hash)


class TwoLayerAnalysisHandler:
    """Thread-safe two-layer analysis handler for loopback ``AnalysisService``."""

    def __init__(
        self,
        embed_fn: Callable[[tuple[DirtyNode, ...]], Any],
        classify_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]],
        *,
        sequence_fn: Callable[[tuple[DirtyNode, ...], tuple[Signal, ...]], Iterable[Signal]] | None = None,
        register_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]] | None = None,
        redundancy_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]] | None = None,
        slow_review_fn: Callable[[str, dict[str, Any]], Iterable[Signal]] | None = None,
        label_store: Any = None,
        model_version: str | None = None,
        signal_flags: Mapping[str, SignalFlag] | None = None,
        enforce_gates: bool = True,
        visibility: VisibilityPolicy | None = None,
        results_dir: Path | str = DEFAULT_RESULTS_DIR,
        show_cautious: bool = False,
        triage_cutoff: float | None = None,
        role_accept_tau: float | None = None,
        session_id: str = "analysis-service",
        max_workers: int = 2,
        max_pending: int = 8,
        cache_entries: int = 128,
        disagreement_window: int = 200,
        default_level: str = "sentence",
        latency_tracker: Any = None,
        latency_operation: str = LATENCY_OPERATION,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not callable(embed_fn):
            raise AnalysisHandlerError("embed_fn must be callable")
        if not callable(classify_fn):
            raise AnalysisHandlerError("classify_fn must be callable")
        for opt_name, opt_fn in (
            ("sequence_fn", sequence_fn),
            ("register_fn", register_fn),
            ("redundancy_fn", redundancy_fn),
            ("slow_review_fn", slow_review_fn),
        ):
            if opt_fn is not None and not callable(opt_fn):
                raise AnalysisHandlerError(f"{opt_name} must be callable or None")

        _validate_bool(enforce_gates, "enforce_gates")
        _validate_bool(show_cautious, "show_cautious")
        if role_accept_tau is not None:
            _validate_cutoff(role_accept_tau)
        if triage_cutoff is not None:
            resolved_triage_cutoff = _validate_cutoff(triage_cutoff)
        elif role_accept_tau is not None:
            resolved_triage_cutoff = _validate_cutoff(role_accept_tau)
        elif getattr(classify_fn, "role_accept_tau", None) is not None:
            resolved_triage_cutoff = _validate_cutoff(getattr(classify_fn, "role_accept_tau"))
        else:
            resolved_triage_cutoff = DEFAULT_TRIAGE_CUTOFF
        _validate_nonempty_str(session_id, "session_id")
        _validate_nonempty_str(default_level, "default_level")
        _validate_nonempty_str(latency_operation, "latency_operation")
        _validate_positive_int(max_workers, "max_workers")
        _validate_positive_int(max_pending, "max_pending")
        _validate_positive_int(cache_entries, "cache_entries")
        _validate_positive_int(disagreement_window, "disagreement_window")
        if not callable(clock):
            raise AnalysisHandlerError("clock must be callable")
        if latency_tracker is not None and not callable(getattr(latency_tracker, "record", None)):
            raise AnalysisHandlerError("latency_tracker must expose a callable record method")

        if label_store is not None:
            if not callable(getattr(label_store, "append", None)):
                raise AnalysisHandlerError("label_store must expose a callable append method")
            if slow_review_fn is None:
                raise AnalysisHandlerError("label_store requires slow_review_fn to be provided")
            if not isinstance(model_version, str) or not model_version.strip():
                raise AnalysisHandlerError(
                    "model_version must be a non-empty string when label_store is provided"
                )

        res_dir = Path(results_dir)
        resolved_flags = _resolve_signal_flags(
            signal_flags,
            results_dir=res_dir,
            enforce_gates=enforce_gates,
        )

        if visibility is None:
            resolved_visibility = load_visibility_policy(res_dir)
        elif isinstance(visibility, VisibilityPolicy):
            resolved_visibility = visibility
        else:
            raise AnalysisHandlerError(
                f"visibility must be a VisibilityPolicy or None, got {type(visibility).__name__}"
            )

        self._lock = threading.Lock()
        self._closed = False
        self._forgotten_sections_total = 0
        self._section_nodes: dict[str, set[str]] = {}
        self._node_section: dict[str, str] = {}
        self._default_level = default_level
        self._triage_cutoff = resolved_triage_cutoff
        self._latency_tracker = latency_tracker
        self._latency_operation = latency_operation
        self._flags = resolved_flags
        self._visibility = resolved_visibility
        self._monitor = DisagreementMonitor(window_size=disagreement_window)
        self._reconciler = _MonitoringReconciler(self._monitor)

        if slow_review_fn is not None:
            self._slow_path: SlowPath | None = SlowPath(
                slow_review_fn,
                max_workers=max_workers,
                max_pending=max_pending,
                cache_entries=cache_entries,
                reconciler=self._reconciler,
                label_store=label_store,
                model_version=model_version,
                clock=clock,
            )
            self._triage: TriageSession | None = TriageSession(
                self._slow_path,
                session_id=session_id,
                cutoff=self._triage_cutoff,
            )
        else:
            self._slow_path = None
            self._triage = None

        self._fast_path = FastPath(
            embed_fn=embed_fn,
            classify_fn=classify_fn,
            sequence_fn=sequence_fn,
            register_fn=register_fn,
            redundancy_fn=redundancy_fn,
            reconciler=self._reconciler,
            slow_path=self._slow_path,
            triage=self._triage,
            flags=self._flags,
            visibility=self._visibility,
            show_cautious=show_cautious,
        )

    @property
    def visibility(self) -> VisibilityPolicy:
        return self._visibility

    @property
    def flags(self) -> dict[str, SignalFlag]:
        return dict(self._flags)

    @property
    def reconciler(self) -> LayerReconciler:
        return self._reconciler

    @property
    def monitor(self) -> DisagreementMonitor:
        return self._monitor

    @property
    def slow_path(self) -> SlowPath | None:
        return self._slow_path

    @property
    def triage(self) -> TriageSession | None:
        return self._triage

    @property
    def triage_cutoff(self) -> float:
        return self._triage_cutoff

    @property
    def forgotten_sections_total(self) -> int:
        with self._lock:
            return self._forgotten_sections_total

    def _track_section_node_locked(self, section_id: str, node_id: str) -> None:
        if node_id == section_id:
            self._section_nodes.setdefault(section_id, set())
            return
        prev = self._node_section.get(node_id)
        if prev is not None and prev != section_id:
            prev_nodes = self._section_nodes.get(prev)
            if prev_nodes is not None:
                prev_nodes.discard(node_id)
        self._section_nodes.setdefault(section_id, set()).add(node_id)
        self._node_section[node_id] = section_id

    def _pop_section_nodes_locked(self, section_id: str) -> set[str]:
        child_node_ids = self._section_nodes.pop(section_id, None)
        if not child_node_ids:
            return set()
        for node_id in child_node_ids:
            if self._node_section.get(node_id) == section_id:
                del self._node_section[node_id]
        return child_node_ids

    def _forget_section_locked(self, section_id: str) -> None:
        child_node_ids = self._pop_section_nodes_locked(section_id)
        fast_forgotten = self._fast_path.forget_sections((section_id,))
        if self._slow_path is not None and not fast_forgotten:
            for node_id in child_node_ids:
                if node_id != section_id:
                    self._slow_path.forget(node_id)
        self._forgotten_sections_total += 1

    def on_dirty(
        self,
        dirty_nodes: Iterable[DirtyNode],
        *,
        deleted_sections: Iterable[str] = (),
        edited_sections: Iterable[EditedSection | str] = (),
    ) -> dict[str, Any]:
        """Run one non-blocking fast-path pass and return JSON-serializable visible signals."""
        validated_deleted = _validate_deleted_sections(deleted_sections)
        nodes_tuple = tuple(dirty_nodes)
        deleted_set = set(validated_deleted)
        with self._lock:
            if self._closed:
                raise AnalysisHandlerError("TwoLayerAnalysisHandler is shut down")
            result = self._fast_path.on_dirty(
                nodes_tuple,
                deleted_sections=validated_deleted,
                edited_sections=edited_sections,
            )
            for sec_id in validated_deleted:
                self._pop_section_nodes_locked(sec_id)
            if validated_deleted:
                if self._slow_path is not None:
                    for node in nodes_tuple:
                        if (
                            isinstance(node, DirtyNode)
                            and node.section_id in deleted_set
                            and node.node_id not in deleted_set
                        ):
                            self._slow_path.forget(node.node_id)
                self._forgotten_sections_total += len(validated_deleted)
            for node in nodes_tuple:
                if (
                    isinstance(node, DirtyNode)
                    and node.section_id is not None
                    and node.section_id not in deleted_set
                ):
                    self._track_section_node_locked(node.section_id, node.node_id)
            if self._latency_tracker is not None:
                self._latency_tracker.record(self._latency_operation, result.elapsed_ms)
            return {
                "visible": [serialize_signal(sig) for sig in result.visible],
                "emitted_count": len(result.emitted),
                "triaged_count": result.triaged_count,
                "forgotten_sections": list(result.forgotten_sections),
                "elapsed_ms": result.elapsed_ms,
            }

    def forget_section(self, section_id: str) -> None:
        """Drop slow-path guard and owned signals for a deleted section (LY-09)."""
        _validate_nonempty_str(section_id, "section_id")
        with self._lock:
            self._forget_section_locked(section_id)

    def current_signal(self, node_id: str, level: str, kind: str) -> dict[str, Any] | None:
        """Return the current reconciled signal dict for ``(node_id, level, kind)`` or None."""
        _validate_nonempty_str(node_id, "node_id")
        _validate_nonempty_str(level, "level")
        _validate_nonempty_str(kind, "kind")
        sig = self._reconciler.current(node_id, level, kind)
        return serialize_signal(sig) if sig is not None else None

    def debug_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable debug payload (LY-08, I8-compliant naming)."""
        payload: dict[str, Any] = {
            "disagreement": self._monitor.debug_payload(),
            "visibility": {
                "gate_passed": self._visibility.gate_passed,
                "modes": dict(self._visibility.modes),
            },
            "enabled_kinds": sorted(k for k, f in self._flags.items() if f.enabled),
            "slow_path_active": self._slow_path is not None,
            "forgotten_sections_total": self.forgotten_sections_total,
        }
        if self._triage is not None:
            payload["triage"] = {
                "call_count": self._triage.call_count,
                "busy_count": self._triage.busy_count,
            }
        if self._slow_path is not None:
            payload["slow_path_discards"] = self._slow_path.discard_count
        return payload

    def shutdown(self, wait: bool = True) -> None:
        """Stop accepting requests and shut down background slow-path workers."""
        _validate_bool(wait, "wait")
        with self._lock:
            self._closed = True
        if self._slow_path is not None:
            self._slow_path.shutdown(wait=wait)

    def _parse_batch_items(
        self,
        items: Sequence[Mapping[str, Any]],
    ) -> tuple[list[DirtyNode], list[EditedSection]]:
        if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
            raise AnalysisHandlerError("items must be a sequence of mappings")

        nodes: list[DirtyNode] = []
        section_nodes: dict[str, list[DirtyNode]] = {}
        section_headings: dict[str, str] = {}
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping):
                raise AnalysisHandlerError(f"items[{idx}] must be a mapping")
            node_id = item.get("id")
            if not isinstance(node_id, str) or not node_id.strip():
                raise AnalysisHandlerError(f"items[{idx}] must have non-empty string 'id'")
            text = item.get("text")
            if not isinstance(text, str):
                raise AnalysisHandlerError(f"items[{idx}] must have string 'text'")

            expected_hash = node_hash(text)
            supplied_hash = item.get("hash")
            if supplied_hash is not None:
                if not isinstance(supplied_hash, str) or supplied_hash != expected_hash:
                    raise AnalysisHandlerError(
                        f"items[{idx}] hash does not match its text"
                    )

            raw_level = item.get("level")
            if raw_level is None:
                level = self._default_level
            elif isinstance(raw_level, str) and raw_level.strip():
                level = raw_level
            else:
                raise AnalysisHandlerError(
                    f"items[{idx}] level must be a non-empty string, got {raw_level!r}"
                )

            raw_section = item.get("section_id")
            if raw_section is None:
                section_id = None
            elif isinstance(raw_section, str) and raw_section.strip():
                section_id = raw_section
            else:
                raise AnalysisHandlerError(
                    f"items[{idx}] section_id must be a non-empty string, got {raw_section!r}"
                )

            raw_heading = item.get("section_heading")
            if raw_heading is not None and not isinstance(raw_heading, str):
                raise AnalysisHandlerError(
                    f"items[{idx}] section_heading must be a string, got {raw_heading!r}"
                )

            node = DirtyNode(
                node_id=node_id,
                text=text,
                level=level,
                section_id=section_id,
                content_hash=expected_hash,
            )
            nodes.append(node)
            if section_id is not None:
                section_nodes.setdefault(section_id, []).append(node)
                if raw_heading is not None:
                    prev_heading = section_headings.get(section_id)
                    if prev_heading is None or (not prev_heading.strip() and raw_heading.strip()):
                        section_headings[section_id] = raw_heading

        edited_sections = [
            EditedSection(
                section_id=sec_id,
                text=" ".join(n.text for n in sec_list),
                context=(
                    {"section_heading": section_headings[sec_id]}
                    if sec_id in section_headings
                    else {}
                ),
                edited=True,
                sentence_hashes={n.node_id: n.resolved_hash() for n in sec_list},
            )
            for sec_id, sec_list in section_nodes.items()
        ]
        return nodes, edited_sections

    def handle_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        deleted_sections: Iterable[str] = (),
    ) -> list[dict[str, Any]]:
        """Process one ``/v1/batch`` request with optional ``deleted_sections`` (LY-09)."""
        validated_deleted = _validate_deleted_sections(deleted_sections)
        nodes, edited_sections = self._parse_batch_items(items)
        if not nodes:
            with self._lock:
                if self._closed:
                    raise AnalysisHandlerError("TwoLayerAnalysisHandler is shut down")
                for sec_id in validated_deleted:
                    self._forget_section_locked(sec_id)
            return []

        outcome = self.on_dirty(
            nodes,
            deleted_sections=validated_deleted,
            edited_sections=edited_sections,
        )
        visible_by_node: dict[str, list[dict[str, Any]]] = {}
        for sig in outcome["visible"]:
            visible_by_node.setdefault(sig["node_id"], []).append(sig)

        return [
            {
                "node_id": node.node_id,
                "content_hash": node.resolved_hash(),
                "signals": visible_by_node.get(node.node_id, []),
            }
            for node in nodes
        ]

    def __call__(self, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Process one ``/v1/batch`` request and return one JSON-serializable dict per item."""
        return self.handle_batch(items)


def create_analysis_service(
    embed_fn: Callable[[tuple[DirtyNode, ...]], Any],
    classify_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]],
    *,
    sequence_fn: Callable[[tuple[DirtyNode, ...], tuple[Signal, ...]], Iterable[Signal]] | None = None,
    register_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]] | None = None,
    redundancy_fn: Callable[[tuple[DirtyNode, ...], Any], Iterable[Signal]] | None = None,
    slow_review_fn: Callable[[str, dict[str, Any]], Iterable[Signal]] | None = None,
    label_store: Any = None,
    model_version: str | None = None,
    signal_flags: Mapping[str, SignalFlag] | None = None,
    enforce_gates: bool = True,
    visibility: VisibilityPolicy | None = None,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    show_cautious: bool = False,
    triage_cutoff: float | None = None,
    role_accept_tau: float | None = None,
    session_id: str = "analysis-service",
    max_workers: int = 2,
    max_pending: int = 8,
    cache_entries: int = 128,
    disagreement_window: int = 200,
    default_level: str = "sentence",
    latency_tracker: Any = None,
    latency_operation: str = LATENCY_OPERATION,
    clock: Callable[[], float] = time.time,
    host: str = "127.0.0.1",
    port: int = 0,
    policy: NetworkPolicy = NetworkPolicy(),
    max_batch: int = 256,
    max_body_bytes: int = 1 << 20,
    contract: bool = True,
    max_node_chars: int = DEFAULT_MAX_NODE_CHARS,
    debug_handler: Callable[[], dict[str, Any]] | None = None,
) -> tuple[AnalysisService, TwoLayerAnalysisHandler]:
    """Create a loopback-only ``AnalysisService`` wired to ``TwoLayerAnalysisHandler``."""
    handler = TwoLayerAnalysisHandler(
        embed_fn=embed_fn,
        classify_fn=classify_fn,
        sequence_fn=sequence_fn,
        register_fn=register_fn,
        redundancy_fn=redundancy_fn,
        slow_review_fn=slow_review_fn,
        label_store=label_store,
        model_version=model_version,
        signal_flags=signal_flags,
        enforce_gates=enforce_gates,
        visibility=visibility,
        results_dir=results_dir,
        show_cautious=show_cautious,
        triage_cutoff=triage_cutoff,
        role_accept_tau=role_accept_tau,
        session_id=session_id,
        max_workers=max_workers,
        max_pending=max_pending,
        cache_entries=cache_entries,
        disagreement_window=disagreement_window,
        default_level=default_level,
        latency_tracker=latency_tracker,
        latency_operation=latency_operation,
        clock=clock,
    )
    try:
        service = AnalysisService(
            handler,
            host=host,
            port=port,
            policy=policy,
            max_batch=max_batch,
            max_body_bytes=max_body_bytes,
            contract=contract,
            max_node_chars=max_node_chars,
            debug_handler=handler.debug_payload if debug_handler is None else debug_handler,
        )
    except BaseException:
        handler.shutdown()
        raise
    return service, handler
