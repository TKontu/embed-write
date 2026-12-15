"""Local read-only application debug panel (AP-05, invariants I5/I6/I8/I9).

Composes cache statistics (``service.segcache.SegmentationCache``,
``analysis.slow_cache.SlowLayerCache``, or their ``CacheStats`` directly),
bounded thread-safe rolling latency telemetry (``LatencyTracker``),
per-signal-kind layer disagreement rates (``analysis.disagreement_monitor``),
and gate/flag compliance statuses (``service.gate_debug_panel``) into a
deterministic, read-only, privacy-safe snapshot for the app shell.

Invariants:
- I5: strictly read-only; ``build_debug_panel`` never mutates any cache,
  tracker, monitor, flag, or file on disk.
- I6: delegates gate/flag verification to ``service.gate_debug_panel`` so
  unpassed gates are never shown as passed and premature flags are flagged.
- I8: zero combined or aggregate quality/disagreement scores.
- I9: stdlib and local project modules only; zero network calls.

Connections: composes ``service.segcache``, ``analysis.slow_cache``,
``analysis.disagreement_monitor``, and ``service.gate_debug_panel``. Unwired
in the live app shell by design until ``AP-01`` mounts the debug panel.
Memory is bounded at ``O(caches + operations * window_size + kinds * window_size + gates)``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any

from analysis.disagreement_monitor import DisagreementMonitor, KindStats
from analysis.signal_gates import DEFAULT_RESULTS_DIR, SignalFlag
from analysis.signals import SignalKind
from experiments.continuous import FlagRegistry
from service.gate_debug_panel import (
    GateDebugPanel,
    build_gate_debug_panel,
    format_debug_panel as format_gate_debug_panel,
    panel_to_dict as gate_panel_to_dict,
)


class DebugPanelError(ValueError):
    """Raised when debug panel inputs or telemetry samples fail validation."""


@dataclass(frozen=True)
class CacheSnapshot:
    """Read-only point-in-time snapshot of a single cache's counters."""

    name: str
    hits: int
    misses: int
    evictions: int
    size: int
    lookups: int
    hit_rate: float | None


@dataclass(frozen=True)
class LatencySummary:
    """Rolling-window latency summary for a single named operation."""

    operation: str
    count: int
    total_recorded: int
    min_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    mean_ms: float
    window_size: int


@dataclass(frozen=True)
class AppDebugPanel:
    """Unified read-only snapshot of all AP-05 debug panel telemetry."""

    caches: tuple[CacheSnapshot, ...]
    latency: tuple[LatencySummary, ...]
    disagreement: tuple[KindStats, ...]
    gates: GateDebugPanel

    def to_dict(self) -> dict[str, Any]:
        return panel_to_dict(self)

    def to_json(self) -> str:
        return panel_to_json(self)


def _validate_non_empty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DebugPanelError(f"{field} must be a non-empty string, got {value!r}")
    return value


def _validate_non_negative_int(value: Any, field: str, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DebugPanelError(
            f"{context}: {field} must be a non-negative int, got {value!r}"
        )
    return value


def snapshot_cache(name: str, source: Any) -> CacheSnapshot:
    """Snapshot cache counters from a cache exposing ``.stats()`` or a ``CacheStats`` object.

    Supports ``service.segcache.SegmentationCache``, ``analysis.slow_cache.SlowLayerCache``,
    their ``CacheStats`` instances directly, or any compatible read-only stats object.
    """
    _validate_non_empty_str(name, "name")
    if source is None:
        raise DebugPanelError(f"cache {name!r}: source must not be None")

    stats_fn = getattr(source, "stats", None)
    raw = stats_fn() if callable(stats_fn) else source

    values: dict[str, int] = {}
    for field in ("hits", "misses", "evictions", "size"):
        if not hasattr(raw, field):
            raise DebugPanelError(
                f"cache {name!r}: stats object missing required attribute {field!r}"
            )
        values[field] = _validate_non_negative_int(
            getattr(raw, field), field, f"cache {name!r}"
        )

    hits = values["hits"]
    misses = values["misses"]
    lookups = hits + misses
    hit_rate = (hits / lookups) if lookups > 0 else None
    return CacheSnapshot(
        name=name,
        hits=hits,
        misses=misses,
        evictions=values["evictions"],
        size=values["size"],
        lookups=lookups,
        hit_rate=hit_rate,
    )


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute a deterministic linear-interpolation percentile on a non-empty sorted list.

    Uses rank ``(pct / 100) * (n - 1)`` with linear interpolation between adjacent
    order statistics (matching standard ``method='linear'``).
    """
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


class LatencyTracker:
    """Thread-safe rolling-window latency tracker per named operation.

    Retains at most ``window_size`` recent samples per operation via
    ``collections.deque(maxlen=window_size)``, bounding memory at
    ``O(operations * window_size)`` while preserving lifetime ``total_recorded``.
    """

    def __init__(self, window_size: int = 200) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise DebugPanelError(f"window_size must be an int >= 1, got {window_size!r}")
        self._window_size = window_size
        self._lock = threading.Lock()
        self._samples: dict[str, deque[float]] = {}
        self._totals: dict[str, int] = {}

    @property
    def window_size(self) -> int:
        return self._window_size

    def record(self, operation: str, duration_ms: float) -> None:
        """Record a finite non-negative latency sample in milliseconds."""
        _validate_non_empty_str(operation, "operation")
        if (
            isinstance(duration_ms, bool)
            or not isinstance(duration_ms, (int, float))
            or not math.isfinite(duration_ms)
            or duration_ms < 0.0
        ):
            raise DebugPanelError(
                f"operation {operation!r}: duration_ms must be a finite non-negative number, "
                f"got {duration_ms!r}"
            )
        sample = float(duration_ms)
        with self._lock:
            window = self._samples.get(operation)
            if window is None:
                window = deque(maxlen=self._window_size)
                self._samples[operation] = window
            window.append(sample)
            self._totals[operation] = self._totals.get(operation, 0) + 1

    def _summarize_locked(self, operation: str) -> LatencySummary | None:
        window = self._samples.get(operation)
        if not window:
            return None
        sorted_vals = sorted(window)
        count = len(sorted_vals)
        return LatencySummary(
            operation=operation,
            count=count,
            total_recorded=self._totals[operation],
            min_ms=sorted_vals[0],
            p50_ms=_percentile(sorted_vals, 50.0),
            p95_ms=_percentile(sorted_vals, 95.0),
            max_ms=sorted_vals[-1],
            mean_ms=sum(sorted_vals) / count,
            window_size=self._window_size,
        )

    def summary(self, operation: str) -> LatencySummary | None:
        """Return rolling-window latency summary for ``operation``, or ``None`` if empty."""
        _validate_non_empty_str(operation, "operation")
        with self._lock:
            return self._summarize_locked(operation)

    def all_summaries(self) -> tuple[LatencySummary, ...]:
        """Return deterministic operation-sorted summaries for all recorded operations."""
        with self._lock:
            summaries: list[LatencySummary] = []
            for operation in sorted(self._samples):
                item = self._summarize_locked(operation)
                if item is not None:
                    summaries.append(item)
            return tuple(summaries)

    def reset(self, operation: str | None = None) -> None:
        """Clear rolling samples and lifetime count for one operation or all when ``None``."""
        if operation is not None:
            _validate_non_empty_str(operation, "operation")
        with self._lock:
            if operation is None:
                self._samples.clear()
                self._totals.clear()
            else:
                self._samples.pop(operation, None)
                self._totals.pop(operation, None)


def build_debug_panel(
    *,
    caches: Mapping[str, Any] | None = None,
    latency: LatencyTracker | None = None,
    disagreement: DisagreementMonitor | None = None,
    results_dir: Path | None = None,
    flags: dict[str, SignalFlag] | None = None,
    registry: FlagRegistry | None = None,
    gates: Iterable[str] | None = None,
    kinds: Iterable[SignalKind] | None = None,
) -> AppDebugPanel:
    """Build a strictly read-only, deterministic AP-05 debug panel snapshot (I5/I6/I8/I9)."""
    cache_snapshots: tuple[CacheSnapshot, ...] = ()
    if caches is not None:
        if not isinstance(caches, Mapping):
            raise DebugPanelError(
                f"caches must be a Mapping or None, got {type(caches).__name__}"
            )
        for key in caches:
            _validate_non_empty_str(key, "caches key")
        cache_snapshots = tuple(
            snapshot_cache(name, caches[name]) for name in sorted(caches)
        )

    if latency is not None and not isinstance(latency, LatencyTracker):
        raise DebugPanelError(
            f"latency must be a LatencyTracker or None, got {type(latency).__name__}"
        )
    latency_summaries = latency.all_summaries() if latency is not None else ()

    if disagreement is not None and not isinstance(disagreement, DisagreementMonitor):
        raise DebugPanelError(
            f"disagreement must be a DisagreementMonitor or None, "
            f"got {type(disagreement).__name__}"
        )
    if disagreement is not None:
        snap = disagreement.snapshot()
        disagreement_stats = tuple(snap[kind] for kind in sorted(snap))
    else:
        disagreement_stats = ()

    gate_panel = build_gate_debug_panel(
        results_dir=DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir),
        gates=gates,
        signal_flags=flags,
        flag_registry=registry,
        kinds=kinds,
    )

    return AppDebugPanel(
        caches=cache_snapshots,
        latency=latency_summaries,
        disagreement=disagreement_stats,
        gates=gate_panel,
    )


def panel_to_dict(panel: AppDebugPanel) -> dict[str, Any]:
    """Convert ``AppDebugPanel`` to a deterministic JSON-serializable dict (I8-safe)."""
    if not isinstance(panel, AppDebugPanel):
        raise DebugPanelError(
            f"panel must be an AppDebugPanel, got {type(panel).__name__}"
        )
    return {
        "caches": [
            {
                "name": c.name,
                "hits": c.hits,
                "misses": c.misses,
                "evictions": c.evictions,
                "size": c.size,
                "lookups": c.lookups,
                "hit_rate": c.hit_rate,
            }
            for c in panel.caches
        ],
        "latency": [
            {
                "operation": s.operation,
                "count": s.count,
                "total_recorded": s.total_recorded,
                "min_ms": s.min_ms,
                "p50_ms": s.p50_ms,
                "p95_ms": s.p95_ms,
                "max_ms": s.max_ms,
                "mean_ms": s.mean_ms,
                "window_size": s.window_size,
            }
            for s in panel.latency
        ],
        "disagreement": [
            {
                "kind": d.kind,
                "total": d.total,
                "disagreements": d.disagreements,
                "rate": d.rate,
                "window_size": d.window_size,
            }
            for d in panel.disagreement
        ],
        "gates": gate_panel_to_dict(panel.gates),
    }


def panel_to_json(panel: AppDebugPanel) -> str:
    """Serialize ``AppDebugPanel`` to canonical JSON (sorted keys, no NaN/Inf)."""
    return json.dumps(panel_to_dict(panel), indent=2, sort_keys=True, allow_nan=False) + "\n"


def format_debug_panel(panel: AppDebugPanel) -> str:
    """Format a concise plain-text debug panel covering all four sections (I8-safe)."""
    if not isinstance(panel, AppDebugPanel):
        raise DebugPanelError(
            f"panel must be an AppDebugPanel, got {type(panel).__name__}"
        )
    lines: list[str] = ["App Debug Panel (read-only, local-only)", "", "Caches:"]
    if panel.caches:
        for c in panel.caches:
            rate_str = f"{c.hit_rate:.1%}" if c.hit_rate is not None else "n/a"
            lines.append(
                f"  {c.name} | hits={c.hits} misses={c.misses} evictions={c.evictions} "
                f"size={c.size} hit_rate={rate_str}"
            )
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Latency:")
    if panel.latency:
        for s in panel.latency:
            lines.append(
                f"  {s.operation} | n={s.count}/{s.total_recorded} "
                f"min={s.min_ms:.2f}ms p50={s.p50_ms:.2f}ms "
                f"p95={s.p95_ms:.2f}ms max={s.max_ms:.2f}ms mean={s.mean_ms:.2f}ms"
            )
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append("Layer Disagreement:")
    if panel.disagreement:
        for d in panel.disagreement:
            rate_str = f"{d.rate:.1%}" if d.rate is not None else "n/a"
            lines.append(
                f"  {d.kind} | disagreements={d.disagreements}/{d.total} "
                f"rate={rate_str} (window={d.window_size})"
            )
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append(format_gate_debug_panel(panel.gates).rstrip("\n"))
    return "\n".join(lines) + "\n"
