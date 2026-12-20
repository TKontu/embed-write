"""LY-08 rolling fast-vs-slow disagreement monitor for the debug panel.

Provides a bounded, thread-safe per-signal-kind rolling window of fast
(provisional) vs slow (confirmed) value comparisons, a JSON-serializable
debug-panel payload (I8-compliant naming), and a non-mutating
``observe_before_reconcile`` helper for ``LayerReconciler``.

Memory is bounded at O(kinds * window_size) via ``collections.deque(maxlen=...)``.
Unwired in the editor debug panel by design until the app shell and G-04 pass.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Callable

from analysis.reconcile_layers import LayerReconciler
from analysis.signals import Signal


def _validate_content_hash(content_hash: str) -> None:
    if not isinstance(content_hash, str):
        raise TypeError("content_hash must be a string")
    if not content_hash.strip():
        raise ValueError("content_hash must be a non-empty string")


@dataclass(frozen=True)
class DisagreementEvent:
    """Single provisional-vs-confirmed comparison recorded by the monitor."""

    node_id: str
    level: str
    kind: str
    content_hash: str
    provisional_value: Any
    confirmed_value: Any
    agreed: bool
    recorded_at: float


@dataclass(frozen=True)
class KindStats:
    """Rolling disagreement summary for one signal kind."""

    kind: str
    total: int
    disagreements: int
    rate: float | None
    window_size: int


class DisagreementMonitor:
    """Thread-safe rolling fast-vs-slow disagreement tracker per signal kind.

    Stores at most ``window_size`` boolean outcomes per observed kind
    (O(kinds * window_size) memory).
    """

    def __init__(
        self,
        window_size: int = 200,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise TypeError("window_size must be an int >= 1")
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._window_size = window_size
        self._clock = clock
        self._lock = threading.Lock()
        self._windows: dict[str, deque[bool]] = {}

    @property
    def window_size(self) -> int:
        return self._window_size

    def observe(
        self,
        provisional: Signal,
        confirmed: Signal,
        content_hash: str,
    ) -> DisagreementEvent:
        """Compare a provisional and confirmed signal for the same key and hash."""
        if not isinstance(provisional, Signal):
            raise TypeError(
                f"provisional must be a Signal, got {type(provisional).__name__}"
            )
        if not isinstance(confirmed, Signal):
            raise TypeError(
                f"confirmed must be a Signal, got {type(confirmed).__name__}"
            )
        if provisional.layer != "provisional":
            raise ValueError(
                f"provisional signal must have layer='provisional', got {provisional.layer!r}"
            )
        if confirmed.layer != "confirmed":
            raise ValueError(
                f"confirmed signal must have layer='confirmed', got {confirmed.layer!r}"
            )
        if (provisional.node_id, provisional.level, provisional.kind) != (
            confirmed.node_id,
            confirmed.level,
            confirmed.kind,
        ):
            raise ValueError(
                "provisional and confirmed signals must share (node_id, level, kind)"
            )
        _validate_content_hash(content_hash)

        agreed = bool(provisional.value == confirmed.value)
        with self._lock:
            recorded_at = float(self._clock())
            window = self._windows.get(confirmed.kind)
            if window is None:
                window = deque(maxlen=self._window_size)
                self._windows[confirmed.kind] = window
            window.append(agreed)

        return DisagreementEvent(
            node_id=confirmed.node_id,
            level=confirmed.level,
            kind=confirmed.kind,
            content_hash=content_hash,
            provisional_value=provisional.value,
            confirmed_value=confirmed.value,
            agreed=agreed,
            recorded_at=recorded_at,
        )

    def rate(self, kind: str) -> float | None:
        """Return rolling disagreement rate in [0.0, 1.0] for ``kind``, or None if empty."""
        if not isinstance(kind, str):
            raise TypeError("kind must be a string")
        with self._lock:
            window = self._windows.get(kind)
            if not window:
                return None
            total = len(window)
            disagreements = sum(1 for agreed in window if not agreed)
            return disagreements / total

    def snapshot(self) -> dict[str, KindStats]:
        """Return a deterministic sorted-by-kind snapshot of rolling statistics."""
        with self._lock:
            result: dict[str, KindStats] = {}
            for kind in sorted(self._windows):
                window = self._windows[kind]
                total = len(window)
                disagreements = sum(1 for agreed in window if not agreed)
                rate = (disagreements / total) if total > 0 else None
                result[kind] = KindStats(
                    kind=kind,
                    total=total,
                    disagreements=disagreements,
                    rate=rate,
                    window_size=self._window_size,
                )
            return result

    def debug_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable debug-panel payload with I8-compliant labels."""
        snap = self.snapshot()
        return {
            "window_size": self._window_size,
            "kinds": {
                kind: {
                    "total": stats.total,
                    "disagreements": stats.disagreements,
                    "rate": stats.rate,
                }
                for kind, stats in snap.items()
            },
        }

    def reset(self, kind: str | None = None) -> None:
        """Clear rolling observations for one ``kind`` or all kinds when None."""
        if kind is not None and not isinstance(kind, str):
            raise TypeError("kind must be a string or None")
        with self._lock:
            if kind is None:
                self._windows.clear()
            else:
                self._windows.pop(kind, None)


def observe_before_reconcile(
    reconciler: LayerReconciler,
    confirmed: Signal,
    content_hash: str,
    monitor: DisagreementMonitor,
) -> DisagreementEvent | None:
    """Record disagreement if ``reconciler`` holds a matching provisional signal.

    Inspects ``reconciler`` without mutating it. Returns the recorded
    ``DisagreementEvent`` only when the reconciler currently holds a
    ``"provisional"`` signal for ``(confirmed.node_id, confirmed.level, confirmed.kind)``
    stored under the same ``content_hash``; otherwise returns ``None``. Pass the
    hash the confirmed signal will be stored under: for a sentence that a section
    review was told the hash of, the sentence's own (LY-11, D-154).
    """
    if not isinstance(reconciler, LayerReconciler):
        raise TypeError(
            f"reconciler must be a LayerReconciler, got {type(reconciler).__name__}"
        )
    if not isinstance(confirmed, Signal):
        raise TypeError(
            f"confirmed must be a Signal, got {type(confirmed).__name__}"
        )
    if confirmed.layer != "confirmed":
        raise ValueError(
            f"confirmed signal must have layer='confirmed', got {confirmed.layer!r}"
        )
    _validate_content_hash(content_hash)
    if not isinstance(monitor, DisagreementMonitor):
        raise TypeError(
            f"monitor must be a DisagreementMonitor, got {type(monitor).__name__}"
        )

    entry = reconciler.entry(confirmed.node_id, confirmed.level, confirmed.kind)
    if entry is None:
        return None
    current, stored_hash = entry
    if current.layer != "provisional" or stored_hash != content_hash:
        return None
    return monitor.observe(current, confirmed, content_hash)
