"""In-memory reconciliation for LY-04; O(live keys) storage.

Called by FastPath (LY-01) and SlowPath (LY-02), which may share one instance;
both stay unwired in the editor by design until the app shell and G-04.
Offers are ordered by arrival, not computed_at. The caller owns async staleness
rejection (LY-05); a different content hash starts a fresh state for that key.

Threads (LY-10): each public method is atomic under the store's own lock; a
series of calls is not. Lock order: SlowPath's lock, then this one, never the
other way round. So nothing here calls out while holding it: no hook, callback,
review or SlowPath method. The lock is not reentrant.
"""

from threading import Lock

from analysis.signals import Signal


def _validate_hash(content_hash: str) -> None:
    if not isinstance(content_hash, str):
        raise TypeError("content_hash must be a string")
    if not content_hash:
        raise ValueError("content_hash must not be empty")


class LayerReconciler:
    """Retain one original Signal and content hash per (node, level, kind)."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str, str], tuple[Signal, str]] = {}
        self._lock = Lock()

    def offer(self, signal: Signal, content_hash: str) -> str:
        """Offer a result, returning the transition taken in O(1) expected time.

        Changed content is treated as empty before selecting the transition.
        Confirmed results win over provisional ones only for identical content.
        """
        if not isinstance(signal, Signal):
            raise TypeError("signal must be a Signal")
        _validate_hash(content_hash)
        key = (signal.node_id, signal.level, signal.kind)
        with self._lock:
            previous = self._entries.get(key)
            old_layer = (
                previous[0].layer
                if previous is not None and previous[1] == content_hash
                else "empty"
            )
            if signal.layer == "provisional":
                if old_layer == "confirmed":
                    return "ignored_provisional"
                transition = (
                    "replace_provisional" if old_layer == "provisional"
                    else "set_provisional"
                )
            else:
                transition = "replace_confirmed" if old_layer == "confirmed" else "confirm"
            self._entries[key] = (signal, content_hash)
            return transition

    def current(self, node_id: str, level: str, kind: str) -> Signal | None:
        """Return the stored signal unchanged, or None for an empty key."""
        with self._lock:
            entry = self._entries.get((node_id, level, kind))
        return entry[0] if entry is not None else None

    def entry(self, node_id: str, level: str, kind: str) -> tuple[Signal, str] | None:
        """Return the stored signal with the hash it is stored under, in one read.

        None for an empty key. Called by ``observe_before_reconcile`` (LY-08).
        """
        with self._lock:
            return self._entries.get((node_id, level, kind))

    def state(self, node_id: str, level: str, kind: str) -> str:
        """Return empty, provisional or confirmed for this key (one read)."""
        signal = self.current(node_id, level, kind)
        return signal.layer if signal is not None else "empty"

    def remove(self, signal: Signal, content_hash: str) -> bool:
        """Drop this very signal if it is still stored under this hash, in O(1).

        Compares by object, so an equal signal from another offer stays.
        Returns whether an entry was removed. SlowPath calls it (LY-09).
        """
        if not isinstance(signal, Signal):
            raise TypeError("signal must be a Signal")
        _validate_hash(content_hash)
        key = (signal.node_id, signal.level, signal.kind)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry[0] is not signal or entry[1] != content_hash:
                return False
            del self._entries[key]
            return True

    def invalidate(self, node_id: str, content_hash: str) -> None:
        """Drop this node's entries for other content hashes.

        Scans all O(live keys) under the lock, so every other call waits that
        long; the deletion list uses at most O(live keys) memory.
        Other nodes and entries matching the supplied hash remain unchanged.
        """
        _validate_hash(content_hash)
        with self._lock:
            stale = [key for key, (_, stored_hash) in self._entries.items()
                     if key[0] == node_id and stored_hash != content_hash]
            for key in stale:
                del self._entries[key]
