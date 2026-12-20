"""State-machine checks using synthetic LLM-built signals."""

import unittest
from dataclasses import replace
from threading import Event, Lock, Thread

from analysis.reconcile_layers import LayerReconciler
from analysis.signals import Signal


def signal(layer="provisional", **changes):
    return replace(Signal("n1", "sentence", "move", "claim", 0.8,
                          "synthetic", layer, "2026-11-25T00:00:00Z"), **changes)


class LayerReconcilerTests(unittest.TestCase):
    def setUp(self):
        self.store = LayerReconciler()
        self.key = ("n1", "sentence", "move")

    def test_empty(self):
        self.assertIsNone(self.store.current(*self.key))
        self.assertEqual(self.store.state(*self.key), "empty")

    def test_set_provisional(self):
        item = signal()
        self.assertEqual(self.store.offer(item, "a"), "set_provisional")
        self.assertIs(self.store.current(*self.key), item)

    def test_replace_provisional(self):
        self.store.offer(signal(), "a")
        item = signal(value="replacement")
        self.assertEqual(self.store.offer(item, "a"), "replace_provisional")
        self.assertIs(self.store.current(*self.key), item)

    def test_confirm(self):
        self.store.offer(signal(), "a")
        item = signal("confirmed")
        self.assertEqual(self.store.offer(item, "a"), "confirm")
        self.assertIs(self.store.current(*self.key), item)

    def test_replace_confirmed(self):
        self.store.offer(signal("confirmed"), "a")
        item = signal("confirmed", value="replacement")
        self.assertEqual(self.store.offer(item, "a"), "replace_confirmed")
        self.assertIs(self.store.current(*self.key), item)

    def test_ignored_provisional(self):
        item = signal("confirmed")
        self.store.offer(item, "a")
        self.assertEqual(self.store.offer(signal(), "a"), "ignored_provisional")
        self.assertIs(self.store.current(*self.key), item)

    def test_full_transition_table_preserves_layers(self):
        # Different content starts from empty, regardless of the old layer.
        table = {
            ("empty", "provisional"): "set_provisional",
            ("empty", "confirmed"): "confirm",
            ("provisional", "provisional"): "replace_provisional",
            ("provisional", "confirmed"): "confirm",
            ("confirmed", "provisional"): "ignored_provisional",
            ("confirmed", "confirmed"): "replace_confirmed",
        }
        for old in ("empty", "provisional", "confirmed"):
            for incoming in ("provisional", "confirmed"):
                for same_hash in (False, True):
                    with self.subTest(old=old, incoming=incoming, same_hash=same_hash):
                        store = LayerReconciler()
                        previous = signal(old) if old != "empty" else None
                        if previous is not None:
                            store.offer(previous, "a")
                        item = signal(incoming, value="new")
                        expected = table[(old if same_hash else "empty", incoming)]
                        self.assertEqual(store.offer(item, "a" if same_hash else "b"), expected)
                        kept = previous if expected == "ignored_provisional" else item
                        self.assertIs(store.current(*self.key), kept)
                        self.assertEqual(store.state(*self.key), kept.layer)
                        self.assertEqual(item.layer, incoming)
                        if previous is not None:
                            self.assertEqual(previous.layer, old)

    def test_keys_are_independent(self):
        items = [signal(), signal(node_id="n2"), signal(level="paragraph"),
                 signal(kind="support")]
        for item in items:
            self.store.offer(item, "a")
        for item in items:
            self.assertIs(self.store.current(item.node_id, item.level, item.kind), item)

    def test_invalidate_drops_only_changed_hashes_for_node(self):
        stale = [signal("confirmed"), signal(level="paragraph")]
        kept = [signal(kind="support"), signal(node_id="n2")]
        for item in stale:
            self.store.offer(item, "a")
        self.store.offer(kept[0], "b")
        self.store.offer(kept[1], "a")
        self.store.invalidate("n1", "b")
        self.store.invalidate("unknown", "b")
        for item in stale:
            key = (item.node_id, item.level, item.kind)
            self.assertIsNone(self.store.current(*key))
            self.assertEqual(self.store.state(*key), "empty")
        for item in kept:
            self.assertIs(self.store.current(item.node_id, item.level, item.kind), item)
        self.assertEqual(self.store.offer(signal(), "b"), "set_provisional")

    def test_rejects_non_signal_without_mutation(self):
        for value in (None, {}, "signal", 1):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.store.offer(value, "a")
        self.assertEqual(self.store.state(*self.key), "empty")

    def test_rejects_invalid_hash_without_mutation(self):
        item = signal("confirmed")
        self.store.offer(item, "a")
        for value, error in (("", ValueError), (None, TypeError), (1, TypeError)):
            for operation in (lambda: self.store.offer(signal(), value),
                              lambda: self.store.invalidate("n1", value)):
                with self.subTest(value=value), self.assertRaises(error):
                    operation()
                self.assertIs(self.store.current(*self.key), item)

    def test_entry_gives_the_signal_and_the_hash_it_is_stored_under(self):
        self.assertIsNone(self.store.entry(*self.key))
        first, second = signal("confirmed"), signal()
        self.store.offer(first, "a")
        self.store.offer(signal(), "a")  # ignored
        stored, content_hash = self.store.entry(*self.key)
        self.assertIs(stored, first)
        self.assertEqual(content_hash, "a")
        self.store.offer(second, "b")
        stored, content_hash = self.store.entry(*self.key)
        self.assertIs(stored, second)
        self.assertEqual(content_hash, "b")
        self.assertIsNone(self.store.entry("n2", "sentence", "move"))

    def test_remove_drops_only_the_stored_signal_at_its_hash(self):
        item, other = signal("confirmed"), signal("confirmed", node_id="n2")
        self.store.offer(item, "a")
        self.store.offer(other, "a")
        twin = signal("confirmed")
        self.assertEqual(twin, item)
        # Another hash, an equal but different object, an unknown key.
        for args in ((item, "b"), (twin, "a"), (signal(kind="support"), "a")):
            with self.subTest(args=args):
                self.assertFalse(self.store.remove(*args))
                self.assertIs(self.store.current(*self.key), item)
        self.assertTrue(self.store.remove(item, "a"))
        self.assertEqual(self.store.state(*self.key), "empty")
        self.assertFalse(self.store.remove(item, "a"))
        self.assertIs(self.store.current("n2", "sentence", "move"), other)

    def test_remove_leaves_a_later_entry(self):
        for later, content in ((signal(), "b"), (signal("confirmed"), "a")):
            with self.subTest(layer=later.layer, content=content):
                item = signal("confirmed")
                self.store.offer(item, "a")
                self.store.offer(later, content)
                self.assertFalse(self.store.remove(item, "a"))
                self.assertIs(self.store.current(*self.key), later)

    def test_remove_rejects_invalid_input_without_mutation(self):
        item = signal("confirmed")
        self.store.offer(item, "a")
        for args, error in (((None, "a"), TypeError), ((item, None), TypeError),
                            ((item, ""), ValueError)):
            with self.subTest(args=args), self.assertRaises(error):
                self.store.remove(*args)
            self.assertIs(self.store.current(*self.key), item)


WAIT = 5  # seconds; the limit of every wait below


class WatchedLock:
    """Stands in for the store's lock: counts its use, tells when one must wait."""

    def __init__(self, contended):
        self.lock, self.contended, self.taken = Lock(), contended, 0

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            self.contended.set()
            if not self.lock.acquire(timeout=WAIT):
                raise TimeoutError("the store's lock was not released")
        self.taken += 1

    def __exit__(self, *exc):
        self.lock.release()


class PausingDict(dict):
    """Calls ``pause`` once: after a read, inside a scan or at the end of one."""

    def arm(self, point, pause):
        self.point, self.pause = point, pause

    def _reach(self, point):
        if self.pause is not None and point == self.point:
            pause, self.pause = self.pause, None
            pause()

    def get(self, key, default=None):
        value = super().get(key, default)
        self._reach("read")
        return value

    def items(self):
        for pair in super().items():
            yield pair
            self._reach("scan")
        self._reach("scan end")


class LayerReconcilerConcurrencyTests(unittest.TestCase):
    """LY-10: two threads in a forced order; no test relies on chance or sleep."""

    def setUp(self):
        self.store = LayerReconciler()
        self.key = ("n1", "sentence", "move")

    def interleave(self, first, point, second):
        """Run ``second`` in another thread while ``first`` is paused at ``point``.

        ``first`` goes on when ``second`` has ended or waits for the store's
        lock, whichever the store makes happen. Returns both return values.
        """
        moved, returned = Event(), []

        def other():
            try:
                returned.append(second())
            finally:
                moved.set()

        thread = Thread(target=other, daemon=True)

        def pause():
            thread.start()
            if not moved.wait(WAIT):
                raise TimeoutError("the second call neither ended nor waited")

        self.store._entries = PausingDict(self.store._entries)
        self.store._lock = WatchedLock(moved)
        self.store._entries.arm(point, pause)
        result = first()
        self.assertIsNotNone(thread.ident, f"the first call never reached {point!r}")
        thread.join(WAIT)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(returned), 1, "the second call raised")
        return result, returned[0]

    def test_confirmed_offer_inside_a_provisional_one_is_kept(self):
        confirmed = signal("confirmed", value="evidence")
        transitions = self.interleave(lambda: self.store.offer(signal(), "a"), "read",
                                      lambda: self.store.offer(confirmed, "a"))
        self.assertIs(self.store.current(*self.key), confirmed)
        self.assertEqual(transitions, ("set_provisional", "confirm"))

    def test_offer_inside_a_remove_is_kept(self):
        old, new = signal("confirmed"), signal("confirmed", value="evidence")
        self.store.offer(old, "a")
        removed, _ = self.interleave(lambda: self.store.remove(old, "a"), "read",
                                     lambda: self.store.offer(new, "b"))
        self.assertTrue(removed)
        self.assertIs(self.store.current(*self.key), new)

    def test_invalidate_does_not_raise_when_a_key_is_added_during_its_scan(self):
        self.store.offer(signal(), "a")
        self.store.offer(signal(node_id="n2"), "a")
        added = signal(node_id="n3")
        self.interleave(lambda: self.store.invalidate("n1", "b"), "scan",
                        lambda: self.store.offer(added, "a"))
        self.assertEqual(self.store.state(*self.key), "empty")
        self.assertIs(self.store.current("n3", "sentence", "move"), added)

    def test_invalidate_does_not_raise_when_a_stale_key_is_removed_meanwhile(self):
        old = signal()
        self.store.offer(old, "a")
        self.interleave(lambda: self.store.invalidate("n1", "b"), "scan end",
                        lambda: self.store.remove(old, "a"))
        self.assertEqual(self.store.state(*self.key), "empty")

    def test_invalidate_keeps_a_newer_result_offered_meanwhile(self):
        self.store.offer(signal(), "a")
        new = signal("confirmed", value="evidence")
        self.interleave(lambda: self.store.invalidate("n1", "b"), "scan end",
                        lambda: self.store.offer(new, "b"))
        self.assertIs(self.store.current(*self.key), new)

    def test_every_public_method_takes_the_lock_and_gives_it_back(self):
        item = signal()
        calls = {"offer": (item, "a"), "current": self.key, "state": self.key,
                 "entry": self.key, "remove": (item, "a"), "invalidate": ("n1", "a")}
        self.assertEqual(set(calls), {name for name in vars(LayerReconciler)
                                      if not name.startswith("_")})
        for name, args in calls.items():
            with self.subTest(method=name):
                lock = self.store._lock = WatchedLock(Event())
                getattr(self.store, name)(*args)
                self.assertEqual(lock.taken, 1)
                self.assertFalse(lock.lock.locked())


if __name__ == "__main__":
    unittest.main()
