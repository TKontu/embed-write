"""CK-03 segmentation cache tests with a counting fake segmenter."""

import threading
import unittest

from service.contract import node_hash
from service.segcache import CacheStats, SegmentationCache


class Counting:
    def __init__(self, output=None):
        self.calls = 0
        self.output = output

    def __call__(self, text):
        self.calls += 1
        return self.output if self.output is not None else text.split(". ")


class SegCacheTests(unittest.TestCase):
    def test_hit_avoids_call(self):
        seg = Counting(); c = SegmentationCache(seg, 4)
        self.assertEqual(c.get("A. B"), ("A", "B"))
        self.assertEqual(c.get("A. B"), ("A", "B"))
        self.assertEqual(seg.calls, 1)

    def test_different_text_misses(self):
        seg = Counting(); c = SegmentationCache(seg, 4)
        c.get("A"); c.get("B")
        self.assertEqual(seg.calls, 2)

    def test_identical_text_shares_entry(self):
        seg = Counting(); c = SegmentationCache(seg, 4)
        blocks = {"b1": "Same. Text", "b2": "Same. Text"}
        for text in blocks.values():
            c.get(text)
        self.assertEqual((seg.calls, len(c)), (1, 1))

    def test_lru_at_cap_and_over(self):
        seg = Counting(); c = SegmentationCache(seg, 2)
        c.get("a"); c.get("b")
        self.assertEqual(c.stats(), CacheStats(0, 2, 0, 2))
        c.get("c")
        self.assertEqual(c.stats(), CacheStats(0, 3, 1, 2))
        c.get("b"); c.get("c")
        self.assertEqual(seg.calls, 3)
        c.get("a")
        self.assertEqual(seg.calls, 4)

    def test_hit_refreshes_recency(self):
        seg = Counting(); c = SegmentationCache(seg, 2)
        c.get("a"); c.get("b"); c.get("a"); c.get("c")
        c.get("a")
        self.assertEqual(seg.calls, 3)
        c.get("b")
        self.assertEqual(seg.calls, 4)

    def test_bad_output(self):
        for bad in ([1, 2], "abc", 5, ["ok", None]):
            seg = Counting(); seg.output = bad
            c = SegmentationCache(seg, 2)
            with self.assertRaises(TypeError):
                c.get("x")
            self.assertEqual(len(c), 0)

    def test_invalid_args(self):
        for bad in (0, -1, 1.5, True, "2"):
            with self.assertRaises(ValueError):
                SegmentationCache(Counting(), bad)
        with self.assertRaises(TypeError):
            SegmentationCache("nope", 2)

    def test_immutable(self):
        c = SegmentationCache(Counting(output=["a", "b"]), 2)
        r = c.get("x")
        self.assertIsInstance(r, tuple)
        with self.assertRaises(TypeError):
            r[0] = "z"

    def test_key_version_change_misses(self):
        seg = Counting()
        c1 = SegmentationCache(seg, 2, key_version="v1")
        c2 = SegmentationCache(seg, 2, key_version="v2")
        c1.get("x"); c2.get("x")
        self.assertEqual(seg.calls, 2)
        self.assertNotEqual(c1._key("h"), c2._key("h"))

    def test_invalidate_and_clear(self):
        seg = Counting(); c = SegmentationCache(seg, 4)
        c.get("x"); c.get("y")
        c.invalidate(node_hash("x"))
        c.invalidate("missing")
        self.assertEqual(len(c), 1)
        c.get("x")
        self.assertEqual(seg.calls, 3)
        c.clear()
        self.assertEqual(c.stats().size, 0)

    def test_stats(self):
        c = SegmentationCache(Counting(), 1)
        c.get("a"); c.get("a"); c.get("b")
        self.assertEqual(c.stats(), CacheStats(hits=1, misses=2, evictions=1, size=1))

    def test_concurrent_stress_maintains_bounds_and_stats(self):
        max_entries = 4
        n_threads = 12
        iters_per_thread = 200
        keys = [f"block-{i}. sentence two" for i in range(12)]
        cache = SegmentationCache(lambda text: text.split(". "), max_entries)

        self.assertTrue(hasattr(cache, "_lock"), "SegmentationCache must guard state with _lock")

        barrier = threading.Barrier(n_threads)
        errors = []

        def worker(tid):
            try:
                barrier.wait(timeout=5)
                for step in range(iters_per_thread):
                    text = keys[(tid + step) % len(keys)]
                    res = cache.get(text)
                    self.assertEqual(res, tuple(text.split(". ")))
                    self.assertLessEqual(len(cache), max_entries)
                    if step % 17 == 0:
                        cache.invalidate(node_hash(keys[(tid + step + 1) % len(keys)]))
                    if step % 13 == 0:
                        st = cache.stats()
                        self.assertLessEqual(st.size, max_entries)
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
            self.assertFalse(t.is_alive())

        self.assertEqual(errors, [])
        self.assertLessEqual(len(cache), max_entries)
        st = cache.stats()
        self.assertEqual(st.hits + st.misses, n_threads * iters_per_thread)
        self.assertLessEqual(st.size, max_entries)

    def test_slow_segmenter_miss_does_not_block_concurrent_hit(self):
        miss_entered = threading.Event()
        release_miss = threading.Event()

        def segmenter(text):
            if text == "slow-miss":
                miss_entered.set()
                if not release_miss.wait(5):
                    raise RuntimeError("slow segmenter timed out")
            return [text]

        cache = SegmentationCache(segmenter, max_entries=4)
        self.addCleanup(release_miss.set)

        # Prime a cached key first.
        self.assertEqual(cache.get("cached-hit"), ("cached-hit",))

        miss_result = []
        miss_errors = []

        def run_miss():
            try:
                miss_result.append(cache.get("slow-miss"))
            except BaseException as exc:  # pragma: no cover
                miss_errors.append(exc)

        t = threading.Thread(target=run_miss)
        t.start()
        try:
            self.assertTrue(miss_entered.wait(3))
            # While the miss is blocked inside segmenter, cache hits and stats must not block.
            hit_done = threading.Event()
            hit_val = []

            def run_hit():
                hit_val.append(cache.get("cached-hit"))
                hit_done.set()

            hit_thread = threading.Thread(target=run_hit)
            hit_thread.start()
            self.assertTrue(hit_done.wait(2), "concurrent hit was blocked by slow segmenter")
            hit_thread.join(2)
            self.assertEqual(hit_val, [("cached-hit",)])
            self.assertEqual(cache.stats().hits, 1)
        finally:
            release_miss.set()
            t.join(3)

        self.assertFalse(t.is_alive())
        self.assertEqual(miss_errors, [])
        self.assertEqual(miss_result, [("slow-miss",)])


if __name__ == "__main__":
    unittest.main()
