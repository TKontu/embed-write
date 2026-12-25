import itertools
import math
import random
import time
import unittest
from unittest import mock

import analysis.redundancy as redundancy_mod
from analysis.redundancy import RedundantPair, Unit, redundant_pairs
from service.vectors import CrossLevelError, Level, LevelVector, cosine


def vec(*values, level=Level.SENTENCE):
    return LevelVector(level, values)


def unit(node, section, index, *values, level=Level.SENTENCE):
    return Unit(node, section, index, vec(*values, level=level))


class RedundancyTests(unittest.TestCase):
    def test_cross_section_pair_exact_score(self):
        units = [unit('a', 's1', 0, 3, 4), unit('x', 's1', 1, 0, 1),
                 unit('y', 's2', 2, 1, 0), unit('b', 's2', 3, 4, 3)]
        self.assertEqual(redundant_pairs(units, threshold=0.96),
                         (RedundantPair('a', 'b', 's1', 's2', 0.96),))

    def test_same_section_not_reported(self):
        units = [unit('a', 's1', 0, 1, 0), unit('b', 's1', 2, 1, 0)]
        self.assertEqual(redundant_pairs(units), ())

    def test_adjacent_across_boundary_excluded(self):
        units = [unit('a', 's1', 0, 1, 0), unit('b', 's2', 1, 1, 0)]
        self.assertEqual(redundant_pairs(units), ())

    def test_threshold_inclusive(self):
        units = [unit('a', 's1', 0, 3, 4), unit('b', 's2', 2, 4, 3)]
        self.assertEqual(len(redundant_pairs(units, threshold=0.96)), 1)
        self.assertEqual(redundant_pairs(units, threshold=0.9600001), ())

    def test_first_is_earlier_in_document_order(self):
        units = [unit('late', 's2', 5, 1, 0), unit('early', 's1', 0, 1, 0)]
        pair, = redundant_pairs(units)
        self.assertEqual((pair.first, pair.second_section), ('early', 's2'))

    def test_mixed_levels_rejected(self):
        units = [unit('a', 's1', 0, 1, 0), unit('b', 's2', 2, 1, 0, level=Level.BLOCK)]
        with self.assertRaises(CrossLevelError):
            redundant_pairs(units)

    def test_duplicates_rejected(self):
        for units in ([unit('a', 's1', 0, 1), unit('a', 's2', 2, 1)],
                      [unit('a', 's1', 0, 1), unit('b', 's2', 0, 1)]):
            with self.subTest(units=units), self.assertRaises(ValueError):
                redundant_pairs(units)

    def test_invalid_arguments(self):
        units = [unit('a', 's1', 0, 1)]
        for threshold in (-1, 1.5, True, '0.5', float('nan')):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                redundant_pairs(units, threshold=threshold)
        for limit in (0, -1, True, 1.0):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                redundant_pairs(units, limit=limit)
        with self.assertRaises(TypeError):
            redundant_pairs([object()])

    def test_unit_validation(self):
        v = vec(1)
        for args in (('', 's', 0, v), ('a', '', 0, v), ('a', 's', -1, v),
                     ('a', 's', True, v), ('a', 's', 1.0, v), (1, 's', 0, v)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Unit(*args)
        with self.assertRaises(TypeError):
            Unit('a', 's', 0, (1.0,))

    def test_deterministic_order_and_limit(self):
        units = [unit('a', 's1', 0, 1, 0), unit('b', 's2', 2, 1, 0),
                 unit('c', 's3', 4, 1, 0), unit('d', 's4', 6, 3, 4)]
        pairs = redundant_pairs(units, threshold=0.5)
        self.assertEqual([(p.first, p.second) for p in pairs],
                         [('a', 'b'), ('a', 'c'), ('b', 'c'),
                          ('a', 'd'), ('b', 'd'), ('c', 'd')])
        self.assertEqual(redundant_pairs(list(reversed(units)), threshold=0.5), pairs)
        self.assertEqual(redundant_pairs(units, threshold=0.5, limit=2), pairs[:2])

    def test_zero_vector_propagates(self):
        units = [unit('a', 's1', 0, 0, 0), unit('b', 's2', 2, 1, 0)]
        with self.assertRaises(ValueError):
            redundant_pairs(units)

    def test_empty(self):
        self.assertEqual(redundant_pairs([]), ())
        self.assertEqual(redundant_pairs(iter([])), ())

    def _reference_redundant_pairs(self, units, *, threshold=0.9, limit=None):
        items = sorted(units, key=lambda u: u.index)
        found = []
        for a, b in itertools.combinations(items, 2):
            if a.section_id == b.section_id or b.index - a.index == 1:
                continue
            score = cosine(a.vector, b.vector)
            if score >= threshold:
                found.append(((-score, a.index, b.index), RedundantPair(
                    a.node_id, b.node_id, a.section_id, b.section_id, score)))
        found.sort(key=lambda item: item[0])
        if limit is not None:
            found = found[:limit]
        return tuple(pair for _, pair in found)

    def test_numerical_parity_varied_dims_signs_ties_and_limit(self):
        rng = random.Random(313751)
        for dim in (1, 7, 64, 256):
            units = []
            for idx in range(10):
                sec = f's{idx // 3}'
                # Include ties (identical vectors) and positive/negative values.
                if idx in (0, 4, 8):
                    vals = [1.0 if j % 2 == 0 else -0.5 for j in range(dim)]
                else:
                    vals = [rng.uniform(-5.0, 5.0) for _ in range(dim)]
                units.append(unit(f'u{idx}', sec, idx, *vals))
            for threshold, limit in ((-0.5, None), (0.0, 5), (0.99, None)):
                with self.subTest(dim=dim, threshold=threshold, limit=limit):
                    got = redundant_pairs(units, threshold=threshold, limit=limit)
                    ref = self._reference_redundant_pairs(
                        units, threshold=threshold, limit=limit)
                    self.assertEqual(len(got), len(ref))
                    for g, r in zip(got, ref):
                        self.assertEqual(
                            (g.first, g.second, g.first_section, g.second_section),
                            (r.first, r.second, r.first_section, r.second_section),
                        )
                        self.assertIs(type(g.score), float)
                        self.assertLessEqual(abs(g.score - r.score), 1e-12)

    def test_overflow_and_underflow_safety(self):
        for scale in (1e200, 1e-200):
            with self.subTest(scale=scale):
                units = [
                    unit('a', 's1', 0, 3.0 * scale, 4.0 * scale),
                    unit('b', 's2', 2, 4.0 * scale, 3.0 * scale),
                    unit('c', 's3', 4, -3.0 * scale, -4.0 * scale),
                ]
                got = redundant_pairs(units, threshold=0.95)
                ref = self._reference_redundant_pairs(units, threshold=0.95)
                self.assertEqual(len(got), 1)
                self.assertEqual(got[0].first, 'a')
                self.assertEqual(got[0].second, 'b')
                self.assertIs(type(got[0].score), float)
                self.assertTrue(math.isfinite(got[0].score))
                self.assertLessEqual(abs(got[0].score - ref[0].score), 1e-12)

    def test_zero_norm_and_mismatched_dim_edge_cases(self):
        # Participating in an eligible pair -> ValueError.
        with self.assertRaises(ValueError):
            redundant_pairs([unit('a', 's1', 0, 1, 2), unit('b', 's2', 2, 1, 2, 3)])
        with self.assertRaises(ValueError):
            redundant_pairs([unit('a', 's1', 0, 0, 0), unit('b', 's2', 2, 1, 0)])

        # Excluded by same-section or adjacency -> returns ().
        self.assertEqual(
            redundant_pairs([unit('a', 's1', 0, 0, 0), unit('b', 's1', 2, 1, 0)]),
            (),
        )
        self.assertEqual(
            redundant_pairs([unit('a', 's1', 0, 0, 0), unit('b', 's2', 1, 1, 0)]),
            (),
        )
        self.assertEqual(
            redundant_pairs([unit('a', 's1', 0, 1, 2), unit('b', 's1', 2, 1, 2, 3)]),
            (),
        )
        self.assertEqual(
            redundant_pairs([unit('a', 's1', 0, 1, 2), unit('b', 's2', 1, 1, 2, 3)]),
            (),
        )

        # Non-participating zero/mismatched unit alongside an eligible pair -> ignored.
        units_with_isolated_bad = [
            unit('a', 's1', 0, 3, 4),
            unit('bad_zero', 's2', 1, 0, 0),
            unit('b', 's2', 2, 4, 3),
        ]
        pairs = redundant_pairs(units_with_isolated_bad, threshold=0.95)
        self.assertEqual([(p.first, p.second) for p in pairs], [('a', 'b')])

        units_with_isolated_dim = [
            unit('a', 's1', 0, 3, 4),
            unit('bad_dim', 's2', 1, 1, 2, 3),
            unit('b', 's2', 2, 4, 3),
        ]
        pairs_dim = redundant_pairs(units_with_isolated_dim, threshold=0.95)
        self.assertEqual([(p.first, p.second) for p in pairs_dim], [('a', 'b')])

    def test_stdlib_fallback_parity(self):
        rng = random.Random(42)
        units = [
            unit(f'u{i}', f's{i // 2}', i, *(rng.uniform(-1, 1) for _ in range(32)))
            for i in range(6)
        ]
        vec_res = redundant_pairs(units, threshold=-0.5, limit=4)
        with mock.patch.object(redundancy_mod, 'np', None):
            fallback_res = redundant_pairs(units, threshold=-0.5, limit=4)
        self.assertEqual(len(vec_res), len(fallback_res))
        for v, f in zip(vec_res, fallback_res):
            self.assertEqual(
                (v.first, v.second, v.first_section, v.second_section),
                (f.first, f.second, f.first_section, f.second_section),
            )
            self.assertIs(type(v.score), float)
            self.assertIs(type(f.score), float)
            self.assertLessEqual(abs(v.score - f.score), 1e-12)

    def test_12x1024_microbenchmark_under_15ms(self):
        rng = random.Random(1024)
        units = [
            unit(f's{i}', f'sec{i // 4}', i, *(rng.uniform(-1.0, 1.0) for _ in range(1024)))
            for i in range(12)
        ]
        # Warmup one call, then time 5 runs and take the median.
        redundant_pairs(units, threshold=0.85)
        timings_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            redundant_pairs(units, threshold=0.85)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        timings_ms.sort()
        median_ms = timings_ms[len(timings_ms) // 2]
        self.assertLess(
            median_ms,
            15.0,
            f'Expected 12x1024 redundant_pairs median < 15 ms, got {median_ms:.3f} ms',
        )


if __name__ == '__main__':
    unittest.main()
