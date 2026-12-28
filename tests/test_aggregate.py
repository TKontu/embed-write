import itertools
import math
import time
import unittest

from analysis.aggregate import AggregateLabel, SentenceLabel, aggregate, aggregate_section
from service.vectors import Level, LevelVector


def L(i, move, conf):
    return SentenceLabel(f's{i}', move, conf)


class AggregateTest(unittest.TestCase):
    def test_weight_beats_count(self):
        labels = [L(1, 'a', 0.2), L(2, 'a', 0.2), L(3, 'b', 0.9)]
        result = aggregate(labels, Level.BLOCK)
        self.assertEqual(result.move, 'b')
        self.assertAlmostEqual(result.confidence, 0.9 / 1.3)
        self.assertEqual(result.support, 3)
        self.assertIs(result.level, Level.BLOCK)

    def test_tie_broken_by_name(self):
        result = aggregate([L(1, 'zeta', 0.5), L(2, 'alpha', 0.5)], Level.SECTION)
        self.assertEqual(result.move, 'alpha')
        self.assertEqual([m for m, _ in result.distribution], ['alpha', 'zeta'])

    def test_empty(self):
        self.assertEqual(aggregate([], Level.BLOCK),
                         AggregateLabel(Level.BLOCK, None, 0.0, (), 0))

    def test_all_zero_falls_back_to_counts(self):
        result = aggregate([L(1, 'b', 0), L(2, 'a', 0.0), L(3, 'b', 0.0)], Level.BLOCK)
        self.assertEqual(result.move, 'b')
        self.assertAlmostEqual(result.confidence, 2 / 3)
        self.assertEqual(result.support, 3)

    def test_distribution_sums_to_one_and_sorted(self):
        labels = [L(1, 'c', 0.3), L(2, 'a', 0.3), L(3, 'b', 0.7), L(4, 'c', 0.1)]
        dist = aggregate(labels, Level.BLOCK).distribution
        self.assertAlmostEqual(math.fsum(w for _, w in dist), 1.0)
        self.assertEqual(dist, tuple(sorted(dist, key=lambda x: (-x[1], x[0]))))
        self.assertEqual([m for m, _ in dist], ['b', 'c', 'a'])

    def test_generator_input(self):
        gen = (L(i, 'a' if i % 2 else 'b', 0.5) for i in range(5))
        result = aggregate(gen, Level.BLOCK)
        self.assertEqual((result.move, result.support), ('b', 5))

    def test_sentence_level_rejected(self):
        with self.assertRaises(ValueError):
            aggregate([L(1, 'a', 1.0)], Level.SENTENCE)

    def test_level_vector_rejected(self):
        vec = LevelVector(Level.SENTENCE, (1.0, 0.0))
        with self.assertRaises(TypeError):
            aggregate([L(1, 'a', 1.0), vec], Level.BLOCK)
        with self.assertRaises(TypeError):
            aggregate(['a'], Level.BLOCK)
        with self.assertRaises(TypeError):
            aggregate_section([[vec]])

    def test_invalid_label_fields(self):
        for bad in (float('nan'), -0.1, 1.1, float('inf')):
            with self.assertRaises(ValueError):
                SentenceLabel('s', 'a', bad)
        with self.assertRaises(ValueError):
            SentenceLabel('', 'a', 0.5)
        with self.assertRaises(ValueError):
            SentenceLabel('s', '', 0.5)

    def test_section_pools_sentences(self):
        # Paragraph winners: a, a, b -> a paragraph vote would pick 'a'.
        paragraphs = [
            [L(1, 'a', 0.4), L(2, 'b', 0.3)],
            [L(3, 'a', 0.4), L(4, 'b', 0.3)],
            [L(5, 'b', 0.9)],
        ]
        winners = [aggregate(p, Level.BLOCK).move for p in paragraphs]
        self.assertEqual(winners, ['a', 'a', 'b'])
        result = aggregate_section(iter(paragraphs))
        self.assertEqual(result.move, 'b')
        self.assertEqual(result.support, 5)
        self.assertIs(result.level, Level.SECTION)

    def test_permutation_determinism(self):
        labels = [L(1, 'a', 0.1), L(2, 'b', 0.2), L(3, 'a', 0.2), L(4, 'c', 0.3),
                  L(5, 'b', 0.1)]
        results = {(r.move, r.distribution) for r in
                   (aggregate(p, Level.SECTION) for p in itertools.permutations(labels))}
        self.assertEqual(len(results), 1)

    def test_bare_str_and_bytes_rejected(self):
        for bad in ('abc', '', b'abc', b''):
            with self.assertRaises(TypeError):
                aggregate(bad, Level.BLOCK)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                aggregate_section(bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                aggregate_section([bad])  # type: ignore[list-item]

    def test_streaming_100k_scale_order_independence_and_wall_time(self):
        moves = ('background', 'method', 'finding', 'caveat', 'conclusion')
        confs = (0.25, 0.5, 0.75, 0.875, 0.625)
        n_paragraphs = 2_000
        sents_per_para = 50
        total_n = n_paragraphs * sents_per_para

        def gen_flat(reverse: bool = False):
            indices = range(total_n - 1, -1, -1) if reverse else range(total_n)
            for i in indices:
                yield SentenceLabel(f's{i}', moves[i % len(moves)], confs[(i * 3) % len(confs)])

        def gen_paragraphs(reverse: bool = False):
            p_indices = range(n_paragraphs - 1, -1, -1) if reverse else range(n_paragraphs)
            for p in p_indices:
                base = p * sents_per_para
                s_indices = (
                    range(base + sents_per_para - 1, base - 1, -1)
                    if reverse
                    else range(base, base + sents_per_para)
                )
                yield (
                    SentenceLabel(f's{i}', moves[i % len(moves)], confs[(i * 3) % len(confs)])
                    for i in s_indices
                )

        t0 = time.perf_counter()
        fwd_block = aggregate(gen_flat(reverse=False), Level.BLOCK)
        rev_block = aggregate(gen_flat(reverse=True), Level.BLOCK)
        fwd_sec = aggregate_section(gen_paragraphs(reverse=False))
        rev_sec = aggregate_section(gen_paragraphs(reverse=True))
        elapsed = time.perf_counter() - t0

        for res in (fwd_block, rev_block, fwd_sec, rev_sec):
            self.assertEqual(res.support, total_n)
            self.assertAlmostEqual(math.fsum(w for _, w in res.distribution), 1.0, places=12)

        self.assertEqual(
            (fwd_block.move, fwd_block.confidence, fwd_block.distribution),
            (rev_block.move, rev_block.confidence, rev_block.distribution),
        )
        self.assertEqual(
            (fwd_sec.move, fwd_sec.confidence, fwd_sec.distribution),
            (rev_sec.move, rev_sec.confidence, rev_sec.distribution),
        )
        self.assertEqual(
            (fwd_block.move, fwd_block.confidence, fwd_block.distribution),
            (fwd_sec.move, fwd_sec.confidence, fwd_sec.distribution),
        )
        self.assertLess(elapsed, 10.0, msg=f'100k streaming scale took {elapsed:.2f}s >= 10s')


if __name__ == '__main__':
    unittest.main()
