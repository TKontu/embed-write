"""EP-01 pairs, directions and statistics on planted stub vectors (no model, no network)."""
import json
import unittest

import numpy as np

from experiments import epistemic_directions as ed
from experiments import epistemic_pairs as ep
from experiments import epistemic_stats as es


def planted(n=90, dims=24, seed=1, noise=0.3):
    rng = np.random.default_rng(seed)
    axis = np.eye(dims)[3]
    topic = rng.normal(size=(n, dims))
    high = topic + axis + noise * rng.normal(size=(n, dims))
    low = topic - axis + noise * rng.normal(size=(n, dims))
    return high, low, axis, np.repeat(np.array(['a', 'b', 'c']), n // 3)


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.high, self.low, self.axis, self.writers = planted()

    def test_planted_direction_is_recovered(self):
        d = ed.direction(self.high - self.low)
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0)
        self.assertGreater(float(d @ self.axis), 0.95)

    def test_split_half_uses_disjoint_halves_and_is_seeded(self):
        a, b = ed.split_halves(90, 7)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(a) + len(b), 90)
        got = ed.split_half_cosines(self.high - self.low, seeds=20)
        self.assertEqual(len(got), 20)
        self.assertGreater(min(got), 0.9)
        self.assertEqual(got, ed.split_half_cosines(self.high - self.low, seeds=20))

    def test_held_out_writers_and_shuffled_null(self):
        got = ed.held_out(self.high, self.low, self.writers)
        self.assertEqual(set(got), {'a', 'b', 'c'})
        self.assertGreater(min(got.values()), 0.95)
        null = ed.held_out_null(self.high, self.low, self.writers, seeds=40)
        self.assertLess(abs(null - 0.5), 0.15)

    def test_shuffled_pole_direction_is_not_the_planted_one(self):
        cos = [float(ed.shuffled_direction(self.high - self.low, s) @ self.axis) for s in range(40)]
        self.assertLess(abs(np.mean(cos)), 0.2)

    def test_marker_pair_test_counts_ties_apart(self):
        got = ed.marker_pairs([1.0, 0.0, -1.0, 0.5], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(got, {'n': 4, 'wins': 0.5, 'ties': 0.25, 'losses': 0.25})


class PairTests(unittest.TestCase):
    def rec(self, high, low, dim='hedged_asserted'):
        return {'dimension': dim, 'pole_high': high, 'pole_low': low, 'writer': 'w', 'seed_topic': 't'}

    def test_filter_reasons(self):
        good = self.rec('Perhaps the lamp is red.', 'The lamp is surely red.')
        rows = [good, dict(good), self.rec('', 'x y z'), self.rec('Same text.', 'same  text.'),
                self.rec('Perhaps the lamp over there by the old door is red.', 'Lamp red.')]
        kept, dropped = ep.filter_pairs(rows)
        self.assertEqual(kept, [good])
        self.assertEqual(dropped, {'duplicate': 1, 'empty': 1, 'same_poles': 1, 'length_ratio': 1})

    def test_pairs_sharing_six_words_with_the_private_frame_are_dropped(self):
        near = self.rec('Perhaps the lamp by the old door is red.', 'The lamp by the old door is red.')
        far = self.rec('Perhaps the gate is green.', 'The gate is green.')
        shared = ep.shared_runs([near, far], ['We saw the LAMP by the old, door there.'])
        self.assertEqual(shared, {('the', 'lamp', 'by', 'the', 'old', 'door')})
        self.assertEqual(ep.filter_pairs([near, far], shared), ([far], {'corpus_overlap': 1}))

    def test_reply_parser_keeps_only_well_formed_items(self):
        reply = 'Sure:\n```json\n' + json.dumps([
            {'topic': 1, 'high': 'A.', 'low': 'B.'}, {'topic': 99, 'high': 'A.', 'low': 'B.'},
            {'topic': 2, 'high': 3, 'low': 'B.'}]) + '\n```'
        got = ep.parse_reply(reply, ['lamps', 'doors'], 'hedged_asserted', 'w')
        self.assertEqual([r['seed_topic'] for r in got], ['lamps'])
        self.assertEqual(ep.parse_reply('no json', ['lamps'], 'hedged_asserted', 'w'), [])

    def test_seed_topics_are_disjoint_between_writers(self):
        sets = [set(ep.topics(w)) for w in ep.WRITERS]
        self.assertEqual([len(s) for s in sets], [72] * 3)
        self.assertEqual(len(set.union(*sets)), 216)

    def test_tracked_pairs_meet_the_minimum(self):
        for dim in ep.DIMENSIONS:
            rows = ep.load_pairs(dim)
            kept, dropped = ep.filter_pairs(rows)
            self.assertEqual((len(kept), dropped), (len(rows), {}))
            for w in ep.WRITERS:
                self.assertGreaterEqual(sum(r['writer'] == w for r in rows), 60, (dim, w))


class StatsTests(unittest.TestCase):
    def test_ranks_and_spearman_with_ties(self):
        np.testing.assert_allclose(es.ranks(np.array([3., 1., 3., 2.])), [3.5, 1, 3.5, 2])
        self.assertAlmostEqual(es.spearman(np.arange(9.), np.arange(9.) ** 3), 1.0)
        self.assertTrue(np.isnan(es.spearman(np.zeros(5), np.arange(5.))))

    def test_planted_correlation_and_document_bootstrap(self):
        rng = np.random.default_rng(0)
        doc = np.repeat(np.arange(30), 40)
        x = rng.normal(size=1200)
        y = 0.6 * x + 0.8 * rng.normal(size=1200)
        draws = es.document_draws(30, 200, 5)
        boot = es.bootstrap_spearman(x, y, doc, draws)
        lo, hi = es.interval(boot)
        rho = es.spearman(x, y)
        self.assertTrue(0.45 < rho < 0.7)
        self.assertTrue(lo < rho < hi)
        # resampling whole documents is wider than the unit-level spread when documents differ
        shift = rng.normal(size=30)[doc] * 2
        lo2, hi2 = es.interval(es.bootstrap_spearman(x + shift, y - shift, doc, draws))
        self.assertGreater(hi2 - lo2, hi - lo)

    def test_bootstrap_equals_explicit_resample(self):
        x, y = np.arange(6.), np.array([0., 2., 1., 5., 3., 4.])
        doc = np.array([0, 0, 1, 1, 2, 2])
        got = es.bootstrap_spearman(x, y, doc, np.array([[0, 0, 2]]))[0]
        take = [0, 1, 0, 1, 4, 5]
        self.assertAlmostEqual(got, es.spearman(x[take], y[take]))

    def test_per_document(self):
        x = np.arange(8.)
        got = es.per_document(x, np.r_[x[:4], -x[4:]], np.repeat([0, 1], 4))
        np.testing.assert_allclose(got, [1, -1])

    def test_grouped_r2(self):
        rng = np.random.default_rng(2)
        doc = np.repeat(np.arange(20), 30)
        X = rng.normal(size=(600, 5))
        self.assertGreater(es.grouped_r2(X, X @ np.ones(5) + 5, doc), 0.99)
        self.assertLess(es.grouped_r2(X, rng.normal(size=600), doc), 0.02)


if __name__ == '__main__':
    unittest.main()
