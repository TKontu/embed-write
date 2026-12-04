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

    def test_signed_null_and_random_floor_are_near_zero(self):
        rng = np.random.default_rng(6)
        units = rng.normal(size=(600, 24))
        m = (units @ self.axis > 0.5).astype(float)[:, None]
        nulls = ed.shuffled_directions(self.high - self.low, 200)
        floor = ed.random_directions(24, 200, 1)
        np.testing.assert_allclose(np.linalg.norm(nulls, axis=1), 1)
        np.testing.assert_allclose(np.linalg.norm(floor, axis=1), 1)
        for table in (nulls, floor):
            got = es.signed_summary(es.spearman_columns(m, units @ table.T)[0])
            self.assertEqual(got['draws'], 200)
            self.assertLess(abs(got['mean']), 0.08)
            self.assertTrue(got['low'] < 0 < got['high'])
        real = es.spearman(m[:, 0], units @ ed.direction(self.high - self.low))
        self.assertGreater(real, 0.6)

    def test_leakage_matrix_catches_a_planted_leak(self):
        clean = {'a': self.high - self.low}
        other = np.zeros((90, 24))
        other[:, 7] = 1
        clean['b'] = other + 0.3 * np.random.default_rng(2).normal(size=other.shape)
        clean['a'][:, 7] = np.random.default_rng(8).normal(size=90) * .3
        got = ed.leakage_matrix(clean)
        self.assertGreater(got[0][0], .95)
        self.assertLess(abs(got[0][1] - .5), .2)  # pairs of a, direction of b
        leaking = {'a': clean['a'] + other, 'b': clean['b']}
        self.assertGreater(ed.leakage_matrix(leaking)[0][1], .95)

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

    def strict(self, high, low, dim='hedged_asserted', **extra):
        return self.rec(high, low, dim) | {'set': 'r313', 'seed': 1} | extra

    def test_planted_leak_into_another_dimension_is_dropped_and_named(self):
        good = self.strict('Perhaps the lamp is red.', 'The lamp is in truth red.')
        leak = self.strict('Perhaps the lamp should be red.', 'The lamp is in truth quite red.')
        own = self.strict('The lamp should be red.', 'The lamp is red now.', 'prescriptive_descriptive')
        kept, dropped = ep.filter_pairs([good, leak, own])
        self.assertEqual(kept, [good, own])
        self.assertEqual(dropped, {'leakage_prescriptive_descriptive': 1})
        self.assertEqual(ep.filter_pairs([{k: v for k, v in leak.items() if k != 'set'}])[1], {})

    def test_change_of_person_tense_or_length_is_dropped_in_the_new_set(self):
        rows = [self.strict('Our lamp may be red.', 'This lamp is red now.'),
                self.strict('Perhaps the lamp by the old door is red.', 'The lamp is all red.'),
                self.strict('Perhaps the lamp is red.', 'The old lamp was red.'),
                self.strict('Perhaps the paint hardens.', 'The old paint hardened.')]
        self.assertEqual(ep.filter_pairs(rows)[1],
                         {'person_change': 1, 'length_ratio': 1, 'tense_change': 2})
        passive = self.strict('Perhaps crews polish the red lamp.', 'The red lamp is polished by crews.')
        self.assertEqual(ep.filter_pairs([passive])[1], {})

    def test_bad_plain_text_is_removed_and_the_pair_kept(self):
        row = self.strict('The gap suggests that the beam moved.', 'The beam was seen to have moved.',
                          'inferred_observed', plain='The beam should be bent.')
        row['pole_high'] = 'The gap suggests that the beam is bent.'
        row['pole_low'] = 'The beam is seen here to be bent.'
        kept, dropped = ep.filter_pairs([row, row | {'pole_low': 'The beam is seen to be bent here.',
                                                     'plain': 'The beam is quite bent.'}])
        self.assertEqual(['plain' in r for r in kept], [False, True])
        self.assertEqual(dropped, {'plain_only_leakage': 1})

    def test_writer_is_offered_dropped_topics_again(self):
        calls = []

        def model(prompt, temperature):
            calls.append(prompt)
            listed = prompt[prompt.index('Topics:'):].splitlines()[1:]
            names = [x.partition('. ')[2] for x in listed if x[:1].isdigit()]
            low = 'The {} is red today.' if len(calls) > 12 else 'The {} should be red.'
            return json.dumps([{'topic': i, 'high': f'The {n} may be red.', 'low': low.format(n)}
                               for i, n in enumerate(names, 1)])

        raw, report = ep.write_stream(model, 'deepseek', 'hedged_asserted', 1)
        self.assertEqual((report['valid'], report['raw'], len(calls)), (72, 144, 24))
        cut = [r for r in raw if r['seed_topic'] not in (raw[0]['seed_topic'], raw[1]['seed_topic'])]
        again, report = ep.write_stream(model, 'deepseek', 'hedged_asserted', 1, cut)
        self.assertEqual((report['calls'], report['valid'], len(again)), (1, 72, 142))
        kept, counts = ep.select(raw)
        self.assertEqual(len(kept['hedged_asserted']), 72)
        self.assertEqual(counts['hedged_asserted']['deepseek']['1']['dropped'],
                         {'leakage_prescriptive_descriptive': 72})

    def test_overused_cue_words_are_named_to_the_writer(self):
        rows = [self.rec(f'Lamp {i} may be red.', f'Lamp {i} is red.') for i in range(ep.REPEAT)]
        self.assertEqual(ep.overused(rows), ['may'])
        self.assertIn('any of these words again: may.', ep.build_prompt('hedged_asserted', ['t'], rows))
        self.assertIn('words again: may.', ep.build_prompt('hedged_asserted', ['t', 'u'], rows))

    def test_reply_parser_keeps_only_well_formed_items(self):
        reply = 'Sure:\n```json\n' + json.dumps([
            {'topic': 1, 'high': 'A.', 'low': 'B.'}, {'topic': 99, 'high': 'A.', 'low': 'B.'},
            {'topic': 2, 'high': 3, 'low': 'B.'}]) + '\n```'
        got = ep.parse_reply(reply, ['lamps', 'doors'], 'hedged_asserted', 'w', 2)
        self.assertEqual([r['seed_topic'] for r in got], ['lamps'])
        self.assertEqual(ep.parse_reply('no json', ['lamps'], 'hedged_asserted', 'w', 2), [])

    def test_seed_topics_are_disjoint_between_writers_and_generations(self):
        sets = [set(ep.topics(w, s)) for w in ep.WRITERS for s in ep.SEEDS]
        self.assertEqual([len(s) for s in sets], [72] * 6)
        self.assertEqual(len(set.union(*sets)), 432)

    def test_tracked_pairs_meet_the_minimum(self):
        for dim in ep.DIMENSIONS:
            rows = ep.load_pairs(dim)
            kept, dropped = ep.filter_pairs(rows)
            self.assertEqual((len(kept), dropped), (len(rows), {}))
            for w in ep.WRITERS:
                self.assertGreaterEqual(sum(r['writer'] == w for r in rows), 60, (dim, w))
            rows = ep.load_pairs(dim, 'r313')
            kept, dropped = ep.filter_pairs(rows)
            self.assertEqual((len(kept), dropped), (len(rows), {}))
            for w in ep.WRITERS:
                for s in ep.SEEDS:
                    self.assertGreaterEqual(sum((r['writer'], r['seed']) == (w, s) for r in rows), 60,
                                            (dim, w, s))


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

    def test_pole_auc_recovers_planted_separation_and_not_an_empty_one(self):
        rng = np.random.default_rng(3)
        doc, area = np.repeat(np.arange(20), 100), np.arange(20) % 4
        group = rng.permutation(2000) % 3  # 0 free, 1 planted high, 2 no signal
        x = rng.normal(size=2000) + (group == 1) * 1.0 + rng.normal(size=20)[doc] * .2
        draws = es.document_draws(20, 300, 1)
        good, boot = es.auc_report(x, group == 1, group == 0, doc, area, draws)
        self.assertTrue(0.70 < good['auc'] < 0.82)
        self.assertGreater(good['ci'][0], 0.5)
        self.assertEqual(len(boot), 300)
        self.assertLess(good['lowest_document'], good['auc'])
        self.assertEqual((0 < good['documents_counted'] < 20, good['areas_counted']), (True, 4))
        none, _ = es.auc_report(x, group == 2, group == 0, doc, area, draws)
        self.assertTrue(none['ci'][0] < 0.5 < none['ci'][1])

    def test_auc_counts_ties_as_half_and_equals_the_explicit_resample(self):
        x, pos = np.array([1., 2., 2., 3., 0., 2.]), np.array([0, 1, 0, 1, 0, 1], bool)
        doc = np.array([0, 0, 1, 1, 2, 2])
        def brute(rows):
            p, n = [x[i] for i in rows if pos[i]], [x[i] for i in rows if not pos[i]]
            return np.mean([(a > b) + .5 * (a == b) for a in p for b in n])
        got, boot = es.auc_report(x, pos, ~pos, doc, np.zeros(3, int), np.array([[0, 0, 2]]), least=1)
        self.assertAlmostEqual(got['auc'], brute(range(6)))
        self.assertAlmostEqual(boot[0], brute([0, 1, 0, 1, 4, 5]))
        empty, boot = es.auc_report(x, pos & False, ~pos, doc, np.zeros(3, int), np.array([[0, 0, 2]]))
        self.assertTrue(np.isnan(empty['auc']) and np.isnan(boot).all())

    def test_columns_spearman_equals_one_by_one(self):
        rng = np.random.default_rng(4)
        m, d = rng.integers(0, 3, (50, 2)).astype(float), rng.normal(size=(50, 4))
        got = es.spearman_columns(m, d)
        self.assertEqual(got.shape, (2, 4))
        self.assertAlmostEqual(got[1, 2], es.spearman(m[:, 1], d[:, 2]))

    def test_residual_removes_a_planted_confound(self):
        rng = np.random.default_rng(5)
        c = rng.normal(size=500)
        doc = np.repeat(np.arange(5), 100)
        x = 3 * c + doc + rng.normal(size=500) * .1
        left = es.residual(x, c[:, None], doc)
        self.assertLess(abs(es.pearson(left, c)), 1e-6)
        self.assertLess(left.std(), .2)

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
