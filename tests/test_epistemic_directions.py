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

    def test_reply_parser_keeps_only_well_formed_items(self):
        reply = 'Sure:\n```json\n' + json.dumps([
            {'topic': 1, 'high': 'A.', 'low': 'B.'}, {'topic': 99, 'high': 'A.', 'low': 'B.'},
            {'topic': 2, 'high': 3, 'low': 'B.'}]) + '\n```'
        got = ep.parse_reply(reply, ['lamps', 'doors'], 'hedged_asserted', 'w', 2)
        self.assertEqual([r['seed_topic'] for r in got], ['lamps'])
        self.assertEqual(ep.parse_reply('no json', ['lamps'], 'hedged_asserted', 'w', 2), [])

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
                for s in (1, 2):
                    self.assertGreaterEqual(sum((r['writer'], r['seed']) == (w, s) for r in rows), 60,
                                            (dim, w, s))


class Ep15PairTests(unittest.TestCase):
    def rec(self, dim, high, low, topic='t'):
        return {'set': 'ep15', 'dimension': dim, 'pole_high': high, 'pole_low': low, 'writer': 'w', 'seed': 1,
                'seed_topic': topic}

    def drops(self, *rows):
        return ep.filter_pairs([self.rec(*r) for r in rows])[1]

    def test_a_source_that_says_we_is_dropped(self):
        self.assertEqual(self.drops(
            (ep.FRAME, 'The crew notes that we find the old red lamp dim.', 'The old red lamp dims in the hall.'),
            (ep.STANCE, 'The crew holds that our old lamp is too dim.', 'We hold here that the old lamp is too dim.')),
            {'source_says_we': 2})

    def test_frame_pair_differs_by_the_frame_only(self):
        good = (ep.FRAME, 'The old red lamp in the long hall, in the eyes of the caretaker, is dim.',
                'The old red lamp in the long hall is dim.')
        self.assertEqual(self.drops(good), {})
        self.assertEqual(self.drops(
            (ep.FRAME, 'To the caretaker the new green lamp by a wide gate is dim.',
             'The old red lamp in the long hall is dim.'),
            (ep.FRAME, 'The old red lamp in the long hall is dim.', good[1] + ' And cold.'),
            (ep.FRAME, 'To the caretaker the old red lamp in the long hall was dim.', good[2])),
            {'statement_changed': 1, 'length_ratio': 1, 'tense_change': 1})

    def test_stance_pair_needs_both_frames_and_equal_length(self):
        self.assertEqual(self.drops(
            (ep.STANCE, 'To the caretaker the old lamp is too dim.', 'To us the old lamp is plainly too dim.')), {})
        self.assertEqual(self.drops(
            (ep.STANCE, 'To the caretaker the old lamp is too dim.', 'The old lamp in the hall is too dim.'),
            (ep.STANCE, 'To the caretaker of the house by the river the old lamp is dim.', 'To us the old lamp is dim.')),
            {'own_stance_without_frame': 1, 'length_ratio': 1})

    def test_causal_explanation_is_no_pole_of_inferred(self):
        self.assertEqual(self.drops(
            (ep.INFERRED, 'The old lamp is dim, because the wick is short.', 'The old lamp is dim, as anyone in here sees.')),
            {'causal_explanation': 1})

    def test_repaired_tense_check(self):
        for now, then in (('Filters misclassify the mail.', 'The filter misclassified the mail.'),
                          ('The splice creeps when hot.', 'The splice crept when hot.'),
                          ('The valve drops at night.', 'The valve dropped at night.'),
                          ('The load is high here.', 'The load was high here.'),
                          ('Refusals decline in spring.', 'The refusal declined in spring.')):
            self.assertTrue(ep.tense_differs(now, then) and ep.tense_differs(then, now), (now, then))
        for a, b in (('Crews polish the lamp.', 'The lamp is polished by the crew.'),
                     ('The reduced flow reduces wear.', 'This reduced flow reduces wear.'),
                     ('The valves dropped at night.', 'The valve dropped at night.')):
            self.assertFalse(ep.tense_differs(a, b), (a, b))
        # the r313 check let these through
        self.assertFalse(ep._tense_change('filters misclassify the mail', 'the filter misclassified the mail'))

    def test_names_and_numbers(self):
        for text in ('The pump at Marlow stops.', 'The pump has 3 blades.', 'The pump has three blades.',
                     "Karsta's pump stops.", 'The MRI scan is dim.'):
            self.assertTrue(ep.name_or_number(text), text)
        for text in ('The pump stops. This one is old.', 'In this hall I see the pump.', 'This pump, the one by the gate, stops.'):
            self.assertFalse(ep.name_or_number(text), text)

    def test_share_of_particular_poles_without_names_is_counted(self):
        rows = [self.rec(ep.GENERAL, 'Pumps stop here in winter.', low, t) | {'writer': 'claude'} for low, t in (
            ('This pump stops in winter.', 'a'), ('The pump stops in winter.', 'b'), ('The Marlow pump stops in winter.', 'c'))]
        got = ep.select(rows)[1][ep.GENERAL]['claude']['1']
        self.assertEqual(got['kept'], 3)
        self.assertAlmostEqual(got['particular_without_name_or_number'], 2 / 3)

    def test_template_check_tells_one_frame_from_many(self):
        things = ('lamp', 'door', 'gate', 'wall', 'roof', 'pump')
        same = [self.rec(ep.INFERRED, f'The {t} is old, a conclusion from signs.', f'The {t} is old, a fact from books.')
                for t in things]
        other = [self.rec(ep.INFERRED, f'The {t} is old, as {a} {b}.', f'The {t} is old, as {c} {d}.') for t, a, b, c, d in zip(
            things, 'abcdef', 'ghijkl', 'mnopqr', 'stuvwx')]
        got = ep.template_share(same)
        self.assertEqual((got['largest'], got['share'], got['frames']), (1.0, 1.0, 1.0))
        got = ep.template_share(other)
        self.assertLessEqual(got['share'], .5)
        self.assertEqual(got['frames'], 0.0)

    def test_frame_and_stance_are_not_filtered_against_each_other(self):
        a, b = 'Critics claim that the old lamp is dim.', 'The old lamp is dim.'
        self.assertEqual(ep.leaks(a, b, ep.FRAME, 3), [])
        self.assertEqual(ep.leaks(a, b, ep.INFERRED, 3), [ep.STANCE])

    def test_writer_is_offered_dropped_topics_again_and_never_sees_a_pair(self):
        calls = []

        def model(prompt, temperature):
            calls.append(prompt)
            names = [x.partition('. ')[2].partition(' (')[0].replace(':', '') for x in
                     prompt[prompt.index('Topics:'):].splitlines() if x[:1].isdigit()]
            low = 'This {} pair is red.' if len(calls) > 12 else 'This {} pair should be red.'  # a modal in one pole
            return json.dumps([{'topic': i, 'high': f'Any {n} pair is red.', 'low': low.format(n)}
                               for i, n in enumerate(names, 1)])

        raw, report = ep.write_stream(model, 'deepseek', ep.GENERAL, 1)
        self.assertEqual((report['valid'], report['raw'], len(calls)), (72, 144, 24))
        self.assertFalse(any('pair is red' in c for c in calls))
        kept, counts = ep.select(raw)
        self.assertEqual(len(kept[ep.GENERAL]), 72)
        self.assertEqual(counts[ep.GENERAL]['deepseek']['1']['dropped'], {'modal_change': 72})

    def test_one_topic_at_a_time_writes_high_then_low(self):
        calls = []

        def model(prompt, temperature):
            calls.append(prompt)
            if len(calls) % 5 == 1:
                raise ValueError('empty')
            if 'Finished:' not in prompt:
                return f'"Any {prompt.partition("Topic: ")[2].partition(" (")[0]} pair is red."'
            return 'This ' + prompt.partition('"high" version: Any ')[2].partition(chr(10))[0]

        raw, report = ep.write_stream(model, 'minimax', ep.GENERAL, 1)
        self.assertEqual((len(raw), report['calls'] - report['empty_replies']), (72, 144))
        self.assertTrue(all(r['pole_high'][:4] == 'Any ' and r['pole_low'][:5] == 'This ' for r in raw))

    def test_seed_topics_are_disjoint_between_writers_and_generations(self):
        sets = [set(ep.topics(w, s)) for w in ep.WRITERS for s in (1, 2, 3)]
        self.assertEqual([len(s) for s in sets], [72] * 9)
        self.assertEqual(len(set.union(*sets)), 648)

    def test_tracked_ep15_pairs_meet_the_packet(self):
        counts = json.loads((ep.SETS['ep15'] / 'counts.json').read_text())
        for dim, seeds in ep.SEEDS.items():
            rows = ep.load_pairs(dim, 'ep15')
            self.assertEqual(ep.filter_pairs(rows), (rows, {}))
            for w in ep.WRITERS:
                for s in seeds:
                    mine = [r for r in rows if (r['writer'], r['seed']) == (w, s)]
                    self.assertGreaterEqual(len(mine), 60, (dim, w, s))
                    self.assertEqual(counts[dim][w][str(s)]['kept'], len(mine))
                if dim == ep.GENERAL:
                    mine = [r for r in rows if r['writer'] == w]
                    self.assertGreaterEqual(sum(not ep.name_or_number(r['pole_low']) for r in mine) / len(mine), .5)
        self.assertEqual(ep.load_pairs('hedged_asserted', 'ep15'), ep.load_pairs('hedged_asserted', 'r313'))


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
