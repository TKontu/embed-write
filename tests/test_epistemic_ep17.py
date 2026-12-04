"""EP-17: pair rules, pair reads, wide families, wording cap, unit control (LLM-built synthetic text; offline)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_dims as dims
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_stats as es

PRE, HED = 'prescriptive_descriptive', 'hedged_asserted'


def rec(dim, high, low, plain=None, **more):
    r = {'set': 'ep17', 'dimension': dim, 'pole_high': high, 'pole_low': low, 'writer': 'claude', 'seed': 1,
         'seed_topic': 't'} | more
    return r | ({'plain': plain} if plain else {})


GOOD = {
    ep.FRAME: ('The old red lamp in the long hall, in the eyes of the night porter, is dim.',
               'The old red lamp in the long hall, at the foot of the main stair, is dim.',
               'The old red lamp in the long hall is dim.'),
    ep.STANCE: ('The harbour council holds that the old lamp is far too dim for the quay.',
                'The present report holds that the old lamp is far too dim for the quay.'),
    ep.INFERRED: ('Soot on the ceiling above the hook gives the old lamp away as the source of the smell.',
                  'Film of the hall at night gives the old lamp away as the source of the smell.'),
    ep.GENERAL: ('Oil lamps in stone halls lose their glass in hard frost.',
                 'The oil lamp in this stone hall loses its glass in hard frost.'),
    PRE: ('The porter must trim the wick of the lamp in the hall.',
          'The wick of the lamp in the hall must shorten as it burns.'),
    HED: ('The old lamp in the hall burns whale oil, though this point remains open to doubt.',
          'The old lamp in the hall burns whale oil.')}


class PairRules(unittest.TestCase):
    def drops(self, *rows):
        return ep.filter_pairs([rec(*r) for r in rows])[1]

    def test_good_pairs_of_every_dimension_stay(self):
        for d, texts in GOOD.items():
            with self.subTest(d):
                self.assertEqual(self.drops((d, *texts)), {})

    def test_person_tense_aspect_and_content_are_held(self):
        low = GOOD[ep.GENERAL][1]
        for reason, high in {'person_change': 'Our oil lamps in stone halls lose their glass in hard frost.',
                             'tense_change': 'Oil lamps in stone halls lost their glass in hard frost.',
                             'aspect_change': 'Oil lamps in stone halls are losing their glass in hard frost.',
                             'modal_change': 'Oil lamps in stone halls can lose their glass in hard frost.',
                             'statement_changed': 'Wooden gates near big rivers need new paint by late spring.'}.items():
            with self.subTest(reason):
                self.assertEqual(self.drops((ep.GENERAL, high, low)), {reason: 1})

    def test_first_person_is_no_pole_of_frame_or_stance(self):
        self.assertEqual(self.drops((ep.STANCE, 'We hold that the old lamp is far too dim for the quay.',
                                     'We say that the old lamp is far too dim for the quay.')), {'first_person': 1})

    def test_a_marker_as_the_only_difference_is_dropped(self):
        self.assertEqual(self.drops((ep.INFERRED, 'The lamp is presumably the source of the smell in here.',
                                     'The lamp is the source of the smell in here.')), {'stock_word': 1})
        self.assertEqual(self.drops((HED, 'The old lamp in the hall probably burns whale oil.',
                                     'The old lamp in the hall burns whale oil.')), {'marker_only': 1})

    def test_prescriptive_needs_the_same_modal_in_both_poles(self):
        high = 'The porter must trim the wick of the lamp in the hall.'
        self.assertEqual(self.drops((PRE, high, 'The porter trims the wick of the lamp in the hall.'),
                                    (PRE, high, 'The porter should have trimmed the wick of the lamp in the hall.'),
                                    (PRE, 'The porter trims the wick of the lamp.', 'The wick of the lamp shortens.')),
                         {'modal_differs': 2, 'modal_missing': 1})
        self.assertEqual(self.drops((PRE, 'The porter should trim the wick of the lamp in the hall.',
                                     'The porter should have trimmed the wick of the lamp in the hall.')), {})
        self.assertEqual(self.drops((PRE, 'The porters have to trim the wick of the lamp in the hall.',
                                     'The wick of the lamp in the hall has to shorten as it burns.')), {})

    def test_frame_needs_a_neutral_phrase_of_equal_length_and_no_lexicon_word(self):
        high, low, plain = GOOD[ep.FRAME]
        self.assertEqual(self.drops(
            (ep.FRAME, high, low),
            (ep.FRAME, high, plain, plain),
            (ep.FRAME, 'The old red lamp in the long hall, according to the night porter, is dim.',
             'The old red lamp in the long hall, at the main stair, is dim.', plain),
            (ep.FRAME, high, 'The new red door in the long hall, at the foot of the main stair, is wide.', plain)),
            {'no_plain': 1, 'control_length': 1, 'stock_word': 1, 'statement_changed': 1})

    def test_hedged_keeps_the_statement_and_has_no_boosted_low_pole(self):
        high = GOOD[HED][0]
        self.assertEqual(self.drops((HED, high, 'The old lamp in the hall certainly burns whale oil.'),
                                    (HED, high, 'The old lamp in the hall burns seal oil and tallow.')),
                         {'boosted': 1, 'statement_changed': 1})

    def test_inferred_names_different_evidence_without_the_stock_words(self):
        high, low = GOOD[ep.INFERRED]
        self.assertEqual(self.drops((ep.INFERRED, high.replace('gives', 'indicates'), low.replace('gives', 'indicates')),
                                    (ep.INFERRED, low.replace('Film', 'Work'), low)),
                         {'stock_word': 1, 'same_evidence': 1})

    def test_particular_is_one_definite_thing_without_name_or_number(self):
        high = GOOD[ep.GENERAL][0]
        self.assertEqual(self.drops((ep.GENERAL, high, 'The oil lamp in the Marlow hall loses its glass in hard frost.'),
                                    (ep.GENERAL, high, 'An oil lamp in a stone hall loses glass in hard frost.'),
                                    (ep.GENERAL, 'Oil lamps in stone halls generally lose their glass in hard frost.', GOOD[ep.GENERAL][1])),
                         {'name_or_number': 1, 'not_definite': 1, 'stock_word': 1})

    def test_stance_names_the_writers_own_text_in_the_third_person(self):
        high, low = GOOD[ep.STANCE]
        self.assertEqual(self.drops((ep.STANCE, high, high.replace('harbour', 'city'))), {'own_text_missing': 1})

    def test_one_word_swaps_are_counted_per_writer(self):
        rows = [rec(ep.STANCE, 'The council holds that the lamp is too dim.', 'This council holds that the lamp is too dim.'),
                rec(*[ep.STANCE, *GOOD[ep.STANCE]])]
        self.assertEqual(ep.one_word_share(rows), .5)

    def test_instructions_are_the_same_for_every_writer_and_show_no_pair(self):
        for d in em.AXES:
            self.assertIn(ep.INSTRUCTIONS[d], ep.build_prompt(d, ['lamps (x)']))
            self.assertIn(ep.INSTRUCTIONS[d], ep.one_prompt(d, 'lamps (x)', {}))


class PairReads(unittest.TestCase):
    def rows(self):
        return [rec(*[d, *GOOD[d]], seed_topic=f'{w}{s}{i}') | {'writer': w, 'seed': s}
                for d in em.AXES for w in ('deepseek', 'claude') for s in (1, 2) for i in range(30)]

    def test_the_sheet_is_seeded_balanced_and_shows_no_writer(self):
        sheet, key = ep.read_sheet(self.rows(), 5)
        self.assertEqual((sheet, key), ep.read_sheet(self.rows(), 5))
        self.assertEqual(len(sheet), 6 * 2 * ep.READ)
        self.assertEqual({tuple(x) for x in sheet}, {('item', 'dimension', 'high', 'low')})
        got = [(k['dimension'], k['writer'], k['seed']) for k in key]
        self.assertEqual({got.count(x) for x in set(got)}, {ep.READ // 2})

    def test_a_writer_passes_only_with_both_readers_and_a_dimension_with_two_writers(self):
        _, key = ep.read_sheet(self.rows(), 5)
        yes = {k['item']: True for k in key}
        second = {k['item']: not (k['dimension'] == ep.STANCE and k['writer'] == 'claude') for k in key}
        got = ep.tally_reads(key, yes, second)
        self.assertTrue(got['writers'][PRE]['claude']['passes'])
        self.assertFalse(got['writers'][ep.STANCE]['claude']['passes'])
        self.assertEqual(got['writers'][ep.STANCE]['claude']['first'], ep.READ)
        self.assertEqual(got['not_measurable'], [ep.STANCE])
        self.assertEqual(got['left_out'], {ep.STANCE: ['claude']})
        self.assertAlmostEqual(got['agreement'], 11 / 12, places=3)
        with self.assertRaises(ValueError):
            ep.tally_reads(key, yes, {})


# version 5: changed family: (fires, do not fire)
CASES_5 = {
    'hedging_modals': (('The gate may have been open.', 'The lamp might be the cause.', 'This could be due to frost.',
                        'Frost may explain the crack.', 'The gate may well be old.'),
                       ('You may enter the hall.', 'The crew could see the gate.', 'It opened on 4 May 1987.',
                        'If the crew had seen it, they might have been safe.', 'Might the lamp be the cause?')),
    'perception_record_verbs': (('A crack was measured at the gate.', 'Two lamps were counted in the hall.',
                                 'A crack was observed in the beam.', 'The crack observed at the gate is old.'),
                                ('Wear was measured in terms of mass.', 'The gate was seen as a risk.', 'The crew obeyed.')),
    'evidential_verbs': (('The test data indicated that the beam moved.', 'From these tests the panel concluded that it moved.',
                          'The age can be inferred from the paint.', 'Presumably the beam moved.'),
                         ('The panel concludes that the beam moved.', 'The manual indicates that the beam is long.',
                          'This does not imply that the beam moved.'))}


class Version5Tests(unittest.TestCase):
    def test_changed_families_and_the_floor(self):
        lex, kept = em.lexicon()['version_5'], {f['id'] for f in em.families(5)}
        self.assertEqual({f['id'] for f in lex['families'] + lex['dropped']}, set(CASES_5))
        for name, (yes, no) in CASES_5.items():
            for text, want in [(t, name in kept) for t in yes] + [(t, False) for t in no]:
                got = [h for v in em.score(text, 5).values() for h in v['hits'] if h.startswith(name + ': ')]
                self.assertEqual(bool(got), want, (name, text))
        for f, keep in [(f, True) for f in lex['families']] + [(f, False) for f in lex['dropped']]:
            got = f['read']
            self.assertEqual((got['right'] / (got['right'] + got['wrong'] + got['unclear']) >= lex['read_rule']['floor'],
                              got['seed']), (keep, lex['read_rule']['seed']), f['id'])

    def test_version_4_is_unchanged_and_the_other_families_are_its_own(self):
        self.assertEqual([f for f in em.families(4) if f['id'] not in CASES_5],
                         [f for f in em.families(5) if f['id'] not in CASES_5])
        self.assertEqual(em.score('The gate may have been open.', 4)[HED]['hits'], [])
        self.assertEqual(em.wide('Crews must wait.', 4), {})

    def test_a_wide_modal_keeps_a_sentence_out_of_marker_free_and_marks_nothing(self):
        text = 'Light must travel at one speed in the void.'
        self.assertEqual(em.score(text, 5)[PRE]['hits'], [])
        self.assertTrue(em.wide(text, 5)[PRE])
        self.assertFalse(em.wide('Light travels at one speed in May.', 5)[PRE] or em.wide('It opened on 4 May.', 5)[HED])
        nums = {'keep': np.ones(2, bool), 'counts': {5: np.zeros((2, 2, 6), np.float32)},
                'wide': {5: np.array([[em.wide(t, 5).get(d, False) for d in em.AXES] for t in (text, 'Light travels.')])}}
        axes = dims.axes_of(nums, 5)
        self.assertEqual(axes[PRE]['free'].tolist(), [False, True])
        self.assertEqual(axes[PRE]['high'].tolist(), [False, False])
        self.assertEqual(axes[ep.GENERAL]['free'].tolist(), [True, True])

    def test_one_wording_may_not_make_up_most_of_the_evidential_family(self):
        one = ['concludes that'] * 6 + ['concluded that'] * 3 + ['suggests that'] * 4
        got = em.wording_share(one)
        self.assertEqual((got['wording'], got['hits']), ('conc', 13))
        self.assertAlmostEqual(got['share'], 9 / 13)
        self.assertEqual(em.over_cap({'evidential_verbs': one}), ['evidential_verbs'])
        self.assertEqual(em.over_cap({'evidential_verbs': one + ['indicates that'] * 6, 'past_events': ['was'] * 9}), [])


class FrozenRuleTests(unittest.TestCase):
    def test_the_unit_control_removes_a_planted_dilution_effect(self):
        rng = np.random.default_rng(4)
        doc, marked = np.repeat(np.arange(30), 100), rng.random(3000) < .1
        score = marked * 2. + rng.normal(size=3000)
        members = np.column_stack([np.arange(0, 2999), np.arange(1, 3000)])
        members = members[doc[members[:, 0]] == doc[members[:, 1]]]
        window = dims.member_means(members, score[:, None])[:, 0]  # a window vector that adds nothing to its members
        group, draws = marked[members].any(axis=1), es.document_draws(30, 200, 1)
        sentence = es.within_auc(score, marked, ~marked, doc, draws)[1]
        wide = es.within_auc(window, group, ~group, doc[members[:, 0]], draws)[1]
        flat = np.full(200, .7)
        boot = {'pole_auc': {'sentence': sentence, 'window2': wide}, 'stability': {'sentence': flat, 'window2': flat}}
        control = {'pole_auc': {'sentence': sentence, 'window2': wide}, 'stability': boot['stability']}
        self.assertEqual(dims.compare_units(boot)['favoured'], 'sentence')  # the ep11 rule: dilution alone decides
        self.assertIsNone(dims.compare_units(dims.effects(boot, control))['favoured'])
        better = {m: v | {'window2': v['window2'] + (.05 if m == 'pole_auc' else 0)} for m, v in boot.items()}
        self.assertEqual(dims.compare_units(dims.effects(better, control))['favoured'], 'window2')

    def test_a_group_under_the_least_size_is_shown_and_does_not_decide(self):
        rng, n = np.random.default_rng(6), 6000
        doc = np.repeat(np.arange(30), 200)
        own, rare = rng.random(n) < .2, np.zeros(n, bool)
        rare[rng.permutation(n)[:60]] = True
        axes = {k: {'high': g, 'low': g & False, 'free': ~g} for k, g in (('a', own), ('b', rare))}
        full, draws = {'a': own * 1. + rare * 4. + rng.normal(size=n)}, es.document_draws(30, 80, 1)
        self.assertEqual(dims.coverage_free(axes, full, doc, draws, least=30)['a']['reads'], 'another')
        got = dims.coverage_free(axes, full, doc, draws)['a']
        self.assertEqual((got['reads'], got['least'], got['groups']['b high']['n']), ('too few', dims.LEAST_GROUP, 60))

    def test_window_loader(self):
        """Direct test: numbers of a window come from its members, in the order of the window file."""
        texts = ['Is the lamp on?', 'Inspect the beam.', 'It must be old.', 'The lamp is on.']
        nums = {'row': {f's{i}': i for i in range(4)}, 'doc': np.array([0, 0, 1, 1]), 'words': np.array([4, 3, 4, 4]),
                'pos': np.array([0., .5, 0., .5]), 'area': np.array([0, 1]),
                'counts': {5: np.array([[[em.tally(t, 5)[d][k] for d in em.AXES] for t in texts] for k in (0, 1)], np.float32)},
                'wide': {5: np.array([[em.wide(t, 5).get(d, False) for d in em.AXES] for t in texts])}}
        units = [(0, ['s0', 's1']), (1, ['s2', 's3']), (1, ['s3', 's2']), (1, ['s2', 's3'])]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'units-window2.jsonl').write_text(''.join(json.dumps(
                {'doc': d, 'members': m, 'text': ' '.join(texts[int(x[1])] for x in m)}) + '\n' for d, m in units))
            got = dims.load_windows(tmp, 'window2', nums)
        self.assertEqual(got['members'].tolist(), [[0, 1], [2, 3], [3, 2], [2, 3]])
        self.assertEqual((got['doc'].tolist(), got['words'].tolist(), got['pos'].tolist()), ([0, 1, 1, 1], [7, 8, 8, 8], [.25] * 4))
        self.assertEqual(got['keep'].tolist(), [True, True, True, False])  # the last repeats the second
        at = em.AXES.index(PRE)
        self.assertEqual(got['counts'][5][0, :, at].tolist(), [1, 0, 0, 0])  # the imperative of the second member
        self.assertEqual(got['wide'][5][:, at].tolist(), [False, True, True, True])
        np.testing.assert_array_equal(got['counts'][5], nums['counts'][5][:, got['members']].sum(axis=2))

    def test_a_start_anchored_marker_after_a_question_is_lost_in_joined_text(self):
        first, second = 'Is the lamp on?', 'Inspect the beam.'
        self.assertEqual(len(em.score_members([first, second], 5)[PRE]['hits']), 1)
        self.assertEqual(em.score(f'{first} {second}', 5)[PRE]['hits'], [])  # what scoring windows as joined text would give

    def test_the_second_pass_has_another_order_and_is_joined_back(self):
        order = dims.second_order(PRE, 60)
        self.assertEqual(sorted(order), list(range(60)))
        self.assertNotEqual(order, list(range(60)))
        first = {d: [('high', 'low', 'neither')[i % 3] for i in range(60)] for d in em.AXES}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'blind-labels-second.jsonl').write_text(''.join(json.dumps(
                {'dimension': d, 'item': n, 'label': first[d][i]}) + '\n'
                for d in em.AXES for n, i in enumerate(dims.second_order(d, 60))))
            self.assertEqual(dims.second_labels(tmp, {d: [None] * 60 for d in em.AXES}), first)
        got = dims.same_labels(['high', 'low', 'high', 'low'], ['high', 'low', 'low', 'high'])
        self.assertEqual((got['same'], got['share'], got['kappa']), (2, .5, 0.))


if __name__ == '__main__':
    unittest.main()
