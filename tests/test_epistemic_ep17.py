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


if __name__ == '__main__':
    unittest.main()
