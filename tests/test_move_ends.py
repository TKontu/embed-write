"""SQ-05 on invented section sequences only."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import move_ends


class MoveEndsTest(unittest.TestCase):
    def test_planted_pattern_is_shown_only_at_the_planted_end(self):
        rng = np.random.default_rng(312)
        sections = [['orient', *rng.choice(['describe', 'report', 'orient'], 24),
                     rng.choice(['describe', 'report', 'orient'])] for _ in range(40)]
        for planted, seqs in [('opening', sections), ('close', [s[::-1] for s in sections])]:
            with self.subTest(planted=planted):
                ends = move_ends.analyze(seqs)['ends']
                self.assertEqual([end for end, row in ends.items() if row['one']['shown']], [planted])

    def test_differing_compositions_short_sections_and_long_stays(self):
        # All rotations of a section occur, so neither end has a preferred move.
        rng = np.random.default_rng(314)
        sections = [['other']] * 8
        for seq in (['qualify'] * 12 + ['orient'] * 4, ['report'] * 9 + ['support'] * 7):
            sections.extend(seq[i:] + seq[:i] for i in rng.permutation(len(seq)))
        for row in move_ends.analyze(sections)['ends'].values():
            self.assertFalse(row['one']['shown'])

    def test_own_section_never_enters_scores_and_two_uses_same_fit(self):
        # The other section gives p_end/p_all of 1.5 / 1 and 0.5 / 1.
        sections = [['describe', 'report', 'report'], ['describe', 'report']]
        row = move_ends.analyze(sections)['ends']['opening']
        contrast = math.log2(3)
        expected = [2 * contrast / 3, math.log2(1.5 / (0.5 + 1/3)) / 2
                    - math.log2(0.5 / (0.5 + 2/3)) / 2]
        np.testing.assert_allclose(row['gains'], expected)
        self.assertAlmostEqual(row['two']['E'], (contrast / 6 + 0) / 2)
        idx = np.random.default_rng(20261217).integers(0, 2, size=(2000, 2))
        np.testing.assert_allclose(row['one']['interval'],
                                   np.percentile(np.asarray(expected)[idx].mean(axis=1), [2.5, 97.5]))

    def test_unanswered_at_either_end_singletons_and_empty_sections(self):
        trimmed = [['other', 'report'], ['qualify'], ['report', 'describe', 'orient']]
        padded = [[None, *s, None] for s in trimmed]
        got = move_ends.analyze([[None], *padded])
        self.assertEqual(got['sections'], 3)
        self.assertEqual(got['omitted'], 1)
        self.assertEqual(got['ends'], move_ends.analyze(trimmed)['ends'])
        for row in got['ends'].values():
            self.assertEqual(row['gains'][1], 0)
            self.assertEqual(sum(m['count'] for m in row['moves'].values()), 3)
        self.assertEqual(got['ends']['opening']['moves']['other']['count'], 1)
        with self.assertRaisesRegex(ValueError, 'no labelled section'):
            move_ends.analyze([[None]])

    def test_agreed_reader_removes_disagreements_before_computing_all_figures(self):
        a = [[None, 'other', 'report'], ['report'], ['describe', 'orient']]
        b = [['report', 'other', 'orient'], [None], ['describe', 'orient']]
        expected = move_ends.analyze([['other'], [], ['describe', 'orient']])
        got = move_ends.summarize({'L': a, 'D': b, 'M': a})
        self.assertEqual(got['agreed'], expected)
        self.assertEqual(got['readers']['L'], move_ends.analyze(a))

    def test_unrounded_bars_and_exclusive_order(self):
        bars = move_ends.bars
        self.assertEqual(bars(.2, 1e-10, .39999), dict(shown=True, ruled_out=False))
        self.assertEqual(bars(.2, 0, .39999), dict(shown=False, ruled_out=True))
        self.assertEqual(bars(.199999, .01, .4), dict(shown=False, ruled_out=False))

    def test_all_readings_for_each_end_and_beside_reader_never_decides(self):
        def row(e, low, high):
            return {'one': dict(interval=[low, high], E=e) | move_ends.bars(e, low, high),
                    'moves': {'orient': {'direction': 'more'}}}
        hit, out, unclear = row(.25, .01, .5), row(-.04, -.08, -.01), row(.1, -.02, .45)
        for end in ('opening', 'close'):
            for l, d, number, alone in [(hit, hit, 1, []), (out, out, 2, []), (hit, out, 3, ['L']),
                                         (unclear, hit, 3, ['D']), (out, unclear, 3, [])]:
                got = move_ends.reading(end, {'L': l, 'D': d, 'M': hit})
                self.assertEqual((got['number'], got['shown_alone']), (number, alone))
                self.assertEqual('D' in got['wholly_below_zero'], d == out)
                if number == 1:
                    self.assertEqual(got['both_deciding'], ['orient'])
                if number == 2:
                    self.assertIn('a weaker one is not excluded', got['reading'])

    def test_descriptive_names_require_all_three_inclusive_thresholds(self):
        direction = move_ends.direction
        self.assertEqual(direction(10, 5), 'more')
        self.assertEqual(direction(4, 8), 'fewer')
        for count, shares in ((0, 4.99), (2, 5), (9, 5), (5, 9)):
            self.assertIsNone(direction(count, shares))

    def test_existing_output_directory_refused_before_reading_anything(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(SystemExit, 'output folder exists'):
                move_ends.run(Path(folder))
