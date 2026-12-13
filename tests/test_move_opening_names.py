"""SQ-07 on invented paragraphs, journals and moves."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import move_opening_names as names
from experiments import move_windows


class OpeningNamesTests(unittest.TestCase):
    def test_population_uses_the_first_source_paragraph_and_actual_frame_offsets(self):
        def paragraph(text, *frame):
            return dict(text=text, frame=list(frame))

        a = paragraph('One.', 'One.')
        b = paragraph('Two. Three.', 'Two.', 'Three.')
        c = paragraph('Prefix. Four.', 'Four.')
        empty = paragraph('No frame.')
        self.assertEqual(names.starts([a, empty, c, b], 1), ('kept', [0, 2]))
        self.assertEqual(names.starts([a, empty, c, b], 2), ('first', []))
        self.assertEqual(names.starts([empty, b, b], 1), ('first', []))
        self.assertEqual(names.starts([b, a, c], 2), ('later', []))
        self.assertEqual(names.starts([b, a, c, b], 2), ('kept', [0, 4]))

    def test_planted_difference_and_no_difference_when_later_starts_match(self):
        for later, expected in [('report', 2), ('orient', 4)]:
            data = [(str(d), 'orient', [later] * (1 + d % 3)) for d in range(10)]
            fig = names.figure(data)
            reading = names.decide(dict(M=fig, D=fig))
            self.assertEqual(reading['number'], expected)
            if expected == 2:
                self.assertEqual(reading['more'], ['orient'])
                self.assertEqual(reading['less'], ['report'])
                self.assertIn('less often with report', reading['text'])

    def test_unanswered_denominators_other_and_section_weighting(self):
        data = [('a', None, ['other']), ('b', 'other', [None]), ('c', 'orient', ['other', None]),
                ('d', 'other', ['orient', 'report', 'other'])]
        fig = names.figure(data)
        self.assertEqual(fig['unanswered'], dict(opening=1, later=2))
        self.assertEqual(fig['total'], dict(opening=4, later=7))
        self.assertEqual((fig['kept'], fig['left_out']), (2, 2))
        self.assertAlmostEqual(fig['moves']['orient']['F'], (1 - 1/3)/2)
        self.assertEqual(names.decide(dict(M=fig, D=fig))['number'], 1)
        empty = names.figure([('a', None, [None])])
        self.assertEqual(names.decide(dict(M=empty, D=fig))['number'], 1)

    def test_interval_resamples_sorted_documents_with_all_their_sections(self):
        rows = [('z', 'orient', ['other']), ('a', 'other', ['orient']),
                ('m', 'other', ['other']), ('z', 'other', ['other'])]
        draws = np.random.default_rng(20261219).integers(0, 3, size=(2000, 3))
        points = np.array([-1, 0, 1])[draws].sum(axis=1) / np.array([1, 1, 2])[draws].sum(axis=1)
        f = names.figure(rows)['moves']['orient']
        self.assertEqual(f['F'], 0)
        np.testing.assert_allclose([f['low'], f['high']], np.percentile(points, [2.5, 97.5]))

    def test_five_readings_in_order_with_strict_interval_and_inclusive_point_bars(self):
        def summary(pos=(0, 0, 0), neg=(0, 0, 0), missing=0):
            moves = {m: dict(F=0, low=0, high=0) for m in move_windows.MOVES}
            for m, triplet in [('orient', pos), ('report', neg)]:
                moves[m] = dict(zip(('F', 'low', 'high'), triplet))
            return dict(moves=moves, unanswered=dict(opening=0, later=missing), total=dict(opening=10, later=10))
        plus, minus = (.10, .01, .19), (-.10, -.19, -.01)
        for expected, member in [(1, summary(plus, minus, 2)), (2, summary(plus, minus, 1)),
                                 (3, summary(neg=minus)), (4, summary()), (5, summary((.1, 0, .2))),
                                 (5, summary(neg=(-.1, -.2, 0)))]:
            self.assertEqual(names.decide(dict(M=member, D=member))['number'], expected)
        self.assertEqual(names.decide(dict(M=summary(plus), D=summary(neg=minus)))['number'], 4)

    def test_mv27_arm_order_chunk_tail_and_mv28_nonconsecutive_paragraphs(self):
        key = ('invented', 'section')
        line = dict(sections=[dict(section=key, sentences=3, order=['N', 'O'])], chunks={'M': 2},
                    jobs={'M': 4})
        outcomes = {('M', i): labels for i, labels in enumerate(
            [['qualify', 'qualify'], ['qualify'], ['describe', 'other'], ['report']])}
        self.assertEqual(names.stored(line, outcomes, 'MV-27', 'M')[key],
                         {0: 'describe', 1: 'other', 2: 'report'})
        outcomes['M', 2] = ['other']
        with self.assertRaisesRegex(SystemExit, 'length'):
            names.stored(line, outcomes, 'MV-27', 'M')
        groups = dict(sections=[dict(section=key, order=['G', 'S'], paragraphs=[
            dict(start=1, sentences=2), dict(start=5, sentences=2)])], jobs={'D': 4})
        outcomes = {('D', i): labels for i, labels in enumerate(
            [[['report', 1]] * 2, [['other', 1]] * 2, ['report', 'other'], [None, None]])}
        self.assertEqual(names.stored(groups, outcomes, 'MV-28', 'D')[key],
                         {1: 'report', 2: 'other', 5: None, 6: None})

    def test_sq06_hidden_lead_is_removed_across_chunks(self):
        key = ('invented', 'section')
        freeze = dict(draw=[dict(section=key, sentences=3, lead_sentences=2)], chunks={'L': 3},
                      jobs={'L_hidden': 2})
        outcomes = {('L_hidden', 0): ['report', 'report', 'orient'], ('L_hidden', 1): ['other', 'explain']}
        self.assertEqual(names.stored(freeze, outcomes, 'SQ-06', 'L', 'hidden')[key],
                         {0: 'orient', 1: 'other', 2: 'explain'})

    def test_changed_digest_or_population_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'freeze.json'
            p.write_text('{}')
            with self.assertRaisesRegex(SystemExit, 'digest'):
                names.check_digests(p.parent, {p.name: '0' * 64})
        counts = {s: dict(x) for s, x in names.EXPECTED.items()}
        names.check_counts(counts, 32)
        counts['MV-28']['later_starts'] += 1
        with self.assertRaises(SystemExit):
            names.check_counts(counts, 32)
        with self.assertRaises(SystemExit):
            names.check_counts(names.EXPECTED, 33)

    def test_beside_shares_agreement_sign_and_document_omission(self):
        m = [('second', 'orient', [None]), ('first', 'other', ['orient', 'orient']),
             ('second', 'report', ['other'])]
        d = [('second', None, ['other']), ('first', 'other', ['report']),
             ('second', 'other', ['other'])]
        shares = names.shares(m)
        self.assertAlmostEqual(shares['later']['orient'], 2 / 3)
        self.assertEqual(shares['opening']['orient'], 1 / 3)
        self.assertEqual(names.agreement(m, d), dict(same=1, answered=2, share=.5))
        self.assertEqual(names.leave_one_out(m, ['orient'], ['first', 'second']),
                         [{'orient': 0.}, {'orient': -1.}])
        self.assertEqual(names.signs({'orient': {'F': 0}, 'report': {'F': -.1}},
                                    ['orient'], ['report']), {'orient': False, 'report': True})
