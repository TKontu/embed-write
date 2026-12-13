"""MV-37 on invented documents, planted labels, a loopback reader and fake cloud readers; no request leaves this
machine, and no real ``gq`` is asked."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_reports as t
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp
from tests.test_zone_reader_local import FakeServer, models, running_many

NAN = float('nan')
GLIMMER, OTHER_C0, ON_C2 = 'c0.muse-glimmer', 'c0.gemma-26b', 'c2.qwen3.8-27b-hq'
MOVES = ('report', 'describe', 'conclude')
INVENTORY = dict(moves=[dict(name=m, definition=f'Old {m}.', **{'not': f'Not {m}.'}) for m in mw.MOVES],
                 other='Anything else.', procedure=['Is it so? Then report.'])
PASSES = ('L1', 'L2', 'L3')
READERS = (*PASSES, 'M', 'D')


def section(n, paragraphs=3, index=0):
    """A section as ``moves_zones.sections_of`` gives it, as far as the draw reads it."""
    return dict(sentences=[f'{index}-{k}' for k in range(n)], paragraphs=list(range(paragraphs)), index=index)


def steady(r, i, k):
    return MOVES[(i + k) % 3]


def off(readers, every, sections=None):
    """Those readers give another move to every ``every``-th sentence, in all sections or the numbered ones."""
    return lambda r, i, k: MOVES[(i + k + (r in readers and k % every == 0
                                           and (sections is None or i in sections))) % 3]


def rows_of(sections, label=steady, loads=(1, 1, 2)):
    """One row per sentence of ``sections``: (document, kind, sentences); ``label(reader, i, k)`` the labels."""
    return [dict(section=(doc, f's{i}'), doc=doc, kind=kind, pos=k, size=n,
                 loads=dict(zip(PASSES, loads, strict=True)), **{r: label(r, i, k) for r in READERS})
            for i, (doc, kind, n) in enumerate(sections) for k in range(n)]


def fewer_draws(test):
    """200 resamples where the test does not check an interval."""
    test.enterContext(mock.patch.object(t, 'DRAWS', 200))


WHOLE = [(d, kind, 12 if kind == 'usual' else 45) for d in 'abcdefgh' for kind in ('usual', 'long')]


class PopulationTests(unittest.TestCase):
    def test_the_drawn_documents_are_sixteen_of_those_with_100_to_400_mapped_sentences(self):
        sizes = {f'd{i:02d}': 100 + i for i in range(30)} | dict(low=99, high=401, a=400, z=100)
        sections = {(doc, f's{j}'): section(n, index=j) for doc, size in reversed(sizes.items())
                    for j, n in enumerate((60, size - 60))}
        pool = sorted(set(sizes) - {'low', 'high'})
        want = [pool[i] for i in np.random.default_rng(37001).choice(32, 16, replace=False)]
        self.assertEqual(len(pool), 32)
        self.assertEqual(t.documents(sections), (pool, want))

    def test_every_section_of_a_drawn_document_in_reading_order(self):
        sections = {('b', 's9'): section(3, index=1), ('b', 's1'): section(4, index=10), ('a', 's0'): section(5),
                    ('b', 's5'): section(2, index=2), ('c', 's0'): section(5)}
        self.assertEqual(t.in_order(sections, ['b', 'a']), [('b', 's9'), ('b', 's5'), ('b', 's1'), ('a', 's0')])

    def test_the_kinds_of_section(self):
        for n, paragraphs, kind in ((9, 5, 'short'), (10, 3, 'usual'), (40, 3, 'usual'), (10, 2, 'few'),
                                    (40, 1, 'few'), (41, 2, 'long'), (41, 9, 'long'), (1, 1, 'short')):
            self.assertEqual(t.kind_of(section(n, paragraphs)), kind)

    def test_counts_of_each_set(self):
        sections = {('b', 's0'): section(12), ('b', 's1'): section(3), ('a', 's0'): section(50),
                    ('a', 's1'): section(11, 2)}
        got = t.counts(sections, list(sections))
        self.assertEqual(got, dict(
            all=dict(sections=4, sentences=76, documents=2), usual=dict(sections=1, sentences=12, documents=1),
            outside=dict(sections=3, sentences=64, documents=2), long=dict(sections=1, sentences=50, documents=1),
            short=dict(sections=1, sentences=3, documents=1), few=dict(sections=1, sentences=11, documents=1)))


class FigureTests(unittest.TestCase):
    sections = [('z', 'usual', 12), ('a', 'long', 41), ('m', 'short', 9), ('a', 'usual', 10)]

    def noisy(self, r, i, k):
        moved = (r == 'L1' and k % 4 == 0) + (r == 'L2' and k % 9 == 0) + (r == 'L3' and k % 5 == 1) \
            + (r == 'M' and k % 6 == 2) + (r == 'D' and k % 7 == 3)
        return MOVES[(i + k + moved) % 3]

    def resampled(self, rows, figure, seed=37002, documents='amz'):
        """By hand: a document drawn twice stands in the resample twice, with every one of its sentences."""
        n = len(documents)
        values = [figure([r for j in one for r in rows if r['doc'] == documents[j]])
                  for one in np.random.default_rng(seed).integers(0, n, size=(2000, n))]
        kept = [v for v in values if math.isfinite(v)]
        return np.quantile(kept, [.025, .975]), len(values) - len(kept)

    @staticmethod
    def k(rows, a, b):
        rows = [r for r in rows if r['L1'] and r['M'] and r['D']]
        return mi.kappa([r[a] for r in rows], [r[b] for r in rows])

    def g(self, rows):
        return (self.k(rows, 'L1', 'M') + self.k(rows, 'L1', 'D')) / 2 - self.k(rows, 'M', 'D')

    def test_kappas_and_g_from_pass_1_with_whole_documents_resampled_by_one_matrix(self):
        rows = rows_of(self.sections, self.noisy)
        for at, r in ((0, 'L1'), (15, 'M'), (30, 'D'), (31, 'L3')):
            rows[at][r] = None
        got = t.summarize(rows)['A']['sets']
        self.assertEqual((got['all']['sentences'], got['all']['documents']), (69, 3))
        self.assertAlmostEqual(got['all']['answered_by_all_three'], 69 / 72)
        self.assertAlmostEqual(got['all']['kappa(L, M)']['figure'], self.k(rows, 'L1', 'M'), 12)
        self.assertAlmostEqual(got['all']['kappa(M, D)']['figure'], self.k(rows, 'M', 'D'), 12)
        outside = [r for r in rows if r['kind'] != 'usual']
        for name, use in (('all', rows), ('outside', outside)):  # the outside rows stand in documents a and m only
            interval, left_out = self.resampled(use, self.g)
            self.assertAlmostEqual(got[name]['G']['figure'], self.g(use), 12)
            np.testing.assert_allclose(got[name]['G']['interval'], interval, atol=1e-12)
            self.assertEqual(got[name]['G']['left_out'], left_out)
        self.assertGreater(got['outside']['G']['left_out'], 0)  # a draw of document z alone holds no outside row

    def test_g_outside_minus_g_usual_is_paired_in_each_resample(self):
        rows = rows_of(self.sections, self.noisy)
        part = lambda use, usual: [r for r in use if (r['kind'] == 'usual') == usual]
        gap = lambda use: self.g(part(use, False)) - self.g(part(use, True))
        got = t.summarize(rows)['beside']['G outside minus G usual']
        interval, left_out = self.resampled(rows, gap)
        self.assertAlmostEqual(got['figure'], gap(rows), 12)
        np.testing.assert_allclose(got['interval'], interval, atol=1e-12)
        self.assertEqual(got['left_out'], left_out)

    def test_s_holds_only_sentences_answered_twice_in_different_loads(self):
        rows = rows_of(self.sections, self.noisy)
        for r in rows[:12]:  # one job chain of pass 3 that ran in the load of pass 1
            r['loads'] = dict(L1=2, L2=2, L3=2)
        rows[20]['L1'], rows[21]['L3'] = None, None
        got = t.summarize(rows)['B']
        use = [r for r in rows if r['loads']['L1'] != r['loads']['L3'] and r['L1'] and r['L3']]
        self.assertEqual((got['S']['sentences'], got['S']['documents']), (58, 2))
        self.assertAlmostEqual(got['S']['of all sentences'], 58 / 72)
        share = lambda rs: np.mean([r['L1'] == r['L3'] for r in rs]) if rs else NAN
        keep = lambda rs: [r for r in rs if r['loads']['L1'] != r['loads']['L3'] and r['L1'] and r['L3']]
        interval, left_out = self.resampled(rows, lambda rs: share(keep(rs)))
        self.assertAlmostEqual(got['S']['figure'], share(use), 12)
        np.testing.assert_allclose(got['S']['interval'], interval, atol=1e-12)
        self.assertEqual(got['S']['left_out'], left_out)

    def test_s_minus_the_same_move_in_passes_1_and_2_in_one_load_is_paired(self):
        rows = rows_of(self.sections, self.noisy)
        for r in rows[53:62]:
            r['loads'] = dict(L1=1, L2=2, L3=3)  # pass 2 went on in a new load here
        got = t.summarize(rows)['B']
        once = lambda rs: [r for r in rs if r['loads']['L1'] == r['loads']['L2']]
        share = lambda rs, b: np.mean([r['L1'] == r[b] for r in rs]) if rs else NAN
        gap = lambda rs: share(rs, 'L3') - share(once(rs), 'L2')
        same = got['the same move in passes 1 and 2']
        self.assertEqual(same['sentences'], 63)
        self.assertAlmostEqual(same['figure'], share(once(rows), 'L2'), 12)
        interval, left_out = self.resampled(rows, gap)
        self.assertAlmostEqual(got['S minus that share']['figure'], gap(rows), 12)
        np.testing.assert_allclose(got['S minus that share']['interval'], interval, atol=1e-12)
        self.assertEqual(got['S minus that share']['left_out'], left_out)


def figures(lm=(.5, .6), ld=(.5, .6), g=(-.05, .05), answered=1., points=(.55, .55, 0.)):
    got = {name: dict(figure=p, interval=list(i), left_out=0)
           for name, p, i in zip(('kappa(L, M)', 'kappa(L, D)', 'G'), points, (lm, ld, g), strict=True)}
    return got | dict(answered_by_all_three=answered)


above, below = (lambda x: math.nextafter(x, 9)), (lambda x: math.nextafter(x, -9))


class ReadingTests(unittest.TestCase):
    setUp = fewer_draws
    good, wide = figures(), figures(lm=(.3, .5))
    poor = figures(lm=(.1, .3))
    none = dict(all=0., outside=0.)

    def test_every_bar_and_reading_of_a_in_order(self):
        good, wide, poor, none = self.good, self.wide, self.poor, self.none
        cases = [(dict(all=above(.1), outside=0.), good, good, 1), (dict(all=0., outside=above(.1)), poor, poor, 1),
                 (dict(all=.1, outside=.1), good, good, 2), (none, good, good, 2),
                 (none, figures(lm=(above(.4), .6), ld=(above(.4), .6), g=(above(-.15), 0)), good, 2),
                 (none, poor, good, 3), (none, poor, poor, 3), (none, figures(ld=(.1, below(.4))), wide, 3),
                 (none, figures(g=(-.4, below(-.15))), good, 3),
                 (none, good, poor, 4), (none, wide, poor, 4), (none, good, figures(g=(-.3, -.2)), 4),
                 (none, good, wide, 5), (none, wide, good, 5), (none, figures(lm=(.4, .6)), good, 5),
                 (none, figures(g=(-.15, .1)), good, 5), (none, figures(lm=(.1, .4)), wide, 5),
                 (none, figures(g=(-.3, -.15)), wide, 5)]
        for unanswered, whole, outside, number in cases:
            with self.subTest(unanswered=unanswered, whole=whole, outside=outside):
                self.assertEqual(t.decide_a(unanswered, dict(all=whole, outside=outside)), number)

    def test_a_set_under_ninety_in_a_hundred_answered_by_all_three_meets_and_misses_nothing(self):
        few = below(.9)
        good, poor = self.good, self.poor
        for whole, outside, number in (
                (figures(answered=.9), figures(answered=.9), 2),
                (figures(answered=few), good, 5), (figures(lm=(.1, .3), answered=few), good, 5),  # neither 2 nor 3
                (figures(lm=(.1, .3), answered=few), poor, 4),
                (good, figures(answered=few), 5), (good, figures(lm=(.1, .3), answered=few), 5),  # neither 2 nor 4
                (poor, figures(answered=few), 3)):
            self.assertEqual(t.decide_a(self.none, dict(all=whole, outside=outside)), number)

    def test_a_figure_that_is_not_a_number_meets_no_bar_and_misses_none(self):
        for x in (None, NAN):
            for bad in (figures(lm=(x, x)), figures(ld=(x, x)), figures(g=(x, x)), figures(points=(x, .5, 0.))):
                self.assertEqual(t.decide_a(self.none, dict(all=bad, outside=self.good)), 5)
                self.assertEqual(t.decide_a(self.none, dict(all=self.good, outside=bad)), 5)
            self.assertEqual(t.decide_a(self.none, dict(all=figures(lm=(.1, .2), points=(x, .5, 0.)),
                                                        outside=self.good)), 5)
            self.assertEqual(t.decide_b(1., dict(figure=x, interval=[.95, .99])), 'c')
            self.assertEqual(t.decide_b(1., dict(figure=.97, interval=[x, x])), 'c')

    def test_every_bar_and_reading_of_b(self):
        of = lambda low, high: dict(figure=(low + high) / 2, interval=[low, high])
        for entering, s, letter in ((1., of(above(.9), .99), 'a'), (.9, of(.95, .99), 'a'), (1., of(.9, .99), 'c'),
                                    (1., of(.8, below(.9)), 'b'), (1., of(.8, .9), 'c'), (1., of(.85, .95), 'c'),
                                    (below(.9), of(.95, .99), 'c'), (below(.9), of(.5, .6), 'c')):
            with self.subTest(entering=entering, s=s):
                self.assertEqual(t.decide_b(entering, s), letter)

    def test_readings_of_a_from_planted_labels(self):
        gone = lambda readers, kind, some: lambda r, i, k: (
            None if r in readers and (i % 2 == 1) == (kind == 'long') and k % some == 0 else steady(r, i, k))
        # Sections stand usual, long, usual, long ...; the long ones are the outside set.
        far = lambda kind, documents=range(99): lambda r, i, k: MOVES[
            (i + k + (r == 'L1' and (i % 2 == 1) == (kind == 'long') and i in documents and k % 5 < 3)) % 3]
        whole = lambda r, i, k: MOVES[(i + k + (r == 'L1' and k % 5 < 3)) % 3]
        cases = [(steady, 2), (gone(('L1',), 'long', 6), 1), (whole, 3), (far('long', range(1, 99)), 3),
                 (far('usual'), 3), (far('long', (1, 3)), 5), (gone(('M',), 'long', 6), 5)]
        for label, number in cases:
            got = t.summarize(rows_of(WHOLE, label))['A']
            with self.subTest(number=number):
                self.assertEqual(got['number'], number)
                self.assertTrue(got['reading'].startswith(t.READINGS_A[number - 1]))
                self.assertIn('on labels of three language models, 16 whole documents, no expert or operator '
                              'judgment', got['qualifier'])
                self.assertEqual(got['leads_to'], t.LEADS_TO_A[number - 1])
                self.assertEqual('24 long sections' in got['qualifier'], number == 2)
        small = [(d, kind, 150 if kind == 'usual' else 12) for d in 'abcdefgh' for kind in ('usual', 'long')]
        self.assertEqual(t.summarize(rows_of(small, far('long')))['A']['number'], 4)

    def test_a_reading_names_the_reader_and_the_share_where_too_few_were_answered_by_all(self):
        label = lambda r, i, k: None if r == 'M' and i % 2 and k % 6 == 0 else steady(r, i, k)
        got = t.summarize(rows_of(WHOLE, label))['A']
        share = 8 / 45
        self.assertAlmostEqual(got['sets']['outside']['answered_by_all_three'], 1 - share)
        self.assertIn('outside', got['reading'])
        self.assertIn('M', got['reading'])
        self.assertIn(f'{share:.3f}', got['reading'])
        self.assertEqual(got['sets']['outside']['unanswered'], dict(L=0, M=share, D=0))
        self.assertEqual(t.summarize(rows_of(WHOLE))['A']['reading'], t.READINGS_A[1])

    def test_ls_unanswered_share_is_pass_1s_over_every_sentence_of_the_set(self):
        label = lambda r, i, k: None if (r == 'L3' and k % 2) or (r == 'L1' and i == 1 and k < 5) else steady(r, i, k)
        got = t.summarize(rows_of(WHOLE, label))['A']['sets']
        self.assertEqual(got['all']['unanswered']['L'], 5 / (8 * 57))
        self.assertEqual(got['outside']['unanswered']['L'], 5 / (8 * 45))

    def test_readings_of_b_from_planted_labels(self):
        for label, letter in ((steady, 'a'), (off(('L3',), 20), 'a'), (off(('L3',), 4), 'b'),
                              (off(('L3',), 2, sections=(1,)), 'c'),
                              (lambda r, i, k: None if r == 'L3' and k % 8 == 0 else steady(r, i, k), 'c')):
            got = t.summarize(rows_of(WHOLE, label))['B']
            with self.subTest(letter=letter):
                self.assertEqual((got['letter'], got['reading']), (letter, t.READINGS_B[letter]))
                self.assertEqual(got['leads_to'], t.LEADS_TO_B[letter])
                self.assertTrue(got['qualifier'].endswith('one reload'))
                self.assertEqual(got['the same move in passes 1 and 2']['figure'], 1)
                self.assertIn('figure', got['S minus that share'])
        together = t.summarize(rows_of(WHOLE, loads=(1, 1, 1)))['B']
        self.assertEqual((together['letter'], together['S']['sentences']), ('c', 0))

    def test_the_readings_in_the_rows_words(self):
        self.assertEqual(t.READINGS_A, (
            'the local reader does not answer steadily on whole reports',
            'the local reader holds over whole reports, also outside the sections read so far',
            'the local reader does not hold over whole reports',
            'the local reader does not hold outside the sections read so far', 'cannot tell at this size'))
        self.assertEqual(t.READINGS_B, dict(
            a='a second read after a reload gives the same notes',
            b='a second read after a reload changes more than one note in ten', c='cannot tell at this size'))


class BesideTests(unittest.TestCase):
    setUp = fewer_draws
    def test_sets_apart_bands_of_twenty_and_each_document_left_out(self):
        sections = [*WHOLE, ('a', 'short', 3), ('b', 'few', 11)]
        rows = rows_of(sections, off(('L1',), 5))
        got = t.summarize(rows)
        self.assertEqual(set(got['A']['sets']), {'all', 'outside'})
        self.assertEqual({k: v['sentences'] for k, v in got['beside']['sets apart'].items()},
                         dict(usual=96, long=360, short=3))
        self.assertEqual({k: v['sentences'] for k, v in got['beside']['by place in the section'].items()},
                         {'1 to 20': 96 + 160 + 14, '21 to 40': 160, '41 to 60': 40})
        without = got['beside']['G without document']
        self.assertEqual([x['document'] for x in without], list(range(1, 9)))
        self.assertEqual(without[0]['sentences'], len(rows) - 60)
        rest = [r for r in rows if r['doc'] != 'a']
        k = lambda a, b: mi.kappa([r[a] for r in rest], [r[b] for r in rest])
        self.assertAlmostEqual(without[0]['G'], (k('L1', 'M') + k('L1', 'D')) / 2 - k('M', 'D'))
        json.dumps(got, allow_nan=False)

    def test_flags_per_document_and_pooled_and_how_often_l_is_with_the_cloud_readers(self):
        def label(r, i, k):
            moved = (r == 'L3' and k % 4 == 0) or (r == 'L1' and k % 8 == 0) or (r == 'D' and k % 6 == 0)
            return MOVES[(i + k + moved) % 3]
        rows = rows_of([('b', 'usual', 24), ('a', 'long', 24)], label)
        rows[0]['L3'] = rows[1]['D'] = rows[2]['M'] = None
        got = t.summarize(rows)['beside']['where the notes can be trusted']
        self.assertEqual([x['document'] for x in got['per document']], [1, 2])
        for use, x in ((rows, got['pooled']), ([r for r in rows if r['doc'] == 'a'], got['per document'][0])):
            twice = [r for r in use if r['L1'] and r['L3']]
            other = [r for r in use if r['L1'] and r['D']]
            either = [r for r in twice if r['D']]
            self.assertEqual(x['passes 1 and 3 differ']['sentences'], len(twice))
            self.assertAlmostEqual(x['passes 1 and 3 differ']['share'], np.mean([r['L1'] != r['L3'] for r in twice]))
            self.assertAlmostEqual(x['D differs from L']['share'], np.mean([r['L1'] != r['D'] for r in other]))
            self.assertAlmostEqual(x['either']['share'], np.mean([r['L1'] != r['D'] or r['L1'] != r['L3']
                                                                  for r in either]))
            for flagged in (True, False):
                agreed = [r for r in twice if r['M'] and r['M'] == r['D'] and (r['L1'] != r['L3']) == flagged]
                cell = x['passes 1 and 3 differ']['flagged' if flagged else 'not flagged']
                self.assertEqual(cell['sentences'], len(agreed))
                self.assertAlmostEqual(cell["L gives M's and D's move"],
                                       np.mean([r['L1'] == r['M'] for r in agreed]))
                scored = [r for r in other if r['M'] and (r['L1'] != r['D']) == flagged]
                cell = x['D differs from L']['flagged' if flagged else 'not flagged']
                self.assertEqual(cell['sentences'], len(scored))
                self.assertAlmostEqual(cell["L gives M's move"], np.mean([r['L1'] == r['M'] for r in scored]))

    def test_per_move_and_unanswered_by_reader_set_and_length(self):
        sections = [('a', 'usual', 12), ('b', 'long', 90), ('c', 'long', 50), ('c', 'short', 4)]
        label = lambda r, i, k: None if (r, i) == ('M', 1) and k < 9 else off(('L1',), 5)(r, i, k)
        rows = rows_of(sections, label)
        got = t.summarize(rows)['beside']
        use = [r for r in rows if r['M']]
        one = got['per move']['report']
        self.assertEqual(set(got['per move']), {*mw.MOVES, mi.OTHER})
        self.assertAlmostEqual(one['kappa(L, M)'], mi.move_kappa([r['L1'] for r in use], [r['M'] for r in use],
                                                                 'report'))
        self.assertAlmostEqual(one['share L'], np.mean([r['L1'] == 'report' for r in use]))
        self.assertIsNone(got['per move']['qualify']['kappa(L, M)'])
        shares = got['unanswered']
        self.assertEqual((shares['all']['M'], shares['long']['M'], shares['over 80 sentences']['M']),
                         (9 / 156, 9 / 140, .1))
        self.assertEqual((shares['41 to 80 sentences']['M'], shares['1 to 9 sentences']['L3']), (0, 0))
        self.assertIsNone(shares['few']['M'])
        self.assertEqual(set(shares['all']), set(READERS))

    def test_seconds_by_length_and_document_with_the_loading_of_the_model_apart(self):
        jobs = {'L1': [(('b', 's0'), (0, 5)), (('b', 's0'), (5, 10)), (('a', 's0'), (0, 5))], 'M': []}
        sizes = {('b', 's0'): 10, ('a', 's0'): 45}
        line = lambda event, job, seconds, listing: dict(event=event, arm='L1', job=job, attempt=1, load=1,
                                                         seconds=seconds, listing=listing)
        log = [dict(event='sent', arm='L1', job=0), line('attempt', 0, 40., 'card free'),
               line('outcome', 0, 1., 'loaded'), line('outcome', 1, 2., 'loaded'), line('outcome', 2, 6., 'loaded')]
        got = t.seconds(log, {arm: [mt.Job(k, c, '') for k, c in js] for arm, js in jobs.items()}, sizes)
        self.assertEqual(got['L1']['that loaded the model'], [40.])
        self.assertEqual(got['L1']['by length']['10 to 40 sentences'], dict(requests=2, mean=1.5, median=1.5))
        self.assertEqual(got['L1']['by length']['41 to 80 sentences'], dict(requests=1, mean=6., median=6.))
        self.assertIsNone(got['L1']['by length']['1 to 9 sentences']['mean'])
        self.assertEqual(got['L1']['per document'], [dict(document=1, requests=1, seconds=6.),
                                                     dict(document=2, requests=2, seconds=3.)])


def status(*leases, models=(), count=None):
    """The text ``gq status`` prints, invented; ``leases``: (id, state, claims)."""
    lines = ['GPUs:', '  1  NVIDIA GeForce RTX 3090     21.4/24 GB  util   0%',
             '  ! GPU 3 is PAUSED, no new leases: cooling', 'llama-swap models:']
    lines += [f'  GPU 1    {m:<28} ready     idle' for m in models]
    n = len(leases) if count is None else count
    lines.append(f'Leases ({n} active):' if n else 'Leases: none active')
    for number, state, claims in leases:
        timing = 'until 19:28 (1h57m left)' if state == 'granted' else '#1 in queue, predicted start 19:00, needs 1h'
        lines += [f'  {number}  {state:<8} {"some-project/dev":<32} {claims:<28} {timing}',
                  f'{"":14}note: a note that says llm={mt.ALIAS} and llm={OTHER_C0}']
    return '\n'.join(lines) + '\n'


MINE = ('aaaaaaaa01', 'granted', f'llm={mt.ALIAS}')


class LeaseTests(unittest.TestCase):
    def test_the_models_each_lease_names_are_read_from_the_lease_lines_only(self):
        self.assertEqual(t.leases(status(MINE, ('bbbbbbbb02', 'queued', f'llm={OTHER_C0} cpu:8'),
                                         ('cccccccc03', 'granted', 'gpu.a2000#4:6GB'))),
                         {'aaaaaaaa01': ('granted', {mt.ALIAS}), 'bbbbbbbb02': ('queued', {OTHER_C0}),
                          'cccccccc03': ('granted', set())})
        self.assertEqual(t.leases(status()), {})

    def test_an_unreadable_status_is_none(self):
        for text in (None, '', 'gq: broker unreachable', status(MINE, count=2), status(MINE, count=0),
                     status(MINE).replace('granted ', 'revoking')):
            self.assertIsNone(t.leases(text))

    def test_a_failing_or_missing_gq_gives_no_text(self):
        for name in ('/bin/false', '/nonexistent/gq'):
            with mock.patch.object(t, 'GQ', name):
                self.assertIsNone(t._gq_status())
        with mock.patch.object(t, 'GQ', '/bin/echo'):
            self.assertEqual(t._gq_status(), 'status\n')


class FakeReader:
    """A cloud reader that answers every item asked; ``script`` holds replies or failures (kind, fields) first."""
    def __init__(self, test, provider):
        self.test, self.provider, self.last_failure_meta, self.last_reply_meta = test, provider, None, None

    def __call__(self, prompt, temperature=None):
        assert temperature == 0
        self.test.clouds.append((self.provider, prompt))
        self.last_failure_meta = None
        if self.test.cloud_script:
            got = self.test.cloud_script.pop(0)
            if isinstance(got, dict):
                self.last_failure_meta = got
                raise tp.TrialProviderError('failed', retryable=got.get('http_status') not in (401, 403))
            return got
        return self.test.reply('M' if self.provider == 'minimax' else 'D', prompt)


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files, with a loopback endpoint whose card holds what the last
    request loaded, invented ``gq status`` text and fake cloud readers. Three of the four documents in the pool are
    drawn. They are made alike, so the counts do not hang on the draw: a usual section of 12 sentences, a short one of
    3, one of 11 in two paragraphs and a long one of 42."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv37', self.root/'move_reports.json'
        self.sections, self.views = {}, {}
        for doc in ('da', 'db', 'dc', 'dd', 'tiny', 'huge'):
            make = [(12, 3), (3, 1), (11, 2), (42, 4)]
            make = dict(tiny=[(3, 1)], huge=[(90, 4)]).get(doc, make)
            for i, (n, p) in enumerate(make):
                text = [f'Kettle {doc} {i} thing {k}.' for k in range(n)]
                cuts = np.array_split(np.arange(n), p)
                self.sections[doc, f's{i}'] = section(n, p, index=i)
                paragraphs = [dict(text=' '.join(text[k] for k in c) + ' Unframed.', frame=[text[k] for k in c])
                              for c in cuts]
                self.views[doc, f's{i}'] = dict(heading='Glazes', paragraphs=paragraphs)
        paths = {k: self.root/k for k in ('frame.jsonl', 'inventory')}
        paths['frame.jsonl'].write_text('{}')
        paths['inventory'].write_text(json.dumps(INVENTORY))
        self.rendered = mi.render_inventory(INVENTORY)
        rec = {'inputs': {k: dict(path=str(p), sha256=mz.ec.sha256(p)) for k, p in paths.items()}}
        for name, value in (('zones2-r313/freeze.json', {}), ('mv32-r313/results.json', dict(number=2))):
            (self.root/'moves'/name).parent.mkdir(parents=True)
            (self.root/'moves'/name).write_text(json.dumps(value))
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(mz, '_stage_setup', return_value=(rec, dict(record_sha256='fixture'), self.sections, paths))
        patch(mz, 'section_views', side_effect=lambda root, record, sections, keys: {k: self.views[k] for k in keys})
        patch(t, 'MV32_SHA256', mz.ec.sha256(self.root/'moves/mv32-r313/results.json'))
        patch(t, 'SIZE', (60, 80))
        patch(t, 'DRAWN', 3)
        of = lambda sections, sentences: dict(sections=sections, sentences=sentences, documents=3)
        patch(t, 'POPULATION', dict(mapped=6, pool=4, all=of(12, 204), usual=of(3, 36), outside=of(9, 168),
                                    long=of(3, 126), short=of(3, 9), few=of(3, 33)))
        patch(t, 'JOBS', dict(L1=48, L2=48, L3=48, M=48, D=30))
        self.merged = patch(t.ml.ms, 'on_main', return_value=True)
        self.clouds, self.cloud_script, self.cloud_label = [], [], self.label
        self.factory = patch(tp, 'cloud_model', side_effect=lambda provider, **k: FakeReader(self, provider))
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='aaaaaaaa01'))
        self.leases = [MINE]
        self.status = patch(t, '_gq_status', side_effect=lambda: status(*self.leases))
        self.server = self.enterContext(FakeServer())
        patch(mt, 'BASE', self.server.base)
        self.card, self.script = [(GLIMMER, 'ready')], []
        self.server.route('GET', '/v1/models', models(mt.ALIAS, GLIMMER, OTHER_C0))
        self.server.route('GET', '/running', lambda srv, req: running_many(*self.card, (ON_C2, 'ready'))(srv, req))
        self.server.route('POST', '/v1/chat/completions', self.answer)

    @staticmethod
    def label(r, doc, i, k):
        return MOVES[(ord(doc[1]) + i + k + (r == 'D' and k == 7) + (r == 'M' and k == 3)) % 3]

    @staticmethod
    def asked(prompt):
        return [(int(n), doc, int(i), int(k)) for n, doc, i, k in re.findall(
            r'^(\d+)\. SENTENCE: Kettle (\w+) (\d+) thing (\d+)\.$', prompt, re.M)]

    def reply(self, r, prompt):
        return '\n'.join(f'{n}: {self.label(r, doc, i, k)}' for n, doc, i, k in self.asked(prompt))

    def answer(self, srv, req):
        got = self.script.pop(0) if self.script else None
        if isinstance(got, int):
            return got, {}, {}
        self.card = [(mt.ALIAS, 'ready')]
        got = self.reply('L', req['body']['messages'][0]['content']) if got is None else got
        return 200, {'choices': [{'message': {'content': got}, 'finish_reason': 'stop'}]}, {}

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_reports', alias=mt.ALIAS, opt_in='MV-37 under D-085 and D-019', confirmed_by='fixture',
            threshold='test', metric='test', confirmed_at='2026-12-13T00:00:00Z',
            freeze_sha256=mz.ec.sha256(self.out/'freeze.json'), module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, *stages):
        for stage in stages:
            got = t.run(stage, self.root, self.out, self.root)
        return got

    def journal(self, bucket, *arms):
        path = self.out/f'requests-{bucket}.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if not arms or r['arm'] in arms]

    def sent(self, bucket, *arms):
        return [(e['arm'], e['job']) for e in self.journal(bucket, *arms) if e['event'] == 'sent']

    def unload(self):
        self.card = []

    def local(self):
        """The local stages as step 2 runs them."""
        self.stage('smoke local')
        self.unload()
        self.stage('local 1')
        self.unload()
        return self.stage('local 3')

    # --- freeze

    def test_freeze_holds_the_plan_and_no_text_and_sends_nothing(self):
        frozen = self.prepare()
        self.assertEqual((frozen['row'], frozen['population']), ('MV-37', t.POPULATION))
        self.assertEqual(frozen['jobs'], dict(smoke_L=1, smoke_M=1, smoke_D=1) | t.JOBS)
        self.assertEqual(frozen['first_requests'], dict(local=144, cloud=78))
        self.assertEqual((frozen['caps'], frozen['attempts'], frozen['draws'], frozen['seeds']),
                         (dict(local=3300, cloud=1750), 3, 2000, dict(draw=37001, interval=37002)))
        self.assertEqual(frozen['bars'], dict(unanswered=.10, kappa=.40, gap=-.15, answered=.90, same=.90))
        self.assertEqual(frozen['local'], dict(base=self.server.base, alias='c0.qwen4-35b-a3b-iq4', timeout=900,
                                               max_tokens=16384, temperature=0, presence_penalty=0))
        self.assertEqual({p: s['model'] for p, s in frozen['cloud'].items()},
                         dict(minimax='MiniMax-M3', deepseek='deepseek-v4-flash'))
        self.assertEqual(frozen['cloud']['minimax']['extra_body'], dict(thinking=dict(type='disabled')))
        self.assertEqual(frozen['chunks'], dict(L=5, M=5, D=10))
        self.assertEqual(frozen['module_sha256'], mz.ec.sha256(t.__file__))
        self.assertLessEqual({'move_line.py', 'moves_targets.py', 'move_segments.py',
                              'trial_provider.py', 'zone_reader_local.py'}, set(frozen['reused_sha256']))
        pool = ['da', 'db', 'dc', 'dd']
        docs = [pool[i] for i in np.random.default_rng(37001).choice(4, 3, replace=False)]
        self.assertEqual([tuple(s['section']) for s in frozen['sections']],
                         [(d, f's{i}') for d in docs for i in range(4)])
        self.assertEqual([s['kind'] for s in frozen['sections'][:4]], ['usual', 'short', 'few', 'long'])
        whole = [mt.Job(None, None, mt._prompt(self.views[d, f's{i}'], c, self.rendered, 'L')) for d in docs
                 for i, n in enumerate((12, 3, 11, 42)) for c in mz.chunks(n, 5)]
        for arm in ('L1', 'L2', 'L3', 'M'):
            self.assertEqual(frozen['prompts_sha256'][arm], mt._digest(whole))
        self.assertNotEqual(frozen['prompts_sha256']['D'], mt._digest(whole))
        self.assertEqual(frozen['words']['as_sent']['M'], sum(len(j.prompt.split()) for j in whole))
        self.assertEqual(frozen['words']['longest']['L'], max(len(j.prompt.split()) for j in whole))
        for word in ('Kettle', 'Glazes', 'thing', 'Unframed'):
            self.assertNotIn(word, (self.out/'freeze.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)
        self.assertFalse(self.server.srv.requests)
        self.factory.assert_not_called()
        self.status.assert_not_called()

    def test_freeze_stops_on_another_count_or_if_mv32_did_not_read_2(self):
        for name, value in (('POPULATION', t.POPULATION | dict(mapped=7)), ('POPULATION', t.POPULATION | dict(pool=5)),
                            ('POPULATION', t.POPULATION | dict(few=dict(sections=3, sentences=34, documents=3))),
                            *(('JOBS', t.JOBS | {arm: 47}) for arm in ('L1', 'M', 'D'))):
            with self.subTest(name, **value), mock.patch.object(t, name, value), \
                    self.assertRaisesRegex(SystemExit, 'counts'):
                t.freeze(self.root, self.out)
        path = self.root/'moves/mv32-r313/results.json'
        for number in (1, 3, 4):
            path.write_text(json.dumps(dict(number=number)))
            with self.assertRaisesRegex(SystemExit, 'MV-32 results.json differs'):
                t.freeze(self.root, self.out)
            with mock.patch.object(t, 'MV32_SHA256', mz.ec.sha256(path)), self.assertRaisesRegex(SystemExit, 'MV-32'):
                t.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_a_view_that_lost_a_sentence_stops_the_freeze(self):
        for doc in ('da', 'db'):  # one of them is drawn, whatever the draw
            self.views[doc, 's0']['paragraphs'][0]['frame'].pop()
        with self.assertRaisesRegex(SystemExit, 'number of sentences'):
            t.freeze(self.root, self.out)

    # --- refusals

    def test_every_stage_refuses_without_the_record_on_main_the_freeze_or_this_module(self):
        self.prepare()
        for stage in (*t.STAGES, 'read'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'move_reports'):
                self.stage(stage)
            for wrong in (dict(opt_in='D-085'), dict(opt_in='D-019'), dict(alias='c0.other'), dict(freeze_sha256='x'),
                          dict(module_sha256='x'), dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.subTest(stage, **wrong), self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.assert_called_with(self.record)
            self.merged.return_value = True
            with mock.patch.object(t, 'DRAWS', 10), self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
        self.assertFalse(self.server.srv.requests)
        self.assertFalse(self.clouds)
        self.assertFalse(list(self.out.glob('requests*')))

    def test_local_stages_need_a_granted_lease_on_l_and_the_cloud_needs_none(self):
        self.prepare()
        for name in ('', ' '):
            with mock.patch.dict(os.environ, GQ_LEASE=name):
                for stage in ('smoke local', 'local 1', 'local 3'):
                    with self.assertRaisesRegex(SystemExit, 'lease'):
                        self.stage(stage)
        for leases in ([], [('aaaaaaaa01', 'queued', f'llm={mt.ALIAS}')], [('aaaaaaaa01', 'granted', 'cpu:8')]):
            self.leases = leases
            with self.subTest(leases=leases), self.assertRaisesRegex(SystemExit, 'lease'):
                self.stage('smoke local')
        self.assertFalse(self.server.chats)
        with mock.patch.dict(os.environ, GQ_LEASE=''):
            self.assertTrue(self.stage('smoke cloud')['complete'])

    def test_nothing_local_is_sent_while_another_lease_names_l_or_the_status_is_unreadable(self):
        self.prepare()
        self.stage('smoke local')
        self.unload()
        before = len(self.server.chats)
        for state in ('granted', 'queued'):
            self.leases = [MINE, ('bbbbbbbb02', state, f'cpu:4 llm={mt.ALIAS}')]
            with self.subTest(state), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('local 1')
        self.leases = [MINE]
        for text in (None, 'gq: broker unreachable', status(MINE, count=3)):
            self.status.side_effect = lambda: text
            with self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('local 1')
        self.assertEqual((len(self.server.chats), self.sent('local', 'L1')), (before, []))
        # A lease that appears in mid-pass stops the pass before its next request, with L loaded too.
        calls = []
        self.status.side_effect = lambda: calls.append(0) or status(
            MINE, *([('bbbbbbbb02', 'granted', f'llm={mt.ALIAS}')] if len(calls) > 3 else []))
        with self.assertRaisesRegex(SystemExit, '^waiting'):
            self.stage('local 1')
        self.assertEqual(len(self.sent('local', 'L1')), 3)

    def test_the_card_rule_loads_over_an_unleased_model_on_c0_and_never_over_a_leased_one(self):
        self.prepare()
        for card, leases in (([(OTHER_C0, 'ready')], [(('bbbbbbbb02', 'granted', f'llm={OTHER_C0}'))]),
                             ([(OTHER_C0, 'ready')], [(('bbbbbbbb02', 'queued', f'llm={OTHER_C0}'))]),
                             ([(GLIMMER, 'ready')], [(('bbbbbbbb02', 'granted', f'llm={GLIMMER}'))]),
                             ([('both-cards', 'ready')], []), ([(mt.ALIAS, 'starting')], []),
                             ([(mt.ALIAS, 'stopping')], [])):
            self.card, self.leases = card, [MINE, *leases]
            with self.subTest(card=card, leases=leases), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('smoke local')
        self.leases = [MINE, ('dddddddd04', 'granted', f'llm={ON_C2}')]
        self.server.route('GET', '/v1/models', models(GLIMMER))
        with self.assertRaisesRegex(SystemExit, '^waiting'):
            self.stage('smoke local')
        self.assertFalse(self.server.chats)
        self.assertFalse(self.journal('local'))
        self.server.route('GET', '/v1/models', models(mt.ALIAS))
        self.card = [(OTHER_C0, 'ready')]
        self.assertTrue(self.stage('smoke local')['complete'])
        self.assertEqual([(e['load'], e['listing']) for e in self.journal('local')], [(1, 'not loaded')] * 2)

    # --- loads

    def test_passes_1_and_3_open_new_loads_and_every_line_carries_the_number_and_the_listing(self):
        self.prepare()
        self.assertTrue(self.local()['complete'])
        loads = {arm: {e['load'] for e in self.journal('local', arm)} for arm in ('smoke_L', *PASSES)}
        self.assertEqual(loads, dict(smoke_L={1}, L1={2}, L2={2}, L3={3}))
        for arm in PASSES:
            log = self.journal('local', arm)
            fresh = [e['listing'] != 'loaded' for e in log]
            self.assertEqual(fresh, [arm != 'L2'] * 2 + [False] * (len(log) - 2))
        self.assertEqual({e['lease_id'] for e in self.journal('local')}, {'aaaaaaaa01'})

    def test_pass_1_is_refused_on_a_loaded_model_and_pass_3_in_the_load_of_pass_1_or_2(self):
        self.prepare()
        self.stage('smoke local')  # L stays loaded: nobody unloaded it
        with self.assertRaisesRegex(SystemExit, 'refused.*new load'):
            self.stage('local 1')
        self.assertFalse(self.sent('local', *PASSES))
        self.unload()
        with self.assertRaisesRegex(SystemExit, 'pass 3 is not sent'):
            self.stage('local 3')
        self.stage('local 1')
        with self.assertRaisesRegex(SystemExit, 'refused.*new load'):
            self.stage('local 3')
        self.assertFalse(self.sent('local', 'L3'))
        self.unload()
        self.assertTrue(self.stage('local 3')['complete'])

    def test_an_unreadable_listing_stops_as_waiting_and_counts_no_load(self):
        self.prepare()
        self.stage('smoke local')
        self.unload()
        good = self.server.srv.routes['GET', '/running']
        calls = []

        def unreadable_at_third(srv, req):
            calls.append(0)
            return (200, {'running': 'no'}, {}) if len(calls) == 3 else good(srv, req)
        self.server.route('GET', '/running', unreadable_at_third)
        with self.assertRaisesRegex(SystemExit, '^waiting.*unreadable'):
            self.stage('local 1')
        self.assertEqual(len(self.sent('local', 'L1')), 2)
        self.assertTrue(self.stage('local 1')['complete'])  # L still loaded: in mid-pass it goes on, same load
        self.assertEqual({e['load'] for e in self.journal('local', 'L1', 'L2')}, {2})

    def test_a_pass_resumed_in_mid_pass_goes_on_in_a_new_load_with_its_own_number(self):
        self.prepare()
        self.stage('smoke local')
        self.unload()
        ok = '\n'.join(f'{i}. report' for i in range(1, 6))
        self.script = [ok, 'no', 500]
        with self.assertRaisesRegex(SystemExit, '^waiting'):
            self.stage('local 1')
        self.assertEqual([(e['event'], e['job'], e['attempt']) for e in self.journal('local', 'L1')],
                         [('sent', 0, 1), ('outcome', 0, 1), ('sent', 1, 1), ('attempt', 1, 1), ('sent', 1, 2),
                          ('lost', 1, 2)])
        self.assertEqual(self.journal('local')[-1]['why'], 'http 500')
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')
        self.card = [(GLIMMER, 'ready')]
        self.stage('local 1')
        self.unload()
        self.stage('local 3')
        outcomes = {e['job']: e['load'] for e in self.journal('local', 'L1') if e['event'] == 'outcome'}
        self.assertEqual((outcomes[0], outcomes[1], outcomes[47]), (2, 3, 3))
        self.assertEqual({e['load'] for e in self.journal('local', 'L3')}, {4})
        self.assertEqual(sum(e['event'] == 'outcome' for e in self.journal('local', 'L1')), 48)
        self.assertEqual(self.sent('local', 'L1').count(('L1', 0)), 1)

    # --- sending

    def test_each_smoke_is_one_request_with_that_readers_longest_prompt_and_its_passes_wait_for_it(self):
        self.prepare()
        for stage, why in (('local 1', 'smoke'), ('cloud', 'smoke')):
            with self.assertRaisesRegex(SystemExit, why):
                self.stage(stage)
        self.stage('smoke local', 'smoke local', 'smoke cloud', 'smoke cloud')
        self.assertEqual((self.sent('local'), self.sent('cloud')), ([('smoke_L', 0)], [('smoke_M', 0), ('smoke_D', 0)]))
        self.assertEqual([p for p, _ in self.clouds], ['minimax', 'deepseek'])
        plan = t._build(self.root)
        longest = lambda arm: max((plan.prompt(arm, i) for i in range(len(plan.jobs[arm]))),
                                  key=lambda p: len(p.split()))
        self.assertEqual(self.server.chats[0]['body']['messages'][0]['content'], longest('L1'))
        self.assertEqual([p for _, p in self.clouds], [longest('M'), longest('D')])

    def test_a_smoke_without_a_full_answer_or_a_reply_is_not_sent_again(self):
        self.prepare()
        for name, script in (('a', ['1. report']), ('b', [500])):
            self.out = self.root/f'moves/mv37-{name}'
            self.prepare()
            self.script = list(script)
            with self.assertRaises(SystemExit):
                self.stage('smoke local')
            for stage in ('smoke local', 'local 1'):
                with self.assertRaisesRegex(SystemExit, 'smoke'):
                    self.stage(stage)
            self.assertEqual(self.sent('local'), [('smoke_L', 0)])
        for name, script in (('c', ['1. report']), ('d', [dict(kind='timeout')]), ('e', [dict(kind='length')])):
            self.out = self.root/f'moves/mv37-{name}'
            self.prepare()
            self.cloud_script = list(script)
            with self.assertRaises(SystemExit):
                self.stage('smoke cloud')
            for stage in ('smoke cloud', 'cloud'):
                with self.assertRaisesRegex(SystemExit, 'smoke'):
                    self.stage(stage)
            self.assertEqual(self.sent('cloud'), [('smoke_M', 0)])

    def test_a_refusal_for_length_stops_the_readers_stages_for_the_planner(self):
        for code in (400, 413):
            self.out = self.root/f'moves/mv37-{code}'
            self.prepare()
            self.card = []
            self.stage('smoke local', 'smoke cloud')
            self.unload()
            self.script, self.cloud_script = [code], [dict(kind='http_status', http_status=code)]
            for stage, bucket in (('local 1', 'local'), ('cloud', 'cloud')):
                for _ in range(2):  # a second start sends nothing
                    with self.assertRaisesRegex(SystemExit, '^stopped.*length.*planner'):
                        self.stage(stage)
                self.assertEqual([e['event'] for e in self.journal(bucket)][-2:], ['sent', 'refused'])
                self.assertEqual(self.journal(bucket)[-1]['why'], f'http {code}')

    def test_every_other_cloud_error_waits_and_a_credential_refuses(self):
        self.prepare()
        self.stage('smoke cloud')
        for meta, why in ((dict(kind='timeout'), '^waiting.*timeout'), (dict(kind='no_choices', provider_code=1002),
                                                                        '^waiting.*1002'),
                          (dict(kind='http_status', http_status=429), '^waiting.*429'),
                          (dict(kind='http_status', http_status=401), '^refused.*credential')):
            self.cloud_script = [meta]
            with self.subTest(meta), self.assertRaisesRegex(SystemExit, why):
                self.stage('cloud')
        self.assertEqual(self.sent('cloud', 'M'), [('M', 0)] * 4)
        self.assertEqual({e['attempt'] for e in self.journal('cloud', 'M')}, {1})  # a loss uses no attempt
        self.factory.side_effect = tp.TrialProviderError('missing credential')
        with self.assertRaisesRegex(SystemExit, '^refused.*credential'):
            self.stage('cloud')
        self.assertEqual(len(self.sent('cloud', 'M')), 4)

    def test_the_cloud_pass_asks_both_readers_once_about_every_section_and_no_finished_job_again(self):
        self.prepare()
        self.stage('smoke cloud')
        self.cloud_script = ['1. report', dict(kind='length'), 'no']  # three replies without a full answer
        self.assertTrue(self.stage('cloud')['complete'])
        first = [e for e in self.journal('cloud', 'M') if e['job'] == 0]
        self.assertEqual([e['event'] for e in first], ['sent', 'attempt', 'sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual((first[-1]['labels'], first[3]['cut']), ([None] * 5, True))
        for e in self.journal('cloud'):
            self.assertFalse({'load', 'listing', 'lease_id'} & set(e))
        self.assertEqual([self.asked(p)[0][2:] for _, p in self.clouds[5:8]], [(0, 5), (0, 10), (1, 0)])
        self.assertEqual({p for p, _ in self.clouds[2:52]}, {'minimax'})
        self.assertEqual({p for p, _ in self.clouds[52:]}, {'deepseek'})
        self.assertEqual(self.factory.call_args_list[0], mock.call('minimax', **mz.SETTINGS_2['minimax']))
        before = len(self.clouds)
        self.assertTrue(self.stage('cloud')['complete'])
        self.assertEqual((before, len(self.clouds)), (2 + 48 + 2 + 30, before))

    def test_a_line_outside_the_items_asked_for_is_no_answer(self):
        self.prepare()
        self.stage('smoke local')
        self.unload()
        lines = lambda numbers: '\n'.join(f'{i}. report' for i in numbers)
        self.script = [lines(range(1, 7)), lines(range(6)), lines(range(1, 6)) + '\n9. report']
        self.stage('local 1')
        last = [e for e in self.journal('local', 'L1') if e['job'] == 0][-1]
        self.assertEqual((last['event'], last['attempt'], last['labels']), ('outcome', 3, [None] * 5))

    def test_the_three_passes_send_the_same_prompts_in_the_same_order(self):
        self.prepare()
        self.local()
        prompts = [r['body']['messages'][0]['content'] for r in self.server.chats[1:]]
        self.assertEqual(prompts[:48], prompts[48:96])
        self.assertEqual(prompts[:48], prompts[96:])
        before = len(self.server.chats)
        self.assertTrue(self.stage('local 1', 'local 3')['complete'])
        self.assertEqual(len(self.server.chats), before)

    def test_a_reached_cap_smokes_included_decides_no_reading(self):
        with mock.patch.object(t, 'CAPS', dict(local=10, cloud=12)):
            self.prepare()
            self.stage('smoke local', 'smoke cloud')
            self.unload()
            for stage, bucket, cap in (('local 1', 'local', 10), ('cloud', 'cloud', 12)):
                for _ in range(2):
                    got = self.stage(stage)
                    self.assertEqual((got['complete'], len(self.sent(bucket))), (False, cap))
                    self.assertIn('cap; planner decision', got['stop'])
            with self.assertRaisesRegex(SystemExit, 'no outcome'):
                self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_the_two_journals_have_a_lock_each_and_read_takes_both(self):
        self.prepare()
        with t._locked(self.out, 'local'):
            with self.assertRaisesRegex(SystemExit, 'another run'):
                self.stage('smoke local')
            with self.assertRaisesRegex(SystemExit, 'another run'):
                self.stage('read')
            self.assertTrue(self.stage('smoke cloud')['complete'])
        with t._locked(self.out, 'cloud'):
            with self.assertRaisesRegex(SystemExit, 'another run'):
                self.stage('cloud')
            self.assertTrue(self.stage('smoke local')['complete'])

    def test_a_journal_of_another_freeze_or_a_torn_line_is_refused(self):
        self.prepare()
        self.stage('smoke cloud')
        path = self.out/'requests-cloud.jsonl'
        whole = path.read_text()
        for text, why in ((whole.replace(mz.ec.sha256(self.out/'freeze.json'), 'x'), 'another freeze'),
                          (whole[:-1], 'incomplete')):
            path.write_text(text)
            with self.assertRaisesRegex(SystemExit, why):
                self.stage('cloud')

    def test_the_module_never_unloads_a_model(self):
        self.prepare()
        self.local()
        self.assertEqual({r['path'] for r in self.server.srv.requests},
                         {'/v1/models', '/running', '/v1/chat/completions'})
        self.assertNotIn('models/unload', Path(t.__file__).read_text())

    # --- reading

    def test_every_label_and_load_lands_on_its_sentence_and_one_read(self):
        frozen = self.prepare()
        self.local()
        self.stage('smoke cloud', 'cloud')
        with mock.patch.object(t, 'summarize', side_effect=t.summarize) as read:
            got = self.stage('read')
        rows = read.call_args.args[0]
        self.assertEqual([(r['section'], r['pos']) for r in rows],
                         [(tuple(s['section']), k) for s in frozen['sections'] for k in range(s['sentences'])])
        for r in rows:
            doc, i = r['section'][0], int(r['section'][1][1:])
            self.assertEqual((r['doc'], r['size'], r['loads']), (doc, (12, 3, 11, 42)[i], dict(L1=2, L2=2, L3=3)))
            self.assertEqual(r['kind'], ('usual', 'short', 'few', 'long')[i])
            for reader in READERS:
                self.assertEqual(r[reader], self.label(reader[0], doc, i, r['pos']))
        self.assertEqual((got['row'], got['A']['number'], got['B']['letter'], got['freeze_sha256']),
                         ('MV-37', 2, 'a', mz.ec.sha256(self.out/'freeze.json')))
        self.assertIn('D-023', got['order'])
        self.assertEqual(got, json.loads((self.out/'results.json').read_text()))
        self.assertEqual(got['counts']['D'], dict(requests=30, replies=30, failed_jobs=0, length_cuts=0, lost=0))
        self.assertEqual(got['loads'], dict(smoke_L=[1], L1=[2], L2=[2], L3=[3]))
        self.assertEqual(got['lease_ids'], ['aaaaaaaa01'])
        self.assertEqual(set(got['seconds']), set(READERS))
        self.assertEqual(len(got['seconds']['L3']['that loaded the model']), 1)
        self.assertEqual(sum(d['requests'] for d in got['seconds']['M']['per document']), 48)
        text = (self.out/'results.json').read_text()
        for word in ('Kettle', '"da"', '"db"', '"dc"', '"dd"'):
            self.assertNotIn(word, text)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')


class ModuleTests(unittest.TestCase):
    def test_the_rows_constants(self):
        of = lambda sections, sentences, documents: dict(sections=sections, sentences=sentences, documents=documents)
        self.assertEqual(t.POPULATION, dict(
            mapped=65, pool=32, all=of(181, 4014, 16), usual=of(79, 1835, 13), outside=of(102, 2179, 16),
            long=of(24, 1766, 13), short=of(69, 303, 12), few=of(9, 110, 5)))
        self.assertEqual((t.SIZE, t.DRAWN), ((100, 400), 16))
        self.assertEqual(t.JOBS, dict(L1=879, L2=879, L3=879, M=879, D=488))
        self.assertEqual((t.CAPS, t.SEEDS, t.DRAWS), (dict(local=3300, cloud=1750), dict(draw=37001, interval=37002),
                                                      2000))
        note = (Path(t.__file__).parents[1]/'docs/discovery/move-local-r313.md').read_text()
        self.assertRegex(note, rf'(?m)^results\.json +{t.MV32_SHA256}$')

    def test_the_pinned_modules_keep_their_own_settings(self):
        self.assertEqual((mt.CAPS, t.ml.CAPS, t.ml.GATE), (dict(cloud=600, local=450, control=450), dict(cloud=1400),
                                                           'move_line'))

    def test_command_line(self):
        for argv, stage in ((['smoke', 'local'], 'smoke local'), (['smoke', 'cloud'], 'smoke cloud'),
                            (['local', '1'], 'local 1'), (['local', '3'], 'local 3'), (['cloud'], 'cloud')):
            with mock.patch.object(t, 'run', return_value=dict(complete=False, stop='cap')) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(t.main(argv), 2)
            self.assertEqual(run.call_args.args[0], stage)
        for argv in ([], ['local'], ['local', '2'], ['smoke'], ['control']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(argv)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_and_the_rule_in_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['alias'], record['lease_claim']), (mt.ALIAS, f'llm={mt.ALIAS}'))
        for text in ('D-085', 'D-019'):
            self.assertIn(text, record['opt_in'])
        for reading in (*t.READINGS_A, *t.READINGS_B.values(), t.QUALIFIER):
            self.assertIn(reading, record['threshold'])
        for leads in (*t.LEADS_TO_A, *t.LEADS_TO_B.values()):
            self.assertIn(leads, record['consequences'])
        row = (Path(t.__file__).parents[1]/'docs/todo-09-corpus.md').read_text()
        for field in ('population', 'readers_and_passes', 'metric', 'threshold', 'bars_rule', 'consequences', 'beside',
                      'limits', 'caps_and_card', 'order', 'known_before_freeze'):
            self.assertIn(record[field], row, field)
        self.assertEqual((record['caps'], record['seeds'], record['draws'], record['counts'], record['jobs']),
                         (t.CAPS, t.SEEDS, t.DRAWS, t.POPULATION, t.JOBS))


if __name__ == '__main__':
    unittest.main()
