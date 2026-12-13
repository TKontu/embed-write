"""MV-26 on invented sections, planted vectors and labels, and fake readers; no request leaves the process."""
import contextlib
from collections import Counter
import io
from itertools import permutations
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_segments as t
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp

NAN = float('nan')
ON_MAIN = t.on_main  # the stage tests patch it
INVENTORY = dict(moves=[dict(name=m, definition='x', **{'not': 'y'}) for m in mw.MOVES], other='Other',
                 procedure=['Which?'])


def along(*topics):
    """One vector per sentence; neighbours of one topic score 0, of two topics 1."""
    return [np.eye(6)[k] * (1 + k) for k in topics]


class DrawTests(unittest.TestCase):
    def test_the_population_leaves_out_spent_mv20_and_sq06_sections_and_their_neighbours(self):
        section = lambda n=12, paragraphs=3: dict(sentences=list(range(n)), paragraphs=list(range(paragraphs)))
        sections = {('d', str(i)): section() for i in range(6)} | {
            ('e', 'short'): section(9), ('e', 'long'): section(41), ('e', 'two'): section(paragraphs=2),
            ('e', 'least'): section(10), ('e', 'most'): section(40)}
        sq06 = [dict(section=['d', '2'], neighbour=['d', '1'])]
        got = t.pool(sections, spent={('d', '0')}, mv20=[('d', '5')], sq06=sq06)
        self.assertEqual(got, {'d': [('d', '3'), ('d', '4')], 'e': [('e', 'least'), ('e', 'most')]})

    def test_three_sections_a_document_in_the_order_of_one_generator(self):
        pool = {'z': [('z', i) for i in range(5)], 'a': [('a', i) for i in range(7)], 'm': [('m', 0), ('m', 1)]}
        rng, want = np.random.default_rng(26001), []
        for doc, n in (('a', 7), ('m', 2), ('z', 5)):
            want += [(doc, int(i)) for i in rng.permutation(n)[:3]]
        self.assertEqual(t.draw(pool), want)
        self.assertEqual(len(want), 8)


class CutTests(unittest.TestCase):
    def test_a_gap_is_cut_only_above_the_threshold(self):
        vectors = along(0, 0, 1, 2, 2)
        self.assertEqual(t.window_lengths(vectors, .5), (2, 1, 2))
        self.assertEqual(t.window_lengths(vectors, 1.), (5,))  # equal to T is not above it
        self.assertEqual(t.window_lengths(vectors, -.1), (1,) * 5)
        self.assertEqual(t.window_lengths(along(3), .5), (1,))

    def test_the_score_is_mv24s_for_two_neighbouring_sentences(self):
        vectors = list(np.random.default_rng(1).normal(size=(6, 8)))
        units = mw.unit(vectors)
        scores = [mw.score(units, c, 1) for c in range(1, 6)]
        at = float(np.median(scores))
        want, start = [], 0
        for c, s in enumerate(scores, 1):
            if s > at:
                want.append(c - start)
                start = c
        self.assertEqual(t.window_lengths(vectors, at), (*want, 6 - start))

    def test_threshold_is_the_quantile_of_mv24s_used_gaps_and_another_value_stops(self):
        values = list(np.random.default_rng(2).random(317))
        counted = dict(used=317, change=164)
        with mock.patch.object(mw, 'stored', return_value=dict(sections='s')), \
                mock.patch.object(mw, 'counts', return_value=counted), \
                mock.patch.object(mw, 'check_counts') as checked, mock.patch.object(mw, 'vectors_of'), \
                mock.patch.object(mw, 'scores', return_value={1: values, 3: [9.] * 317}):
            want = float(np.quantile(values, 1 - 164 / 317))
            with mock.patch.object(t, 'THRESHOLD', round(want, 6)):
                self.assertEqual(t.threshold(), want)
            checked.assert_called_once_with(counted)
            with self.assertRaisesRegex(SystemExit, 'threshold'):
                t.threshold()
        self.assertEqual(t.THRESHOLD, .799251)

    def test_orders_are_every_distinct_order_once_and_sorted(self):
        for lengths in ((2, 1), (1, 1, 2), (2, 1, 3, 1), (2, 2, 2), (1, 2, 1, 2, 3)):
            with self.subTest(lengths):
                self.assertEqual(list(t.orders(lengths)), sorted(set(permutations(lengths))))

    def test_random_cuts_follow_the_row_and_are_never_the_window_cuts(self):
        seen, mine, theirs = Counter(), np.random.default_rng(26002), np.random.default_rng(26002)
        for _ in range(600):
            got = t.random_lengths((2, 1, 1, 3), mine)
            options = sorted(set(permutations((2, 1, 1, 3))) - {(2, 1, 1, 3)})
            self.assertEqual(got, options[theirs.integers(len(options))])
            seen[got] += 1
        self.assertEqual(set(seen), set(options))
        self.assertNotIn((2, 1, 1, 3), seen)
        self.assertEqual(t.random_lengths((1, 2), mine), (2, 1))  # one other order is left

    def test_paragraphs_with_equal_lengths_are_left_out_and_draw_nothing(self):
        # (2, 1, 2), then (1, 1, 1), then one segment of two, then (1, 2).
        vectors = along(0, 0, 1, 2, 2, 0, 1, 2, 4, 4, 5, 3, 3)
        rng = mock.Mock(wraps=np.random.default_rng(3))
        got = t.cut_section([5, 3, 2, 3], vectors, .5, rng)
        self.assertEqual([(p['start'], p['window']) for p in got], [(0, [2, 1, 2]), (10, [1, 2])])
        self.assertEqual(rng.integers.call_count, 2)
        for p in got:
            self.assertEqual(sorted(p['random']), sorted(p['window']))
            self.assertNotEqual(p['random'], p['window'])
        self.assertEqual(t.cut_section([3, 2], vectors[5:10], .5, rng), [])
        self.assertEqual(rng.integers.call_count, 2)


def view(*frames):
    return dict(heading='Glazes', paragraphs=[dict(text=' '.join(f) + ' Unframed.', frame=list(f)) for f in frames])


class ItemTests(unittest.TestCase):
    paragraphs = [dict(start=0, window=[2, 1], random=[1, 2]), dict(start=5, window=[1, 2], random=[2, 1])]
    texts = ['A  runs.', 'B $\\\\%$ C.', 'D\nsits.', 'E.', 'F.', 'G.', 'H.', 'I.']

    def test_an_item_is_its_sentences_each_normed_once_and_joined_by_one_space(self):
        of = lambda arm: t.items_of(self.texts, self.paragraphs, arm)
        self.assertEqual(of('W'), ['A runs. B $\\%$ C.', 'D sits.', 'G.', 'H. I.'])
        self.assertEqual(of('R'), ['A runs.', 'B $\\%$ C. D sits.', 'G. H.', 'I.'])
        self.assertEqual(of('S'), ['A runs.', 'B $\\%$ C.', 'D sits.', 'G.', 'H.', 'I.'])

    def test_the_prompt_is_mv20s_with_one_line_more(self):
        shown = view(self.texts[:3], self.texts[3:5], self.texts[5:])
        rendered = mi.render_inventory(INVENTORY)
        singles = [mz.norm(x) for x in self.texts]
        old, new = mt._prompt(shown, (2, 6), rendered, 'M'), t.prompt(shown, singles[2:6], rendered)
        line = 'A numbered item may hold several sentences that stand together; give the whole item one move.'
        self.assertEqual(new.count(line), 1)
        self.assertIn(f'nothing else.\n\n{line}\n\nHeading: Glazes\n\n', new)
        self.assertEqual(new.replace(line + '\n\n', ''), old)
        segments = t.prompt(shown, t.items_of(self.texts, self.paragraphs, 'W'), rendered)
        self.assertTrue(segments.endswith('\n\nSentences to label:\n'
                                          '1. SENTENCE: A runs. B $\\%$ C.\n2. SENTENCE: D sits.\n'
                                          '3. SENTENCE: G.\n4. SENTENCE: H. I.\n'))
        self.assertEqual(segments.split('Sentences to label:')[0], new.split('Sentences to label:')[0])


def planted(sections, label):
    """``labels[arm][reader]`` per section; ``label(arm, reader, section number, item number)``."""
    return {arm: {r: [[label(arm, r, i, k) for k in range(sum(len(x) for x in t.lengths_of(s['paragraphs'], arm)))]
                      for i, s in enumerate(sections)] for r in 'MD'} for arm in 'SWR'}


def asked(*docs, window=(2, 1), random=(1, 2)):
    return [dict(section=[d, f'k{i}'], paragraphs=[dict(start=0, window=list(window), random=list(random))])
            for i, d in enumerate(docs)]


class FigureTests(unittest.TestCase):
    def test_every_sentence_takes_its_items_label(self):
        sections = asked('b', 'a')
        rows = t.rows_of(sections, planted(sections, lambda arm, r, i, k: f'{arm}{r}{i}{k}'))
        self.assertEqual([r['doc'] for r in rows], ['b'] * 3 + ['a'] * 3)
        self.assertEqual([r['W'] for r in rows[:3]], [('WM00', 'WD00')] * 2 + [('WM01', 'WD01')])
        self.assertEqual([r['R'] for r in rows[3:]], [('RM10', 'RD10')] + [('RM11', 'RD11')] * 2)
        self.assertEqual([r['S'][0] for r in rows[:3]], ['SM00', 'SM01', 'SM02'])
        self.assertEqual([r['wide'] for r in rows], [True] * 6)
        narrow = asked('a', window=(1, 1, 3), random=(1, 3, 1))
        rows = t.rows_of(narrow, planted(narrow, lambda *_: 'report'))
        self.assertEqual([r['wide'] for r in rows], [False] + [True] * 4)

    def rows(self, seed=4, n=60, docs='cab', none=.1):
        rng = np.random.default_rng(seed)
        pick = lambda: None if rng.random() < none else ('report', 'explain', 'support')[rng.integers(3)]
        return [dict(doc=docs[i % len(docs)], wide=bool(i % 2), **{a: (pick(), pick()) for a in 'SWR'})
                for i in range(n)]

    def test_the_difference_and_its_document_bootstrap(self):
        rows = self.rows()
        got = t.difference(rows, 'W', 'R')
        kept = [r for r in rows if None not in (*r['W'], *r['R'])]
        self.assertLess(len(kept), len(rows))
        kappa = lambda rs, arm: mi.kappa(*zip(*(r[arm] for r in rs)))
        self.assertEqual((got['sentences'], got['documents']), (len(kept), 3))
        self.assertEqual(got['kappa'], {a: kappa(kept, a) for a in 'WR'})
        self.assertEqual(got['difference'], kappa(kept, 'W') - kappa(kept, 'R'))
        draws = np.random.default_rng(26004).integers(0, 3, size=(2000, 3))
        samples = []
        for one in draws[:2000]:
            rs = [r for d in one for r in kept if r['doc'] == 'abc'[d]]  # repeated, not weighted
            samples.append(kappa(rs, 'W') - kappa(rs, 'R'))
        np.testing.assert_allclose(got['interval'], np.quantile(samples, [.025, .975]))
        self.assertEqual(got['left_out'], 0)

    def test_the_resampled_documents_are_those_with_a_sentence_left(self):
        rows = self.rows(none=0) + [dict(doc='d', wide=True, S=('report',) * 2, W=(None, 'report'), R=('report',) * 2)]
        self.assertEqual(t.difference(rows, 'W', 'R'), t.difference(rows[:-1], 'W', 'R'))
        self.assertEqual(t.difference(rows, 'S', 'R')['documents'], 4)
        self.assertEqual(t.difference(rows, 'S', 'R', arms='SWR')['documents'], 3)

    def test_a_resample_that_is_not_a_number_is_left_out_and_counted(self):
        one = lambda doc, label: dict(doc=doc, wide=True, **{a: (label, label) for a in 'SWR'})
        rows = [one('a', 'report'), one('a', 'explain'), one('b', 'report')]  # b alone has one label: no kappa
        got = t.difference(rows, 'W', 'R')
        only_b = int((np.random.default_rng(26004).integers(0, 2, size=(2000, 2)) == 1).all(axis=1).sum())
        self.assertGreater(only_b, 0)
        self.assertEqual((got['difference'], got['interval'], got['left_out']), (0, [0, 0], only_b))

    def test_figures_that_are_not_a_number_are_null(self):
        same = [dict(doc='a', wide=True, **{a: ('report', 'report') for a in 'SWR'})]
        for rows in (same, [], [dict(same[0], W=(None, None))]):
            got = t.difference(rows, 'W', 'R')
            self.assertEqual((got['difference'], got['interval'], got['left_out']), (None, [None, None], 2000))
            self.assertEqual(got['kappa'], dict(W=None, R=None))


class ReadingTests(unittest.TestCase):
    def decide(self, difference=.1, interval=(.01, .2), **unanswered):
        shares = {arm: dict(M=0., D=0.) for arm in 'SWR'}
        for name, share in unanswered.items():
            shares[name[0]][name[1]] = share
        return t.decide(shares, dict(difference=difference, interval=list(interval)))

    def test_every_bar_and_reading_in_order(self):
        over = math.nextafter(.1, 1)
        cases = [(dict(WM=over), 1), (dict(WD=over), 1), (dict(RM=over), 1), (dict(RD=over), 1),
                 (dict(WM=over, interval=(-.1, 0.)), 1), (dict(WM=.1, RD=.1), 2), (dict(SM=1., SD=1.), 2),
                 (dict(difference=.05), 2), (dict(difference=math.nextafter(.05, 0)), 4),
                 (dict(interval=(0., .2)), 4), (dict(interval=(5e-324, .2)), 2),
                 (dict(difference=.06, interval=(.01, .09)), 2),  # (2) comes before (3)
                 (dict(difference=.04, interval=(.01, .09)), 3), (dict(difference=-.2, interval=(-.4, -.1)), 3),
                 (dict(difference=0., interval=(-.1, .1)), 4),
                 (dict(difference=0., interval=(-.1, math.nextafter(.1, 0))), 3)]
        for kwargs, number in cases:
            with self.subTest(**kwargs):
                self.assertEqual(self.decide(**kwargs), number)

    def test_not_a_number_meets_no_bar(self):
        for empty in (None, NAN):
            self.assertEqual(self.decide(empty, (empty, empty)), 4)
            self.assertEqual(self.decide(.2, (empty, empty)), 4)
            self.assertEqual(self.decide(empty, (.1, .2)), 4)

    def test_what_each_reading_leads_to(self):
        page, planner = t.leads_to(2, dict(W=.6, S=.6)), 'the planner decides'
        self.assertIn('page', page)
        self.assertEqual(t.leads_to(2, dict(W=math.nextafter(.6, 0), S=.6)), planner)
        self.assertEqual(t.leads_to(2, dict(W=.6, S=None)), planner)
        self.assertEqual(t.leads_to(2, dict(W=None, S=.6)), planner)
        self.assertIn('mark the boundaries themselves', t.leads_to(3, dict(W=.9, S=.1)))
        self.assertEqual([t.leads_to(n, dict(W=.9, S=.1)) for n in (1, 4)], [planner] * 2)

    def test_readings_from_planted_labels(self):
        sections = asked(*'abcdefghij', window=(2, 1, 2), random=(2, 2, 1))
        moves = ('report', 'explain', 'support')
        true = lambda arm, r, i, k: moves[(i + k) % 3]

        def differs(bad, every):
            """D departs from M in arm ``bad`` on every ``every``-th item."""
            return lambda arm, r, i, k: moves[(i + k + (arm == bad and r == 'D' and (i + k) % every == 0)) % 3]
        cases = [(lambda arm, r, i, k: None if (arm, r, k) == ('R', 'M', 0) else true(arm, r, i, k), 1),
                 (differs('R', 2), 2), (true, 3), (differs('W', 2), 3)]
        for label, number in cases:
            with self.subTest(number=number):
                got = t.summarize(sections, planted(sections, label))
                self.assertEqual((got['number'], got['reading']), (number, t.READINGS[number - 1]))
                json.dumps(got, allow_nan=False)
        self.assertEqual(got['figure']['sentences'], 50)


class BesideTests(unittest.TestCase):
    def test_shares_are_over_items_and_single_sentences_stand_on_all_three_arms(self):
        sections = asked('a', 'b', 'c')
        label = lambda arm, r, i, k: None if (arm, r, i, k) in {('W', 'M', 0, 0), ('S', 'D', 1, 0)} else (
            'report', 'explain')[(i + k) % 2]
        got = t.summarize(sections, planted(sections, label))
        self.assertEqual(got['unanswered_share']['W'], dict(M=1 / 6, D=0))
        self.assertEqual(got['unanswered_share']['S'], dict(M=0, D=1 / 9))
        self.assertEqual(got['figure']['sentences'], 7)  # the unanswered item held two sentences
        self.assertEqual(got['beside']['against_single']['W']['sentences'], 6)
        self.assertEqual(set(got['beside']['against_single']), {'W', 'R'})
        self.assertEqual(got['beside']['wide']['sentences'], 7)

    def test_items_labelled_unlike_most_of_their_sentences(self):
        paragraph = dict(start=0, window=[3, 2, 2, 2, 1], random=[1, 2, 2, 2, 3])
        sections = [dict(section=['a', 'k'], paragraphs=[paragraph])]
        s = ['report', 'report', 'explain', 'report', 'explain', 'support', 'support', None, None, 'orient']
        w = ['explain', 'orient', 'support', 'report', 'report']
        labels = {'S': dict(M=[s], D=[s]), 'W': dict(M=[w], D=[[None] * 5]), 'R': dict(M=[w], D=[w])}
        got = t.unlike_single(sections, labels)
        # unlike; a tie counts as the same; the same; nothing answered in S; one sentence long
        self.assertEqual(got['W']['M'], dict(items=3, other_label=1, share=1 / 3, ties=1, ties_neither=1,
                                             item_unanswered=0, single_unanswered=1))
        self.assertEqual(got['W']['D'], dict(items=0, other_label=0, share=None, ties=0, ties_neither=0,
                                             item_unanswered=4, single_unanswered=0))

    def test_agreement_per_move_rests_on_one_set_of_sentences(self):
        rows = FigureTests.rows(None, n=90)
        kept = [r for r in rows if None not in (*r['S'], *r['W'], *r['R'])]
        got = t.per_move(rows)
        self.assertEqual(set(got), {*mw.MOVES, 'other'})
        for arm in 'SWR':
            m, d = zip(*(r[arm] for r in kept))
            self.assertAlmostEqual(got['report'][arm]['kappa'], mi.move_kappa(m, d, 'report'))
            self.assertEqual(got['report'][arm]['M'], m.count('report'))
            self.assertIsNone(got['orient'][arm]['kappa'])


class FakeReader:
    """Answers every numbered item; ``script`` holds replies or errors that come first."""
    def __init__(self, provider, log):
        self.provider, self.log, self.script, self.last_failure_meta = provider, log, [], None

    def __call__(self, prompt, temperature=None):
        self.log.append((self.provider, prompt))
        assert temperature == 0
        self.last_failure_meta = None
        if self.script:
            got = self.script.pop(0)
            if isinstance(got, BaseException):
                self.last_failure_meta = dict(kind='timeout')
                raise got
            return got
        n = len(re.findall(r'^\d+\. SENTENCE: ', prompt, re.M))
        return '\n'.join(f'{i}. {mw.MOVES[(i + len(prompt)) % 8]}' for i in range(1, n + 1))


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files; MV-16's record checks, the views and vectors are invented.

    Documents a, b, c: paragraphs of 5, 4 and 3 sentences cut (2, 1, 2), (1, 1, 1, 1), (2, 1), so 8 asked sentences
    and 5 segments a section. Document d has one topic and is asked for nothing."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv26', self.root/'move_segments.json'
        self.sections, self.views, self.vectors = {}, {}, {}
        for doc in ('d', 'b', 'a', 'c', 'practice'):
            for k in range(4):
                key = (doc, f's{k}')
                sids = [f'{doc}{k}-{i}' for i in range(12)]
                text = [f'Kettle {doc} {k} thing {i}.' for i in range(12)]
                self.sections[key] = dict(sentences=sids, paragraphs=[0, 1, 2])
                self.views[key] = view(text[:5], text[5:9], text[9:])
                topics = {'d': [0] * 12, 'practice': [0, 0, 1, 2, 3, 0, 0, 1, 2, 4, 4, 5]}.get(
                    doc, [0, 0, 1, 2, 2, 0, 1, 2, 3, 4, 4, 5])
                self.vectors |= dict(zip(sids, along(*topics)))
        paths = {k: self.root/k for k in ('frame.jsonl', 'vectors', 'inventory', 'mv10_freeze')}
        for p in paths.values():
            p.write_text('{}')
        paths['inventory'].write_text(json.dumps(INVENTORY))
        paths['mv10_freeze'].write_text(json.dumps(dict(development=[], main=[], reread=[])))
        prior = dict(development=[['practice', 's1'], ['practice', 's0']], main=[['practice', 's2']],
                     reread=[['practice', 's3']], record_sha256='fixture')
        for name, value in (('zones2-r313', prior),
                            ('sq06-r313', dict(draw=[dict(section=['b', 's1'], neighbour=['b', 's0'])]))):
            (self.root/'moves'/name).mkdir(parents=True)
            (self.root/'moves'/name/'freeze.json').write_text(json.dumps(value))
        rec = {'inputs': {k: dict(path=str(p), sha256=mz.ec.sha256(p)) for k, p in paths.items()}}
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(mz, '_stage_setup', return_value=(rec, prior, self.sections, paths))
        patch(mt, '_draw', return_value=(dict(sections=16, documents=4, sentences=192), [('a', 's3')]))
        patch(mz, 'section_views', side_effect=lambda root, record, sections, keys: {k: self.views[k] for k in keys})
        self.opened = patch(mz, 'centred_vectors',
                            side_effect=lambda v, f, wanted: {s: self.vectors[s] for s in wanted})
        patch(t, 'threshold', return_value=.5)
        patch(t, 'SQ06_SHA256', mz.ec.sha256(self.root/'moves/sq06-r313/freeze.json'))
        patch(t, 'POPULATION', dict(sections=13, documents=4, drawn=11))
        patch(t, 'ASKED', dict(sentences=64, segments=40, paragraphs=16, sections=8, documents=3))
        patch(t, 'FIRST_REQUESTS', 56)
        self.merged = patch(t, 'on_main', return_value=True)
        self.sent, self.readers = [], {}

        def cloud_model(provider, **settings):
            self.readers.setdefault(provider, FakeReader(provider, self.sent)).settings = settings
            return self.readers[provider]
        self.factory = patch(t.engine.tp, 'cloud_model', side_effect=cloud_model)

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_segments', opt_in='MV-26 under D-019', confirmed_by='fixture', threshold='test', metric='test',
            confirmed_at='2026-12-13T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage):
        return t.run(stage, self.root, self.out, self.root, sleep=lambda _: None)

    def journal(self):
        return [json.loads(x) for x in (self.out/'requests.jsonl').read_text().splitlines()]

    def test_freeze_holds_the_draw_the_cuts_and_the_hashes_and_no_text(self):
        frozen = self.prepare()
        self.assertEqual(frozen['population'], t.POPULATION)
        self.assertEqual(frozen['asked'], t.ASKED)
        self.assertEqual((frozen['threshold'], frozen['first_requests']), (.5, 56))
        self.assertEqual(frozen['jobs'], dict(smoke_M=1, smoke_D=1, M=32, D=24))
        self.assertEqual(frozen['seeds'], dict(draw=26001, random_cuts=26002, order=26003, interval=26004))
        self.assertEqual((frozen['caps'], frozen['smoke_caps'], frozen['attempts']),
                         (dict(cloud=1200), dict(cloud=6), 3))
        self.assertEqual(frozen['module_sha256'], mz.ec.sha256(t.__file__))
        for name in ('move_windows.py', 'moves_targets.py', 'moves_zones.py', 'trial_provider.py'):
            self.assertIn(name, frozen['reused_sha256'])
        self.assertEqual(set(frozen['prompts_sha256']), set(frozen['jobs']))
        self.assertEqual(set(frozen['cloud']), {'minimax', 'deepseek'})
        self.assertEqual(frozen['drawn'], [list(k) for k in t.draw(t.pool(
            self.sections, {k for k in self.sections if k[0] == 'practice'}, [('a', 's3')],
            [dict(section=['b', 's1'], neighbour=['b', 's0'])]))])
        self.assertEqual([s['section'] for s in frozen['sections']], [k for k in frozen['drawn'] if k[0] != 'd'])
        self.assertEqual(frozen['smoke']['section'], ['practice', 's1'])
        self.assertNotIn('random', frozen['smoke']['paragraphs'][0])  # the smoke draws nothing
        rng = np.random.default_rng(26002)
        for s in frozen['sections']:
            self.assertEqual([p['window'] for p in s['paragraphs']], [[2, 1, 2], [2, 1]])
            self.assertEqual([p['random'] for p in s['paragraphs']],
                             [[[1, 2, 2], [2, 2, 1]][rng.integers(2)], [[1, 2]][rng.integers(1)]])
        text = (self.out/'freeze.json').read_text()
        for word in ('Kettle', 'Glazes', 'thing'):
            self.assertNotIn(word, text)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)
        self.factory.assert_not_called()

    def test_freeze_stops_on_other_counts_another_sq06_file_or_too_many_requests(self):
        for name, value, why in (('POPULATION', dict(t.POPULATION, drawn=12), 'population'),
                                 ('ASKED', dict(t.ASKED, segments=41), 'asked'), ('FIRST_REQUESTS', 55, 'request'),
                                 ('STOP_REQUESTS', 55, 'pass 55'), ('SQ06_SHA256', 'x', 'SQ-06')):
            with self.subTest(name), mock.patch.object(t, name, value), self.assertRaisesRegex(SystemExit, why):
                t.freeze(self.root, self.out)
        self.assertEqual(t.STOP_REQUESTS, 950)
        self.assertFalse(self.out.exists())

    def test_jobs_queue_each_section_in_its_own_order_of_arms_the_same_for_both_readers(self):
        self.prepare()
        plan = t._build(self.root)
        rng, want = np.random.default_rng(26003), []
        for s in plan.snapshot['sections']:
            order = [('S', 'W', 'R')[i] for i in rng.permutation(3)]
            self.assertEqual(s['order'], order)
            want += [(tuple(s['section']), arm) for arm in order]
        self.assertGreater(len({tuple(s['order']) for s in plan.snapshot['sections']}), 1)
        for reader, width in (('M', 5), ('D', 10)):
            queued = [(j.section, j.arm) for j in plan.jobs[reader]]
            self.assertEqual(list(dict.fromkeys(queued)), want)
            for s in plan.snapshot['sections']:
                for arm, items in (('S', 8), ('W', 5), ('R', 5)):
                    jobs = [j for j in plan.jobs[reader] if (j.section, j.arm) == (tuple(s['section']), arm)]
                    self.assertEqual([j.chunk for j in jobs], mz.chunks(items, width))
                    listed = [x for j in jobs for x in re.findall(r'^\d+\. SENTENCE: (.*)$', j.prompt, re.M)]
                    texts = [x for p in self.views[tuple(s['section'])]['paragraphs'] for x in p['frame']]
                    self.assertEqual(listed, t.items_of(texts, s['paragraphs'], arm))

    def test_request_stages_refuse_without_the_record_on_main_the_freeze_or_this_module(self):
        self.prepare()
        for stage in ('smoke', 'cloud'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'move_segments'):
                self.stage(stage)
            for wrong in (dict(opt_in='x'), dict(freeze_sha256='x'), dict(module_sha256='x')):
                self.confirm(**wrong)
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.assert_called_with(self.record)
            self.merged.return_value = True
            with mock.patch.object(t, 'LINE', 'Another line.'), self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
        self.factory.assert_not_called()
        self.assertFalse((self.out/'requests.jsonl').exists())

    def test_only_a_file_identical_to_the_one_on_origin_main_counts_as_merged(self):
        real = ON_MAIN
        repo = self.root/'repo'
        repo.mkdir()
        path = repo/'move_segments.json'
        path.write_text('{}')
        git = lambda *a: subprocess.run(['git', '-c', 'user.name=x', '-c', 'user.email=x', *a], cwd=repo, check=True,
                                        capture_output=True)
        self.assertFalse(real(path))  # no repository
        git('init', '-q')
        git('add', '.')
        git('commit', '-qm', 'x')
        self.assertFalse(real(path))  # no origin/main
        git('update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.assertTrue(real(path))
        path.write_text('{"a": 1}')
        self.assertFalse(real(path))

    def test_smoke_is_the_first_window_chunk_per_reader_and_the_pass_waits_for_it(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('cloud')
        self.assertFalse(self.sent)
        self.assertTrue(self.stage('smoke')['complete'])
        self.assertEqual([p for p, _ in self.sent], ['minimax', 'deepseek'])
        for (_, prompt), items in zip(self.sent, (5, 9)):  # nine window segments: two chunks for M, one for D
            self.assertIn('1. SENTENCE: Kettle practice 1 thing 0. Kettle practice 1 thing 1.\n2. SENTENCE', prompt)
            self.assertEqual(len(re.findall('SENTENCE: ', prompt)), items)

    def test_one_pass_sends_every_job_once_with_the_trial_settings_and_reads_once(self):
        self.prepare()
        for stage in ('smoke', 'smoke', 'cloud', 'cloud'):
            self.assertTrue(self.stage(stage)['complete'])
        self.assertEqual(Counter(p for p, _ in self.sent), dict(minimax=33, deepseek=25))
        for provider, reader in self.readers.items():
            self.assertEqual(reader.settings, mz.SETTINGS_2[provider])
        got = self.stage('read')
        self.assertEqual(got, json.loads((self.out/'results.json').read_text()))
        self.assertEqual(got['counts']['M'], dict(requests=32, attempts=32, failed_jobs=0, length_cuts=0))
        self.assertEqual((got['figure']['sentences'], got['figure']['documents']), (64, 3))
        self.assertEqual(got['freeze_sha256'], mz.ec.sha256(self.out/'freeze.json'))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_a_job_without_a_readable_answer_in_three_attempts_leaves_its_items_unanswered(self):
        self.prepare()
        self.stage('smoke')
        self.readers['minimax'].script = ['no', '1. report', '9. report']
        self.assertTrue(self.stage('cloud')['complete'])
        first = [e for e in self.journal() if (e['arm'], e['job']) == ('M', 0)]
        self.assertEqual([e['event'] for e in first], ['sent', 'attempt', 'sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual(set(first[-1]['labels']), {None})
        arm = t._build(self.root).jobs['M'][0].arm
        self.assertEqual(self.stage('read')['unanswered_share'][arm]['M'], 5 / (64 if arm == 'S' else 40))

    def test_a_reply_numbered_on_past_the_items_is_no_answer(self):
        self.prepare()
        self.stage('smoke')
        lines = lambda numbers: '\n'.join(f'{i}. report' for i in numbers)
        # One line per sentence where the items hold several, then a line 0; then one line per item, with a preamble.
        self.readers['minimax'].script = [lines(range(1, 9)), lines(range(6)), 'The moves:\n' + lines(range(1, 6))]
        self.assertTrue(self.stage('cloud')['complete'])
        first = [e for e in self.journal() if (e['arm'], e['job']) == ('M', 0)]
        self.assertEqual([e['event'] for e in first], ['sent', 'attempt', 'sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual(first[-1]['labels'], ['report'] * 5)

    def test_only_this_rows_engine_refuses_numbers_past_the_items(self):
        reply = '1. report\n[2] explain\n3) report'
        self.assertEqual(t.engine.mz.parse_labels(reply, 3, mw.MOVES), ['report', 'explain', 'report'])
        self.assertEqual(t.engine.mz.parse_labels(reply, 2, mw.MOVES), [None, None])
        self.assertEqual(mz.parse_labels(reply, 2, mw.MOVES), ['report', 'explain'])
        self.assertIs(mt.mz, mz)

    def test_resumption_sends_no_finished_job_again(self):
        self.prepare()
        self.stage('smoke')
        self.readers['minimax'].script = ['\n'.join(f'{i}. report' for i in range(1, 6))] + [
            tp.TrialProviderError('lost')] * 3
        stop = self.stage('cloud')
        self.assertFalse(stop['complete'])
        self.assertIn('waiting', stop['stop'])
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')
        before = len(self.sent)
        finished = {(e['arm'], e['job']) for e in self.journal() if e['event'] == 'outcome'}
        self.assertTrue(self.stage('cloud')['complete'])
        later = [(e['arm'], e['job']) for e in self.journal()[-2 * (len(self.sent) - before):] if e['event'] == 'sent']
        self.assertEqual(len(later), len(set(later)))
        self.assertFalse(finished & set(later))
        self.assertEqual(len(finished | set(later)), 58)

    def test_a_reached_cap_decides_no_reading(self):
        with mock.patch.dict(t.CAPS, cloud=10):
            self.prepare()
            self.stage('smoke')
            for _ in range(2):
                got = self.stage('cloud')
                self.assertEqual((got['complete'], len(self.sent)), (False, 10))
                self.assertIn('cloud cap; planner decision', got['stop'])
            with self.assertRaisesRegex(SystemExit, 'no outcome'):
                self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_smoke_ceiling_is_six_requests(self):
        self.prepare()
        self.factory.side_effect = None
        self.factory.return_value = mock.Mock(side_effect=KeyboardInterrupt, last_failure_meta=None)
        for _ in range(6):
            with self.assertRaises(KeyboardInterrupt):
                self.stage('smoke')
        self.assertIn('smoke ceiling of 6', self.stage('smoke')['stop'])
        self.assertEqual(self.factory.return_value.call_count, 6)

    def test_a_missing_credential_refuses_before_anything_is_sent(self):
        self.prepare()
        self.factory.side_effect = tp.TrialProviderError('missing credential: set X')
        with self.assertRaisesRegex(SystemExit, 'refused: missing credential'):
            self.stage('smoke')
        self.assertFalse((self.out/'requests.jsonl').read_text())

    def test_read_needs_the_confirmed_record_too(self):
        self.prepare()
        self.merged.return_value = False
        with self.assertRaisesRegex(SystemExit, 'not merged'):
            self.stage('read')

    def test_command_line(self):
        with mock.patch.object(t, 'run', return_value=dict(complete=False, stop='cloud cap')) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(t.main(['cloud']), 2)
            run.assert_called_once_with('cloud')
        for stage in ([], ['label']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(stage)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_and_the_rule(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'PR #', 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertIn('D-019', record['opt_in'])
        for reading in t.READINGS:
            self.assertIn(reading, record['threshold'])
        self.assertEqual(record['prompt']['template'], t.template())
        self.assertEqual(record['prompt']['line'], t.LINE)
        self.assertEqual((record['caps'], record['seeds']), (t.CAPS, t.SEEDS))


if __name__ == '__main__':
    unittest.main()
