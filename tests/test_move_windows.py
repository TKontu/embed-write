"""MV-24 on invented labels and vectors only; no corpus text, no label or vector of a real sentence."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from experiments import move_windows as mw

NAN = float('nan')


def section(labels, sizes, doc='a', second=None):
    labels = labels.split() if isinstance(labels, str) else labels
    second = labels if second is None else second.split()
    clean = lambda seq: [None if x == '-' else x for x in seq]
    return dict(doc=doc, L=clean(labels), D=clean(second), sizes=sizes, sids=[f'{doc}{i}' for i in range(len(labels))])


def invented(n=40, seed=5, noise=.3):
    """Two-paragraph sections whose moves last one to four sentences, each move with a direction of its own."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(len(mw.MOVES), 12))
    sections, vectors = [], {}
    for d in range(n):
        labels, move = [], 0
        while len(labels) < 16:
            move = (move + int(rng.integers(1, 8))) % 8
            labels += [move] * int(rng.integers(1, 5))
        labels = labels[:16]
        one = section([mw.MOVES[m] for m in labels], [9, 7], doc=f'doc {d:02d}')
        sections.append(one)
        for sid, m in zip(one['sids'], labels):
            vectors[sid] = directions[m] + noise * rng.normal(size=12)
    return sections, vectors


class GapTests(unittest.TestCase):
    def kinds(self, *args, **kw):
        return [(g['cut'], g['inside'], g['kind']) for g in mw.places([section(*args, **kw)])]

    def test_change_no_change_and_paragraph_break(self):
        self.assertEqual(self.kinds('report report explain explain explain', [3, 2]),
                         [(1, True, 'no change'), (2, True, 'change'), (3, False, 'no change'), (4, True, 'no change')])

    def test_left_out_gaps_name_one_cause_each(self):
        got = self.kinds('report - report report other report', [6], second='report report report explain other report')
        self.assertEqual([k for *_, k in got], ['unanswered', 'unanswered', 'readers differ', 'readers differ', 'other'])
        self.assertTrue(all(k in (*mw.USED, *mw.LEFT_OUT) for *_, k in got))

    def test_one_sentence_paragraph_holds_no_gap(self):
        self.assertEqual([inside for _, inside, _ in self.kinds('report explain report', [1, 1, 1])], [False, False])

    def test_counts(self):
        sections = [section('report explain explain other', [3, 1], 'a'), section('report report', [2], 'b'),
                    section('report', [1], 'c')]
        self.assertEqual(mw.counts(sections), dict(
            sentences=7, gaps=3, used=3, change=1, no_change=2, documents_used=2, documents_change=1,
            documents_no_change=2, left_out={'unanswered': 0, 'readers differ': 0, 'other': 0}))


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.units = mw.unit(np.random.default_rng(1).normal(size=(6, 5)))

    def by_hand(self, before, after):
        a, b = self.units[before].mean(0), self.units[after].mean(0)
        return 1 - a @ b / np.sqrt((a @ a) * (b @ b))

    def test_window_and_window_longer_than_what_is_left(self):
        self.assertAlmostEqual(mw.score(self.units, 3, 3), self.by_hand([0, 1, 2], [3, 4, 5]))
        self.assertAlmostEqual(mw.score(self.units, 1, 3), self.by_hand([0], [1, 2, 3]))
        self.assertAlmostEqual(mw.score(self.units, 5, 5), self.by_hand([0, 1, 2, 3, 4], [5]))
        self.assertAlmostEqual(mw.score(self.units, 2, 1), self.by_hand([1], [2]))

    def test_vectors_are_scaled_to_unit_length(self):
        sections, vectors = [section('report report explain', [3])], dict(a0=[1., 0], a1=[0, 1.], a2=[1., 1.])
        far = {k: np.array(v) * s for (k, v), s in zip(vectors.items(), (1, 50, 7))}
        for a, b in zip(mw.scores(sections, {k: np.array(v) for k, v in vectors.items()})[3],
                        mw.scores(sections, far)[3]):
            self.assertAlmostEqual(a, b)

    def test_window_stays_inside_the_paragraph(self):
        sections, vectors = [section('report report explain explain', [2, 2])], {
            f'a{i}': v for i, v in enumerate(np.eye(4))}
        before = mw.scores(sections, vectors)
        vectors['a2'] = np.array([9., 1, 0, 0])
        self.assertEqual(before[3][0], mw.scores(sections, vectors)[3][0])
        self.assertEqual(len(before[3]), 2)

    def test_one_sentence_each_side_scores_the_same_for_every_window(self):
        got = mw.scores([section('report explain', [2])], dict(a0=np.array([1., 2]), a1=np.array([3., -1])))
        self.assertEqual(len({tuple(got[w]) for w in mw.WINDOWS}), 1)

    def test_shape_score_is_minus_the_shorter_side_at_most_three(self):
        one = section(['report'] * 8, [8])
        self.assertEqual(mw.scores([one], {s: np.ones(2) for s in one['sids']})['shape'],
                         [-1, -2, -3, -3, -3, -2, -1])

    def test_a_vector_without_a_direction_is_refused(self):
        for bad in ([0., 0], [NAN, 1]):
            with self.assertRaisesRegex(SystemExit, 'vector'):
                mw.scores([section('report explain', [2])], dict(a0=np.array(bad), a1=np.ones(2)))


class AucTests(unittest.TestCase):
    def test_ties_count_half_and_changes_score_higher(self):
        one = np.ones((1, 1))
        auc = lambda s, change: mw.aucs(np.array(s, float), np.array(change), np.zeros(len(s), int), one)[0]
        self.assertEqual(auc([3, 2, 1], [True, True, False]), 1)
        self.assertEqual(auc([1, 2], [True, False]), 0)
        self.assertEqual(auc([1, 1, 2], [True, False, False]), .25)
        self.assertTrue(np.isnan(auc([1, NAN], [True, False])))

    def test_weights_are_the_same_as_repeating_the_documents(self):
        rng = np.random.default_rng(2)
        s, change, doc = rng.integers(0, 6, 30).astype(float), rng.random(30) < .5, np.repeat(np.arange(5), 6)
        draw = [0, 0, 3, 4, 4]
        rows = np.concatenate([np.flatnonzero(doc == d) for d in draw])
        pairs = [(a > b) + .5 * (a == b) for a in s[rows][change[rows]] for b in s[rows][~change[rows]]]
        got = mw.aucs(s, change, doc, np.bincount(draw, minlength=5)[None].astype(float))
        self.assertAlmostEqual(got[0], float(np.mean(pairs)))

    def test_resamples_are_the_row_s_and_a_one_class_resample_is_left_out_and_counted(self):
        # Documents out of order: the row sorts them by raw id. Only document "a" has both classes.
        docs, change = ['b', 'b', 'a', 'a', 'a'], [True, True, False, True, False]
        s = np.array([.9, .2, .1, .8, .5])
        got = mw.figures({1: s, 3: s[::-1].copy()}, change, docs)
        draws = np.random.default_rng(24001).integers(0, 2, size=(2000, 2))
        samples = {1: [], 3: []}
        for draw in draws:
            rows = [i for d in draw for i in range(5) if docs[i] == 'ab'[d]]
            for w, v in ((1, s), (3, s[::-1])):
                pairs = [(v[i] > v[j]) + .5 * (v[i] == v[j]) for i in rows if change[i] for j in rows if not change[j]]
                samples[w].append(np.mean(pairs) if pairs else NAN)
        left_out = int(np.isnan(samples[1]).sum())
        self.assertEqual(left_out, int((draws == 1).all(axis=1).sum()))
        self.assertGreater(left_out, 0)
        for w in samples:
            self.assertEqual(got['auc'][w]['left_out'], left_out)
            np.testing.assert_allclose(got['auc'][w]['interval'], np.nanquantile(samples[w], [.025, .975]))
        paired = np.array(samples[3]) - samples[1]
        np.testing.assert_allclose(got['difference'][3]['interval'], np.nanquantile(paired, [.025, .975]))
        self.assertEqual(got['difference'][3]['left_out'], left_out)
        self.assertEqual(got['documents'], 2)

    def test_one_class_alone_gives_no_figure(self):
        got = mw.figures({1: np.ones(2), 3: np.ones(2)}, [True, True], ['a', 'b'])
        self.assertTrue(np.isnan(got['auc'][3]['auc']))
        self.assertTrue(np.isnan(got['auc'][3]['interval']).all())
        self.assertEqual(got['auc'][3]['left_out'], 2000)


class ReadingTests(unittest.TestCase):
    def read(self, three, one=(.5, .4, .65), low_difference=-.1, change=164, no_change=153):
        fig = lambda x: dict(auc=x[0], interval=[x[1], x[2]])
        return mw.reading(change, no_change, fig(three), fig(one), dict(interval=[low_difference, .3]))['number']

    def test_each_reading(self):
        good, weak = (.70, .60, .80), (.55, .45, .65)
        for want, kw in {
            1: dict(three=good, low_difference=.1, change=59),
            2: dict(three=good, low_difference=.01),
            3: dict(three=good, low_difference=0.),
            4: dict(three=weak, one=good),
            5: dict(three=(.5, .4, .59), one=(.5, .4, .59)),
            6: dict(three=weak),
        }.items():
            with self.subTest(want):
                self.assertEqual(self.read(**kw), want)

    def test_edges(self):
        good = (.7, .6, .8)
        self.assertEqual(self.read(good, change=60, no_change=60, low_difference=.1), 2)
        self.assertEqual(self.read(good, no_change=59), 1)
        self.assertEqual(self.read((.6, .51, .7), low_difference=.1), 2)
        self.assertEqual(self.read((.5999999, .51, .7), low_difference=.1), 6)  # unrounded
        self.assertEqual(self.read((.6, .50, .7), low_difference=.1), 6)
        self.assertEqual(self.read((.7, .5, .8), one=(.6, .51, .7)), 4)
        self.assertEqual(self.read((.5, .4, .6), one=(.5, .4, .59)), 6)
        self.assertEqual(self.read((.5, .4, .59), one=(.5, .4, .6)), 6)

    def test_not_a_number_meets_no_bar(self):
        none = (NAN, NAN, NAN)
        self.assertEqual(self.read(none, one=none, low_difference=NAN), 6)
        self.assertEqual(self.read(none, one=(.7, .6, .8)), 4)
        self.assertEqual(self.read((.7, .6, .8), low_difference=NAN), 3)

    def test_every_reading_has_the_row_s_words_and_consequence(self):
        self.assertEqual(sorted(mw.READINGS), [1, 2, 3, 4, 5, 6])
        got = mw.reading(164, 153, *[dict(auc=.5, interval=[.4, .55])] * 2, dict(interval=[-.1, .1]))
        self.assertEqual((got['reading'], got['leads_to']), mw.READINGS[5])


class BesideTests(unittest.TestCase):
    def test_one_sentence_runs(self):
        sections = [section('report explain report report explain explain report - report other report', [4, 7]),
                    section('report explain report explain', [2, 2], 'b')]
        # First section: explain at 1. Second: explain at 1 and report at 2, both across the paragraph break.
        self.assertEqual(mw.single_runs([s['L'] for s in sections], [s['sizes'] for s in sections]),
                         dict(in_the_section=3, inside_one_paragraph=1))

    def test_runs_of_agreed_labels_need_agreement_on_all_three(self):
        one = section('report explain report', [3], second='report explain orient')
        got = mw.beside_runs([one])
        self.assertEqual({k: v['in_the_section'] for k, v in got.items()}, dict(L=1, D=0, agreed=0))

    def test_change_at_breaks_against_inside(self):
        sections = [section('report report explain', [2, 1], 'b'), section('report explain report report', [3, 1], 'a')]
        got = mw.break_shares(mw.places(sections))
        self.assertEqual((got['breaks']['change'], got['breaks']['used'], got['breaks']['share']), (1, 2, .5))
        self.assertEqual((got['inside']['change'], got['inside']['used']), (2, 3))
        self.assertAlmostEqual(got['difference']['share'], .5 - 2 / 3)
        draws = np.random.default_rng(24001).integers(0, 2, size=(2000, 2))  # 0 is "a": break 0 of 1, inside 2 of 2
        share = (draws == 1).mean(axis=1)
        np.testing.assert_allclose(got['breaks']['interval'], np.quantile(share, [.025, .975]))
        self.assertEqual(got['breaks']['left_out'], 0)

    def test_a_resample_without_both_kinds_of_place_is_left_out_of_every_share(self):
        sections = [section('report explain', [1, 1], 'a'), section('report explain report', [2, 1], 'b')]
        got = mw.break_shares(mw.places(sections))
        only_a = int((np.random.default_rng(24001).integers(0, 2, size=(2000, 2)) == 0).all(axis=1).sum())
        self.assertEqual({got[k]['left_out'] for k in ('breaks', 'inside', 'difference')}, {only_a})


class StoredTests(unittest.TestCase):
    """MV-20's plan and log, invented: labels land on their sentences, and anything missing refuses."""
    def setUp(self):
        key = ('doc', 'k')
        job = lambda a, b: SimpleNamespace(section=key, chunk=(a, b))
        self.plan = SimpleNamespace(
            snapshot=dict(main=[list(key)]), rows=[dict(section=key, pos=i, sid=f's{i}') for i in range(3)],
            jobs=dict(L=[job(0, 2), job(2, 3)], D=[job(0, 3)]))
        self.outcomes = {('L', 0): ['report', 'explain'], ('L', 1): [None], ('D', 0): ['report'] * 3}
        self.sizes = {key: [2, 1]}

    def test_labels_in_place(self):
        self.assertEqual(mw.assemble(self.plan, self.outcomes, self.sizes), [dict(
            doc='doc', L=['report', 'explain', None], D=['report'] * 3, sizes=[2, 1], sids=['s0', 's1', 's2'])])

    def test_missing_answer_or_paragraph_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'outcome'):
            mw.assemble(self.plan, {k: v for k, v in self.outcomes.items() if k != ('L', 1)}, self.sizes)
        with self.assertRaisesRegex(SystemExit, 'paragraph'):
            mw.assemble(self.plan, self.outcomes, {('doc', 'k'): [2]})

    def test_counts_that_differ_from_the_row_are_refused(self):
        with self.assertRaisesRegex(SystemExit, 'differ from the row'):
            mw.check_counts(mw.counts([section('report explain', [2])]))


class ReadTests(unittest.TestCase):
    def run_read(self, out, sections, vectors):
        data = dict(sections=sections, inputs_sha256={'vectors': 'abc'}, reused_sha256={})
        with mock.patch.object(mw, 'stored', return_value=data), \
                mock.patch.object(mw, 'vectors_of', return_value=vectors), \
                mock.patch.object(mw, 'check_counts'), \
                mock.patch.object(mw.mo, 'clean_commit', return_value='0' * 40), \
                mock.patch.dict(os.environ, GQ_LEASE='lease'):
            return mw.read(out)

    def test_read_writes_everything_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'mv24'
            sections, vectors = invented()
            printed = self.run_read(out, sections, vectors)
            got = json.loads((out / 'results.json').read_bytes())
            self.assertEqual(printed, dict(results=str(out / 'results.json'),
                                           results_sha256=mw.mo.zs.sha256(out / 'results.json')))
            self.assertEqual(got['module_sha256'], mw.mo.zs.sha256(mw.__file__))
            self.assertEqual(got['inputs_sha256'], {'vectors': 'abc'})
            self.assertEqual(got['counts'], mw.counts(sections))
            self.assertEqual(set(got['figures']['auc']), {'1', '2', '3', '5', 'shape'})
            for fig in got['figures']['auc'].values():
                self.assertEqual(set(fig), {'auc', 'interval', 'left_out'})
            self.assertIn('3', got['figures']['difference'])
            self.assertEqual(set(got['beside']), {'breaks', 'one_sentence_runs'})
            self.assertEqual(set(got['sides']), {'three_on_both', 'one_on_each'})
            self.assertEqual(got['limits'], list(mw.LIMITS))
            self.assertEqual((got['commit'], got['lease_id']), ('0' * 40, 'lease'))
            self.assertIn(got['reading']['number'], (2, 3))  # planted: neighbours of one move point one way
            with self.assertRaisesRegex(SystemExit, 'exists'):
                self.run_read(out, sections, vectors)

    def test_vectors_without_any_boundary_are_not_read_as_seeing_one(self):
        sections, _ = invented()
        rng = np.random.default_rng(8)
        vectors = {sid: rng.normal(size=12) for s in sections for sid in s['sids']}
        with tempfile.TemporaryDirectory() as tmp:
            self.run_read(Path(tmp) / 'mv24', sections, vectors)
            got = json.loads((Path(tmp) / 'mv24/results.json').read_bytes())
        self.assertIn(got['reading']['number'], (5, 6))

    def test_a_figure_that_is_not_a_number_is_stored_as_null(self):
        sections = [section('report explain', [2])]
        with tempfile.TemporaryDirectory() as tmp:
            self.run_read(Path(tmp) / 'mv24', sections, dict(a0=np.array([1., 0]), a1=np.array([0, 1.])))
            got = json.loads((Path(tmp) / 'mv24/results.json').read_bytes())
        self.assertIsNone(got['figures']['auc']['3']['auc'])
        self.assertEqual(got['figures']['auc']['3']['interval'], [None, None])
        self.assertEqual(got['reading']['number'], 1)

    def test_command_line_reaches_read(self):
        with mock.patch.object(mw, 'read', return_value={'results': 'x'}) as read, \
                contextlib.redirect_stdout(io.StringIO()):
            mw.main(['read', '--out', '/nowhere'])
            read.assert_called_once_with(Path('/nowhere'))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                mw.main([])


if __name__ == '__main__':
    unittest.main()
