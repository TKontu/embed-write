"""SQ-04 on invented label sequences only; no corpus text, no label of a real section."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_paragraphs as mp

MOVES = mp.mo.MOVES
K = len(MOVES)


def invented_sizes(seed, n=40):
    rng = np.random.default_rng(seed)
    return [rng.choice([1, 1, 1, 2, 2, 3, 4, 6], size=int(rng.integers(5, 12))).tolist() for _ in range(n)]


def walk(sizes, seed, stay, new_at_break=0., moves=None, following=False):
    """Stays in a move with ``stay``; at a paragraph break a new move is forced with ``new_at_break``."""
    rng = np.random.default_rng(seed)
    out = []
    for section in sizes:
        own = list(range(K)) if moves is None else rng.choice(K, moves, replace=False).tolist()
        starts, seq = set(np.cumsum(section).tolist()), [int(rng.integers(0, len(own)))]
        for pos in range(1, sum(section)):
            leave = rng.random() >= stay or (pos in starts and rng.random() < new_at_break)
            step = (1 if following else int(rng.integers(1, len(own)))) if leave else 0
            seq.append((seq[-1] + step) % len(own))
        out.append([MOVES[own[m]] for m in seq])
    return out


def figure(labels, sizes):
    return mp.figure(mp.section_counts(labels, sizes, mp.shuffle_all(sizes)))


class PlantedTests(unittest.TestCase):
    def setUp(self):
        self.sizes = invented_sizes(1)

    def test_planted_grouping_is_shown(self):
        got = figure(walk(self.sizes, 2, stay=.6, new_at_break=.7), self.sizes)
        self.assertTrue(got['shown'], got)
        self.assertFalse(got['ruled_out'])

    def test_no_grouping_is_not_shown(self):
        cases = dict(long_stay=dict(stay=.85), composition=dict(stay=.4, moves=3),
                     fixed_order=dict(stay=.5, following=True))
        for name, how in cases.items():
            with self.subTest(name):
                got = figure(walk(self.sizes, 3, **how), self.sizes)
                self.assertFalse(got['shown'], got)
                self.assertLess(abs(got['G']), .05)


class ShuffleTests(unittest.TestCase):
    def test_keeps_sizes_and_labels_and_is_the_row_s_stream(self):
        sizes = [[3, 1, 2, 5], [1, 1, 4]]
        labels = walk(sizes, 0, .5)
        before = json.dumps([sizes, labels])
        got = mp.shuffle_all(sizes)
        rng = np.random.default_rng(20261215)
        for section, shuffled in zip(sizes, got, strict=True):
            self.assertEqual(shuffled.tolist(), [rng.permutation(section).tolist() for _ in range(1000)])
            self.assertTrue((np.sort(shuffled, axis=1) == np.sort(section)).all())
        mp.section_counts(labels, sizes, got)
        self.assertEqual(json.dumps([sizes, labels]), before)

    def test_ends_kept_in_place(self):
        sizes = [[3, 1, 2, 5, 4], [7, 1, 2], [2, 9]]
        got = mp.shuffle_all(sizes, keep_ends=True)
        for section, shuffled in zip(sizes, got, strict=True):
            self.assertEqual(shuffled.shape, (1000, len(section)))
            self.assertTrue((shuffled[:, 0] == section[0]).all() and (shuffled[:, -1] == section[-1]).all())
            self.assertTrue((np.sort(shuffled, axis=1) == np.sort(section)).all())
        self.assertEqual(len(set(map(tuple, got[0].tolist()))), 6)


class CountTests(unittest.TestCase):
    def test_unanswered_matches_nothing_and_other_matches_itself(self):
        self.assertEqual(mp.same(['report', 'report', None, None, 'other', 'other', 'orient']).tolist(),
                         [False, True, False, False, False, True, False])

    def test_counts_by_hand(self):
        # a a | a b b: the break is inside a run of a; with the sizes turned round it lies between b's run and a.
        a, b = MOVES[:2]
        shuffled = [np.array([[2, 3], [3, 2], [3, 2], [3, 2]])]
        got = mp.section_counts([[a, a, a, b, b]], [[2, 3]], shuffled)
        self.assertEqual([got[k].tolist() for k in ('real', 'shuffled', 'breaks')], [[1], [.25], [1]])
        self.assertEqual(mp.figure(got)['G'], -.75)
        got = mp.section_counts([[a, a, None, b, b]], [[2, 3]], shuffled)
        self.assertEqual([got['real'].tolist(), got['shuffled'].tolist(), got['breaks'].tolist()], [[0], [0], [1]])

    def test_interval_divides_by_the_resampled_breaks(self):
        rng = np.random.default_rng(0)
        counts = dict(real=rng.random(40), shuffled=rng.random(40) + .3, breaks=rng.integers(2, 12, 40))
        got = mp.figure(counts)
        diff, samples = counts['shuffled'] - counts['real'], []
        for draw in np.random.default_rng(20261216).integers(0, 40, size=(2000, 40)):
            samples.append(sum(diff[i] for i in draw) / sum(counts['breaks'][i] for i in draw))
        np.testing.assert_allclose(got['interval'], np.percentile(samples, [2.5, 97.5]))
        self.assertAlmostEqual(got['G'], diff.sum() / counts['breaks'].sum())
        self.assertAlmostEqual(got['G'], got['share_same_shuffled'] - got['share_same_real'])

    def test_chunk_edges_leave_real_and_shuffled_breaks(self):
        a, b = MOVES[:2]
        # Cuts of the real sizes: 1 and 3; an edge at 3 leaves the one at 1.
        labels, sizes = [[a, a, a, a, b]], [[1, 2, 2]]
        shuffled = [np.array([[1, 2, 2], [2, 2, 1], [2, 1, 2]])]  # cuts 1 3, 2 4, 2 3
        got = mp.section_counts(labels, sizes, shuffled, edges=[[0, 3]])
        self.assertEqual([got['real'].tolist(), got['breaks'].tolist()], [[1], [1]])
        # Off the edge the shuffles have cuts 1, 2, 4, 2, of which three are same; one real break is left.
        self.assertAlmostEqual(got['shuffled'][0], 3 / 4)
        whole = mp.section_counts(labels, sizes, shuffled)
        none = mp.section_counts(labels, sizes, shuffled, edges=[[0]])
        for key in whole:
            np.testing.assert_allclose(none[key], whole[key])
        gone = mp.section_counts(labels, sizes, shuffled, edges=[[0, 1, 2, 3, 4]])
        self.assertEqual([gone[k].tolist() for k in ('real', 'shuffled', 'breaks')], [[0], [0], [0]])

    def test_agreed_labels(self):
        self.assertEqual(mp.agreed([['a', 'b', None, None]], [['a', 'c', None, 'a']]), [['a', None, None, None]])

    def test_moves_per_paragraph(self):
        a, b = MOVES[:2]
        got = mp.moves_per_paragraph([[a, a, b, None]], [[1, 3]], [np.array([[1, 3], [3, 1]])])
        self.assertEqual(got, [dict(sentences=1, paragraphs=1, real=1., shuffled=.5),
                               dict(sentences=3, paragraphs=1, real=2., shuffled=2.)])


def reader(g, low, high):
    return dict(G=g, interval=[low, high], share_same_real=.2, share_same_shuffled=.2 + g) | mp.bars(g, low, high)


SHOWN, OUT, OPEN = (.1, .02, .2), (.01, -.05, .09), (.04, -.01, .12)


class ReadingTests(unittest.TestCase):
    def test_bars(self):
        for args, want in {(.05, .001, .2): (True, False), (.0499, .001, .0999): (False, True),
                           (.06, 0, .0999): (False, True), (.04, .01, .10): (False, False),
                           (.06, .01, .09): (True, False)}.items():
            with self.subTest(args):
                self.assertEqual(tuple(mp.bars(*args).values()), want)

    def test_every_reading_is_reachable(self):
        cases = {(SHOWN, SHOWN): (1, 'sentence moves group by paragraph', []),
                 (OUT, OUT): (2, 'no grouping of 0.10 or more', []),
                 (OPEN, OUT): (3, 'cannot tell at this size', []),
                 (OPEN, OPEN): (3, 'cannot tell at this size', []),
                 (SHOWN, OUT): (3, 'cannot tell at this size', ['L']),
                 (OPEN, SHOWN): (3, 'cannot tell at this size', ['D'])}
        for (l, d), want in cases.items():
            with self.subTest(want=want):
                got = mp.reading({'L': reader(*l), 'D': reader(*d), 'M': reader(*SHOWN)})
                self.assertEqual((got['number'], got['reading'], got['shown_alone']), want)
                self.assertEqual(got['qualifier'], (
                    'on labels of language models, one section from each of 40 documents, no expert or operator '
                    "judgment; the readers saw the paragraph breaks, so a grouping may be their response to them "
                    "and not the text's"))
                self.assertEqual('shares' in got, want[0] == 1)
        for l, d in itertools.product((SHOWN, OUT, OPEN), repeat=2):
            self.assertIn(mp.reading({'L': reader(*l), 'D': reader(*d)})['number'], (1, 2, 3))

    def test_interval_below_zero_is_named(self):
        got = mp.reading({'L': reader(-.1, -.2, -.01), 'D': reader(*OUT)})
        self.assertEqual((got['number'], got['wholly_below_zero']), (2, ['L']))


class PopulationTests(unittest.TestCase):
    def test_stops_when_the_paragraphs_differ(self):
        good = [[1] * 112 + [3] * 208 + [95, 95]]
        want = dict(paragraphs=322, of_one_sentence=112, pairs_inside=604, breaks=321)
        with mock.patch.object(mp, 'PARAGRAPHS', want):
            mp.check_paragraphs(good, [sum(good[0])])
            with self.assertRaisesRegex(SystemExit, 'refused'):
                mp.check_paragraphs(good, [sum(good[0]) + 1])
            with self.assertRaisesRegex(SystemExit, 'refused'):
                mp.check_paragraphs([good[0][:-1] + [94, 1]], [sum(good[0])])


class RunTests(unittest.TestCase):
    def test_one_run_writes_one_result_and_never_reuses_the_folder(self):
        sizes = invented_sizes(5)
        labels = {r: walk(sizes, seed, .6, .7) for r, seed in (('L', 1), ('D', 1), ('M', 3))}
        starts = {r: [list(range(0, sum(s), 5)) for s in sizes] for r in labels}
        data = dict(labels=labels, starts=starts, sizes=sizes, sentences=sum(map(sum, sizes)),
                    unanswered={r: 0. for r in labels})
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(mp, 'stored', return_value=data) as stored, \
                mock.patch.object(mp.mo, 'clean_commit', return_value='abc'):
            out = Path(tmp) / 'new'
            mp.run(out)
            result = json.loads((out / 'results.json').read_text())
            self.assertEqual(result['reading']['number'], 1)
            self.assertEqual(set(result['readers']), set('LDM'))
            # L and D are the same labels here, and each reader has a fresh generator.
            self.assertEqual(result['readers']['L'], result['readers']['D'])
            self.assertEqual(result['beside']['where_L_and_D_agree'], result['readers']['L'])
            self.assertEqual(set(result['beside']), {
                'off_chunk_edges', 'where_L_and_D_agree', 'first_and_last_paragraph_kept', 'moves_per_paragraph'})
            with self.assertRaisesRegex(SystemExit, 'exists'):
                mp.run(out)
            stored.assert_called_once()


if __name__ == '__main__':
    unittest.main()
