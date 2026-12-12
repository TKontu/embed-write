"""SQ-03 on invented label sequences only; no corpus text, no label of a real section."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_order as mo

K = len(mo.MOVES)


def draw(rng, row):
    return int(rng.choice(K, p=row))


def ring(forward, backward):
    """Invented transition table: to the next move, to the one before, the rest spread evenly."""
    p = np.full((K, K), (1 - forward - backward) / (K - 3))
    for i in range(K):
        p[i, i], p[i, (i + 1) % K], p[i, (i - 1) % K] = 0, forward, backward
    return p


def sections(p, seed, n=40, lo=10, hi=20, first=None):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        seq = [int(rng.integers(0, K)) if first is None else first]
        for _ in range(int(rng.integers(lo, hi)) - 1):
            seq.append(draw(rng, p[seq[-1]]))
        out.append(seq)
    return out


def gains(seqs):
    return mo.read_gains(seqs, mo.fit_held_out(seqs), mo.shuffle_all(seqs, np.random.default_rng(mo.SEED_SHUFFLE)))


class PlantedTests(unittest.TestCase):
    def check(self, seqs, a, b):
        got = gains(seqs)
        self.assertEqual((got['a']['shown'], got['b']['shown']), (a, b), got)
        return got

    def test_directed_order_shows_both(self):
        self.check(sections(ring(.6, .02), 1), True, True)

    def test_symmetric_order_shows_adjacency_only(self):
        self.check(sections(ring(.4, .4), 2), True, False)

    def test_no_order_shows_neither(self):
        self.check(sections(ring(1 / 8, 1 / 8), 3), False, False)

    def test_forced_openings_show_neither(self):
        self.check(sections(ring(1 / 8, 1 / 8), 4, first=0), False, False)

    def test_different_composition_shows_neither(self):
        rng = np.random.default_rng(5)
        seqs = []
        for _ in range(40):
            own = rng.choice(K, 4, replace=False)
            seq = [int(rng.choice(own))]
            while len(seq) < 14:
                seq.append(int(rng.choice([m for m in own if m != seq[-1]])))
            seqs.append(seq)
        self.check(seqs, False, False)


class SequenceTests(unittest.TestCase):
    def test_staying_longer_changes_no_gain(self):
        seqs = sections(ring(.5, .1), 6)
        rng = np.random.default_rng(0)
        longer = [[m for m in s for _ in range(int(rng.integers(1, 5)))] for s in seqs]
        merged = [[m for m, *_ in mo.runs(s)] for s in longer]
        self.assertEqual(merged, seqs)
        self.assertEqual(gains(merged), gains(seqs))

    def test_unanswered_is_left_out_before_runs_are_formed(self):
        self.assertEqual(mo.runs([1, None, 1, 2, None, 3]), [(1, 0, 2), (2, 3, 3), (3, 5, 5)])
        self.assertEqual(mo.runs([None, None]), [])

    def test_removed_other_joins_its_neighbours(self):
        other = mo.MOVES.index('other')
        self.assertEqual(mo.runs([1, other, 1, 2], drop=other), [(1, 0, 2), (2, 3, 3)])


class ShuffleTests(unittest.TestCase):
    def test_keeps_runs_ends_and_unequal_neighbours(self):
        seq = [0, 1, 2, 0, 3, 1, 4, 0, 2]
        got = mo.shuffles(seq, 200, np.random.default_rng(1))
        self.assertEqual(got.shape, (200, len(seq)))
        self.assertTrue((np.sort(got, axis=1) == np.sort(seq)).all())
        self.assertTrue((got[:, 0] == seq[0]).all() and (got[:, -1] == seq[-1]).all())
        self.assertTrue((got[:, 1:] != got[:, :-1]).all())
        self.assertGreater(len(set(map(tuple, got.tolist()))), 50)

    def test_chain_is_the_row_s_scalar_chain(self):
        """The rule written out with one scalar draw at a time gives the same shuffles and generator state."""
        seq = [0, 1, 2, 0, 3, 1, 0]
        k, rng, cur, want = len(seq), np.random.default_rng(7), list(seq), []
        for _ in range(20):
            for _ in range(10 * k):
                i = int(rng.integers(1, k - 1))
                j = int(rng.integers(1, k - 1))
                new = list(cur)
                new[i], new[j] = new[j], new[i]
                if all(x != y for x, y in zip(new, new[1:])):
                    cur = new
            want.append(cur)
        other = np.random.default_rng(7)
        self.assertEqual(mo.shuffles(seq, 20, other).tolist(), want)
        self.assertEqual(rng.random(), other.random())

    def test_reaches_every_allowed_order_about_evenly(self):
        seq = [0, 1, 2, 3, 4]
        got = [tuple(s) for s in mo.shuffles(seq, 3000, np.random.default_rng(2)).tolist()]
        share = [got.count((0, *p, 4)) / 3000 for p in itertools.permutations([1, 2, 3])]
        self.assertAlmostEqual(sum(share), 1)
        self.assertTrue(all(abs(s - 1 / 6) < .03 for s in share), share)

    def test_under_four_runs_is_its_own_shuffle_and_counts_its_transitions(self):
        rng = np.random.default_rng(3)
        before = rng.bit_generator.state
        self.assertEqual(mo.shuffles([0, 1, 2], 200, rng).tolist(), [[0, 1, 2]])
        self.assertEqual(rng.bit_generator.state, before)
        seqs = sections(ring(.6, .02), 8, n=6)
        short = seqs + [[0, 1, 2], [3]]
        shuf = mo.shuffle_all(short, np.random.default_rng(0))
        sums = mo.section_sums(short, mo.fit_held_out(short), shuf)
        self.assertEqual(sums['a'][-2:].tolist() + sums['b'][-2:].tolist(), [0, 0, 0, 0])
        self.assertEqual(sums['n'][-2:].tolist(), [2, 0])
        got = mo.read_gains(short, mo.fit_held_out(short), shuf)
        self.assertEqual(got['transitions'], sum(len(s) - 1 for s in short))
        self.assertAlmostEqual(got['a']['bits'], sums['a'].sum() / got['transitions'])


class FitTests(unittest.TestCase):
    def test_smoothing_off_the_diagonal_and_symmetric_model(self):
        c = np.zeros((K, K))
        c[0, 1], c[1, 0], c[0, 2] = 3, 1, 2
        t, s = (2 ** m for m in mo.fit(c))
        self.assertAlmostEqual(t[0, 1], 3.5 / (5 + 8 * .5))
        self.assertAlmostEqual(t[0, 3], .5 / 9)
        self.assertAlmostEqual(s[0, 1], 2.5 / (2 + 1 + 4))
        self.assertAlmostEqual(s[2, 0], 1.5 / (1 + 4))
        self.assertTrue(np.isnan(np.diag(t)).all())
        np.testing.assert_allclose(np.nansum(t, axis=1), 1)

    def test_held_out_document_never_enters_its_own_fit(self):
        seqs = sections(ring(.5, .1), 9, n=5)
        changed = seqs[:2] + [[7, 8] * 30] + seqs[3:]
        a, b = mo.fit_held_out(seqs), mo.fit_held_out(changed)
        np.testing.assert_array_equal(a[2], b[2])
        for i in (0, 1, 3, 4):
            self.assertFalse(np.array_equal(a[i], b[i], equal_nan=True))
        np.testing.assert_array_equal(a[2], mo.fit(sum(mo.count([s]) for i, s in enumerate(seqs) if i != 2)))


class GainTests(unittest.TestCase):
    def test_chunk_split_adds_up_to_adjacency(self):
        seqs = sections(ring(.5, .1), 10)
        rng = np.random.default_rng(0)
        into = [rng.random(len(s) - 1) < .3 for s in seqs]
        models, shuf = mo.fit_held_out(seqs), mo.shuffle_all(seqs, np.random.default_rng(1))
        whole = mo.section_sums(seqs, models, shuf)
        parts = [mo.section_sums(seqs, models, shuf, slots) for slots in (into, [~x for x in into])]
        np.testing.assert_allclose(parts[0]['a'] + parts[1]['a'], whole['a'])
        np.testing.assert_array_equal(parts[0]['n'] + parts[1]['n'], whole['n'])

    def test_transition_into_a_chunk(self):
        # Runs 1 1 | 2 2 2 | 3 with prompt chunks starting at 0, 2 and 4; the second transition is inside a chunk.
        self.assertEqual(mo.into_chunk(mo.runs([1, 1, 2, 2, 2, 3]), [0, 2, 4]).tolist(), [True, False])
        # An unanswered first sentence does not hide the chunk's start.
        self.assertEqual(mo.into_chunk(mo.runs([1, 1, None, 2]), [0, 2]).tolist(), [True])

    def test_shown_needs_both_floor_and_interval(self):
        self.assertTrue(mo.is_shown(.05, .001))
        self.assertFalse(mo.is_shown(.0499, .001))
        self.assertFalse(mo.is_shown(.2, 0))
        self.assertFalse(mo.is_shown(None, None))

    def test_marked_cells(self):
        counts, means = np.zeros((K, K)), np.zeros((K, K))
        for j, (c, m) in enumerate([(10, 5), (9, 5), (3, 6), (4, 6), (0, 4.9)], 1):
            counts[0, j], means[0, j] = c, m
        got = [(x['from'], x['to'], x['side']) for x in mo.marked_cells(counts, means)]
        self.assertEqual(got, [(mo.MOVES[0], mo.MOVES[1], 'at least twice'), (mo.MOVES[0], mo.MOVES[3], 'at most half')])


def deciding(a_l, b_l, a_d, b_d, below=()):
    cell = lambda name, shown: dict(shown=shown, bits=.1 if shown else 0.,
                                    interval=[-.2, -.1] if name in below else [-.1, .1])
    return {'L': {'a': cell('La', a_l), 'b': cell('Lb', b_l)}, 'D': {'a': cell('Da', a_d), 'b': cell('Db', b_d)}}


def powers(a=1., b=1., **change):
    got = {r: {'a': a, 'b': b, 'both': min(a, b)} for r in 'LD'}
    for key, value in change.items():
        got[key[0]][key[1]] = value
    return got


class ReadingTests(unittest.TestCase):
    def test_every_reading_is_reachable(self):
        cases = [
            ((1, 1, 1, 1), powers(0, 0), 1, 'sentence moves follow an order', []),
            ((1, 0, 1, 0), powers(.0, .8), 2, 'some moves stand beside each other, no direction shown', []),
            ((1, 0, 1, 0), powers(Db=.79), 2, 'some moves stand beside each other, direction: cannot tell', []),
            ((1, 1, 1, 0), powers(), 2, 'some moves stand beside each other, direction: cannot tell', ['L shows (b) alone']),
            ((0, 0, 0, 0), powers(.8, 0), 3, 'no order of sentence moves shown', []),
            ((0, 1, 0, 1), powers(.8, 0), 3, 'no order of sentence moves shown', []),
            ((0, 0, 0, 0), powers(La=.79), 4, 'cannot tell at this size', []),
            ((0, 0, 1, 1), powers(), 4, 'cannot tell at this size', ['D shows (a) alone'])]
        for flags, power, number, text, alone in cases:
            with self.subTest(flags=flags, power=power):
                got = mo.reading(deciding(*map(bool, flags)), power)
                self.assertEqual((got['number'], got['reading'], got['alone']), (number, text, alone))
                self.assertEqual(got['qualifier'], 'on labels of language models, one section from each of '
                                                   '40 documents, no expert or operator judgment')
                self.assertEqual('not strong' in got['strength'], number < 3)

    def test_every_combination_gives_one_reading_and_below_zero_is_named(self):
        for flags in itertools.product((False, True), repeat=4):
            for pa, pb in itertools.product((.5, .9), repeat=2):
                self.assertIn(mo.reading(deciding(*flags), powers(pa, pb))['number'], (1, 2, 3, 4))
        got = mo.reading(deciding(False, False, True, False, below=('La', 'Db')), powers())
        self.assertEqual(got['wholly_below_zero'], ['L (a)', 'D (b)'])


class PowerTests(unittest.TestCase):
    def test_simulated_sections_keep_length_and_first_run(self):
        seqs = [[3, 1, 2, 3], [0, 1], [5]]
        sim = mo.simulate(seqs, mo.fit(mo.count(seqs))[0], np.random.default_rng(0))
        self.assertEqual([(len(s), s[0]) for s in sim], [(4, 3), (2, 0), (1, 5)])
        self.assertTrue(all(x != y for s in sim for x, y in zip(s, s[1:])))

    def test_power_high_with_order_and_reproducible(self):
        with mock.patch.multiple(mo, POWER_SETS=6, POWER_SHUFFLES=20, POWER_DRAWS=200):
            got = mo.power(sections(ring(.6, .02), 11))
            self.assertEqual(got, mo.power(sections(ring(.6, .02), 11)))
            self.assertGreaterEqual(min(got['a'], got['b'], got['both']), .8)
            # Sections of three runs have nothing to shuffle, so no simulated set can show a gain.
            self.assertEqual(mo.power([[0, 1, 2]] * 40), dict(a=0, b=0, both=0))


class RunTests(unittest.TestCase):
    def stored(self):
        rows = {r: [[mo.MOVES[m] for m in s] for s in sections(ring(.6, .02), seed, n=40, lo=10, hi=14)]
                for r, seed in (('L', 1), ('D', 2), ('M', 3))}
        starts = {r: [list(range(0, len(s), 10 if r == 'D' else 5)) for s in rows[r]] for r in rows}
        return dict(labels=rows, starts=starts, sentences=40, unanswered={r: 0. for r in 'LDM'})

    def test_power_is_written_before_the_reading_and_the_folder_is_not_reused(self):
        seen = []
        reading = mo.reading

        def spy(*args):
            seen.append(sorted(p.name for p in out.iterdir()))
            return reading(*args)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(
                mo, POWER_SETS=2, POWER_SHUFFLES=5, POWER_DRAWS=50, SHUFFLES=10, reading=spy,
                stored=mock.Mock(side_effect=lambda: self.stored()), clean_commit=lambda: 'abc'):
            out = Path(tmp) / 'new'
            mo.run(out)
            self.assertEqual(seen, [['power.json']])
            result = json.loads((out / 'results.json').read_text())
            self.assertEqual(result['reading']['number'], 1)
            self.assertEqual(set(result['readers']), set('LDM'))
            self.assertEqual(len(result['beside']['fit_on_one_score_on_another']), 6)
            with self.assertRaisesRegex(SystemExit, 'exists'):
                mo.run(out)
            mo.stored.assert_called_once()

    def test_stops_when_the_rebuilt_population_differs(self):
        good = dict(sentences=926, sections=40, documents=40, unanswered={'L': 1 / 926, 'M': 0., 'D': 0.})
        mo.check_population(good, good['unanswered'])
        for change in (dict(sentences=925), dict(sections=39), dict(documents=39),
                       dict(unanswered={'L': 0., 'M': 0., 'D': 0.})):
            with self.subTest(change), self.assertRaisesRegex(SystemExit, 'refused'):
                mo.check_population(good | change, good['unanswered'])


if __name__ == '__main__':
    unittest.main()
