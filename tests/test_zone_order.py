"""ZP-04 (experiments/zone_order.py): synthetic tests, fixed seeds, invented zone sequences, no corpus text, no network."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import zone_order as zo

F, G, M, R, E, V, O = range(7)  # frame grounding method findings reasoning verdict other


def _sec(doc, kind, zones):
    return {'doc': doc, 'kind': kind, 'zones': list(zones)}


def _forward(kind, docs, per_doc, seed):
    """Ranked zones in ascending order, runs of 1-3 paragraphs, a few skipped zones."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(docs):
        for _ in range(per_doc):
            zs = sorted(rng.choice(6, size=4, replace=False).tolist())
            out.append(_sec(f'{kind}{d:02d}', kind, [z for z in zs for _ in range(int(rng.integers(1, 4)))]))
    return out


def _persistence(kind, docs, per_doc):
    """Persistence with a run order that does not run forward: runs (verdict, frame x5, grounding x5) and (findings,
    method x5... reversed pairs) give a forward share of exactly 0.5 and a merged tau under 0, but long low-rank runs
    late in the section give an unmerged tau over 0."""
    out = []
    for d in range(docs):
        for j in range(per_doc):
            if j % 2 == 0:
                z = [V] + [F] * 5 + [G] * 5
            else:
                z = [E] + [G] * 5 + [M] * 5
            out.append(_sec(f'{kind}{d:02d}', kind, z))
    return out


def _shuffled(kind, docs, per_doc, length, seed):
    rng = np.random.default_rng(seed)
    return [_sec(f'{kind}{d:02d}', kind, rng.integers(0, 7, length).tolist())
            for d in range(docs) for _ in range(per_doc)]


class SequenceTest(unittest.TestCase):
    def test_other_removed_then_neighbours_merged(self):
        self.assertEqual(zo.ranked_items([F, O, F], merged=True), [F])
        self.assertEqual(zo.ranked_items([F, O, F], merged=False), [F, F])
        self.assertEqual(zo.ranked_items([F, F, O, G, O, G, M], merged=True), [F, G, M])

    def test_other_paragraphs_counted(self):
        secs = [_sec('a', 'k', [F, O, F, O, O, G]), _sec('b', 'k', [O, G, M])]
        self.assertEqual(zo.kind_counts(secs)['other_removed'], 4)

    def test_forward_share_equal_merged_and_unmerged(self):
        for s in _shuffled('k', 6, 4, 9, 3) + _forward('k', 3, 3, 4) + _persistence('k', 2, 2):
            self.assertEqual(zo.forward_steps(s['zones'], merged=True), zo.forward_steps(s['zones'], merged=False))

    def test_forward_share_is_half_for_balanced(self):
        f, n = zo.forward_steps([F, V, G], merged=True)
        self.assertEqual((f, n), (1, 2))

    def test_tau_ties_and_no_untied_pair(self):
        tau, w = zo.tau_b([F, F, G])
        self.assertEqual(w, 2)
        self.assertAlmostEqual(tau, 2 / np.sqrt(3 * 2))
        self.assertEqual(zo.tau_b([G, G, G]), (None, 0))
        secs = [_sec('a', 'k', [G, G, G]), _sec('a', 'k', [F, G, M]), _sec('a', 'k', [F, O, G])]
        d = zo.doc_sums(secs, train=[_sec('z', 'k', [F, G])])
        self.assertEqual(d['tau_u_no_untied'], 1)
        self.assertEqual(d['tau_u_fewer_than_3'], 1)
        self.assertEqual(d['w_u'], 3)
        self.assertAlmostEqual(d['tau_u_num'], 3.0)

    def test_transition_tables(self):
        t = zo.transitions([_sec('a', 'k', [F, F, O, G])])
        self.assertEqual(t['unmerged']['counts'][F][F], 1)
        self.assertEqual(t['merged']['counts'][F][F], 0)
        self.assertEqual(t['merged']['counts'][O][G], 1)
        self.assertEqual(t['merged']['shares'][F][O], 1.0)


class ReadingTest(unittest.TestCase):
    def _read(self, secs, pw=0.9):
        fig = zo.kind_figures(secs, draws=400)
        return zo.reading('K', fig, pw), fig

    def test_planted_forward_reads_forward(self):
        r, _ = self._read(_forward('k', 8, 6, 11))
        self.assertEqual(r, 'order runs forward within K')

    def test_planted_persistence_reads_persistence_only(self):
        r, fig = self._read(_persistence('k', 8, 4))
        self.assertAlmostEqual(fig['forward_share']['point'], 0.5)
        self.assertEqual(r, 'order is persistence only within K')

    def test_shuffled_does_not_read_forward(self):
        r, _ = self._read(_shuffled('k', 8, 5, 8, 21))
        self.assertNotEqual(r, 'order runs forward within K')
        r2, _ = self._read(_shuffled('k', 8, 5, 8, 21), pw=0.5)
        self.assertIn(r2, ('cannot tell at this size within K', 'order is persistence only within K'))

    def test_reading_order_of_rules(self):
        def fig(fs, tm, tu):
            return {'forward_share': {zo.KEY: fs}, 'tau_merged': {zo.KEY: tm}, 'tau_unmerged': {zo.KEY: tu}}
        self.assertEqual(zo.reading('K', fig([0.51, 0.7], [0.01, 0.2], [-1, 1]), 0.1), 'order runs forward within K')
        self.assertEqual(zo.reading('K', fig([0.5, 0.7], [0.01, 0.2], [0.01, 1]), 0.1),
                         'order is persistence only within K')
        self.assertEqual(zo.reading('K', fig([0.51, 0.7], [0.0, 0.2], [0, 1]), 0.79),
                         'cannot tell at this size within K')
        self.assertEqual(zo.reading('K', fig([0.51, 0.7], [0.0, 0.2], [0, 1]), 0.8), 'no forward order within K')

    def test_held_out_never_holds_the_document(self):
        secs = _forward('k', 5, 3, 2)
        seen = []
        real = zo.doc_sums

        def spy(held, train):
            self.assertTrue({s['doc'] for s in held}.isdisjoint({s['doc'] for s in train}))
            self.assertEqual(len({s['doc'] for s in held}), 1)
            seen.append(held[0]['doc'])
            return real(held, train)
        zo.doc_sums, orig = spy, zo.doc_sums
        try:
            zo.kind_figures(secs, draws=50)
        finally:
            zo.doc_sums = orig
        self.assertEqual(sorted(seen), sorted({s['doc'] for s in secs}))

    def test_same_seed_same_figures(self):
        secs = _shuffled('k', 6, 3, 7, 5)
        self.assertEqual(json.dumps(zo._json(zo.kind_figures(secs, draws=300))),
                         json.dumps(zo._json(zo.kind_figures(secs, draws=300))))
        a = zo.kind_power(secs, sets=3, draws=50)
        self.assertEqual(a, zo.kind_power(secs, sets=3, draws=50))


class PowerTest(unittest.TestCase):
    def test_simulated_lengths_kept_by_redraw(self):
        secs = _forward('k', 4, 3, 7) + [_sec('k00', 'k', [O, F, O])]
        model = zo.fit_merged(secs)
        sim = zo.simulate(secs, model, np.random.default_rng(1))
        for s, t in zip(secs, sim):
            self.assertEqual(len(t['zones']), len(zo.merge(s['zones'])))
            self.assertTrue(all(a != b for a, b in zip(t['zones'], t['zones'][1:])))
            self.assertEqual(t['doc'], s['doc'])

    def test_power_of_strong_forward_is_high(self):
        self.assertGreaterEqual(zo.kind_power(_forward('k', 8, 6, 3), sets=10, draws=100), 0.8)


class FlagTest(unittest.TestCase):
    def test_thresholds_strict(self):
        steps = [{'p': 0.05, 'a': F, 'b': G, 'in_removed': True}, {'p': 0.0499, 'a': G, 'b': F, 'in_removed': True},
                 {'p': 0.10, 'a': M, 'b': O, 'in_removed': False}, {'p': 0.19999, 'a': O, 'b': F, 'in_removed': False},
                 {'p': 0.20, 'a': V, 'b': F, 'in_removed': True}]
        c = zo.flag_counts(steps)
        self.assertEqual(c['tested'], 5)
        self.assertEqual(c['p<0.05']['flagged'], 1)
        self.assertEqual(c['p<0.1']['flagged'], 3)
        self.assertEqual(c['p<0.2']['flagged'], 4)
        self.assertEqual(c['p<0.2']['rank_backward'], 1)
        self.assertEqual(c['p<0.2']['to_or_from_other'], 2)

    def test_rank_backward_excludes_other(self):
        steps = zo.flag_steps(_sec('a', 'k', [V, O, F]), np.full((8, 7), 1 / 7))
        self.assertEqual([(s['a'], s['b']) for s in steps], [(V, O), (O, F)])
        c = zo.flag_counts(steps)
        self.assertEqual(c['p<0.2']['rank_backward'], 0)
        self.assertEqual(c['p<0.2']['to_or_from_other'], 2)
        steps = zo.flag_steps(_sec('a', 'k', [V, V, F]), np.full((8, 7), 1 / 7))
        self.assertEqual(len(steps), 1)
        self.assertEqual(zo.flag_counts(steps)['p<0.2']['rank_backward'], 1)


class CommandTest(unittest.TestCase):
    def _data(self):
        secs = _forward('engineering', 6, 3, 1) + _shuffled('social-science', 6, 3, 6, 2) + \
            _shuffled('biology', 3, 2, 5, 3)
        return {'sections': secs}

    def test_refusals_and_results_hash(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            with self.assertRaises(SystemExit):
                zo.read_cmd(out, data=self._data(), draws=100)
            zo.power_cmd(out, data=self._data(), sets=3, draws=40)
            with self.assertRaises(SystemExit):
                zo.power_cmd(out, data=self._data(), sets=3, draws=40)
            res = zo.read_cmd(out, data=self._data(), draws=100)
            with self.assertRaises(SystemExit):
                zo.read_cmd(out, data=self._data(), draws=100)
            stored = json.loads((out / 'results.json').read_text())
            self.assertEqual(stored, json.loads(json.dumps(zo._json(res))))
            self.assertIn(zo.sha256(out / 'results.json'), (out / 'results.json.sha256').read_text())
            self.assertEqual(set(stored['readings']), {'engineering', 'social-science'})
            self.assertNotIn('reading', stored['kinds']['biology'])

    def test_rebuild_stops_on_other_counts(self):
        with self.assertRaises(SystemExit):
            zo.check_rebuilt(1621, 330, {'engineering': 395, 'social-science': 262})
        with self.assertRaises(SystemExit):
            zo.check_rebuilt(1622, 330, {'engineering': 394, 'social-science': 262})
        zo.check_rebuilt(1622, 330, {'engineering': 395, 'social-science': 262})


if __name__ == '__main__':
    unittest.main()
