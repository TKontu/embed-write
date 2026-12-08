"""ZP-05 (experiments/zone_flag.py): synthetic tests, fixed seeds, invented zone sequences, no corpus text, no network."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import zone_flag as zf
from experiments import zone_sequences as zs

F, G, M, R, E, V, O = range(7)  # frame grounding method findings reasoning verdict other


def _sec(doc, kind, zones, start=0):
    return {'doc': doc, 'kind': kind, 'zones': list(zones), 'start': start}


def _forward(kind, docs, per_doc, seed):
    """Strict forward order: 4 to 6 distinct ranked zones in ascending order."""
    rng = np.random.default_rng(seed)
    return [_sec(f'{kind}{d:02d}', kind, sorted(rng.choice(6, size=int(rng.integers(4, 7)), replace=False).tolist()), j)
            for d in range(docs) for j in range(per_doc)]


def _independent(kind, docs, per_doc, seed):
    rng = np.random.default_rng(seed)
    return [_sec(f'{kind}{d:02d}', kind, rng.integers(0, 7, int(rng.integers(3, 7))).tolist(), j)
            for d in range(docs) for j in range(per_doc)]


def _model(table):
    """An 8x7 table of probabilities (rows: start, then the 7 zones)."""
    return np.asarray(table, float)


class ScoreTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        t = rng.random((8, 7)) + 0.1
        self.m = t / t.sum(1, keepdims=True)

    def p(self, a, b):
        return self.m[0 if a is None else a + 1, b]

    def test_score_first_middle_last_by_hand(self):
        z = [G, M, R, E]
        first = -np.log2(self.p(None, G)) - np.log2(self.p(G, M)) + np.log2(self.p(None, M))
        mid = -np.log2(self.p(G, M)) - np.log2(self.p(M, R)) + np.log2(self.p(G, R))
        last = -np.log2(self.p(R, E))
        self.assertAlmostEqual(zf.score(self.m, z, 0), first)
        self.assertAlmostEqual(zf.score(self.m, z, 1), mid)
        self.assertAlmostEqual(zf.score(self.m, z, 3), last)

    def test_move(self):
        self.assertEqual(zf.move([F, G, M, R], 0, 2), [G, M, F, R])
        self.assertEqual(zf.move([F, G, M, R], 3, 0), [R, F, G, M])

    def test_plant_never_keeps_its_position(self):
        rng = np.random.default_rng(1)
        for n in (3, 4, 7):
            for i in range(n):
                js = {zf.plant_index(rng, n, i) for _ in range(300)}
                self.assertNotIn(i, js)
                self.assertEqual(js, set(range(n)) - {i})

    def test_rank_only_excludes_other(self):
        self.assertEqual(zf.rank_backward([M, F, G], 1), 1)   # M->F backward, F->G forward
        self.assertEqual(zf.rank_backward([V, F, E], 1), 1)
        self.assertEqual(zf.rank_backward([V, R, F], 1), 2)
        self.assertEqual(zf.rank_backward([V, O, F], 1), 0)   # to and from other count 0
        self.assertEqual(zf.rank_backward([O, F], 1), 0)
        self.assertEqual(zf.rank_backward([G, G, F], 0), 0)   # equal zones count 0
        self.assertEqual(zf.rank_backward([G, G, F], 1), 1)

    def test_persistence_score(self):
        self.assertEqual(zf.persistence([F, F, G], 1), 1)
        self.assertEqual(zf.persistence([F, G, F], 1), 2)
        self.assertEqual(zf.persistence([F, F], 0), 0)


class AucTest(unittest.TestCase):
    def test_mid_rank_auc(self):
        auc = zf.auc(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0]))
        # pairs: 2>1 1, 2=2 .5, 2<3 0, 4>all 3 -> 4.5 / 6
        self.assertAlmostEqual(auc, 4.5 / 6)

    def test_resampled_auc_matches_direct(self):
        rng = np.random.default_rng(3)
        dn, sn = rng.integers(0, 5, 30), rng.integers(0, 4, 30).astype(float)
        dp, sp = rng.integers(0, 5, 25), rng.integers(0, 4, 25).astype(float)
        idx = rng.integers(0, 5, size=(7, 5))
        got = zf.resampled_auc(dn, sn, dp, sp, 5, idx)
        for r in range(7):
            nat = np.concatenate([sn[dn == d] for d in idx[r]])
            pla = np.concatenate([sp[dp == d] for d in idx[r]])
            self.assertAlmostEqual(got[r], zf.auc(nat, pla))


class FoldTest(unittest.TestCase):
    def test_folds_dealt_as_the_row_says(self):
        secs = _forward('k', 12, 1, 0)
        docs, fold = zf.folds(secs)
        self.assertEqual(docs, sorted(docs))
        perm = np.random.default_rng(20261213).permutation(12)
        for j in range(12):
            self.assertEqual(fold[docs[perm[j]]], j % 5)

    def test_no_document_on_both_sides_of_a_fit(self):
        secs = _forward('k', 10, 2, 1) + [_sec('k99', 'k', [V, F, V, F], 5), _sec('k99', 'k', [O, O, O], 6)]
        docs, fold = zf.folds(secs)
        models = zf.fold_models(secs, fold)
        for f in range(5):
            train = [[zs.ZONES[x] for x in s['zones']] for s in secs if fold[s['doc']] != f]
            np.testing.assert_allclose(models[f], zs.fit_transition(train))
        m = models[fold['k99']]
        self.assertAlmostEqual(m[O + 1, O], 1 / 7)   # k99's other->other never seen in its model
        it = zf.items(secs, fold, np.random.default_rng(0))
        k = it['docs'].index('k99')
        sec = [V, F, V, F]
        want = sorted(zf.score(m, sec, i) for i in range(4)) + sorted(zf.score(m, [O, O, O], i) for i in range(3))
        got = sorted(np.asarray(it['native_score'])[np.asarray(it['native_doc']) == k].tolist())
        np.testing.assert_allclose(got, sorted(want))


class ItemsTest(unittest.TestCase):
    def test_invisible_plant_counted_and_kept(self):
        secs = [_sec(f'd{d}', 'k', [F, F, F], 0) for d in range(6)]
        docs, fold = zf.folds(secs)
        it = zf.items(secs, fold, np.random.default_rng(0))
        self.assertEqual(len(it['plant_score']), 18)
        self.assertEqual(int(np.sum(it['plant_invisible'])), 18)
        self.assertEqual(len(it['native_score']), 18)

    def test_sections_of_two_fit_but_give_no_items(self):
        secs = [_sec('a', 'k', [F, G]), _sec('b', 'k', [F, G, M]), _sec('c', 'k', [G, M])]
        docs, fold = zf.folds(secs)
        it = zf.items(secs, fold, np.random.default_rng(0))
        self.assertEqual(it['docs'], ['b'])
        self.assertEqual(len(it['native_score']), 3)
        self.assertEqual(len(it['plant_score']), 3)

    def test_thresholds_strict_at_boundaries(self):
        nat = np.arange(1, 21, dtype=float)       # quantiles 0.95, 0.90, 0.80 -> 19.05, 18.1, 16.2
        pla = np.array([19.05, 19.06, 18.1, 18.2, 16.2, 16.3, 0.0])
        got = zf.flagged_shares(nat, pla)
        self.assertAlmostEqual(got['q0.95']['threshold'], 19.05)
        self.assertAlmostEqual(got['q0.95']['plants'], 1 / 7)
        self.assertAlmostEqual(got['q0.9']['plants'], 3 / 7)
        self.assertAlmostEqual(got['q0.8']['plants'], 5 / 7)
        tied = zf.flagged_shares(np.array([0.0] * 10 + [1.0] * 10), np.array([1.0]))
        self.assertEqual(tied['q0.95']['natives'], 0.0)   # threshold 1.0, nothing strictly over it
        self.assertEqual(tied['q0.95']['plants'], 0.0)

    def test_permute_within_documents(self):
        secs = [_sec('a', 'k', [F, G, M]), _sec('a', 'k', [R, E]), _sec('b', 'k', [V, V, O])]
        p = zf.permute(secs, 7)
        self.assertEqual(sorted(p[0]['zones'] + p[1]['zones']), [F, G, M, R, E])
        self.assertEqual(sorted(p[2]['zones']), [V, V, O])
        self.assertEqual([len(s['zones']) for s in p], [3, 2, 3])
        self.assertEqual(zf.permute(secs, 7), p)


class ReadingTest(unittest.TestCase):
    def test_planted_strict_forward_reads_finds(self):
        fig = zf.kind_figures(_forward('k', 40, 3, 11), draws=400)
        self.assertGreater(fig['auc'][zf.KEY][0], 0.6)
        self.assertEqual(zf.reading('k', fig, 0.9, 0.0), 'the flag finds moved paragraphs in k')

    def test_independent_zones_do_not_read_over_half(self):
        fig = zf.kind_figures(_independent('k', 40, 3, 12), draws=400)
        self.assertLessEqual(fig['auc'][zf.KEY][0], 0.5)
        self.assertNotIn('finds', zf.reading('k', fig, 0.9, 0.0))
        self.assertLess(abs(fig['beside']['auc_permuted'] - 0.5), 0.1)

    def test_reading_rules_in_order(self):
        f = lambda lo, hi: {'auc': {zf.KEY: [lo, hi]}}
        self.assertEqual(zf.reading('K', f(0.61, 0.7), 0.1, 0.0), 'the flag finds moved paragraphs in K')
        self.assertEqual(zf.reading('K', f(0.60, 0.7), 0.1, 0.0),
                         'the flag finds moved paragraphs weakly in K; the interval includes 0.60')
        self.assertEqual(zf.reading('K', f(0.51, 0.59), 0.1, 0.0), 'the flag finds moved paragraphs weakly in K')
        self.assertEqual(zf.reading('K', f(0.5, 0.7), 0.79, 0.0), 'cannot tell at this size in K')
        self.assertEqual(zf.reading('K', f(0.5, 0.7), 0.8, 0.0), 'the flag does not find moved paragraphs in K')
        self.assertTrue(zf.reading('K', f(0.5, 0.7), 0.8, 0.06).endswith(zf.FP_CAVEAT))
        self.assertFalse(zf.reading('K', f(0.5, 0.7), 0.8, 0.05).endswith(zf.FP_CAVEAT))

    def test_same_seed_same_figures(self):
        secs = _forward('k', 15, 2, 4) + _independent('k', 5, 2, 4)
        a, b = zf.kind_figures(secs, draws=100), zf.kind_figures(secs, draws=100)
        self.assertEqual(json.dumps(zf._json(a), sort_keys=True), json.dumps(zf._json(b), sort_keys=True))
        pa = zf.kind_power(secs, 1, sets=3, draws=30)
        self.assertEqual(pa, zf.kind_power(secs, 1, sets=3, draws=30))

    def test_power_strong_forward_high_and_null_low(self):
        pw = zf.kind_power(_forward('k', 30, 3, 6), 0, sets=10, draws=100)
        self.assertGreaterEqual(pw['power'], 0.8)
        self.assertLessEqual(pw['independent_rate'], 0.2)


class CommandTest(unittest.TestCase):
    def _data(self):
        secs = [dict(s, kind='engineering') for s in _forward('e', 12, 2, 1)]
        secs += [dict(s, kind='social-science') for s in _independent('s', 12, 2, 2)]
        return {'sections': secs, 'labels': 0}

    def test_refusals_and_results_hash(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'zp05'
            with self.assertRaises(SystemExit):
                zf.read_cmd(out, data=self._data(), draws=50)
            zf.power_cmd(out, data=self._data(), sets=2, draws=20)
            with self.assertRaises(SystemExit):
                zf.power_cmd(out, data=self._data(), sets=2, draws=20)
            res = zf.read_cmd(out, data=self._data(), draws=50)
            with self.assertRaises(SystemExit):
                zf.read_cmd(out, data=self._data(), draws=50)
            text = (out / 'results.json.sha256').read_text().split()[0]
            self.assertEqual(text, zf.sha256(out / 'results.json'))
            stored = json.loads((out / 'results.json').read_text())
            self.assertEqual(stored['readings'], res['readings'])
            self.assertEqual(set(stored['kinds']), {'engineering', 'social-science'})
            k = stored['kinds']['engineering']
            self.assertEqual(k['counts']['natives'], k['counts']['plants'])

    def test_rebuild_stops_on_other_counts(self):
        with self.assertRaises(SystemExit):
            zf.check_rebuilt(1621, 330, {'engineering': 395, 'social-science': 262})
        zf.check_rebuilt(1622, 330, {'engineering': 395, 'social-science': 262})


class TextPositionTest(unittest.TestCase):
    """A section's text position is its index in its document, checked against its smallest paragraph number."""

    def _secs(self):
        # sentence ids are hash-like: their smallest string does not sort in text order
        return {('d1', 'a'): {'index': 0, 'paragraphs': [0, 1], 'sentences': ['f3', 'c9']},
                ('d1', 'b'): {'index': 1, 'paragraphs': [2, 3], 'sentences': ['a7', 'e1']},
                ('d1', 'c'): {'index': 2, 'paragraphs': [5], 'sentences': ['b2']},
                ('d2', 'x'): {'index': 0, 'paragraphs': [0], 'sentences': ['z0']},
                ('d2', 'y'): {'index': 3, 'paragraphs': [4], 'sentences': ['00']}}

    def test_position_is_index_not_smallest_sentence_id(self):
        secs = self._secs()
        pos = zf.text_positions(secs, list(secs))
        self.assertEqual(pos, {k: v['index'] for k, v in secs.items()})
        rows = [_sec(d, 'engineering', [F, G], pos[(d, k)]) for d, k in [('d1', 'c'), ('d1', 'b'), ('d1', 'a')]]
        self.assertEqual([r['start'] for r in zf.ordered(rows)], [0, 1, 2])

    def test_stops_when_index_and_paragraph_orders_disagree(self):
        secs = self._secs()
        secs[('d1', 'c')]['paragraphs'] = [1]  # index says after b, paragraphs say before
        secs[('d1', 'a')]['paragraphs'] = [0]
        with self.assertRaises(SystemExit):
            zf.text_positions(secs, list(secs))

    def test_zp03_folder_is_found_from_root(self):
        self.assertEqual(zf.zp03_dir('/r'), Path('/r') / 'moves' / 'zp03-r313')


if __name__ == '__main__':
    unittest.main()
