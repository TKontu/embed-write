"""Synthetic tests of MV-09 (experiments/moves_inventory.py): draws, centring, kappa, kill/revision/reading, budget."""
import math
import unittest

import numpy as np

from experiments import move_discovery as md
from experiments import moves_inventory as mi


class DrawTests(unittest.TestCase):
    def test_three_disjoint_draws_with_cap_and_seeds(self):
        doc = np.repeat(np.arange(65), 100)
        draws = mi.three_draws(doc, size=600, share=0.05, seeds=(1, 2, 3))
        sets = [set(d.tolist()) for d in draws]
        self.assertTrue(all(len(s) == 600 for s in sets))
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        for d in draws:
            self.assertLessEqual(np.bincount(doc[d]).max(), 30)
        again = mi.three_draws(doc, size=600, share=0.05, seeds=(1, 2, 3))
        self.assertTrue(all((a == b).all() for a, b in zip(draws, again)))
        other = mi.three_draws(doc, size=600, share=0.05, seeds=(4, 2, 3))
        self.assertFalse((draws[0] == other[0]).all())

    def test_reread_is_inside_draw(self):
        d = np.arange(1000, 1600)
        r = mi.reread_ids(d, 150, seed=5)
        self.assertEqual(len(set(r.tolist())), 150)
        self.assertTrue(set(r.tolist()) <= set(d.tolist()))


class CentringTests(unittest.TestCase):
    def test_document_mean_removed_unit_length(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(30, 4)).astype(np.float32)
        doc = np.repeat([0, 1, 2], 10)
        X[doc == 1] += 5
        Y = mi.centre(X.copy(), doc)
        np.testing.assert_allclose(np.linalg.norm(Y, axis=1), 1, atol=1e-5)
        Z = X.copy()
        for d in range(3):
            Z[doc == d] -= Z[doc == d].mean(0)
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        np.testing.assert_allclose(Y, Z, atol=1e-5)

    def test_kmeans_and_ari(self):
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal(c, 0.05, size=(50, 3)) for c in ([1, 0, 0], [0, 1, 0], [0, 0, 1])]).astype(np.float32)
        a, b = mi.kmeans(X, 3, seed=0), mi.kmeans(X, 3, seed=7)
        self.assertAlmostEqual(mi.ari(a, b), 1.0)
        self.assertAlmostEqual(mi.ari([0, 0, 1, 1], [1, 1, 0, 0]), 1.0)
        self.assertLess(abs(mi.ari([0, 1, 0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 0, 0, 1, 1])), 0.2)

    def test_nmi_matches_move_discovery(self):
        a, b = [0, 0, 1, 1, 2, 2, 2], ['x', 'x', 'y', 'x', 'y', 'y', 'z']
        table = {}
        for x, y in zip(a, b):
            table.setdefault(x, {}).setdefault(y, 0)
            table[x][y] += 1
        self.assertAlmostEqual(mi.nmi(a, b), md._nmi_table(list(table.values())))


class KappaTests(unittest.TestCase):
    # Known table: 20 x/x, 5 x/y, 10 y/x, 15 y/y -> po 0.7, pe 0.5*0.6 + 0.5*0.4 = 0.5, kappa 0.4.
    A = ['x'] * 25 + ['y'] * 25
    B = ['x'] * 20 + ['y'] * 5 + ['x'] * 10 + ['y'] * 15

    def test_kappa_known_table(self):
        self.assertAlmostEqual(mi.kappa(self.A, self.B), 0.4)
        self.assertAlmostEqual(mi.kappa(self.A, self.B, np.ones(50) * 3), 0.4)

    def test_per_move_one_against_rest(self):
        a = ['x', 'x', 'y', 'z', 'z', 'y']
        b = ['x', 'y', 'y', 'z', 'x', 'y']
        k = mi.move_kappa(a, b, 'x')
        aa = [v == 'x' for v in a]
        bb = [v == 'x' for v in b]
        po = np.mean([p == q for p, q in zip(aa, bb)])
        pe = np.mean(aa) * np.mean(bb) + (1 - np.mean(aa)) * (1 - np.mean(bb))
        self.assertAlmostEqual(k, (po - pe) / (1 - pe))

    def test_bootstrap_interval_contains_point(self):
        doc = np.arange(50) % 10
        got = mi.agreement(self.A, self.B, doc, ['x', 'y'], draws=200, seed=3)
        lo, hi = got['kappa_ci']
        self.assertLessEqual(lo, got['kappa'])
        self.assertGreaterEqual(hi, got['kappa'])
        self.assertAlmostEqual(got['share_a']['x'], 0.5)


class RuleTests(unittest.TestCase):
    MOVES = ['m1', 'm2', 'm3']

    def rule(self, overall, kap, sa=None, sb=None, hi=0.9, cross=0.7, revised=False):
        sa = sa or {m: 0.3 for m in self.MOVES}
        sb = sb or {m: 0.3 for m in self.MOVES}
        return mi.verdict(overall, kap, sa, sb, hi, cross, self.MOVES, revised)

    def test_kill(self):
        v = self.rule(0.39, {'m1': 0.5, 'm2': 0.5, 'm3': 0.5})
        self.assertTrue(v['killed'])
        self.assertEqual(v['reading'], 'killed')
        self.assertFalse(v['revision_due'])

    def test_revision_condition_kappa_and_share(self):
        v = self.rule(0.5, {'m1': 0.29, 'm2': 0.5, 'm3': 0.5})
        self.assertEqual(v['revision_moves'], ['m1'])
        self.assertTrue(v['revision_due'])
        v = self.rule(0.5, {'m1': 0.5, 'm2': 0.5, 'm3': 0.5}, sa={'m1': 0.3, 'm2': 0.3, 'm3': 0.02},
                      sb={'m1': 0.3, 'm2': 0.3, 'm3': 0.029})
        self.assertEqual(v['revision_moves'], ['m3'])
        v = self.rule(0.5, {'m1': 0.5, 'm2': 0.5, 'm3': 0.5}, sa={'m1': 0.3, 'm2': 0.3, 'm3': 0.02})
        self.assertEqual(v['revision_moves'], [])
        v = self.rule(0.5, {'m1': float('nan'), 'm2': 0.5, 'm3': 0.5})
        self.assertEqual(v['revision_moves'], ['m1'])
        v = self.rule(0.5, {'m1': 0.1, 'm2': 0.5, 'm3': 0.5}, revised=True)
        self.assertFalse(v['revision_due'])
        v = self.rule(0.3, {'m1': 0.1, 'm2': 0.5, 'm3': 0.5})
        self.assertTrue(v['killed'] and v['revision_due'])

    def test_readings(self):
        v = self.rule(0.65, {'m1': 0.6, 'm2': 0.45, 'm3': 0.7})
        self.assertEqual(v['reading'], 'goes to MV-10')
        v = self.rule(0.55, {'m1': 0.6, 'm2': 0.35, 'm3': 0.7})
        self.assertEqual(v['reading'], 'goes to MV-10, weak')
        self.assertEqual(v['weak_moves'], ['m2'])
        v = self.rule(0.65, {'m1': 0.6, 'm2': 0.35, 'm3': 0.7})
        self.assertEqual(v['reading'], 'goes to MV-10, weak')

    def test_unsteady(self):
        self.assertTrue(self.rule(0.65, {m: 0.6 for m in self.MOVES}, hi=0.6, cross=0.7)['instrument_unsteady'])
        self.assertFalse(self.rule(0.65, {m: 0.6 for m in self.MOVES}, hi=0.75, cross=0.7)['instrument_unsteady'])

    def test_clusters_kill_and_best_k(self):
        rows = {6: {'median_ari': 0.5, 'nmi_document': 0.2}, 8: {'median_ari': 0.45, 'nmi_document': 0.1},
                10: {'median_ari': 0.3, 'nmi_document': 0.05}}
        self.assertEqual(mi.cluster_reading(rows), (False, 8))
        rows[8]['nmi_document'] = 0.16
        self.assertEqual(mi.cluster_reading(rows), (True, 6))


class BudgetTests(unittest.TestCase):
    def test_planned_and_refusal(self):
        self.assertEqual(mi.planned_calls(2, 600, 150, 10), 2 + 120 + 135 + 135)
        mi.check_budget(392, 800)
        with self.assertRaises(SystemExit):
            mi.check_budget(801, 800)


class ParseTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(mi.parse_phrases('1: to set the scene\n2. **gives a result**\n2: twice', 3),
                         ['to set the scene', None, None])
        self.assertEqual(mi.parse_moves('1: Describe\n2: other\n3: nonsense', 3, ['describe', 'claim']),
                         ['describe', 'other', None])

    def test_parse_accepts_bracketed_numbers_beside_the_old_forms(self):
        for form in ('1: {}\n2: {}', '1. {}\n2. {}', '1) {}\n2) {}', '1 - {}\n2 - {}', '[1]: {}\n[2]: {}',
                     '[1] {}\n[2] {}', '[1]. {}\n[2]. {}', '[1] {}\n2: {}'):
            with self.subTest(form=form):
                self.assertEqual(mi.parse_phrases(form.format('a', 'b'), 2), ['a', 'b'])
                self.assertEqual(mi.parse_moves(form.format('describe', 'claim'), 2, ['describe', 'claim']),
                                 ['describe', 'claim'])
        self.assertEqual(mi.parse_phrases('[1] a\n1: b\n2: c', 2), [None, 'c'])  # doubled
        self.assertEqual(mi.parse_phrases('[2] c', 2), [None, 'c'])  # missing
        self.assertEqual(mi.parse_moves('[1] banana\n[2]: claim', 2, ['claim']), [None, 'claim'])  # unknown
        self.assertEqual(mi.parse_phrases('2024 was a year\n1 a', 2), [None, None])  # a bare number needs a mark


if __name__ == '__main__':
    unittest.main()


class DeviationTests(unittest.TestCase):
    """D-041: deviation-1.json sets MiniMax's part-3 transport; its earlier part-3 replies are history."""

    def test_settings_and_history(self):
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(mi._settings(d, 'check-1.jsonl', 'minimax'), ({}, ''))
            Path(d, 'deviation-1.json').write_text(json.dumps({
                'providers': {'minimax': {'timeout': 300.0, 'max_tokens': 4096}},
                'at': '2026-12-06T18:00:00+0000', 'code_sha256': 'x'}))
            self.assertEqual(mi._settings(d, 'check-1.jsonl', 'minimax')[0], {'timeout': 300.0, 'max_tokens': 4096})
            self.assertEqual(mi._settings(d, 'check-1.jsonl', 'deepseek'), ({}, ''))
            self.assertEqual(mi._settings(d, 'names.jsonl', 'minimax'), ({}, ''))
            rows = [{'event': 'reply', 'key': 'main:0', 'provider': p, 'at': t, 'ids': [p + t], 'labels': ['x']}
                    for p, t in (('minimax', '2026-12-06T17:00:00+0000'), ('deepseek', '2026-12-06T17:00:00+0000'),
                                 ('minimax', '2026-12-06T18:05:00+0000'))]
            Path(d, 'check-1.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            got = mi.read_labels(d, 'check-1.jsonl')
            self.assertEqual(sorted(k[1:] for k in got), [('deepseek', 'deepseek2026-12-06T17:00:00+0000'),
                                                          ('minimax', 'minimax2026-12-06T18:05:00+0000')])


class TestDeviation2(unittest.TestCase):
    """D-042: deviation-2.json gives MiniMax 5 sentences to a part-3 call, same order; DeepSeek keeps 10."""

    def test_batch_from_deviation_2(self):
        import json
        import tempfile
        from pathlib import Path
        items = [{'sentence_id': f's{i}'} for i in range(23)]
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'deviation-1.json').write_text(json.dumps({
                'providers': {'minimax': {'timeout': 300.0, 'max_tokens': 4096}},
                'at': '2026-12-06T16:00:00+0000', 'code_sha256': 'x'}))
            self.assertEqual(mi.batch_size(d, 'check-1.jsonl', 'minimax'), 10)
            jobs = mi._jobs(items, 7, [('main', mi.MODELS, items, 7)], d, 'check-1.jsonl')
            self.assertEqual({j[0] for j in jobs if j[1] == 'minimax'}, {'main:0', 'main:1', 'main:2'})
            Path(d, 'deviation-2.json').write_text(json.dumps({
                'providers': {'minimax': {'timeout': 300.0, 'max_tokens': 4096, 'batch': 5}},
                'at': '2026-12-06T18:00:00+0000', 'code_sha256': 'y'}))
            self.assertEqual(mi.batch_size(d, 'check-1.jsonl', 'minimax'), 5)
            self.assertEqual(mi.batch_size(d, 'check-1.jsonl', 'deepseek'), 10)
            self.assertEqual(mi.batch_size(d, 'names.jsonl', 'minimax'), 10)
            self.assertEqual(mi._settings(d, 'check-1.jsonl', 'minimax'),
                             ({'timeout': 300.0, 'max_tokens': 4096}, '2026-12-06T18:00:00+0000'))
            jobs = mi._jobs(items, 7, [('main', mi.MODELS, items, 7)], d, 'check-1.jsonl')
            ds = [j for j in jobs if j[1] == 'deepseek']
            mm = [j for j in jobs if j[1] == 'minimax']
            self.assertEqual([j[0] for j in ds], ['main:0', 'main:1', 'main:2'])
            self.assertEqual([len(j[2]) for j in mm], [5, 5, 5, 5, 3])
            self.assertEqual(mm[0][0], 'main:b5-0')
            flat = lambda js: [it['sentence_id'] for j in js for it in j[2]]
            self.assertEqual(flat(mm), flat(ds))
