"""PL-13: synthetic checks of the epistemic profile on matched plants (fixed seeds; no corpus, no provider)."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import placement_profile as pp
from experiments import planted_misplacement as pm

N_DOCS = 40
IDX = pm.resample_index(N_DOCS, 500, 20261209)


def _synth(seed, mode, n_par=6, size=5):
    """Profiles per document and paragraph, natives' keys and plants' keys (one plant per host, from a far paragraph).

    mode 'profile': plants' profiles come from another distribution, W is the same noise for plants and natives;
    'one': every sentence's profile from one distribution."""
    rng = np.random.default_rng(seed)
    prof, nat, pla, Wn, Wp, dn, dp = [], [], [], [], [], [], []
    for k in range(N_DOCS):
        off = 0.2 if mode == 'profile' else 0.0
        paras = [rng.standard_normal(4) * off + rng.standard_normal((size, 4)) * 0.3 for _ in range(n_par)]
        plants = []
        for q in pm.hosts(n_par):
            h = (q + 3) % n_par
            s = int(rng.integers(size))
            if mode == 'profile':
                paras[h][s] = rng.standard_normal(4) * 2.0 + 3.0
            plants.append((k, q, h, s))
        prof.append(paras)
        for q in pm.hosts(n_par):
            for i in range(size):
                nat.append((k, q, i))
                Wn.append(rng.standard_normal())
                dn.append(k)
        for key in plants:
            pla.append(key)
            Wp.append(rng.standard_normal())
            dp.append(k)
    return prof, nat, pla, np.array(Wn), np.array(Wp), np.array(dn), np.array(dp)


def _run(seed, mode):
    prof, nat, pla, Wn, Wp, dn, dp = _synth(seed, mode)
    En, Ep = pp.e_scores(prof, nat, pla)
    fold = pp.doc_folds([f'd{k:03d}' for k in range(N_DOCS)])
    fig, _ = pp.compare(Wp, Ep, dp, Wn, En, dn, fold, IDX)
    return fig


class TestEOwn(unittest.TestCase):
    def test_native_leaves_itself_out(self):
        rng = np.random.default_rng(3)
        P = rng.standard_normal((5, 4))
        for i in range(5):
            ref = np.linalg.norm(P[i] - np.delete(P, i, axis=0).mean(axis=0))
            self.assertAlmostEqual(pp.e_native(P, i), ref, places=12)
            wrong = np.linalg.norm(P[i] - P.mean(axis=0))
            self.assertNotAlmostEqual(pp.e_native(P, i), wrong, places=6)

    def test_plant_against_receiving_paragraph_as_it_was(self):
        rng = np.random.default_rng(4)
        Pq, x = rng.standard_normal((4, 4)), rng.standard_normal(4) + 5
        self.assertAlmostEqual(pp.e_plant(Pq, x), np.linalg.norm(x - Pq.mean(axis=0)), places=12)
        with_plant = np.vstack([Pq, x[None, :]]).mean(axis=0)
        self.assertNotAlmostEqual(pp.e_plant(Pq, x), np.linalg.norm(x - with_plant), places=6)

    def test_e_scores_standardise_over_natives_and_use_keys(self):
        prof, nat, pla, *_ = _synth(5, 'profile')
        rows = np.array([prof[k][q][i] for k, q, i in nat])
        mu, sd = rows.mean(axis=0), rows.std(axis=0)
        En, Ep = pp.e_scores(prof, nat, pla)
        k, q, i = nat[7]
        self.assertAlmostEqual(En[7], pp.e_native((prof[k][q] - mu) / sd, i), places=12)
        k, q, h, s = pla[3]
        self.assertAlmostEqual(Ep[3], pp.e_plant((prof[k][q] - mu) / sd, (prof[k][h][s] - mu) / sd), places=12)

    def test_missing_row_gives_nan_and_is_left_out_of_means(self):
        P = np.array([[0.0] * 4, [np.nan] * 4, [2.0] * 4])
        self.assertTrue(np.isnan(pp.e_native(P, 1)))
        self.assertAlmostEqual(pp.e_native(P, 0), np.linalg.norm(np.full(4, -2.0)), places=12)
        self.assertTrue(np.isnan(pp.e_plant(P, np.full(4, np.nan))))


class TestFolds(unittest.TestCase):
    def test_round_robin_after_shuffle_of_sorted_ids(self):
        ids = [f'd{k}' for k in (5, 1, 9, 3, 7, 2, 8)]
        f = pp.doc_folds(ids)
        order = sorted(range(len(ids)), key=lambda i: ids[i])
        perm = np.random.default_rng(pp.FOLD_SEED).permutation(len(ids))
        for j, p in enumerate(perm):
            self.assertEqual(f[order[p]], j % pp.FOLDS)

    def test_fold_never_trains_on_test_document_plants_included(self):
        rng = np.random.default_rng(6)
        doc = np.repeat(np.arange(N_DOCS), 30)
        y = (rng.random(len(doc)) < 0.2).astype(int)
        X = np.column_stack([rng.standard_normal(len(doc)), rng.standard_normal(len(doc))])
        fold = pp.doc_folds([f'd{k:03d}' for k in range(N_DOCS)])
        seen = []

        def spy(Xtr, ytr):
            seen.append((Xtr.copy(), ytr.copy()))
            return pp.fit(Xtr, ytr)
        pp.heldout(X, y, doc, fold, fit=spy)
        self.assertEqual(len(seen), pp.FOLDS)
        for f, (Xtr, ytr) in enumerate(seen):
            test_rows = X[fold[doc] == f]
            mu, sd = X[fold[doc] != f].mean(axis=0), X[fold[doc] != f].std(axis=0)
            raw = Xtr * sd + mu
            for r in test_rows[:: max(1, len(test_rows) // 20)]:
                self.assertFalse(np.any(np.all(np.isclose(raw, r), axis=1)))
            self.assertEqual(len(Xtr), int((fold[doc] != f).sum()))


class TestSynthetic(unittest.TestCase):
    def test_profile_only_plants_give_adds(self):
        fig = _run(11, 'profile')
        self.assertGreater(fig['E']['auc'], 0.8)
        self.assertGreater(fig['E']['ci95'][0], 0.5)
        r = pp.reading(fig['diff']['point'], fig['diff']['ci95'][0])
        self.assertEqual(r['reading'], pp.READINGS['none'])

    def test_profile_function_of_w_gives_adds_nothing(self):
        rng = np.random.default_rng(12)
        dn = np.repeat(np.arange(N_DOCS), 20)
        dp = np.repeat(np.arange(N_DOCS), 4)
        Wn, Wp = rng.standard_normal(len(dn)), rng.standard_normal(len(dp)) + 0.8
        fold = pp.doc_folds([f'd{k:03d}' for k in range(N_DOCS)])
        fig, _ = pp.compare(Wp, 3 * Wp + 0.5, dp, Wn, 3 * Wn + 0.5, dn, fold, IDX)
        r = pp.reading(fig['diff']['point'], fig['diff']['ci95'][0])
        self.assertEqual(r['reading'], pp.READINGS['a'])

    def test_one_profile_gives_e_near_half(self):
        fig = _run(13, 'one')
        self.assertLess(abs(fig['E']['auc'] - 0.5), 0.05)
        lo, hi = fig['E']['ci95']
        self.assertTrue(lo <= 0.5 <= hi)

    def test_same_seed_same_figures(self):
        self.assertEqual(_run(14, 'profile'), _run(14, 'profile'))


class TestKeys(unittest.TestCase):
    def test_keys_follow_evaluation_order(self):
        from experiments import placement_far as pf
        from experiments import placement_wide as pw
        from tests.test_placement_matched import IDF, _docs, _structure
        docs = _docs(21, 5, 'twin', n_par=9)
        st = _structure(docs)
        draws = pf.draw_all(st, 1)
        nat, far, near = pp._keys(draws['far'], draws['near'][0], st)
        u = pw.evaluate(iter(docs), {'near': draws['near'], 'far': draws['far']}, {}, IDF, kinds=('near', 'far'))
        self.assertEqual(len(nat), len(u['dn']))
        self.assertEqual([k for k, *_ in nat], u['dn'])
        self.assertEqual([k for k, *_ in far], u['far']['dp'])
        self.assertEqual([k for k, *_ in near], u['near']['dp'])
        self.assertEqual([abs(h - q) for _, q, h, _ in far], u['far']['dist'])
        for k, q, h, s in near:
            self.assertEqual(abs(h - q), 1)


class TestSpearman(unittest.TestCase):
    def test_midranks_and_monotone(self):
        self.assertEqual(list(pp.midranks([3, 1, 3, 2])), [3.5, 1.0, 3.5, 2.0])
        x = np.arange(10.0)
        self.assertAlmostEqual(pp.spearman(x, np.exp(x)), 1.0)
        self.assertAlmostEqual(pp.spearman(x, -x), -1.0)


class TestStops(unittest.TestCase):
    def test_rederivation_stop(self):
        pp.check_rederived(dict(pp.EXPECT))
        for key, bad in (('W', 0.7364), ('plants', 6006), ('skipped', 0), ('hits', 1980)):
            with self.assertRaises(SystemExit):
                pp.check_rederived(dict(pp.EXPECT) | {key: bad})
        pp.check_rederived(dict(pp.EXPECT) | {'W': 0.73634})

    def test_missing_score_stop_at_one_percent(self):
        pp.check_missing(100, 10000, 'natives')
        pp.check_missing(0, 10, 'plants')
        with self.assertRaises(SystemExit):
            pp.check_missing(101, 10000, 'natives')
        with self.assertRaises(SystemExit):
            pp.check_missing(61, 6007, 'plants')
        pp.check_missing(60, 6007, 'plants')

    def test_pl06_results_pinned(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(SystemExit):
                pp.read_pl06(Path(t) / 'results.json')
            p = Path(t) / 'results.json'
            p.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                pp.read_pl06(p)
        self.assertEqual(len(pp.PL06_SHA256), 64)
        self.assertTrue(pp.PL06_SHA256.startswith('4b40571b') and pp.PL06_SHA256.endswith('5d8c6d'))
        self.assertNotEqual(pp.PL06_SHA256, hashlib.sha256(b'{}').hexdigest())


class TestReading(unittest.TestCase):
    def test_branches_and_boundaries(self):
        R = pp.READINGS
        self.assertEqual(pp.reading(0.02, 0.001)['reading'], R['none'])
        self.assertEqual(pp.reading(0.01, 0.001)['reading'], R['none'])          # bar (b) at its boundary
        self.assertEqual(pp.reading(0.0099, 0.001)['reading'], R['b'])
        self.assertEqual(pp.reading(0.0099, 0.001)['killed'], ['b'])
        self.assertEqual(pp.reading(0.05, 0.0)['reading'], R['a'])              # bar (a) at its boundary
        self.assertEqual(pp.reading(0.05, 1e-9)['reading'], R['none'])
        self.assertEqual(pp.reading(0.005, -0.01)['reading'], R['a'])
        self.assertEqual(pp.reading(0.005, -0.01)['killed'], ['a', 'b'])
        for args in ((0.02, 0.001), (0.0099, 0.001), (0.05, 0.0)):
            self.assertEqual(pp.reading(*args)['label'], pp.LABEL)
        self.assertEqual(pp.LABEL,
                         'machine-planted calibration; real misplacements not measured; LLM-built epistemic scores')

    def test_controls_label_decides_nothing(self):
        self.assertTrue(pp.specific([0.001, 0.02], [0.002, 0.03]))
        self.assertFalse(pp.specific([0.0, 0.02], [0.002, 0.03]))
        self.assertFalse(pp.specific([0.001, 0.02], [-0.01, 0.03]))


if __name__ == '__main__':
    unittest.main()
