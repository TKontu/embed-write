"""PL-03: synthetic checks of placement candidates and their calibration (fixed seeds; no corpus, no provider)."""
from collections import Counter
import unittest

import numpy as np

from experiments import placement_candidates as pc
from experiments import planted_misplacement as pm


def _doc(rng, n_par, size, topics, dim=32, noise=0.3):
    return [topics[j][None, :] + noise * rng.standard_normal((size, dim)) for j in range(n_par)]


def _docs(seed, n_docs, distinct):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_docs):
        if distinct:
            out.append(_doc(rng, 6, 4, rng.standard_normal((6, 32)) * 3))
        else:
            t = rng.standard_normal(32)
            out.append(_doc(rng, 6, 4, [t] * 6, noise=1.0))
    return out


def _units(docs):
    """Sentence and paragraph units (scores, doc index) for the centred arm, as the run builds them."""
    sizes = [[len(d[h]) for h in pm.hosts(len(d))] for d in docs]
    draws = pm.draw_plants(sizes)
    sp, sn, pp, pn, dp, dn = [], [], [], [], [], []
    for k, (d, dr) in enumerate(zip(docs, draws)):
        mean = np.concatenate(d).mean(axis=0)
        cen = [p - mean for p in d]
        native = pc.native_vec(cen)
        for h in pm.hosts(len(d)):
            sn.extend(native[h][0])
            dn.extend([k] * len(native[h][0]))
        for h, (s, qd) in zip(pm.hosts(len(d)), dr):
            alt, q = pm.plant(cen, h, s, qd)
            mis, _ = pc.misfit_vec(alt, q)
            sp.append(mis[-1])
            pp.append(max(mis))
            pn.append(max(native[q][0]))
            dp.append(k)
    return (np.array(sp), np.array(dp), np.array(sn), np.array(dn), np.array(pp), np.array(pn))


class TestAuc(unittest.TestCase):
    def test_mann_whitney_mid_ranks(self):
        auc, ties = pc.auc([3, 2], [1, 2])
        self.assertAlmostEqual(auc, (1 + 1 + 1 + 0.5) / 4)
        self.assertEqual(ties, 1)
        self.assertEqual(pc.auc([1], [2])[0], 0.0)

    def test_weighted_auc_matches_duplication(self):
        rng = np.random.default_rng(5)
        p, n = rng.integers(0, 5, 30).astype(float), rng.integers(0, 5, 40).astype(float)
        dp, dn = rng.integers(0, 4, 30), rng.integers(0, 4, 40)
        w = np.array([2, 0, 1, 3])
        rep_p = np.repeat(p, w[dp])
        rep_n = np.repeat(n, w[dn])
        got = pc.boot_auc(p, dp, n, dn, np.array([[0, 0, 2, 3, 3, 3]]))
        self.assertAlmostEqual(got[0], pc.auc(rep_p, rep_n)[0])


class TestCalibration(unittest.TestCase):
    def test_distinct_topic_auc_near_one(self):
        sp, dp, sn, dn, pp, pn = _units(_docs(1, 20, True))
        self.assertGreater(pc.auc(sp, sn)[0], 0.95)
        self.assertGreater(pc.auc(pp, pn)[0], 0.9)
        idx = pm.resample_index(20, 500, pc.RESAMPLE_SEED)
        lo, _ = pc.ci(pc.boot_auc(sp, dp, sn, dn, idx))
        self.assertGreater(lo, 0.9)

    def test_one_topic_auc_near_half(self):
        sp, dp, sn, dn, pp, pn = _units(_docs(2, 40, False))
        point = pc.auc(sp, sn)[0]
        self.assertLess(abs(point - 0.5), 0.07)
        lo, hi = pc.ci(pc.boot_auc(sp, dp, sn, dn, pm.resample_index(40, 1000, pc.RESAMPLE_SEED)))
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(hi, 0.5)

    def test_paragraph_score_is_max_of_sentences(self):
        rng = np.random.default_rng(3)
        paras = [rng.standard_normal((k, 8)) for k in (3, 4, 5, 3)]
        native = pc.native_vec(paras)
        for i, (mis, _best) in enumerate(native):
            self.assertEqual(pc.paragraph_score(mis), max(mis))
            self.assertEqual(len(mis), len(paras[i]))

    def test_native_never_sees_altered(self):
        rng = np.random.default_rng(4)
        paras = [rng.standard_normal((k, 8)) for k in (3, 4, 5, 3, 4)]
        copy = [p.copy() for p in paras]
        before = pc.native_vec(paras)
        alt, q = pm.plant(paras, 2, 1, 1)
        pc.misfit_vec(alt, q)
        self.assertEqual(pc.native_vec(paras), before)
        self.assertEqual(pc.native_vec(copy), before)
        for a, b in zip(paras, copy):
            np.testing.assert_array_equal(a, b)
        # a native score depends only on its own and its neighbour paragraphs, all unaltered
        mis, best = before[0]
        ref, refb = pc.misfit_vec(paras, 0)
        self.assertEqual(mis, ref)
        self.assertEqual(best, refb)

    def test_misfit_lists_reproduce_pl02_verdicts(self):
        rng = np.random.default_rng(6)
        docs = _docs(6, 10, True) + _docs(7, 10, False)
        vocab = [f'w{i}' for i in range(40)]
        idf = {w: 1.0 + i / 40 for i, w in enumerate(vocab)}
        n_cmp = 0
        for d in docs:
            toks = [[list(rng.choice(vocab, 6)) for _ in range(len(p))] for p in d]
            for h in pm.hosts(len(d)):
                for s in range(len(d[h])):
                    for qd in (0, 1):
                        alt, q = pm.plant(d, h, s, qd)
                        mis, best = pc.misfit_vec(alt, q)
                        self.assertEqual(pc.verdict(mis, best[-1]), pm.score_vec(alt, q) | {})
                        altt, q = pm.plant(toks, h, s, qd)
                        mis, best = pc.misfit_tfidf(altt, q, idf)
                        self.assertEqual(pc.verdict(mis, best[-1]), pm.score_tfidf(altt, q, idf))
                        n_cmp += 1
        self.assertGreater(n_cmp, 500)

    def test_resampling_keeps_documents_together(self):
        # doc 0: positives all high; doc 1: positives all low. A resample drawing only doc 0 gives AUC 1.
        p = np.array([5., 5., 0., 0.])
        dp = np.array([0, 0, 1, 1])
        n = np.array([1., 1., 1., 1.])
        dn = np.array([0, 0, 1, 1])
        figs = pc.boot_auc(p, dp, n, dn, np.array([[0, 0], [1, 1], [0, 1]]))
        np.testing.assert_allclose(figs, [1.0, 0.0, 0.5])

    def test_reading_kills(self):
        ok = dict(sent=(0.8, (0.75, 0.85)), para=(0.7, (0.65, 0.75)), diff=(0.05, (0.02, 0.08)))
        self.assertEqual(pc.reading(**ok), 'placement candidates calibrated')
        for k, v in (('sent', (0.69, (0.6, 0.75))), ('sent', (0.8, (0.49, 0.9))), ('para', (0.59, (0.55, 0.62))),
                     ('para', (0.7, (0.5, 0.8))), ('diff', (0.05, (0.0, 0.1))), ('diff', (-0.05, (-0.1, -0.01)))):
            self.assertEqual(pc.reading(**(ok | {k: v})), 'not calibrated')


if __name__ == '__main__':
    unittest.main()
