"""BU-01: bottom-up clusters against position. Synthetic vectors only, fixed seeds."""
import inspect
import unittest
from unittest import mock

import numpy as np

from experiments import bottom_up_clusters as bu

SHUF, DRAWS = 200, 400


def synth(seed=1, n_docs=24, dim=24, plant=None, doc_signal=0.0, length_signal=False, boundary=False):
    """Documents of sections of 3-5 paragraphs of 3-6 sentences; ``plant`` adds position directions."""
    rng = np.random.default_rng(seed)
    E = np.eye(dim)
    docs = []
    for d in range(n_docs):
        doc_topic = rng.normal(size=dim) * (doc_signal or 0.3)
        vecs, para, sect, words, ids = [], [], [], [], []
        p_no = 0
        for s in range(rng.integers(3, 6)):
            sect_topic = rng.normal(size=dim) * (3.0 if boundary else 0.3)
            n_p = int(rng.integers(3, 6))
            for pi in range(n_p):
                para_topic = rng.normal(size=dim) * (3.0 if boundary else 0.3)
                n_s = int(rng.integers(3, 7))
                for si in range(n_s):
                    v = doc_topic + sect_topic + para_topic + rng.normal(size=dim) * (0.1 if boundary else 1.0)
                    w = int(rng.integers(5, 40))
                    if plant:
                        if si == 0:
                            v = v + 4 * E[0]
                        elif si == n_s - 1:
                            v = v + 4 * E[1]
                        if pi == 0:
                            v = v + 4 * E[2]
                        elif pi == n_p - 1:
                            v = v + 4 * E[3]
                    if length_signal:
                        w = int(rng.integers(30, 40)) if si == 0 else int(rng.integers(5, 15))
                        v = v + 0.4 * (w - 20) * E[0]
                    vecs.append(v)
                    para.append(p_no)
                    sect.append(f's{s}')
                    words.append(w)
                    ids.append(f'd{d}-{len(ids)}')
                p_no += 1
        docs.append({'doc': f'doc{d:02d}', 'area': f'a{d % 2}', 'vecs': np.array(vecs, np.float32),
                     'para': para, 'sect': sect, 'words': words, 'ids': ids})
    return docs


def analyse(docs, **kw):
    kw.setdefault('n_shuffles', SHUF)
    kw.setdefault('n_draws', DRAWS)
    kw.setdefault('ks', (8,))
    return bu.analyse([(d['doc'], d['area']) for d in docs], lambda keep: (d for d in docs if d['doc'] in keep), **kw)


def ci_has_zero(ci):
    return ci[0] <= 0 <= ci[1]


class Split(unittest.TestCase):
    def test_no_document_in_both_halves_and_alternate_within_area(self):
        meta = [('d3', 'x'), ('d1', 'x'), ('d2', 'y'), ('d4', 'x'), ('d5', 'y'), ('d0', 'x')]
        fit, read = bu.split_documents(meta)
        self.assertFalse(fit & read)
        self.assertEqual(fit | read, {m[0] for m in meta})
        self.assertEqual(fit, {'d0', 'd3', 'd2'})


class Removal(unittest.TestCase):
    def test_local_window_and_unit_length(self):
        rng = np.random.default_rng(0)
        V = rng.normal(size=(14, 6))
        doc = np.array([0] * 12 + [1] + [2])
        R, kept = bu.local_residuals(V, doc)
        self.assertEqual(kept.tolist(), [True] * 12 + [False, False])
        np.testing.assert_allclose(np.linalg.norm(R[kept], axis=1), 1, atol=1e-6)
        want = V[6] - V[[1, 2, 3, 4, 5, 7, 8, 9, 10, 11]].mean(axis=0)
        np.testing.assert_allclose(R[6], want / np.linalg.norm(want), atol=1e-6)
        want0 = V[0] - V[1:6].mean(axis=0)
        np.testing.assert_allclose(R[0], want0 / np.linalg.norm(want0), atol=1e-6)

    def test_other_variants_unit_length(self):
        rng = np.random.default_rng(1)
        V = rng.normal(size=(9, 5))
        doc = np.array([0] * 5 + [1] * 4)
        grp = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3])
        for R, kept in (bu.document_residuals(V, doc), (bu.unit_rows(V), np.ones(9, bool)),
                        bu.confined_residuals(V, grp)):
            np.testing.assert_allclose(np.linalg.norm(R[kept], axis=1), 1, atol=1e-6)
        R, kept = bu.confined_residuals(V, grp)
        self.assertEqual(kept.tolist(), [True] * 8 + [False])
        want = V[0] - V[[1, 2]].mean(axis=0)
        np.testing.assert_allclose(R[0], want / np.linalg.norm(want), atol=1e-6)


class Pieces(unittest.TestCase):
    def test_targets(self):
        self.assertEqual([bu.edge(i, 4) for i in range(4)], [0, 1, 1, 2])
        self.assertEqual([bu.third(i, 7) for i in range(7)], [0, 0, 0, 1, 1, 2, 2])

    def test_length_bins_ties_go_low(self):
        edges = bu.length_edges(np.arange(1, 17))
        self.assertEqual(len(edges), 7)
        self.assertEqual(bu.bin_of(np.array([edges[0], edges[0] + 1]), edges).tolist(), [0, 1])
        self.assertEqual(bu.bin_of(np.array([0, 1000]), edges).tolist(), [0, 7])

    def test_shuffle_permutes_only_inside_unit(self):
        y = np.array([0, 1, 2, 0, 1, 2, 2, 0, 1, 1])
        g = np.array([5, 5, 5, 3, 3, 3, 3, 9, 9, 9])
        S = bu.draw_shuffles(y, g, 50, np.random.default_rng(7))
        self.assertEqual(S.shape, (50, 10))
        for gid in np.unique(g):
            m = g == gid
            for row in S:
                self.assertEqual(sorted(row[m]), sorted(y[m]))
        self.assertTrue((S != y).any())

    def test_share_bounds(self):
        T = np.array([[10, 0, 0], [0, 10, 0], [0, 0, 10]], float)
        self.assertAlmostEqual(float(bu.share(T)), 1.0)
        self.assertAlmostEqual(float(bu.share(np.ones((4, 3)))), 0.0)

    def test_kmeans_takes_no_position_and_finds_blobs(self):
        self.assertEqual(list(inspect.signature(bu.kmeans_fit).parameters), ['X', 'k', 'restarts', 'seed', 'iters'])
        rng = np.random.default_rng(2)
        X = bu.unit_rows(np.concatenate([rng.normal(size=(30, 4)) * 0.05 + c for c in np.eye(4) * 3]))
        C = bu.kmeans_fit(X, 4)
        lab = bu.assign(X, C)
        self.assertEqual(len({tuple(np.unique(lab[i * 30:(i + 1) * 30])) for i in range(4)}), 4)


class Synthetic(unittest.TestCase):
    def test_planted_position_passes_t1_and_p1(self):
        res = analyse(synth(plant=True))
        for lvl, t in (('sentence', 'T1'), ('paragraph', 'P1')):
            r = res['levels'][lvl]['local']['8'][t]
            self.assertFalse(r['killed'], (t, r))
            self.assertGreater(r['cluster']['figure'], 0.01)

    def test_document_only_signal_gives_intervals_with_zero(self):
        res = analyse(synth(doc_signal=5.0))
        for v in ('raw', 'local'):
            for lvl, ts in (('sentence', ('T1', 'T2')), ('paragraph', ('P1', 'P2'))):
                for t in ts:
                    r = res['levels'][lvl][v]['8'][t]
                    self.assertTrue(ci_has_zero(r['cluster']['ci_deciding']), (v, t, r['cluster']))

    def test_length_only_fails_on_rival(self):
        res = analyse(synth(length_signal=True))
        r = res['levels']['sentence']['local']['8']['T1']
        self.assertGreater(r['rival']['figure'], 0.05)
        self.assertTrue(r['killed'])
        self.assertLessEqual(r['difference']['ci_deciding'][0], 0)

    def test_boundary_topics_without_position_give_zero(self):
        res = analyse(synth(boundary=True))
        for lvl, t in (('sentence', 'T1'), ('paragraph', 'P1')):
            self.assertTrue(ci_has_zero(res['levels'][lvl]['confined']['8'][t]['cluster']['ci_deciding']))
        chk = bu.boundary_check(n_shuffles=SHUF, n_draws=DRAWS)
        self.assertIn('holds', chk)

    def test_read_half_never_fits_centres_or_bins(self):
        docs = synth(plant=True, n_docs=12)
        fit, _ = bu.split_documents([(d['doc'], d['area']) for d in docs])
        base = analyse(docs)
        changed = [dict(d) for d in docs]
        for d in changed:
            if d['doc'] not in fit:
                d['vecs'] = d['vecs'][::-1] * 3 + 1
                d['words'] = [w * 7 for w in d['words']]
        other = analyse(changed)
        for lvl in ('sentence', 'paragraph'):
            np.testing.assert_array_equal(base['fitted'][lvl]['edges'], other['fitted'][lvl]['edges'])
            for v in bu.VARIANTS[lvl]:
                np.testing.assert_array_equal(base['fitted'][lvl]['centres'][v][8], other['fitted'][lvl]['centres'][v][8])

    def test_clustering_receives_only_residual_matrices(self):
        docs = synth(n_docs=8)
        calls = []
        real = bu.kmeans_fit

        def spy(X, k, restarts=10, seed=bu.SEED, iters=100):
            calls.append(X)
            return real(X, k, restarts, seed, iters)
        with mock.patch.object(bu, 'kmeans_fit', spy):
            analyse(docs, n_shuffles=20, n_draws=20)
        self.assertTrue(calls)
        for X in calls:
            self.assertEqual(X.shape[1], 24)
            np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)

    def test_reading_rules(self):
        ok = {'killed': False}
        bad = {'killed': True}
        lv = {'T1': ok, 'T2': bad, 'P1': ok, 'P2': bad}
        cf = {'T1': bad, 'P1': ok}
        out = bu.readings(lv, cf, boundary_holds=True)
        self.assertEqual(out['T1'], 'not separable from a boundary effect')
        self.assertEqual(out['P1'], bu.PASS)
        self.assertEqual(out['T2'], bu.FAIL)
        out2 = bu.readings(lv, {'T1': ok, 'P1': bad}, boundary_holds=False)
        self.assertEqual(out2['T1'], bu.PASS)
        self.assertEqual(out2['P1'], bu.FAIL)
        self.assertIn('weak', bu.row_reading({'T1': bu.PASS, 'T2': bu.FAIL, 'P1': bu.FAIL, 'P2': bu.FAIL}))
        self.assertIn('no line-up shown on any target', bu.row_reading(dict.fromkeys(('T1', 'T2', 'P1', 'P2'), bu.FAIL)))


if __name__ == '__main__':
    unittest.main()
