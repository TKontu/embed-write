"""PL-06: synthetic checks of centroid-matched plants (fixed seeds; no corpus, no provider)."""
import copy
import unittest

import numpy as np

from experiments import placement_far as pf
from experiments import placement_matched as pmx
from experiments import placement_wide as pw
from experiments import planted_misplacement as pm

VOCAB = [f'w{i}' for i in range(60)]
IDF = {w: 1.0 + i / 60 for i, w in enumerate(VOCAB)}


def _docs(seed, n_docs, mode, n_par=8, size=4, dim=32):
    """mode 'twin': paragraph j has topic j % (n_par // 2), so each has a twin n_par // 2 away; 'one': one topic."""
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal(dim)
    docs = []
    for _ in range(n_docs):
        if mode == 'twin':
            k = n_par // 2
            topics = rng.standard_normal((k, dim)) * 3
            raw = [topics[j % k][None, :] + 0.3 * rng.standard_normal((size, dim)) for j in range(n_par)]
            toks = [[list(rng.choice(VOCAB[6 * (j % k):6 * (j % k) + 6], 6)) for _ in range(size)]
                    for j in range(n_par)]
        else:
            raw = [shared[None, :] + rng.standard_normal((size, dim)) for _ in range(n_par)]
            toks = [[list(rng.choice(VOCAB, 6)) for _ in range(size)] for _ in range(n_par)]
        docs.append(pf.doc_record(raw, toks, [True] * n_par))
    return docs


def _unit(v):
    return v / np.linalg.norm(v)


def _ref_match(d, rng):
    """Reference: per host, each far candidate draws its own sentence; q whole vs candidate without it; first max."""
    P = d['centred']
    out = []
    for q in pm.hosts(len(P)):
        cand = pf.far_candidates(q, len(P))
        if not cand:
            out.append(None)
            continue
        s = {c: int(rng.integers(len(P[c]))) for c in cand}
        uq = _unit(P[q].mean(axis=0))
        sims = [float(uq @ _unit(np.delete(P[c], s[c], axis=0).mean(axis=0))) for c in cand]
        h = cand[sims.index(max(sims))]
        out.append((h, s[h]))
    return out


def _structure(docs):
    return [[len(p) for p in d['centred']] for d in docs]


def _all(docs, drop_home=True):
    far, _ = pf.draw_far(_structure(docs))
    m = pmx.draw_matched(iter(docs), far)
    um, pull = pmx.evaluate_matched(iter(docs), m, IDF, drop_home=drop_home)
    uf = pw.evaluate(iter(docs), {'far': far}, {}, IDF, kinds=('far',))
    return far, m, um, pull, uf


class TestMatching(unittest.TestCase):
    def test_home_is_far_argmax_lowest_index(self):
        docs = _docs(1, 4, 'one', n_par=9)
        m = pmx.draw_matched(iter(docs))
        rng = np.random.default_rng(pmx.MATCH_SEED)
        for d, row in zip(docs, m['draws']):
            self.assertEqual(row, _ref_match(d, rng))
            for q, (h, s) in zip(pm.hosts(len(d['centred'])), row):
                self.assertNotIn(h, (q - 1, q, q + 1))
                self.assertTrue(0 <= s < len(d['centred'][h]))

    def test_choice_ignores_drawn_sentence_vectors(self):
        docs = _docs(13, 6, 'one', n_par=9)
        m = pmx.draw_matched(iter(docs))
        rng = np.random.default_rng(99)
        changed = 0
        for k, d in enumerate(docs):
            for j, q in enumerate(pm.hosts(len(d['centred']))):
                e = copy.deepcopy(d)
                for c, s in m['cand'][k][j]:            # replace every drawn sentence of q's candidates
                    e['centred'][c][s] = rng.standard_normal(e['centred'][c].shape[1]) * 50
                self.assertEqual(pmx.match_draws(e['centred'], q, m['cand'][k][j]), (m['draws'][k][j], False))
                changed += 1
        self.assertGreater(changed, 0)

    def test_tie_takes_lowest_and_is_counted(self):
        S = np.zeros((6, 6))
        S[2, 0] = S[2, 4] = S[2, 5] = 0.7
        self.assertEqual(pmx.match_host(S, 2), (0, True))
        S[2, 0] = 0.6
        self.assertEqual(pmx.match_host(S, 2), (4, True))
        S[2, 5] = 0.5
        self.assertEqual(pmx.match_host(S, 2), (4, False))
        self.assertEqual(pmx.match_host(np.zeros((3, 3)), 1), (None, False))

    def test_tie_counted_in_draw(self):
        rng = np.random.default_rng(2)
        base = rng.standard_normal(8)
        raw = [np.vstack([base, base]) for _ in range(5)]
        d = pf.doc_record(raw, [[['w1'], ['w2']]] * 5, [True] * 5)
        d['centred'] = [r.copy() for r in raw]                          # identical centroids: every candidate tied
        m = pmx.draw_matched(iter([d]))
        self.assertEqual(m['ties'], 3)                                   # hosts 1, 2, 3 each have two tied candidates
        self.assertEqual([len(c) for c in m['cand'][0]], [2, 2, 2])      # every candidate draws its own sentence
        self.assertEqual([x[0] for x in m['draws'][0]], [3, 0, 0])

    def test_similarity_unaltered_unit_dot(self):
        d = _docs(3, 1, 'twin')[0]
        C = np.stack([p.mean(axis=0) for p in d['centred']])
        U = C / np.linalg.norm(C, axis=1, keepdims=True)
        np.testing.assert_allclose(pmx.similarity(d['centred']), U @ U.T, atol=1e-14)
        before = pmx.similarity(d['centred'])
        _all([d])
        np.testing.assert_array_equal(pmx.similarity(d['centred']), before)

    def test_draws_independent_of_scoring(self):
        docs = _docs(4, 5, 'twin')
        far, _ = pf.draw_far(_structure(docs))
        a = pmx.draw_matched(iter(docs), far)
        scr = copy.deepcopy(docs)
        for d in scr:                                   # change what scoring reads in the TF-IDF arm
            d['tfidf'] = [[['w0'] for _ in p] for p in d['tfidf']]
        pmx.evaluate_matched(iter(docs), a, IDF)
        b = pmx.draw_matched(iter(scr), far)
        self.assertEqual(a['draws'], b['draws'])
        self.assertEqual(a['hosts'], b['hosts'])

    def test_no_candidate_counted_draws_nothing(self):
        docs = _docs(5, 2, 'one', n_par=3) + _docs(6, 1, 'one', n_par=6)
        m = pmx.draw_matched(iter(docs))
        self.assertEqual(m['skipped'], 2)
        self.assertEqual(m['draws'][0], [None])
        self.assertTrue(all(x is not None for x in m['draws'][2]))
        # the generator is not advanced by a host with no candidate
        m2 = pmx.draw_matched(iter(docs[2:]))
        self.assertEqual(m['draws'][2], m2['draws'][0])
        um, pull = pmx.evaluate_matched(iter(docs), m, IDF)
        self.assertEqual(um['far_skipped'], 2)
        self.assertEqual(len(um['far']['dp']), 4)


class TestScoring(unittest.TestCase):
    def test_home_scored_without_copy(self):
        docs = _docs(7, 40, 'one')
        _, m, um, pull, uf = _all(docs)
        f = pmx.summarise(um, pull, uf, m, 40, draws=300, check=False)
        nm = f['naming']['all']['centred']
        self.assertLess(abs(nm['hit_rate'] - nm['mean_chance']), 0.08)
        _, _, leak, lpull, _ = _all(docs, drop_home=False)
        self.assertGreater(np.mean(leak['far']['centred']['hit']), 0.9)   # the test fails with the copy left in

    def test_native_pull_reads_unaltered_whole(self):
        docs = _docs(8, 3, 'twin')
        pristine = copy.deepcopy(docs)
        m = pmx.draw_matched(iter(docs))
        _, pull = pmx.evaluate_matched(iter(docs), m, IDF)
        for k, (d, row) in enumerate(zip(pristine, m['draws'])):
            for a in pw.ARMS:
                R = pw.reps(d[a], a, IDF)
                shares, ties = [], 0
                P = d['centred']
                for q, item, cs in zip(pm.hosts(len(d[a])), row, m['cand'][k]):
                    hits = []
                    for i, x in enumerate(d[a][q]):
                        uq = _unit(np.delete(P[q], i, axis=0).mean(axis=0))
                        sims = [float(uq @ _unit(np.delete(P[c], s, axis=0).mean(axis=0))) for c, s in cs]
                        h = cs[sims.index(max(sims))][0]
                        nm = pw.name(pw.score_all(x, R, a, IDF), q, h)
                        hits.append(nm['hit'])
                        ties += nm['tie']
                    shares.append(np.mean(hits))
                self.assertAlmostEqual(pull[a]['share_sum'][k], sum(shares), 12)
                self.assertEqual(pull[a]['hosts'][k], len(shares))
                self.assertEqual(pull[a]['ties'][k], ties)


class TestCalibration(unittest.TestCase):
    def test_twin_topics_named_near_one(self):
        docs = _docs(9, 20, 'twin')
        far, m, um, pull, uf = _all(docs)
        f = pmx.summarise(um, pull, uf, m, 20, draws=300, check=False)
        self.assertGreater(f['naming']['all']['centred']['hit_rate'], 0.95)

    def test_one_topic_half_chance_no_gain(self):
        for size in (4, 12):
            with self.subTest(size=size):
                docs = _docs(10, 40, 'one', size=size)
                far, m, um, pull, uf = _all(docs)
                f = pmx.summarise(um, pull, uf, m, 40, draws=1000, check=False)
                w = f['detection']['W']['all']['centred']
                self.assertLess(abs(w['auc'] - 0.5), 0.05)
                self.assertLessEqual(w['ci95'][0], 0.5)
                self.assertGreaterEqual(w['ci95'][1], 0.5)
                nm = f['naming']['all']['centred']
                self.assertLess(abs(nm['hit_rate'] - nm['mean_chance']), 0.05)
                chance = nm['mean_chance']
                self.assertLess(abs(f['native_pull']['centred']['rate'] - chance), 0.02)
                g = f['naming_gain']['centred']
                self.assertLessEqual(g['ci95'][0], 0)
                self.assertGreaterEqual(g['ci95'][1], 0)

    def test_unrelated_sentence_no_gain(self):
        docs = _docs(14, 40, 'twin')
        far, m, um, pull, uf = _all(docs)
        rng = np.random.default_rng(5)
        noisy = copy.deepcopy(docs)
        for d, row in zip(noisy, m['draws']):            # the drawn sentence becomes unrelated to its home
            for h, s in row:
                d['centred'][h][s] = rng.standard_normal(d['centred'][h].shape[1]) * 3
                d['tfidf'][h][s] = list(rng.choice(VOCAB, 6))
        um2, pull2 = pmx.evaluate_matched(iter(noisy), m, IDF)   # homes and draws fixed before the change
        f = pmx.summarise(um2, pull2, uf, m, 40, draws=500, check=False)
        self.assertLessEqual(f['naming_gain']['centred']['ci95'][0], 0.02)

    def test_gain_interval_is_per_resample_difference(self):
        idx = np.array([[0, 1], [0, 0], [1, 1]])
        g = pmx.gain_block(np.array([2., 0.]), np.array([2., 1.]), np.array([1., 0.5]), np.array([2., 1.]), idx)
        self.assertAlmostEqual(g['point'], 2 / 3 - 1.5 / 3)
        self.assertEqual(g['resamples_dropped'], 0)
        np.testing.assert_allclose(sorted(g['per_resample']), sorted([2 / 3 - 1.5 / 3, 1 - 0.5, 0 - 0.5]))
        g = pmx.gain_block(np.array([2., 0.]), np.array([2., 0.]), np.array([1., 0.]), np.array([2., 0.]), idx)
        self.assertEqual(g['resamples_dropped'], 1)

    def test_rank_bands_partition(self):
        self.assertEqual([pmx.rank_band(r, 9) for r in range(1, 10)], ['top'] * 3 + ['middle'] * 3 + ['bottom'] * 3)
        self.assertEqual([pmx.rank_band(r, 2) for r in (1, 2)], ['middle', 'bottom'])
        docs = _docs(11, 6, 'twin', n_par=10)
        far, m, um, pull, uf = _all(docs)
        f = pmx.summarise(um, pull, uf, m, 6, draws=100, check=False)
        rb = f['far_by_similarity_rank']
        self.assertEqual(sum(rb[b]['plants'] for b in ('top', 'middle', 'bottom')), len(uf['far']['dp']))

    def test_same_seed_same_figures(self):
        def one():
            docs = _docs(12, 8, 'twin')
            far, m, um, pull, uf = _all(docs)
            return pmx.summarise(um, pull, uf, m, 8, draws=200, check=False)
        self.assertEqual(one(), one())


class TestReading(unittest.TestCase):
    OK = dict(w=0.8, w_ci=(0.75, 0.85), hit=0.4, gain_ci=(0.05, 0.1), wo_ci=(0.01, 0.03))

    def r(self, **kw):
        return pmx.reading(**(self.OK | kw))

    def test_no_kill(self):
        got = self.r()
        self.assertEqual((got['reading'], got['killed']), ('document-wide placement holds for centroid-matched plants', []))
        self.assertEqual(got['label'], 'machine-planted calibration; real misplacements not measured')

    def test_boundaries(self):
        self.assertEqual(self.r(w=0.70)['killed'], [])
        self.assertEqual(self.r(w=0.6999)['killed'], ['a'])
        self.assertEqual(self.r(w_ci=(0.5 + 1e-9, 0.9))['killed'], [])
        self.assertEqual(self.r(w_ci=(0.5, 0.9))['killed'], ['a'])
        self.assertEqual(self.r(hit=0.25)['killed'], [])
        self.assertEqual(self.r(hit=0.2499)['killed'], ['b'])
        self.assertEqual(self.r(gain_ci=(1e-9, 0.1))['killed'], [])
        self.assertEqual(self.r(gain_ci=(0.0, 0.1))['killed'], ['b'])
        self.assertEqual(self.r(wo_ci=(1e-9, 0.1))['killed'], [])
        self.assertEqual(self.r(wo_ci=(0.0, 0.1))['killed'], ['c'])

    def test_every_branch(self):
        a, b, c = dict(w=0.6), dict(hit=0.1), dict(wo_ci=(-0.1, 0.0))
        got = self.r(**a, **b)
        self.assertEqual((got['reading'], got['beside']),
                         ('document-wide placement does not hold for centroid-matched plants', []))
        got = self.r(**a, **b, **c)
        self.assertEqual((got['reading'], got['beside']),
                         ('document-wide placement does not hold for centroid-matched plants', ['adds nothing to own fit']))
        part = 'document-wide placement holds in part for centroid-matched plants'
        for kw, words in ((a, ['does not find matched plants']), (b, ['does not name the home beyond the matching']),
                          (c, ['adds nothing to own fit']),
                          (a | c, ['does not find matched plants', 'adds nothing to own fit']),
                          (b | c, ['does not name the home beyond the matching', 'adds nothing to own fit'])):
            got = self.r(**kw)
            self.assertEqual((got['reading'], got['named']), (part, words))

    def test_rederivation_stop_fires(self):
        good = dict(pmx.EXPECT)
        pmx.check_rederived(good)
        for k, v in good.items():
            with self.assertRaises(SystemExit):
                pmx.check_rederived(good | {k: v + (0.0001 if isinstance(v, float) else 1)})

    def test_pl05_results_stop(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'results.json'
            with self.assertRaises(SystemExit):
                pmx.read_pl05(p)
            p.write_text('{}', encoding='utf-8')
            with self.assertRaises(SystemExit):
                pmx.read_pl05(p)


if __name__ == '__main__':
    unittest.main()
