"""PL-05: synthetic checks of the document-wide placement reading (fixed seeds; no corpus, no provider)."""
import unittest

import numpy as np

from experiments import placement_candidates as pc
from experiments import placement_far as pf
from experiments import placement_wide as pw
from experiments import planted_misplacement as pm

VOCAB = [f'w{i}' for i in range(60)]
IDF = {w: 1.0 + i / 60 for i, w in enumerate(VOCAB)}


def _docs(seed, n_docs, distinct, n_par=7, size=4, dim=32):
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal(dim)
    docs = []
    for _ in range(n_docs):
        if distinct:
            topics = rng.standard_normal((n_par, dim)) * 3
            raw = [topics[j][None, :] + 0.3 * rng.standard_normal((size, dim)) for j in range(n_par)]
            toks = [[list(rng.choice(VOCAB[6 * (j % 10):6 * (j % 10) + 6], 6)) for _ in range(size)]
                    for j in range(n_par)]
        else:
            raw = [shared[None, :] + rng.standard_normal((size, dim)) for _ in range(n_par)]
            toks = [[list(rng.choice(VOCAB, 6)) for _ in range(size)] for _ in range(n_par)]
        docs.append(pf.doc_record(raw, toks, [True] * n_par))
    return docs


def _evaluate(docs, **kw):
    st = [[len(p) for p in d['centred']] for d in docs]
    dr = pf.draw_all(st, 1)
    donors = pf.donor_material(iter(docs), dr['foreign'])
    return dr, pw.evaluate(iter(docs), dr, donors, IDF, **kw)


class TestScores(unittest.TestCase):
    def test_w_never_below_n(self):
        dr, u = _evaluate(_docs(1, 6, False, n_par=8))
        for a in pw.ARMS:
            self.assertTrue(np.all(np.array(u['nat'][a]['W']) >= np.array(u['nat'][a]['N'])))
            for kind in pw.KINDS:
                self.assertTrue(np.all(np.array(u[kind][a]['W']) >= np.array(u[kind][a]['N'])), (a, kind))

    def test_w_equals_n_in_three_paragraph_middle(self):
        dr, u = _evaluate(_docs(2, 4, False, n_par=3))
        for a in pw.ARMS:
            self.assertEqual(u['nat'][a]['W'], u['nat'][a]['N'])
            self.assertEqual(u['foreign'][a]['W'], u['foreign'][a]['N'])

    def test_native_n_matches_pl02_misfit(self):
        docs = _docs(3, 3, True)
        dr, u = _evaluate(docs)
        want = {'centred': [], 'tfidf': []}
        for d in docs:
            for q in pm.hosts(len(d['centred'])):
                want['centred'].extend(pc.misfit_vec(d['centred'], q)[0])
                want['tfidf'].extend(pc.misfit_tfidf(d['tfidf'], q, IDF)[0])
        for a in pw.ARMS:
            np.testing.assert_allclose(u['nat'][a]['N'], want[a], atol=1e-12)
        own = [float(pc.pl.cosine_scorer(v, pc.pl.loo_centroids(d['centred'][q])[i][None, :])[0])
               for d in docs for q in pm.hosts(len(d['centred'])) for i, v in enumerate(d['centred'][q])]
        np.testing.assert_allclose(u['nat']['centred']['O'], -np.array(own), atol=1e-12)

    def test_plant_n_matches_pl04(self):
        docs = _docs(4, 5, True)
        dr, u = _evaluate(docs)
        far = []
        for d, row in zip(docs, dr['far']):
            for q, item in zip(pm.hosts(len(d['centred'])), row):
                if item:
                    h, s = item
                    far.append(pc.misfit_vec(pf.copy_plant(d['centred'], q, d['centred'][h][s]), q)[0][-1])
        np.testing.assert_allclose(u['far']['centred']['N'], far, atol=1e-12)

    def test_native_scores_never_see_altered_paragraph(self):
        docs = _docs(5, 4, True)
        copies = [{a: [np.array(p) if a == 'centred' else [list(s) for s in p] for p in d[a]] for a in pw.ARMS}
                  for d in docs]
        dr, u = _evaluate(docs)
        for d, c in zip(docs, copies):          # inputs unchanged by planting
            for p, cp in zip(d['centred'], c['centred']):
                np.testing.assert_array_equal(p, cp)
            self.assertEqual(d['tfidf'], c['tfidf'])
        alone = pw.evaluate(iter(docs), dr, {}, IDF, kinds=())     # natives with no plant at all
        for a in pw.ARMS:
            self.assertEqual(alone['nat'][a], u['nat'][a])


class TestFarHome(unittest.TestCase):
    def test_home_scored_without_copy(self):
        docs = _docs(6, 1, False, n_par=8)
        d = docs[0]
        q, h, s = 2, 6, 1
        sc = pw.plant_scores(d, 'centred', IDF, q, d['centred'][h][s], drop=(h, s))
        cent = np.delete(d['centred'][h], s, axis=0).mean(axis=0)
        x = d['centred'][h][s]
        self.assertAlmostEqual(sc['scores'][h], float(x @ cent / np.linalg.norm(x) / np.linalg.norm(cent)), 12)
        kept = pw.plant_scores(d, 'centred', IDF, q, x, drop=None)
        self.assertGreater(kept['scores'][h], sc['scores'][h])

    def test_left_in_copy_breaks_one_topic_naming(self):
        docs = _docs(7, 30, False, n_par=8)
        dr, u = _evaluate(docs)
        dr2, leak = _evaluate(docs, drop_home=False)
        rate = np.mean(u['far']['centred']['hit'])
        chance = np.mean(u['far']['chance'])
        self.assertLess(abs(rate - chance), 0.08)
        self.assertGreater(np.mean(leak['far']['centred']['hit']), 0.9)   # the test fails with the copy left in


class TestNaming(unittest.TestCase):
    def test_tie_with_best_is_no_hit_and_counted(self):
        n = pw.name(np.array([0.2, 0.0, 0.5, 0.5, 0.1]), q=1, home=2)
        self.assertEqual((n['hit'], n['tie']), (False, True))
        n = pw.name(np.array([0.9, 0.0, 0.5, 0.5, 0.1]), q=1, home=2)     # below the best: no hit, no tie
        self.assertEqual((n['hit'], n['tie']), (False, False))
        n = pw.name(np.array([0.4, 0.0, 0.5, 0.3, 0.1]), q=1, home=2)
        self.assertEqual((n['hit'], n['tie']), (True, False))
        n = pw.name(np.array([0.5, 0.0, 0.5, 0.3, 0.1]), q=1, home=2)
        self.assertEqual((n['hit'], n['tie'], n['rivals'], n['chance']), (False, True, 4, 0.25))

    def test_top3_and_two_neighbours(self):
        sc = np.array([0.9, 0.0, 0.5, 0.8, 0.7, 0.6, 0.1])
        n = pw.name(sc, q=1, home=5)       # fourth best of all rivals: home 0.6 above 0.5
        self.assertEqual((n['hit'], n['top3']), (False, False))
        self.assertAlmostEqual(n['chance3'], 3 / 6)
        sc[5] = 0.75
        self.assertTrue(pw.name(sc, q=1, home=5)['top3'])
        sc4 = np.array([0.9, 0.0, 0.1, 0.2])        # three rivals: always within the top 3
        self.assertTrue(pw.name(sc4, q=1, home=2)['top3'])
        self.assertEqual(pw.name(sc4, q=1, home=2)['chance3'], 1.0)
        t = pw.name_two(np.array([0.3, 0.0, 0.3]), q=1, home=0)
        self.assertEqual((t['hit'], t['tie'], t['chance']), (False, True, 0.5))
        t = pw.name_two(np.array([0.3, 0.0, 0.2]), q=1, home=0)
        self.assertEqual((t['hit'], t['chance']), (True, 0.5))
        t = pw.name_two(np.array([0.0, 0.3]), q=0, home=1)          # q with one neighbour
        self.assertEqual((t['hit'], t['chance'], t['one_neighbour']), (True, 1.0, True))


class TestThreshold(unittest.TestCase):
    def test_count_threshold_exact_without_ties(self):
        v = np.random.default_rng(8).standard_normal(5000)
        t = pw.count_threshold(v, 938)
        self.assertEqual(t['at_or_above'], 938)
        self.assertEqual(t['tied_at_threshold'], 1)
        self.assertEqual(t['threshold'], float(np.sort(v)[::-1][937]))

    def test_count_threshold_reports_ties(self):
        v = np.array([5.0, 4.0, 3.0, 3.0, 3.0, 1.0])
        t = pw.count_threshold(v, 3)
        self.assertEqual((t['threshold'], t['at_or_above'], t['tied_at_threshold']), (3.0, 5, 3))


class TestCalibration(unittest.TestCase):
    def test_distinct_topic_far_near_one(self):
        docs = _docs(11, 20, True)
        dr, u = _evaluate(docs)
        f = pw.summarise(u, 20, draws=400, check=False)
        w = f['detection']['far']['W']['all']['centred']
        self.assertGreater(w['auc'], 0.95)
        self.assertGreater(w['ci95'][0], 0.9)
        nm = f['naming']['far']['all']['centred']
        self.assertGreater(nm['hit_rate'], 0.9)
        self.assertGreater(nm['excess']['ci95'][0], 0.5)

    def test_one_topic_far_near_half_and_chance(self):
        docs = _docs(12, 40, False)
        dr, u = _evaluate(docs)
        f = pw.summarise(u, 40, draws=1000, check=False)
        w = f['detection']['far']['W']['all']['centred']
        self.assertLess(abs(w['auc'] - 0.5), 0.07)
        self.assertLessEqual(w['ci95'][0], 0.5)
        self.assertGreaterEqual(w['ci95'][1], 0.5)
        ex = f['naming']['far']['all']['centred']['excess']
        self.assertLess(abs(ex['point']), 0.05)
        self.assertLessEqual(ex['ci95'][0], 0)
        self.assertGreaterEqual(ex['ci95'][1], 0)

    def test_same_seed_same_figures(self):
        a = pw.summarise(_evaluate(_docs(13, 8, True))[1], 8, draws=200, check=False)
        b = pw.summarise(_evaluate(_docs(13, 8, True))[1], 8, draws=200, check=False)
        self.assertEqual(a, b)


class TestReading(unittest.TestCase):
    OK = dict(far_w=(0.8, (0.78, 0.82)), far_diff=(0.05, (0.02, 0.08)), far_hit=0.4,
              far_excess=(0.3, (0.2, 0.4)), near_w=0.8)

    def r(self, **kw):
        return pw.reading(**(self.OK | kw))

    def test_no_kill(self):
        got = self.r()
        self.assertEqual((got['reading'], got['killed']), ('document-wide placement holds', []))
        self.assertEqual(got['label'], pw.LABEL)

    def test_boundaries(self):
        # each bar at its boundary value is not a kill; just past it is
        self.assertEqual(self.r(far_w=(0.75, (0.7, 0.8)))['killed'], [])
        self.assertEqual(self.r(far_w=(0.7499, (0.7, 0.8)))['killed'], ['a'])
        self.assertEqual(self.r(far_diff=(0.01, (1e-9, 0.02)))['killed'], [])
        self.assertEqual(self.r(far_diff=(0.01, (0.0, 0.02)))['killed'], ['a'])
        self.assertEqual(self.r(far_diff=(-0.02, (-0.03, -0.01)))['killed'], ['a'])
        self.assertEqual(self.r(far_hit=0.25)['killed'], [])
        self.assertEqual(self.r(far_hit=0.2499)['killed'], ['b'])
        self.assertEqual(self.r(far_excess=(0.01, (1e-9, 0.02)))['killed'], [])
        self.assertEqual(self.r(far_excess=(0.01, (0.0, 0.02)))['killed'], ['b'])
        self.assertEqual(self.r(far_excess=(-0.02, (-0.03, -0.01)))['killed'], ['b'])
        self.assertEqual(self.r(near_w=0.75)['killed'], [])
        self.assertEqual(self.r(near_w=0.7499)['killed'], ['c'])

    def test_every_branch(self):
        a, b = dict(far_w=(0.7, (0.6, 0.8))), dict(far_hit=0.1)
        got = self.r(**a, **b)
        self.assertEqual((got['reading'], got['killed']), ('document-wide reading does not help', ['a', 'b']))
        got = self.r(**a, **b, near_w=0.7)
        self.assertEqual((got['reading'], got['killed']), ('document-wide reading does not help', ['a', 'b', 'c']))
        self.assertEqual(got['beside'], ['costs the neighbour case'])
        for kw, words in ((a, ['does not find far plants better']), (b, ['does not name the home']),
                          (dict(near_w=0.7), ['costs the neighbour case'])):
            got = self.r(**kw)
            self.assertEqual((got['reading'], got['named']), ('document-wide placement holds in part', words))
        got = self.r(**a, near_w=0.7)
        self.assertEqual(got['named'], ['does not find far plants better', 'costs the neighbour case'])
        got = self.r(**b, near_w=0.7)
        self.assertEqual(got['named'], ['does not name the home', 'costs the neighbour case'])

    def test_rederivation_stop_fires(self):
        good = dict(pw.EXPECT_N)
        pw.check_rederived(good, dict(pw.EXPECT_COUNTS), dict(pw.EXPECT_SHARES), pw.EXPECT_THRESHOLD)
        for k in good:
            with self.assertRaises(SystemExit):
                pw.check_rederived(good | {k: good[k] + 0.0001}, dict(pw.EXPECT_COUNTS), dict(pw.EXPECT_SHARES),
                                   pw.EXPECT_THRESHOLD)
        for k in pw.EXPECT_COUNTS:
            with self.assertRaises(SystemExit):
                pw.check_rederived(good, dict(pw.EXPECT_COUNTS) | {k: pw.EXPECT_COUNTS[k] - 1},
                                   dict(pw.EXPECT_SHARES), pw.EXPECT_THRESHOLD)
        for k in pw.EXPECT_SHARES:
            with self.assertRaises(SystemExit):
                pw.check_rederived(good, dict(pw.EXPECT_COUNTS), dict(pw.EXPECT_SHARES) | {k: 0.5},
                                   pw.EXPECT_THRESHOLD)
        with self.assertRaises(SystemExit):
            pw.check_rederived(good, dict(pw.EXPECT_COUNTS), dict(pw.EXPECT_SHARES), 0.2489)


if __name__ == '__main__':
    unittest.main()
