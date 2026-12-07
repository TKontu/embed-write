"""PL-04: synthetic checks of far and foreign plants and draw stability (fixed seeds; no corpus, no provider)."""
import unittest

import numpy as np

from experiments import placement_candidates as pc
from experiments import placement_far as pf
from experiments import planted_misplacement as pm

VOCAB = [f'w{i}' for i in range(60)]
IDF = {w: 1.0 + i / 60 for i, w in enumerate(VOCAB)}


def _docs(seed, n_docs, distinct, n_par=7, size=4, dim=32):
    """In-memory document records as ``pf.evaluate`` reads them (raw vectors, centred arm, tokens, eligibility)."""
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


def _structure(docs):
    return [[len(p) for p in d['centred']] for d in docs]


def _evaluate(docs, draws_n=2):
    st = _structure(docs)
    dr = pf.draw_all(st, draws_n)
    donors = pf.donor_material(iter(docs), dr['foreign'])
    return st, dr, pf.evaluate(iter(docs), dr, donors, IDF, draws_n)


class TestDraws(unittest.TestCase):
    def test_far_home_never_q_or_neighbour(self):
        st = [[3] * n for n in (3, 4, 5, 9, 12)] * 3
        far, skipped = pf.draw_far(st)
        seen = 0
        for sizes, row in zip(st, far):
            self.assertEqual(len(row), len(pm.hosts(len(sizes))))
            for q, item in zip(pm.hosts(len(sizes)), row):
                if item is None:
                    continue
                h, s = item
                self.assertGreaterEqual(abs(h - q), 2)
                self.assertLess(s, sizes[h])
                seen += 1
        self.assertGreater(seen, 50)
        self.assertEqual(skipped, sum(r.count(None) for r in far))

    def test_skipped_host_counted_draws_nothing(self):
        # n = 3: the only host q = 1 has no paragraph two positions away
        st = [[3, 4, 3], [3, 3, 3, 3, 3]]
        far, skipped = pf.draw_far(st)
        self.assertEqual(far[0], [None])
        self.assertEqual(skipped, 1)
        # a skipped host draws nothing: the next document's draws equal those made without the skipped document
        alone, _ = pf.draw_far([[3, 3, 3, 3, 3]])
        self.assertEqual(far[1], alone[0])

    def test_foreign_never_from_receiving_document_and_bound(self):
        st = [[3] * n for n in (3, 4, 5, 6)] * 4
        foreign = pf.draw_foreign(st)
        for k, (sizes, row) in enumerate(zip(st, foreign)):
            self.assertEqual(len(row), len(pm.hosts(len(sizes))))
            for d, p, s in row:
                self.assertNotEqual(d, k)
                self.assertLess(p, len(st[d]))
                self.assertLess(s, st[d][p])
        self.assertEqual(pf.foreign_bound(st, 0), len(st) - 1)

    def test_foreign_draw_bound_is_number_of_other_documents(self):
        st = [[3, 3, 3]] * 5
        rng = np.random.default_rng(pf.FOREIGN_SEED)
        expect = []
        for k in range(5):
            others = [j for j in range(5) if j != k]
            d = others[int(rng.integers(4))]
            expect.append((d, int(rng.integers(3)), int(rng.integers(3))))
        self.assertEqual([r[0] for r in pf.draw_foreign(st)], expect)

    def test_far_and_foreign_generators_separate(self):
        st = [[3] * 6] * 6
        far_a, _ = pf.draw_far(st)
        fo_a = pf.draw_foreign(st)
        # drawing one kind never advances the other's generator, whatever the order
        fo_b = pf.draw_foreign(st)
        far_b, _ = pf.draw_far(st)
        self.assertEqual((far_a, fo_a), (far_b, fo_b))
        dr = pf.draw_all(st, 2)
        self.assertEqual(dr['far'], far_a)
        self.assertEqual(dr['foreign'], fo_a)
        self.assertNotEqual(pf.FAR_SEED, pf.FOREIGN_SEED)

    def test_draw_zero_reproduces_pl02(self):
        st = _structure(_docs(1, 6, True))
        dr = pf.draw_all(st, 3)
        self.assertEqual(dr['near'][0], pm.draw_plants([[s[h] for h in pm.hosts(len(s))] for s in st]))
        self.assertEqual(dr['near'][2], pm.draw_plants([[s[h] for h in pm.hosts(len(s))] for s in st], pm.SEED + 2))

    def test_draws_do_not_depend_on_scoring(self):
        docs = _docs(2, 5, True)
        st = _structure(docs)
        before = pf.draw_all(st, 2)
        pf.evaluate(iter(docs), before, pf.donor_material(iter(docs), before['foreign']), IDF, 2)
        self.assertEqual(pf.draw_all(st, 2), before)
        other = _docs(99, 5, False)        # different content, same structure: same draws
        self.assertEqual(pf.draw_all(_structure(other), 2), before)

    def test_distance_bands_in_population_positions(self):
        self.assertEqual([pf.band(d) for d in (2, 3, 5, 6, 40)], ['2', '3-5', '3-5', '6+', '6+'])
        docs = _docs(3, 6, True, n_par=12)
        st, dr, u = _evaluate(docs)
        dist = [abs(h - q) for sizes, row in zip(st, dr['far'])
                for q, item in zip(pm.hosts(len(sizes)), row) if item for h in [item[0]]]
        self.assertEqual(u['far']['dist'], dist)


class TestPlants(unittest.TestCase):
    def test_copy_plant_leaves_others_unaltered(self):
        rng = np.random.default_rng(4)
        paras = [rng.standard_normal((k, 8)) for k in (3, 4, 5, 3, 4)]
        copy = [p.copy() for p in paras]
        alt = pf.copy_plant(paras, 2, paras[4][1])
        for j in (0, 1, 3, 4):
            self.assertIs(alt[j], paras[j])
            np.testing.assert_array_equal(paras[j], copy[j])
        np.testing.assert_array_equal(alt[2][:-1], copy[2])
        np.testing.assert_array_equal(alt[2][-1], copy[4][1])
        np.testing.assert_array_equal(paras[2], copy[2])
        toks = [[['a'], ['b']], [['c'], ['d'], ['e']], [['f'], ['g']]]
        talt = pf.copy_plant(toks, 1, ['z'])
        self.assertEqual(talt[1], [['c'], ['d'], ['e'], ['z']])
        self.assertEqual(toks[1], [['c'], ['d'], ['e']])
        self.assertIs(talt[0], toks[0])

    def test_foreign_centred_uses_receiving_mean(self):
        docs = _docs(5, 3, True)
        raw = docs[1]['raw'][2][1]
        got = pf.foreign_item({'raw': raw, 'toks': ['x']}, docs[0], 'centred')
        np.testing.assert_allclose(got, raw - docs[0]['mean'])
        self.assertFalse(np.allclose(got, raw - docs[1]['mean']))
        self.assertEqual(pf.foreign_item({'raw': raw, 'toks': ['x']}, docs[0], 'tfidf'), ['x'])

    def test_skipped_host_natives_stay_negatives(self):
        docs = _docs(6, 4, True, n_par=3)      # every host skipped for far
        st, dr, u = _evaluate(docs, 1)
        self.assertEqual(u['far_skipped'], 4)
        self.assertEqual(len(u['far']['dp']), 0)
        self.assertEqual(len(u['dn']), sum(len(d['centred'][1]) for d in docs))

    def test_near_matches_pl03_scores(self):
        docs = _docs(7, 5, True)
        st, dr, u = _evaluate(docs, 1)
        sp = []
        for d, row in zip(docs, dr['near'][0]):
            for h, (s, qd) in zip(pm.hosts(len(d['centred'])), row):
                alt, q = pm.plant(d['centred'], h, s, qd)
                sp.append(pc.misfit_vec(alt, q)[0][-1])
        self.assertEqual(u['near'][0]['sp']['centred'], sp)


class TestCalibration(unittest.TestCase):
    def test_distinct_topic_far_foreign_near_one(self):
        docs = _docs(11, 20, True)
        st, dr, u = _evaluate(docs, 1)
        idx = pm.resample_index(20, 500, pc.RESAMPLE_SEED)
        for kind in ('far', 'foreign'):
            b = pc._block(pf.kind_units(u, kind), idx)
            self.assertGreater(b['centred']['sentence']['auc'], 0.95, kind)
            self.assertGreater(b['centred']['sentence']['ci95'][0], 0.9, kind)

    def test_one_topic_far_foreign_near_half(self):
        docs = _docs(12, 40, False)
        st, dr, u = _evaluate(docs, 1)
        idx = pm.resample_index(40, 1000, pc.RESAMPLE_SEED)
        for kind in ('far', 'foreign'):
            b = pc._block(pf.kind_units(u, kind), idx)
            s = b['centred']['sentence']
            self.assertLess(abs(s['auc'] - 0.5), 0.07, kind)
            self.assertLessEqual(s['ci95'][0], 0.5, kind)
            self.assertGreaterEqual(s['ci95'][1], 0.5, kind)

    def test_same_seed_same_figures(self):
        a = pf.summarise(_evaluate(_docs(13, 8, True), 2)[2], 8, draws=200, check=False)
        b = pf.summarise(_evaluate(_docs(13, 8, True), 2)[2], 8, draws=200, check=False)
        self.assertEqual(a, b)
        self.assertEqual(len(a['stability']['per_draw']), 2)
        self.assertIn('tied_plants', a['stability']['per_draw'][0]['centred'])


class TestReading(unittest.TestCase):
    OK = dict(far=(0.8, (0.75, 0.85)), foreign=(0.9, (0.85, 0.95)), stab_min=0.8, stab_diffs=[0.05, 0.06])

    def test_every_branch(self):
        r = pf.reading
        self.assertEqual(r(**self.OK)['reading'], 'placement detection holds beyond the neighbour')
        got = r(**(self.OK | {'far': (0.64, (0.6, 0.7))}))
        self.assertEqual((got['reading'], got['killed']), ('holds for neighbours only', ['far']))
        got = r(**(self.OK | {'foreign': (0.8, (0.5, 0.9))}))
        self.assertEqual((got['reading'], got['killed']), ('holds for neighbours only', ['foreign']))
        got = r(**(self.OK | {'far': (0.6, (0.4, 0.7)), 'foreign': (0.6, (0.55, 0.7))}))
        self.assertEqual(got['killed'], ['far', 'foreign'])
        self.assertEqual(r(**(self.OK | {'stab_min': 0.69}))['reading'], 'not stable over draws')
        self.assertEqual(r(**(self.OK | {'stab_diffs': [0.05, 0.0]}))['reading'], 'not stable over draws')
        got = r(**(self.OK | {'far': (0.6, (0.55, 0.7)), 'stab_min': 0.6}))
        self.assertEqual(got['reading'], 'not stable over draws')
        self.assertEqual(got['killed'], ['far', 'stability'])
        self.assertEqual(got['label'], pf.LABEL)

    def test_rederivation_stop_fires(self):
        good = dict(pf.EXPECT_PL03)
        pf.check_rederived(good, dict(pc.EXPECT_PL02), pf.EXPECT_CANDIDATES)
        for k in good:
            with self.assertRaises(SystemExit):
                pf.check_rederived(good | {k: good[k] + 0.0001}, dict(pc.EXPECT_PL02), pf.EXPECT_CANDIDATES)
        with self.assertRaises(SystemExit):
            pf.check_rederived(good, dict(pc.EXPECT_PL02) | {'centred_hits': 3830}, pf.EXPECT_CANDIDATES)
        with self.assertRaises(SystemExit):
            pf.check_rederived(good, dict(pc.EXPECT_PL02), 937)


if __name__ == '__main__':
    unittest.main()
