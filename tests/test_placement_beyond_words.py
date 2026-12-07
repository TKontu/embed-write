"""PL-09: synthetic checks of the placement score beyond shared words (fixed seeds; no corpus, no provider)."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import placement_beyond_words as bw
from experiments import placement_candidates as pc
from experiments import planted_misplacement as pm

DRAWS = 400


def _idx(n_docs, draws=DRAWS):
    return pm.resample_index(n_docs, draws, bw.RESAMPLE_SEED)


def _synthetic(seed, n_docs, distinct, shared_words=False):
    """Documents of 6 paragraphs x 4 sentences; every sentence has its own words (no word shared with any other
    sentence) unless ``shared_words``; units built by the module's own per-document function."""
    rng = np.random.default_rng(seed)
    plant_rng = np.random.default_rng(pm.SEED)
    P, N = [], []
    serial = 0
    for k in range(n_docs):
        if distinct:
            topics = rng.standard_normal((6, 32)) * 3
            paras = [topics[j][None, :] + 0.3 * rng.standard_normal((4, 32)) for j in range(6)]
        else:
            t = rng.standard_normal(32)
            paras = [t[None, :] + rng.standard_normal((4, 32)) for _ in range(6)]
        mean = np.concatenate(paras).mean(axis=0)
        cen = [p - mean for p in paras]
        wsets = []
        for j in range(6):
            ps = []
            for _ in range(4):
                n = int(rng.integers(3, 13))
                ps.append({f'w{serial + m}x' for m in range(n)} | ({f'para{j}w'} if shared_words else set()))
                serial += n
            wsets.append(ps)
        toks = [[sorted(s) for s in p] for p in wsets]
        idf = {}
        hs = pm.hosts(6)
        draws = pm.draw_doc(plant_rng, [4] * len(hs))
        nat, pla = bw.doc_units(cen, wsets, toks, idf, hs, draws)
        for u in nat:
            N.append(dict(u, d=k))
        for u in pla:
            P.append(dict(u, d=k))
    return bw.arrays(P), bw.arrays(N)


def _hand(pmis, pwm, psize, phit, pchance, pd, nmis, nwm, nsize, nd):
    P = {'mis': np.array(pmis, float), 'wm': np.array(pwm, float), 'size': np.array(psize, int),
         'hit': np.array(phit, float), 'chance': np.array(pchance, float), 'd': np.array(pd, int)}
    N = {'mis': np.array(nmis, float), 'wm': np.array(nwm, float), 'size': np.array(nsize, int),
         'd': np.array(nd, int)}
    return P, N


class TestWords(unittest.TestCase):
    def test_tokenizer(self):
        self.assertEqual(bw.words('An ox, the cat; 42 dogs-and_birds! é'),
                         {'the', 'cat', 'dogs', 'and', 'birds'})
        self.assertEqual(bw.words('a1b2 to be 99'), set())

    def test_own_best_wm_with_edge(self):
        w = [[{'aaa', 'bbb'}, {'ccc'}], [{'aaa', 'ccc', 'ddd'}, {'aaa'}, {'eee'}], [{'ddd', 'ccc'}]]
        f = bw.word_fields(w, 1, 0)        # S = aaa ccc ddd; own: aaa; prev: aaa ccc; next: ccc ddd
        self.assertEqual((f['size'], f['own'], f['best']), (3, 1, 2))
        self.assertAlmostEqual(f['wm'], 1 / 3)
        self.assertFalse(f['silent'])
        e = bw.word_fields(w, 0, 1)        # first paragraph: one neighbour only
        self.assertEqual(e['n_neighbours'], 1)
        self.assertEqual((e['size'], e['own'], e['best']), (1, 0, 1))
        self.assertTrue(e['best'] > e['own'] and not e['silent'])

    def test_tie_and_empty_are_silent_one_word_lead_names(self):
        w = [[{'aaa'}], [{'aaa', 'bbb'}, {'aaa'}], [{'bbb'}]]
        f = bw.word_fields(w, 1, 0)        # own 1 (aaa), prev 1, next 1: exact tie
        self.assertTrue(f['silent'])
        self.assertEqual(f['wm'], 0.0)
        self.assertFalse(f['strict'])
        w2 = [[{'aaa'}], [set(), {'aaa'}], [{'bbb'}]]
        g = bw.word_fields(w2, 1, 0)
        self.assertTrue(g['silent'] and g['empty'])
        self.assertEqual(g['wm'], 0.0)
        w3 = [[{'aaa', 'bbb'}], [{'aaa', 'bbb'}, {'aaa'}], [set()]]
        h = bw.word_fields(w3, 1, 0)       # neighbour leads by one word
        self.assertFalse(h['silent'])
        self.assertEqual(h['best_j'], 0)

    def test_plant_reads_q_as_it_stood_and_home_without_s(self):
        # p = paragraph 2 (s = its sentence 0); q = paragraph 3 (d = 1)
        w = [[{'zzz'}], [{'yyy'}], [{'aaa', 'bbb'}, {'aaa'}, {'ccc'}], [{'bbb'}, {'qqq'}], [{'xxx'}]]
        cen = [np.eye(8)[[j, j + 1, j + 2][:len(w[j])]] for j in range(5)]
        toks = [[sorted(s) for s in p] for p in w]
        nat, pla = bw.doc_units(cen, w, toks, {}, [2], [(0, 1)])
        u = pla[0]
        self.assertEqual(u['q'], 3)
        self.assertEqual(u['own'], 1)      # bbb from q as it stood
        self.assertEqual(u['best'], 1)     # home without s: aaa only (the s itself not counted)
        self.assertTrue(u['silent'])
        # natives are read on the unaltered document
        n0 = [x for x in nat if x['i'] == 0][0]
        self.assertEqual(n0['own'], 1)
        ref = bw.word_fields(w, 2, 0)
        self.assertEqual({k: n0[k] for k in ref if k in n0}, {k: ref[k] for k in ref if k in n0})

    def test_native_never_sees_altered(self):
        rng = np.random.default_rng(4)
        cen = [rng.standard_normal((k, 8)) for k in (3, 4, 5, 3, 4)]
        w = [[{f'w{rng.integers(6)}aa', f'w{rng.integers(6)}bb'} for _ in range(len(c))] for c in cen]
        toks = [[sorted(s) for s in p] for p in w]
        nat1, _ = bw.doc_units(cen, w, toks, {}, [1, 2, 3], [(0, 0), (1, 1), (2, 0)])
        nat2, _ = bw.doc_units(cen, w, toks, {}, [1, 2, 3], [(2, 1), (0, 0), (1, 1)])
        self.assertEqual(nat1, nat2)
        for u in nat1:
            ref = bw.word_fields(w, u['h'], u['i'])
            self.assertEqual(u['wm'], ref['wm'])
            mis, _ = pc.misfit_vec(cen, u['h'])
            self.assertEqual(u['misfit'], mis[u['i']])

    def test_centred_verdicts_are_pl02(self):
        rng = np.random.default_rng(6)
        n = 0
        for _ in range(15):
            cen = [rng.standard_normal((int(rng.integers(3, 6)), 16)) for _ in range(6)]
            w = [[{f'w{rng.integers(10)}aa'} for _ in range(len(c))] for c in cen]
            toks = [[sorted(s) for s in p] for p in w]
            hs = pm.hosts(6)
            for h in hs:
                for s in range(len(cen[h])):
                    for qd in (0, 1):
                        _, pla = bw.doc_units(cen, w, toks, {}, [h], [(s, qd)])
                        alt, q = pm.plant(cen, h, s, qd)
                        ref = pm.score_vec(alt, q)
                        self.assertEqual((pla[0]['hit'], pla[0]['tie'], pla[0]['chance']),
                                         (ref['hit'], ref['tie'], ref['chance']))
                        self.assertEqual(pla[0]['best_other_home'], ref['best_other'] == h)
                        n += 1
        self.assertGreater(n, 200)

    def test_word_silent_rivals_chance_from_count(self):
        w = [[{'kkk'}], [{'aaa'}, {'bbb'}, {'ccc'}], [{'aaa'}, {'ddd'}, {'eee'}], [{'fff'}]]
        cen = [np.random.default_rng(j).standard_normal((len(w[j]), 8)) for j in range(4)]
        toks = [[sorted(s) for s in p] for p in w]
        _, pla = bw.doc_units(cen, w, toks, {}, [1], [(2, 1)])   # s = ccc into q = 2
        u = pla[0]
        # altered q: aaa (names p, which holds aaa), ddd, eee, ccc: three word-silent, s included
        self.assertEqual(u['n_ws'], 3)
        self.assertAlmostEqual(u['ws_chance'], 1 / 3)


class TestBands(unittest.TestCase):
    def test_cut_points_by_index(self):
        v = [5, 1, 3, 3, 9, 7, 2]       # sorted 1 2 3 3 5 7 9; n = 7: c1 = v[2] = 3, c2 = v[4] = 5
        self.assertEqual(bw.cut_points(v), (3, 5))
        b = bw.bands(np.array([0, 3, 4, 5, 6]), (3, 5))
        np.testing.assert_array_equal(b, [0, 0, 1, 1, 2])
        self.assertIsNone(bw.cut_points([]))

    def test_c1_equal_c2_gives_empty_middle(self):
        c = bw.cut_points([4, 4, 4, 4, 4, 9])
        self.assertEqual(c[0], c[1])
        P, N = _hand([1, 2, 3, 4], [0] * 4, [4, 4, 9, 9], [1] * 4, [0.25] * 4, [0, 1, 0, 1],
                     [0, 1, 0, 1, 2, 0], [0] * 6, [4, 4, 4, 4, 4, 9], [0, 1, 0, 1, 0, 1])
        r = bw.banded(P, N, np.ones(4, bool), np.ones(6, bool), _idx(2, 20))
        self.assertIn('middle', [b['band'] for b in r['left_out']])

    def test_unusable_band_named_and_rules(self):
        # natives span all bands; plants only low and high: middle left out with no plant
        P, N = _hand(range(20), [0] * 20, [1] * 10 + [9] * 10, [1] * 20, [0.25] * 20, [0, 1] * 10,
                     range(9), [0] * 9, [1, 1, 1, 5, 5, 5, 9, 9, 9], [0, 1, 0] * 3)
        r = bw.banded(P, N, np.ones(20, bool), np.ones(9, bool), _idx(2, 50))
        self.assertTrue(r['computable'])
        self.assertEqual(r['left_out'], [{'band': 'middle', 'plants': 0, 'natives': 3}])
        # plants only in low: fewer than two usable bands
        P2 = dict(P, size=np.ones(20, int))
        r2 = bw.banded(P2, N, np.ones(20, bool), np.ones(9, bool), _idx(2, 50))
        self.assertFalse(r2['computable'])
        self.assertEqual(r2['reason'], 'fewer than two usable bands')
        # a band without natives holding over 5 % of plants
        N3 = dict(N, size=np.array([1, 1, 1, 5, 5, 5, 5, 5, 5]))
        P3 = dict(P, size=np.array([1] * 9 + [5] * 9 + [9] * 2))   # 2 of 20 high plants, no high native
        r3 = bw.banded(P3, N3, np.ones(20, bool), np.ones(9, bool), _idx(2, 50))
        self.assertFalse(r3['computable'])
        self.assertEqual(r3['reason'], 'bands left out hold over 5 % of plants')

    def test_weights_and_resample_drop(self):
        # band low: plants in doc 0 only; band high: plants in doc 1 only; natives in both docs, both bands
        P, N = _hand([5, 5, 0, 0, 0], [0] * 5, [1, 1, 9, 9, 9], [1] * 5, [0.25] * 5, [0, 0, 1, 1, 1],
                     [1, 1, 1, 1, 1, 1], [0] * 6, [1, 1, 1, 9, 9, 9], [0, 1, 0, 1, 0, 1])
        idx = np.array([[0, 0], [1, 1], [0, 1], [0, 0]])
        r = bw.banded(P, N, np.ones(5, bool), np.ones(6, bool), idx)
        # point: low A 1.0 (2 plants), high A 0.0 (3 plants): B = (2 * 1 + 3 * 0) / 5
        self.assertAlmostEqual(r['point'], 0.4)
        # resample [0, 0]: high band has no plant drawn -> left out of that resample only -> B = 1.0
        # resample [1, 1]: only high plants -> 0.0; [0, 1]: weights 2 and 3 -> 0.4
        np.testing.assert_allclose(r['boot'][:3], [1.0, 0.0, 0.4])
        # draw counts weight: a row drawing doc 0 twice and doc 1 once weights low by 4, high by 3
        r2 = bw.banded(P, N, np.ones(5, bool), np.ones(6, bool), np.array([[0, 0, 1]]))
        self.assertAlmostEqual(r2['boot'][0], 4 / 7)

    def test_resample_with_no_band_dropped(self):
        P, N = _hand([5, 0], [0, 0], [1, 9], [1, 1], [0.5, 0.5], [0, 0],
                     [1, 1], [0, 0], [1, 9], [1, 1])
        r = bw.banded(P, N, np.ones(2, bool), np.ones(2, bool), np.array([[0, 0], [1, 1], [0, 1]]))
        self.assertEqual(r['dropped'], 2)
        self.assertTrue(np.isnan(r['boot'][:2]).all())

    def test_cut_points_never_recomputed_in_resample(self):
        P, N = _hand(range(10), [0] * 10, [1, 2, 3, 4, 5] * 2, [1] * 10, [0.2] * 10, [0, 1] * 5,
                     range(10), [0] * 10, [1, 2, 3, 4, 5] * 2, [0, 1] * 5)
        with mock.patch.object(bw, 'cut_points', wraps=bw.cut_points) as cp:
            bw.banded(P, N, np.ones(10, bool), np.ones(10, bool), _idx(2, 100))
        self.assertEqual(cp.call_count, 1)

    def test_zero_natives_computes_no_cut_point(self):
        P, N = _hand([1, 2], [0, 0], [3, 4], [1, 1], [0.5, 0.5], [0, 1], [], [], [], [])
        with mock.patch.object(bw, 'cut_points', wraps=bw.cut_points) as cp:
            r = bw.banded(P, N, np.ones(2, bool), np.ones(0, bool), _idx(2, 10))
        self.assertEqual(cp.call_count, 0)
        self.assertFalse(r['computable'])
        s = bw.stratum(P, N, np.ones(2, bool), np.ones(0, bool), _idx(2, 10))
        self.assertEqual(s['reading'], bw.R1_CANNOT)


class TestReadings(unittest.TestCase):
    OK = dict(n_plants=300, n_natives=300, b_computable=True, drops={'H': 0, 'A': 0, 'D': 0, 'B': 0},
              draws=2000, H=0.10, H_lo=0.01, A=0.70, A_lo=0.51, D_lo=0.01, B=0.60, B_lo=0.51)

    def r(self, **kw):
        return bw.reading1(**(self.OK | kw))

    def test_branches_and_boundaries(self):
        self.assertEqual(self.r(), bw.R1_STRONG)
        self.assertEqual(self.r(B=0.5999), bw.R1_WEAK)
        self.assertEqual(self.r(H=0.0999), bw.R1_WEAK)
        self.assertEqual(self.r(A=0.6999), bw.R1_WEAK)
        self.assertEqual(self.r(n_plants=299), bw.R1_CANNOT)
        self.assertEqual(self.r(n_natives=299), bw.R1_CANNOT)
        self.assertEqual(self.r(b_computable=False), bw.R1_CANNOT)
        for k in 'HADB':
            self.assertEqual(self.r(drops={**self.OK['drops'], k: 101}), bw.R1_CANNOT)
            self.assertEqual(self.r(drops={**self.OK['drops'], k: 100}), bw.R1_STRONG)
        self.assertEqual(self.r(H_lo=0.0), bw.R1_NOT)
        self.assertEqual(self.r(A_lo=0.5), bw.R1_NOT)
        self.assertEqual(self.r(D_lo=0.0), bw.R1_NOT)    # a drop in D alone
        self.assertEqual(self.r(B_lo=0.5), bw.R1_NOT)

    def test_reading2(self):
        ok = dict(drops={'wH': 0, 'wA': 0, 'dH': 0, 'dA': 0}, draws=2000, wH=0.10, wH_lo=0.01, wA=0.70,
                  wA_lo=0.51, dH_lo=0.01, dA_lo=0.01)
        self.assertEqual(bw.reading2(**ok), (bw.R2_WORDS, bw.R2_BEATS))
        self.assertEqual(bw.reading2(**(ok | {'wH': 0.0999}))[0], bw.R2_NO_WORDS)
        self.assertEqual(bw.reading2(**(ok | {'wH_lo': 0.0}))[0], bw.R2_NO_WORDS)
        self.assertEqual(bw.reading2(**(ok | {'wA': 0.6999}))[0], bw.R2_NO_WORDS)
        self.assertEqual(bw.reading2(**(ok | {'wA_lo': 0.5}))[0], bw.R2_NO_WORDS)
        self.assertEqual(bw.reading2(**(ok | {'dH_lo': 0.0}))[1], bw.R2_NOT_BEATS)
        self.assertEqual(bw.reading2(**(ok | {'dA_lo': 0.0}))[1], bw.R2_NOT_BEATS)
        self.assertEqual(bw.reading2(**(ok | {'drops': {**ok['drops'], 'dA': 101}})), (bw.R1_CANNOT, bw.R1_CANNOT))


class TestStratum(unittest.TestCase):
    def test_distinct_topic_plants_found(self):
        P, N = _synthetic(1, 80, True)
        self.assertTrue(P['silent'].all() and N['silent'].all())
        idx = _idx(80)
        s = bw.stratum(P, N, P['silent'], N['silent'], idx)
        self.assertEqual(s['reading'], bw.R1_STRONG)

    def test_one_topic_not_shown(self):
        P, N = _synthetic(2, 80, False)
        s = bw.stratum(P, N, P['silent'], N['silent'], _idx(80))
        self.assertEqual(s['reading'], bw.R1_NOT)

    def test_wm_as_informative_as_vector(self):
        P, N = _synthetic(1, 80, True)
        P, N = dict(P, wm=P['mis'] - 100), dict(N, wm=N['mis'] - 100)
        s = bw.stratum(P, N, P['silent'], N['silent'], _idx(80))
        self.assertLessEqual(s['D']['ci95'][0], 0)
        self.assertEqual(s['reading'], bw.R1_NOT)

    def test_length_only_effect_fails_through_b(self):
        rng = np.random.default_rng(9)
        n_p, n_n, docs = 600, 900, 40
        ps = rng.choice([3, 10, 20], n_p, p=[0.8, 0.1, 0.1])
        ns = np.repeat([3, 10, 20], n_n // 3)
        P, N = _hand(-ps.astype(float), np.zeros(n_p), ps, np.ones(n_p), np.full(n_p, 0.25),
                     rng.integers(0, docs, n_p), -ns.astype(float), np.zeros(n_n), ns, rng.integers(0, docs, n_n))
        s = bw.stratum(P, N, np.ones(n_p, bool), np.ones(n_n, bool), _idx(docs))
        self.assertGreater(s['A']['ci95'][0], 0.5)
        self.assertGreaterEqual(s['A']['point'], 0.70)
        self.assertGreater(s['H']['point'], 0.10)
        self.assertLessEqual(s['B']['ci95'][0], 0.5)
        self.assertEqual(s['reading'], bw.R1_NOT)

    def test_under_300_cannot_tell(self):
        P, N = _synthetic(1, 74, True)       # 296 plants
        s = bw.stratum(P, N, P['silent'], N['silent'], _idx(74))
        self.assertEqual(s['plants'], 296)
        self.assertEqual(s['reading'], bw.R1_CANNOT)

    def test_strata_are_subsets(self):
        P, N = _synthetic(3, 20, True, shared_words=True)
        for U in (P, N):
            m = bw.strata(U)
            self.assertFalse((m['strict'] & ~m['silent']).any())
            self.assertFalse((m['both_silent'] & ~m['silent']).any())
            np.testing.assert_array_equal(m['complement'], ~m['silent'])

    def test_resampling_keeps_documents_together_one_index(self):
        hit = np.array([1, 1, 0, 0], float)
        figs = bw.boot_h(hit, np.zeros(4), np.array([0, 0, 1, 1]), np.array([[0, 0], [1, 1], [0, 1]]))
        np.testing.assert_allclose(figs, [1.0, 0.0, 0.5])
        P, N = _synthetic(1, 20, True)
        idx = _idx(20)
        with mock.patch.object(bw.pm, 'resample_index', wraps=pm.resample_index) as ri:
            bw.figures_from_units(P, N, idx=None, n_docs=20, draws=50)
        self.assertEqual(ri.call_count, 1)
        self.assertEqual(ri.call_args[0][2], bw.RESAMPLE_SEED)
        self.assertIsNotNone(idx)


class TestRunPieces(unittest.TestCase):
    def test_rule2_flag(self):
        para = 'One two three four five six seven eight nine. Short one.'
        t = 'One two three four five six seven eight nine.'
        self.assertEqual(bw.rule2(t, para),
                         bw.rp.eligible_sentence(bw.rp.show(t), bw.rp._span(bw.rp.show(para), t)))
        self.assertTrue(bw.rule2(t, para))
        self.assertFalse(bw.rule2('Not in the paragraph at all but eight words long.', para))
        self.assertIsNone(bw.rp._span(bw.rp.show(para), 'Not in the paragraph at all but eight words long.'))

    def test_hash_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'x.jsonl'
            f.write_text('a\n')
            pins = {f: hashlib.sha256(b'a\n').hexdigest()}
            bw.check_pins(pins)
            f.write_text('b\n')
            with self.assertRaises(SystemExit):
                bw.check_pins(pins)

    def test_rederivation_stop(self):
        good = dict(bw.EXPECT)
        bw.check_rederived(good)
        for k in ('plants', 'centred_hits', 'candidates', 'centred_auc'):
            bad = dict(good, **{k: good[k] + 1})
            with self.assertRaises(SystemExit):
                bw.check_rederived(bad)

    def test_candidates_no_text_only_pinned_ids(self):
        nat = [{'sentence_id': 'a1', 'd': 0, 'misfit': 0.3, 'neighbour': ['k', 1], 'silent': True, 'wm': 0.0,
                'own': 1, 'best': 1, 'size': 3, 'elig': True, 'rule2': False, 'tfidf': 0.1, 'strict': False},
               {'sentence_id': 'a2', 'd': 0, 'misfit': 0.3, 'neighbour': ['k', 1], 'silent': False, 'wm': 0.2,
                'own': 0, 'best': 1, 'size': 3, 'elig': True, 'rule2': False, 'tfidf': 0.1, 'strict': False}]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'c.jsonl'
            bw.write_candidates(nat, p, {'a1', 'a2'})
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            self.assertEqual([r['sentence_id'] for r in rows], ['a1'])
            self.assertFalse({'text', 'sentence', 'paragraph_text'} & set(rows[0]))
            with self.assertRaises(SystemExit):
                bw.write_candidates(nat, p, {'a2'})


if __name__ == '__main__':
    unittest.main()
