"""ZP-09 (experiments/zone_gap.py): synthetic tests, fixed seeds, invented zones, no corpus text, no network.

Section and document ids are chosen so that their string order is not text order (D-057)."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import zone_flag as zf
from experiments import zone_flag_null as zn
from experiments import zone_gap as zg
from experiments import zone_sequences as zs

LEVEL = 0.05 / 6


def _world(kind, docs, per_doc, seed, mode='random', alpha=None):
    """Invented sections of one kind; 'start' is the text position, the section and document ids run against it.

    mode 'ordered': each section runs through a subset of the zones in ascending order; 'random': zones in random
    order (with ``alpha``, each section's composition is drawn from its own Dirichlet(alpha) shares)."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(docs):
        doc = f'h{(997 * d) % 1000:03d}{kind[:2]}'
        for j in range(per_doc):
            n = int(rng.integers(2, 8))
            if mode == 'ordered':
                z = sorted(rng.choice(7, size=n, replace=True).tolist())
            elif alpha is not None:
                z = rng.choice(7, size=n, p=rng.dirichlet(np.full(7, alpha))).tolist()
            else:
                z = rng.integers(0, 7, n).tolist()
            out.append({'doc': doc, 'kind': kind, 'start': j, 'section': f's{9 - j}', 'zones': [int(x) for x in z]})
    return out


def _data(docs=6):
    secs = []
    for c, k in enumerate(zg.KINDS):
        secs += _world(k, docs, 3, 60 + c, mode='ordered' if c % 2 == 0 else 'random')
    secs.append({'doc': 'h001es', 'kind': 'essays', 'start': 0, 'section': 's9', 'zones': [0, 1, 2]})
    return {'sections': secs}


def _zp08(t, digest_ok=True):
    p = Path(t) / 'zp08.json'
    kinds = {k: {'reading': f'stored reading of {k}', 'p': 0.01 * (c + 1)} for c, k in enumerate(zg.KINDS)}
    p.write_text(json.dumps({'kinds': kinds}), encoding='utf-8')
    d = hashlib.sha256(p.read_bytes()).hexdigest()
    return (p, d if digest_ok else 'f' * 64)


def _model():
    m = np.array([[9, 1, 1, 1, 1, 1, 1]] + [[1 + ((r * 3 + c * 5) % 7) for c in range(7)] for r in range(7)], float)
    return m / m.sum(axis=1, keepdims=True)


class SettingsTest(unittest.TestCase):
    def test_settings_and_seeds(self):
        self.assertEqual(zg.KINDS, zn.KINDS)
        self.assertEqual(zg.INDEX, zn.INDEX)
        self.assertEqual((zg.NULL_BASE, zg.POWER_BASE, zg.SHUFFLE_BASE, zg.STEP, zg.MULT),
                         (41000003, 42000003, 43000003, 100000, 400))
        self.assertEqual((zg.NULLS, zg.SETS, zg.SHUFFLES), (2000, 200, 399))
        self.assertAlmostEqual(zg.LEVEL, LEVEL)
        self.assertEqual(zg.null_seed(3, 7), 41000003 + 300000 + 7)
        self.assertEqual(zg.power_seed(3, 7), 42000003 + 300000 + 7)
        self.assertEqual(zg.shuffle_seed(3, 7, 11), 43000003 + 300000 + 400 * 7 + 11)
        mine = [zg.null_seed(c, s) for c in range(6) for s in range(zg.NULLS)]
        mine += [zg.power_seed(c, s) for c in range(6) for s in range(zg.SETS)]
        mine += [zg.shuffle_seed(c, s, t) for c in range(6) for s in range(zg.SETS) for t in range(zg.SHUFFLES)]
        self.assertEqual(len(set(mine)), len(mine))
        mine = set(mine)
        # ZP-05 to ZP-07: fixed seeds and the set seeds; ZP-08: null and power seeds
        theirs = {zf.FOLD_SEED, zf.PLANT_SEED, zf.BOOT_SEED, zf.PERM_SEED}
        theirs |= {b + 10000 * c + s + e for b in (zf.POWER_SEED, zf.NULL_SEED) for c in range(12)
                   for s in range(zf.SETS) for e in (0, 5000)}
        theirs |= {zn.seed(zn.NULL_BASE, c, s) for c in range(6) for s in range(zn.NULLS)}
        theirs |= {zn.seed(zn.POWER_BASE, c, s) for c in range(6) for s in range(zn.SETS)}
        self.assertFalse(mine & theirs)
        self.assertGreater(min(mine), 32500202)
        self.assertLessEqual(max(t for t in theirs if t < 31000003), 20500000)


class GapTest(unittest.TestCase):
    def test_gap_by_hand(self):
        m = _model()
        for a, b in ((0, 0), (2, 5), (6, 1)):
            hand = np.log2(sum(m[a + 1, x] * m[x + 1, b] for x in range(7))) - np.log2(m[a + 1, b])
            self.assertAlmostEqual(zg.gap(m, a, b), hand, places=12)
        # a hand-checked number: uniform rows give 0
        u = np.full((8, 7), 1 / 7)
        self.assertAlmostEqual(zg.gap(u, 3, 4), 0.0, places=12)
        # the start row is never used
        m2 = m.copy()
        m2[0] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        for a in range(7):
            for b in range(7):
                self.assertEqual(zg.gap(m, a, b), zg.gap(m2, a, b))

    def test_gap_items_counts_and_plants(self):
        secs = _world('physics', 6, 4, 3)
        secs.append({'doc': secs[0]['doc'], 'kind': 'physics', 'start': 9, 'section': 's0', 'zones': [1, 2]})
        secs.append({'doc': secs[0]['doc'], 'kind': 'physics', 'start': 10, 'section': 's00', 'zones': [4]})
        secs, fold = zn._prep(secs)
        it = zg.gap_items(secs, fold)
        long_ = [s for s in zf.ordered(secs) if len(s['zones']) >= 3]
        self.assertEqual(len(it['native_score']), sum(len(s['zones']) - 1 for s in long_))
        self.assertEqual(len(it['plant_score']), sum(len(s['zones']) - 2 for s in long_))
        self.assertEqual(it['counts']['sections'], len(long_))
        self.assertEqual(it['counts']['documents'], len({s['doc'] for s in long_}))
        models = zf.fold_models(secs, fold)
        nat, pla, same = [], [], []
        for s in long_:
            m, z = models[fold[s['doc']]], s['zones']
            nat += [zg.gap(m, z[i - 1], z[i]) for i in range(1, len(z))]
            pla += [zg.gap(m, z[i - 1], z[i + 1]) for i in range(1, len(z) - 1)]
            same += [z[i - 1] == z[i] == z[i + 1] for i in range(1, len(z) - 1)]
        self.assertEqual(it['native_score'], nat)
        self.assertEqual(it['plant_score'], pla)
        self.assertEqual(it['plant_same'], same)

    def test_hand_built_section(self):
        secs = [{'doc': 'b', 'kind': 'x', 'start': 0, 'section': 's9', 'zones': [0, 3, 3, 3, 5]},
                {'doc': 'a', 'kind': 'x', 'start': 0, 'section': 's1', 'zones': [1, 2]}]
        for d in 'cdefgh':
            secs.append({'doc': d, 'kind': 'x', 'start': 0, 'section': 's1', 'zones': [2, 1, 0]})
        secs, fold = zn._prep(secs)
        it = zg.gap_items(secs, fold)
        m = zf.fold_models(secs, fold)[fold['b']]
        mc = zf.fold_models(secs, fold)[fold['c']]
        sec_b = [zg.gap(m, 0, 3), zg.gap(m, 3, 3), zg.gap(m, 3, 3), zg.gap(m, 3, 5)]
        # 'b' sorts after 'a' but before 'c'..'h': ordered() puts it first among the 3+ sections
        self.assertEqual(it['native_score'][:4], sec_b)
        self.assertEqual(it['plant_score'][:3], [zg.gap(m, 0, 3), zg.gap(m, 3, 3), zg.gap(m, 3, 5)])
        self.assertEqual(it['plant_same'][:3], [False, True, False])
        self.assertEqual(it['native_score'][4:6], [zg.gap(mc, 2, 1), zg.gap(mc, 1, 0)])
        self.assertEqual(it['plant_score'][3], zg.gap(mc, 2, 0))
        self.assertEqual(it['counts'], {'sections': 7, 'documents': 7, 'natives': 16, 'plants': 9,
                                        'same_zone_plants': 1})

    def test_own_fold_model_not_fitted_on_document(self):
        secs, fold = zn._prep(_world('biology', 6, 3, 8))
        seen = []
        real = zf.fit

        def spy(x):
            seen.append({s['doc'] for s in x})
            return real(x)
        with mock.patch.object(zf, 'fit', side_effect=spy):
            zg.gap_items(secs, fold)
        self.assertEqual(len(seen), zf.FOLDS)
        for f, docs in enumerate(seen):
            self.assertTrue(docs)
            self.assertFalse({d for d in docs if fold[d] == f})


class ShuffleTest(unittest.TestCase):
    def test_keeps_multiset_length_fields(self):
        secs = _world('top10', 5, 3, 21)
        rng = np.random.default_rng(5)
        out = zg.shuffle(secs, rng)
        self.assertEqual(len(out), len(secs))
        for a, b in zip(secs, out):
            self.assertEqual(sorted(a['zones']), sorted(b['zones']))
            self.assertEqual({k: v for k, v in a.items() if k != 'zones'}, {k: v for k, v in b.items() if k != 'zones'})
            self.assertTrue(all(type(x) is int for x in b['zones']))
        self.assertNotEqual([s['zones'] for s in secs], [s['zones'] for s in out])

    def test_one_permutation_per_section_in_order(self):
        secs = _world('top10', 4, 3, 22)
        calls = []

        class Rng:
            def permutation(self, n):
                calls.append(n)
                return np.arange(n)[::-1]
        out = zg.shuffle(secs, Rng())
        self.assertEqual(calls, [len(s['zones']) for s in secs])
        self.assertEqual([s['zones'] for s in out], [s['zones'][::-1] for s in secs])
        rng = np.random.default_rng(9)
        hand = [dict(x, zones=[int(x['zones'][k]) for k in rng.permutation(len(x['zones']))]) for x in secs]
        self.assertEqual(zg.shuffle(secs, np.random.default_rng(9)), hand)


class NullTest(unittest.TestCase):
    def test_null_auc_by_hand(self):
        secs, fold = zn._prep(_world('physics', 6, 3, 11))
        c, s = 4, 17
        rng = np.random.default_rng(41000003 + 100000 * c + s)
        sim = [dict(x, zones=[int(x['zones'][k]) for k in rng.permutation(len(x['zones']))]) for x in secs]
        models = zf.fold_models(sim, fold)
        nat, pla = [], []
        for x in zf.ordered(sim):
            z = x['zones']
            if len(z) < 3:
                continue
            m = models[fold[x['doc']]]
            nat += [zg.gap(m, z[i - 1], z[i]) for i in range(1, len(z))]
            pla += [zg.gap(m, z[i - 1], z[i + 1]) for i in range(1, len(z) - 1)]
        hand = zf.auc(nat, pla)
        got = zg.null_aucs(secs, fold, c, 18)
        self.assertEqual(got[s], hand)
        self.assertEqual(got, zg.null_aucs(secs, fold, c, 18))

    def test_power_set_by_hand(self):
        secs, fold = zn._prep(_world('physics', 6, 3, 12, mode='ordered'))
        c, s, n = 2, 3, 19
        rng = np.random.default_rng(42000003 + 100000 * c + s)
        sim = zf._simulate(secs, rng, model=zf.fit(secs))
        it = zg.gap_items(sim, fold)
        a = zf.auc(it['native_score'], it['plant_score'])
        own = []
        for t in range(n):
            r2 = np.random.default_rng(43000003 + 100000 * c + 400 * s + t)
            j = zg.gap_items(zg.shuffle(sim, r2), fold)
            own.append(zf.auc(j['native_score'], j['plant_score']))
        p = (1 + sum(x >= a for x in own)) / (n + 1)
        got = zg.power_sets(secs, fold, c, 4, n)
        self.assertEqual(got['aucs'][s], a)
        self.assertEqual(got['p'][s], p)

    def test_nan_stops(self):
        secs, fold = zn._prep(_world('physics', 6, 3, 11))
        with mock.patch.object(zf, 'auc', return_value=float('nan')):
            with self.assertRaises(SystemExit):
                zg.item_auc(secs, fold)
            with self.assertRaises(SystemExit):
                zg.null_aucs(secs, fold, 0, 3)
            with self.assertRaises(SystemExit):
                zg.power_sets(secs, fold, 0, 2, 3)
            with tempfile.TemporaryDirectory() as t:
                with self.assertRaises(SystemExit):
                    zg.power_cmd(Path(t) / 'out', data=_data(), nulls=3, sets=1, shuffles=3)
                self.assertFalse((Path(t) / 'out' / 'power.json').exists())

    def test_calibration_shuffled_and_ordered(self):
        hits = 0
        for t in range(200):
            secs, fold = zn._prep(_world('computing', 6, 3, 7000 + t, alpha=0.3))
            a = zg.item_auc(secs, fold)
            p = zg.own_p(secs, fold, a, [900000 + 1000 * t + u for u in range(zg.SHUFFLES)])
            hits += p <= zg.LEVEL
        self.assertLessEqual(hits, 7)
        secs, fold = zn._prep(_world('computing', 8, 4, 77, mode='ordered'))
        a = zg.item_auc(secs, fold)
        p = zn.p_value(zg.null_aucs(secs, fold, 3, 239), a)
        self.assertLessEqual(p, LEVEL)
        self.assertEqual(zg.reading('computing', p, 0.1),
                         'the gap score in computing finds a removed paragraph above shuffled order')


class ReadingTest(unittest.TestCase):
    def test_each_case_in_order(self):
        f = 'the gap score in physics finds a removed paragraph above shuffled order'
        n = 'the gap score in physics does not find a removed paragraph above shuffled order'
        self.assertEqual(zg.reading('physics', LEVEL, 0.1), f)
        self.assertEqual(zg.reading('physics', 1 / 2001, 0.95), f)
        self.assertEqual(zg.reading('physics', 0.01, 0.799), 'cannot tell at this size in physics')
        self.assertEqual(zg.reading('physics', 0.01, 0.8), n)
        self.assertEqual(zg.reading('physics', 0.5, 0.9), n)

    def r(self, *forms):
        out = {}
        for k, f in zip(zg.KINDS, forms):
            out[k] = {'F': zg.reading(k, 0.0001, 0.0), 'C': zg.reading(k, 0.5, 0.1), 'N': zg.reading(k, 0.5, 0.9)}[f]
        return zg.summary(out)

    def test_each_summary_form(self):
        self.assertEqual(self.r(*'NNNNNN'), 'finds a removed paragraph in 0 of 6 kinds (none)')
        self.assertEqual(self.r(*'NNNCNN'), 'finds a removed paragraph in 0 of 6 kinds (none); cannot tell: (computing)')
        self.assertEqual(self.r(*'FNNNNN'), 'finds a removed paragraph in 1 of 6 kinds (engineering)')
        self.assertEqual(self.r(*'FCFNCF'), 'finds a removed paragraph in 3 of 6 kinds (engineering, biology, top10); '
                                            'cannot tell: (social-science, physics)')
        self.assertEqual(self.r(*'FFFFFF'), 'finds a removed paragraph in 6 of 6 kinds (engineering, social-science, '
                                            'biology, computing, physics, top10)')
        self.assertEqual(self.r(*'CCCCCC'), 'finds a removed paragraph in 0 of 6 kinds (none); cannot tell: '
                                            '(engineering, social-science, biology, computing, physics, top10)')

    def test_notes(self):
        self.assertEqual(zg.notes({'beside': {'null_mean': 0.5}, 'power': 0.5}), [])
        self.assertEqual(len(zg.notes({'beside': {'null_mean': 0.53}, 'power': 0.75})), 2)
        self.assertEqual(len(zg.notes({'beside': {'null_mean': 0.47}, 'power': 0.9})), 1)


class BesideTest(unittest.TestCase):
    def test_beside_on_hand_built_items(self):
        it = {'native_score': [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
              'plant_score': [9.8, 0.5, 11.0, 3.0],
              'plant_same': [False, True, False, True],
              'counts': {'sections': 2, 'documents': 1, 'natives': 11, 'plants': 4, 'same_zone_plants': 2}}
        null = [0.4, 0.5, 0.6, 0.45, 0.55]
        b = zg.beside(it, null, 0.03)
        self.assertEqual(b['null_mean'], float(np.mean(null)))
        self.assertAlmostEqual(b['null_mean'], 0.5, places=15)
        self.assertAlmostEqual(b['null_sd'], float(np.sqrt(0.005)), places=15)
        self.assertEqual(b['null_quantiles']['q0.95'], float(np.quantile(null, 0.95)))
        self.assertEqual(b['null_quantiles']['q0.99'], float(np.quantile(null, 0.99)))
        self.assertEqual(b['null_quantiles'][f'q{1 - 0.05 / 6:g}'], float(np.quantile(null, 1 - 0.05 / 6)))
        self.assertTrue(b['p_at_0.05'])
        self.assertFalse(zg.beside(it, null, 0.06)['p_at_0.05'])
        self.assertEqual(b['same_zone_plants'], 2)
        # without the two same-zone plants: 9.8 is above 10 of 11 natives, 11.0 above all 11
        self.assertAlmostEqual(b['auc_without_same_zone'], (10 / 11 + 1) / 2, places=15)
        q = float(np.quantile(it['native_score'], 0.95))  # 9.5
        self.assertEqual(q, 9.5)
        self.assertEqual(b['q_native_0.95'], q)
        self.assertEqual(b['plant_share_above_q'], 2 / 4)
        self.assertEqual(b['native_share_above_q'], 1 / 11)
        it2 = dict(it, native_score=[1.0] * 20 + [2.0], plant_score=[1.0, 2.0, 3.0, 1.0])
        b2 = zg.beside(it2, null, 0.5)
        self.assertEqual(b2['native_share_above_q'], 1 / 21)  # q is 1.0: strict
        self.assertEqual(b2['plant_share_above_q'], 2 / 4)


class CommandTest(unittest.TestCase):
    def test_power_stores_2000_null_aucs(self):
        data = _data()
        calls = []

        def cheap(secs, fold):
            calls.append(1)
            return 0.5
        with tempfile.TemporaryDirectory() as t, mock.patch.object(zg, 'item_auc', side_effect=cheap):
            res = zg.power_cmd(Path(t) / 'out', data=data, sets=2, shuffles=3)
            stored = json.loads((Path(t) / 'out' / 'power.json').read_text())
        for k in zg.KINDS:
            self.assertEqual(len(res['kinds'][k]['null']), 2000)
            self.assertEqual(len(stored['kinds'][k]['null']), 2000)
            self.assertEqual(len(stored['kinds'][k]['power_aucs']), 2)
            self.assertEqual(len(stored['kinds'][k]['power_p']), 2)
            self.assertIn('observed_auc', stored['kinds'][k])
        self.assertEqual(stored['settings']['nulls'], 2000)
        self.assertEqual(len(calls), 6 * (1 + 2000 + 2 * (1 + 3)))

    def test_refusals_stops_and_results(self):
        data = _data()
        kw = dict(nulls=30, sets=3, shuffles=19)
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'out'
            st = _zp08(t)
            with self.assertRaises(SystemExit):  # read without power's file
                zg.read_cmd(out, data=data, zp08=st, **kw)
            pw = zg.power_cmd(out, data=data, **kw)
            with self.assertRaises(SystemExit):  # power a second time
                zg.power_cmd(out, data=data, **kw)
            for bad in (dict(kw, nulls=2000), dict(kw, sets=4), dict(kw, shuffles=399)):
                with self.assertRaises(SystemExit):  # settings other than power's
                    zg.read_cmd(out, data=data, zp08=st, **bad)
            with self.assertRaises(SystemExit):  # ZP-08's pinned hash differs
                zg.read_cmd(out, data=data, zp08=_zp08(t, digest_ok=False), **kw)
            text = (out / 'power.json').read_text()
            p2 = json.loads(text)
            p2['settings']['shuffle_seed_base'] += 1
            (out / 'power.json').write_text(json.dumps(p2))
            with self.assertRaises(SystemExit):
                zg.read_cmd(out, data=data, zp08=st, **kw)
            p2 = json.loads(text)
            p2['kinds']['physics']['observed_auc'] += 2e-9
            (out / 'power.json').write_text(json.dumps(p2))
            with self.assertRaises(SystemExit):  # observed AUC differs from the recomputed one
                zg.read_cmd(out, data=data, zp08=st, **kw)
            p2 = json.loads(text)
            p2['kinds']['biology']['null'] = p2['kinds']['biology']['null'][:-1]
            (out / 'power.json').write_text(json.dumps(p2))
            with self.assertRaises(SystemExit):  # null count
                zg.read_cmd(out, data=data, zp08=st, **kw)
            (out / 'power.json').write_text(text)
            self.assertFalse((out / 'results.json').exists())
            res = zg.read_cmd(out, data=data, zp08=st, **kw)
            with self.assertRaises(SystemExit):  # read a second time
                zg.read_cmd(out, data=data, zp08=st, **kw)
            self.assertEqual(list(res['readings']), list(zg.KINDS))
            self.assertEqual(res['power_sha256'], zs.sha256(out / 'power.json'))
            self.assertIn('LLM-built labels agreed by two readers; no expert judgment', res['built_by'])
            for k in zg.KINDS:
                kd = res['kinds'][k]
                null = pw['kinds'][k]['null']
                secs, fold = zn._prep(zn._of(data['sections'], k))
                self.assertEqual(kd['observed_auc'], zg.item_auc(secs, fold))
                self.assertEqual(kd['p'], zn.p_value(null, kd['observed_auc']))
                self.assertEqual(kd['power'], pw['kinds'][k]['power'])
                self.assertEqual(kd['power'], sum(p <= LEVEL for p in pw['kinds'][k]['power_p']) / 3)
                self.assertEqual(kd['reading'], zg.reading(k, kd['p'], kd['power']))
                self.assertEqual(kd['zp08_reading'], f'stored reading of {k}')
                self.assertEqual(kd['zp08_p'], 0.01 * (zg.INDEX[k] + 1))
                self.assertEqual(kd['beside'], json.loads(json.dumps(
                    zg.beside(zg.gap_items(secs, fold), null, kd['p']))))
            self.assertEqual(res['summary'], zg.summary(res['readings']))
            self.assertNotIn('essays', res['kinds'])
            digest = (out / 'results.json.sha256').read_text().split()[0]
            self.assertEqual(digest, zs.sha256(out / 'results.json'))
            self.assertEqual(json.loads((out / 'results.json').read_text())['readings'], res['readings'])

    def test_same_seed_same_figures(self):
        data = _data()
        figs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as t:
                out = Path(t) / 'out'
                zg.power_cmd(out, data=data, nulls=20, sets=2, shuffles=9)
                r = zg.read_cmd(out, data=data, zp08=_zp08(t), nulls=20, sets=2, shuffles=9)
                figs.append(json.dumps(zf._json({k: r[k] for k in ('readings', 'summary', 'kinds')})))
        self.assertEqual(figs[0], figs[1])

    def test_text_order_not_section_id(self):
        a = _world('physics', 6, 3, 9)
        b = [dict(s, start=-s['start']) for s in a]
        sa, fa = zn._prep(a)
        sb, fb = zn._prep(b)
        self.assertNotEqual(zg.gap_items(sa, fa)['native_score'], zg.gap_items(sb, fb)['native_score'])


class PrivateResultTest(unittest.TestCase):
    """The private results.json, when present on this host, equals the sha256 quoted in the record."""
    PATH = Path('/work/embed-write/output/moves/zp09-r313/results.json')

    def test_results_hash(self):
        rec = Path(__file__).resolve().parents[1] / 'docs' / 'discovery' / 'zone-gap-r313.md'
        if not self.PATH.exists() or not rec.exists():
            self.skipTest('private ZP-09 output or record absent')
        self.assertIn(zs.sha256(self.PATH), rec.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
