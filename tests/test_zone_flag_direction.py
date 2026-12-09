"""ZP-12 (experiments/zone_flag_direction.py): synthetic tests, fixed seeds, invented zones, no corpus text, no network.

Section and document ids are chosen so that their string order is not text order (D-057)."""
from __future__ import annotations

import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import zone_flag as zf
from experiments import zone_flag_direction as zd
from experiments import zone_flag_null as zn
from experiments import zone_flag_runs as zu
from experiments import zone_flag_shuffle as zx
from experiments import zone_gap as zg
from experiments import zone_sequences as zs

LEVEL = 0.05 / 6


def _runs(z):
    return [(k, len(list(g))) for k, g in itertools.groupby(z)]


def _pairs(z):
    return sorted(tuple(sorted(p)) for p in zip(z, z[1:]))


def _world(kind, docs, per_doc, seed, mode='ordered'):
    """Invented sections of one kind; 'start' is the text position, the section and document ids run against it.

    ordered: runs of ascending zones (strongly forward). free: the same forward draw from ``seed``, then each section
    reversed with probability one half by a second generator (direction-free; 6 zones, sections of 2 to 8).
    random: independent zones."""
    rng = np.random.default_rng(seed)
    flip = np.random.default_rng(seed + 500000)
    out = []
    for d in range(docs):
        doc = f'h{(997 * d) % 1000:03d}{kind[:2]}'
        for j in range(per_doc):
            if mode in ('ordered', 'free'):
                ks = sorted(rng.choice(6, size=int(rng.integers(2, 5)), replace=False).tolist())
                z = [k for k in ks for _ in range(int(rng.integers(1, 3)))]
                if mode == 'free' and int(flip.integers(0, 2)) == 1:
                    z = z[::-1]
            else:
                z = rng.integers(0, 6, int(rng.integers(3, 7))).tolist()
            out.append({'doc': doc, 'kind': kind, 'start': j, 'section': f's{9 - j}', 'zones': [int(x) for x in z]})
    return out


def _data(docs=6):
    secs = []
    for c, k in enumerate(zd.KINDS):
        secs += _world(k, docs, 3, 60 + c, mode='ordered' if c % 2 == 0 else 'random')
    secs.append({'doc': 'h001es', 'kind': 'essays', 'start': 0, 'section': 's9', 'zones': [0, 1, 2]})
    return {'sections': secs}


DRAWS = 40


def _files(t, data, shift=None, name='a'):
    """ZP-10- and ZP-11-shaped files with the recomputed observed AUCs (one kind shifted in ZP-10's if asked)."""
    out = {}
    for row in ('zp10', 'zp11'):
        kinds = {}
        for k in zd.KINDS:
            pt = zf.kind_figures(zn._of(data['sections'], k), DRAWS)['auc']['point']
            kinds[k] = {'observed_auc': pt + (1e-6 if (k == shift and row == 'zp10') else 0.0),
                        'reading': f'{row} reading of {k}', 'p': 0.01 if row == 'zp10' else 0.02}
        p = Path(t) / f'{row}-{name}.json'
        p.write_text(json.dumps({'kinds': kinds}), encoding='utf-8')
        out[row] = (p, hashlib.sha256(p.read_bytes()).hexdigest())
    return out


class FlipTest(unittest.TestCase):
    def test_by_hand(self):
        secs = [{'doc': 'h9', 'kind': 'physics', 'start': 3, 'section': 's1', 'zones': [2, 2, 0, 1, 3]},
                {'doc': 'h9', 'start': 4, 'section': 's0', 'zones': [5]},
                {'doc': 'h2', 'start': 0, 'section': 's7', 'zones': [1, 0, 1], 'extra': 'kept'},
                {'doc': 'h2', 'start': 1, 'section': 's3', 'zones': [0, 1, 4, 4]},
                {'doc': 'h2', 'start': 2, 'section': 's2', 'zones': [3, 2]}]
        before = json.dumps(secs)
        for seed in (5, 11):
            hand = np.random.default_rng(seed)
            bs = [int(hand.integers(0, 2)) for _ in secs]
            rng = np.random.default_rng(seed)
            got = zd.flip(secs, rng)
            self.assertEqual(rng.random(), hand.random())  # one draw per section, also one-paragraph and same-both-ways
            for x, g, b in zip(secs, got, bs):
                self.assertEqual(g['zones'], x['zones'][::-1] if b else x['zones'])
                self.assertEqual({k: v for k, v in g.items() if k != 'zones'},
                                 {k: v for k, v in x.items() if k != 'zones'})
                self.assertEqual(sorted(_runs(g['zones'])), sorted(_runs(x['zones'])))
                self.assertEqual(_pairs(g['zones']), _pairs(x['zones']))
        self.assertEqual(json.dumps(secs), before)  # input untouched
        bs = [int(b) for b in np.random.default_rng(5).integers(0, 2, 5)]
        self.assertIn(1, bs)
        self.assertIn(0, bs)


class SettingsTest(unittest.TestCase):
    def test_settings_and_seeds(self):
        self.assertEqual(zd.KINDS, zn.KINDS)
        self.assertEqual(zd.INDEX, zn.INDEX)
        self.assertEqual((zd.NULLS, zd.SETS, zd.SHUFFLES), (2000, 200, 399))
        self.assertEqual((zd.NULL_BASE, zd.POWER_BASE, zd.SHUFFLE_BASE, zd.STEP, zd.MULT),
                         (71000003, 72000003, 73000003, 100000, 400))
        self.assertAlmostEqual(zd.LEVEL, LEVEL)
        self.assertEqual(zd.ZP10_SHA256, '2fd55e36a0d1a0414d044445782d25423d2fe2ec0846a9051a0f2c62607b505d')
        self.assertEqual(zd.ZP11_SHA256, '06a45a9157a92d6d80682081c21246e2d4ed002b9f2326e77667fe8156e81182')
        self.assertEqual(zd.null_seed(3, 7), 71000003 + 300000 + 7)
        self.assertEqual(zd.power_seed(2, 9), 72000003 + 200000 + 9)
        self.assertEqual(zd.shuffle_seed(5, 199, 398), 73000003 + 500000 + 400 * 199 + 398)
        mine = [zd.null_seed(c, s) for c in range(6) for s in range(2000)]
        mine += [zd.power_seed(c, s) for c in range(6) for s in range(200)]
        mine += [zd.shuffle_seed(c, s, t) for c in range(6) for s in range(200) for t in range(399)]
        self.assertEqual(len(set(mine)), len(mine))
        self.assertEqual((min(mine), max(mine)), (71000003, 73580001))
        # earlier rows' seeds, from their modules' own constants
        earlier = [(0, 20500000)]
        for m in (zn, zg, zx, zu):
            bases = [m.NULL_BASE, m.POWER_BASE] + ([m.SHUFFLE_BASE] if hasattr(m, 'SHUFFLE_BASE') else [])
            earlier.append((min(bases), max(bases) + 600000))
        for lo, hi in earlier:
            self.assertFalse([x for x in mine if lo <= x <= hi], (lo, hi))
        for b in (zf.FOLD_SEED, zf.PLANT_SEED, zf.BOOT_SEED, zf.PERM_SEED, zf.POWER_SEED, zf.NULL_SEED):
            self.assertLess(b, 20500000)
        self.assertEqual((zn.NULL_BASE, zn.POWER_BASE), (31000003, 32000003))
        self.assertEqual((zg.NULL_BASE, zg.POWER_BASE, zg.SHUFFLE_BASE), (41000003, 42000003, 43000003))
        self.assertEqual((zx.NULL_BASE, zx.POWER_BASE, zx.SHUFFLE_BASE), (51000003, 52000003, 53000003))
        self.assertEqual((zu.NULL_BASE, zu.POWER_BASE, zu.SHUFFLE_BASE), (61000003, 62000003, 63000003))
        self.assertIs(zd._checked, zx._checked)
        self.assertIs(zd._auc, zx._auc)
        self.assertIs(zd.beside, zx.beside)


class NullTest(unittest.TestCase):
    def test_null_auc_by_hand(self):
        k, fold = zn._prep(_world('physics', 6, 3, 11, mode='free'))
        c, s = 4, 17
        rng = np.random.default_rng(71000003 + 100000 * c + s)
        sim = zd.flip(k, rng)
        it = zf.items(sim, fold, rng)
        hand = zf.auc(it['native_score'], it['plant_score'])
        self.assertEqual(zd.null_aucs(k, fold, c, 18)[s], hand)
        self.assertEqual(zd.null_aucs(k, fold, c, 18), zd.null_aucs(k, fold, c, 18))

    def test_power_set_by_hand(self):
        k, fold = zn._prep(_world('physics', 6, 3, 12))
        c, s, sh = 2, 1, 399
        rng = np.random.default_rng(72000003 + 100000 * c + s)
        sim = zf._simulate(k, rng, model=zf.fit(k))
        it = zf.items(sim, fold, rng)
        a = zf.auc(it['native_score'], it['plant_score'])
        aucs = []
        for t in range(sh):
            rng2 = np.random.default_rng(73000003 + 100000 * c + 400 * s + t)
            i2 = zf.items(zd.flip(sim, rng2), fold, rng2)
            aucs.append(zf.auc(i2['native_score'], i2['plant_score']))
        p = (1 + sum(x >= a for x in aucs)) / 400
        got = zd.power_sets(k, fold, c, 2, sh)
        self.assertEqual(got['aucs'][s], a)
        self.assertEqual(got['p'][s], p)
        self.assertEqual(got['power'], sum(q <= LEVEL for q in got['p']) / 2)

    def test_nan_stops(self):
        k, fold = zn._prep(_world('physics', 6, 3, 11, mode='random'))
        with mock.patch.object(zf, 'auc', return_value=float('nan')):
            with self.assertRaises(SystemExit):
                zd.null_aucs(k, fold, 0, 3)
            with self.assertRaises(SystemExit):
                zd.power_sets(k, fold, 0, 2, 3)

    def test_calibration_direction_free_and_forward(self):
        hits, half = 0, 0
        for t in range(200):
            secs, fold = zn._prep(_world('computing', 6, 3, 7000 + t, mode='free'))
            self.assertGreaterEqual(len(secs), 18)
            rng = np.random.default_rng(800000 + t)
            it = zf.items(secs, fold, rng)
            a = zf.auc(it['native_score'], it['plant_score'])
            p = zd.own_p(secs, fold, a, [900000 + 400 * t + u for u in range(399)])
            hits += p <= zd.LEVEL
            half += p <= 0.5
        self.assertLessEqual(hits, 7)
        self.assertGreaterEqual(half, 60)
        secs, fold = zn._prep(_world('computing', 8, 4, 77))
        obs = zf.kind_figures(secs, 20)['auc']['point']
        p = zn.p_value(zd.null_aucs(secs, fold, 3, 399), obs)
        self.assertEqual(zd.reading('computing', p, 0.1),
                         "the flag's AUC in computing is above direction-scrambled order")

    def test_text_order_not_section_id(self):
        a = _world('physics', 6, 3, 9, mode='free')
        b = [dict(s, start=-s['start']) for s in a]
        ka, fa = zn._prep(a)
        kb, fb = zn._prep(b)
        self.assertNotEqual(zd.null_aucs(ka, fa, 4, 5), zd.null_aucs(kb, fb, 4, 5))


class ReadingTest(unittest.TestCase):
    def test_each_case_in_order(self):
        A = "the flag's AUC in physics is above direction-scrambled order"
        N = "the flag's AUC in physics is not above direction-scrambled order"
        self.assertEqual(zd.reading('physics', LEVEL, 0.1), A)
        self.assertEqual(zd.reading('physics', 1 / 2001, 0.95), A)
        self.assertEqual(zd.reading('physics', 0.01, 0.799), 'cannot tell at this size in physics')
        self.assertEqual(zd.reading('physics', 0.01, 0.8), N)
        self.assertEqual(zd.reading('physics', 0.5, 0.9), N)

    def r(self, *forms):
        out = {}
        for k, f in zip(zd.KINDS, forms):
            out[k] = {'A': zd.reading(k, 0.0001, 0.0), 'C': zd.reading(k, 0.5, 0.1), 'N': zd.reading(k, 0.5, 0.9)}[f]
        return zd.summary(out)

    def test_each_summary_form(self):
        S = 'above direction-scrambled order in '
        self.assertEqual(self.r(*'NNNNNN'), S + '0 of 6 kinds (none)')
        self.assertEqual(self.r(*'NNNCNN'), S + '0 of 6 kinds (none); cannot tell: (computing)')
        self.assertEqual(self.r(*'ANNNNN'), S + '1 of 6 kinds (engineering)')
        self.assertEqual(self.r(*'NANANA'), S + '3 of 6 kinds (social-science, computing, top10)')
        self.assertEqual(self.r(*'ACNCAA'), S + '3 of 6 kinds (engineering, physics, top10); '
                                                'cannot tell: (social-science, computing)')
        self.assertEqual(self.r(*'AAAAAA'), S + '6 of 6 kinds (engineering, social-science, '
                                                'biology, computing, physics, top10)')
        self.assertEqual(self.r(*'CCCCCC'), S + '0 of 6 kinds (none); cannot tell: '
                                                '(engineering, social-science, biology, computing, physics, top10)')

    def test_beside_on_hand_built_set(self):
        null = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        b = zd.beside(null, 0.04)
        self.assertAlmostEqual(b['null_mean'], 0.55)
        self.assertAlmostEqual(b['null_sd'], float(np.sqrt(0.0825)))
        self.assertAlmostEqual(b['null_quantiles']['q0.95'], 0.955)
        self.assertAlmostEqual(b['null_quantiles']['q0.99'], 0.991)
        self.assertTrue(b['p_at_0.05'])
        self.assertEqual(zd.distinct(null + [0.1, 0.5]), 10)
        secs = [{'zones': z} for z in ([1, 1, 1], [0, 1], [0, 0, 1, 2], [3], [1, 2, 1], [4, 4])]
        self.assertEqual(zd.direction_beside(secs), {'sections_2plus': 5, 'same_both_ways_share_2plus': 3 / 5})
        self.assertEqual(zd.notes({'power': 0.79}), ['power 0.790 is within 0.06 of 0.8: not settled'])
        self.assertEqual(zd.notes({'power': 0.9}), [])

    def test_differs_from_zp11_is_stated(self):
        kd = {'reading': zd.reading('physics', 0.0001, 0.1), 'zp11_reading': 'cannot tell at this size in physics'}
        self.assertTrue(zd.differs_from_zp11(kd))
        kd['zp11_reading'] = "the flag's AUC in physics is above run-shuffled order"
        self.assertFalse(zd.differs_from_zp11(kd))
        kd = {'reading': zd.reading('physics', 0.5, 0.1), 'zp11_reading': 'cannot tell at this size in physics'}
        self.assertFalse(zd.differs_from_zp11(kd))
        kd = {'reading': zd.reading('physics', 0.5, 0.9), 'zp11_reading': 'cannot tell at this size in physics'}
        self.assertTrue(zd.differs_from_zp11(kd))


class CommandTest(unittest.TestCase):
    def test_two_thousand_nulls_stored_per_kind(self):
        data = {'sections': [s for c, k in enumerate(zd.KINDS) for s in _world(k, 5, 2, 300 + c, mode='random')]}
        with tempfile.TemporaryDirectory() as t:
            f = _files(t, data)
            with mock.patch.object(zd, 'power_sets', return_value={'aucs': [0.5], 'p': [1.0], 'power': 0.0}):
                res = zd.power_cmd(Path(t) / 'out', data=data, files=f, sets=1, shuffles=1, draws=DRAWS)
            stored = json.loads((Path(t) / 'out' / 'power.json').read_text())
        for k in zd.KINDS:
            self.assertEqual(len(res['kinds'][k]['null']), 2000)
            self.assertEqual(len(stored['kinds'][k]['null']), 2000)
            self.assertTrue(all(np.isfinite(stored['kinds'][k]['null'])))
        self.assertEqual(stored['settings']['nulls'], 2000)

    def test_refusals_stops_and_results(self):
        data = _data()
        kw = dict(nulls=30, sets=2, shuffles=9, draws=DRAWS)
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'out'
            f = _files(t, data)
            with self.assertRaises(SystemExit):  # read without power's file
                zd.read_cmd(out, data=data, files=f, **kw)
            for k in (zd.KINDS[0], zd.KINDS[5]):  # power: observed differs from ZP-10's
                with self.assertRaises(SystemExit):
                    zd.power_cmd(out, data=data, files=_files(t, data, shift=k, name=k), **kw)
            for row in ('zp10', 'zp11'):
                with self.assertRaises(SystemExit):  # power: a pin differs
                    zd.power_cmd(out, data=data, files=dict(f, **{row: (f[row][0], 'f' * 64)}), **kw)
                with self.assertRaises(SystemExit):  # power: a file is missing
                    zd.power_cmd(out, data=data, files=dict(f, **{row: (Path(t) / 'none.json', f[row][1])}), **kw)
            self.assertFalse((out / 'power.json').exists())
            pw = zd.power_cmd(out, data=data, files=f, **kw)
            self.assertEqual((pw['zp10_sha256'], pw['zp11_sha256']), (f['zp10'][1], f['zp11'][1]))
            with self.assertRaises(SystemExit):  # power a second time
                zd.power_cmd(out, data=data, files=f, **kw)
            for other in (dict(kw, nulls=2000), dict(kw, sets=3), dict(kw, shuffles=399)):  # read: settings differ
                with self.assertRaises(SystemExit):
                    zd.read_cmd(out, data=data, files=f, **other)
            for row in ('zp10', 'zp11'):
                with self.assertRaises(SystemExit):  # read: a pin differs
                    zd.read_cmd(out, data=data, files=dict(f, **{row: (f[row][0], 'f' * 64)}), **kw)
            with self.assertRaises(SystemExit):  # read: observed differs from ZP-10's
                zd.read_cmd(out, data=data, files=_files(t, data, shift=zd.KINDS[2], name='r'), **kw)
            orig = (out / 'power.json').read_text()
            bad = json.loads(orig)
            bad['kinds'][zd.KINDS[3]]['observed_auc'] += 1e-6
            (out / 'power.json').write_text(json.dumps(bad))
            with self.assertRaises(SystemExit):  # read: power.json's observed differs from the recomputed
                zd.read_cmd(out, data=data, files=f, **kw)
            bad = json.loads(orig)
            bad['settings']['set_multiplier'] = 401
            (out / 'power.json').write_text(json.dumps(bad))
            with self.assertRaises(SystemExit):  # read: power.json's settings differ
                zd.read_cmd(out, data=data, files=f, **kw)
            (out / 'power.json').write_text(orig)
            self.assertFalse((out / 'results.json').exists())
            res = zd.read_cmd(out, data=data, files=f, **kw)
            with self.assertRaises(SystemExit):  # read a second time
                zd.read_cmd(out, data=data, files=f, **kw)
            self.assertEqual(list(res['readings']), list(zd.KINDS))
            self.assertEqual(res['power_sha256'], zs.sha256(out / 'power.json'))
            self.assertIn('LLM-built labels agreed by two readers; no expert judgment', res['built_by'])
            for k in zd.KINDS:
                kd = res['kinds'][k]
                null = pw['kinds'][k]['null']
                self.assertEqual(len(null), 30)
                self.assertEqual(kd['observed_auc'], pw['kinds'][k]['observed_auc'])
                self.assertEqual(kd['p'], zn.p_value(null, kd['observed_auc']))
                self.assertEqual(kd['power'], pw['kinds'][k]['power'])
                self.assertEqual(kd['reading'], zd.reading(k, kd['p'], kd['power']))
                self.assertEqual({x: kd['beside'][x] for x in zx.beside(null, kd['p'])}, zx.beside(null, kd['p']))
                self.assertEqual(kd['beside']['null_distinct'], len(set(null)))
                secs, _f = zn._prep(zn._of(data['sections'], k))
                self.assertEqual(kd['beside']['sections_2plus'], zd.direction_beside(secs)['sections_2plus'])
                self.assertEqual((kd['zp10_reading'], kd['zp10_p']), (f'zp10 reading of {k}', 0.01))
                self.assertEqual((kd['zp11_reading'], kd['zp11_p']), (f'zp11 reading of {k}', 0.02))
            self.assertEqual(res['summary'], zd.summary(res['readings']))
            text = (out / 'results.json.sha256').read_text().split()[0]
            self.assertEqual(text, zs.sha256(out / 'results.json'))
            self.assertEqual(json.loads((out / 'results.json').read_text())['readings'], res['readings'])

    def test_same_seed_same_figures(self):
        data = _data()
        figs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as t:
                out = Path(t) / 'out'
                f = _files(t, data)
                zd.power_cmd(out, data=data, files=f, nulls=20, sets=2, shuffles=5, draws=DRAWS)
                r = zd.read_cmd(out, data=data, files=f, nulls=20, sets=2, shuffles=5, draws=DRAWS)
                figs.append(json.dumps(zf._json({k: r[k] for k in ('readings', 'summary', 'kinds')})))
        self.assertEqual(figs[0], figs[1])


if __name__ == '__main__':
    unittest.main()
