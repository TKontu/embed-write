"""ZP-10 (experiments/zone_flag_shuffle.py): synthetic tests, fixed seeds, invented zones, no corpus text, no network.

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
from experiments import zone_flag_shuffle as zx
from experiments import zone_gap as zg
from experiments import zone_sequences as zs

LEVEL = 0.05 / 6


def _world(kind, docs, per_doc, seed, forward=True, compose=False):
    """Invented sections of one kind; 'start' is the text position, the section and document ids run against it.

    forward: zones ascending within each section. compose: each section draws from its own strongly skewed zone
    shares (sections differ in composition) and its zones lie in random order."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(docs):
        doc = f'h{(997 * d) % 1000:03d}{kind[:2]}'
        for j in range(per_doc):
            n = int(rng.integers(3, 7))
            if forward:
                z = sorted(rng.choice(6, size=n, replace=False).tolist())
            elif compose:
                z = rng.choice(7, size=n, p=rng.dirichlet(np.full(7, 0.3))).tolist()
            else:
                z = rng.integers(0, 7, n).tolist()
            out.append({'doc': doc, 'kind': kind, 'start': j, 'section': f's{9 - j}', 'zones': [int(x) for x in z]})
    return out


def _data(docs=6):
    secs = []
    for c, k in enumerate(zx.KINDS):
        secs += _world(k, docs, 3, 60 + c, forward=(c % 2 == 0))
    secs.append({'doc': 'h001es', 'kind': 'essays', 'start': 0, 'section': 's9', 'zones': [0, 1, 2]})
    return {'sections': secs}


DRAWS = 40


def _files(t, data, shift=None, name='a'):
    """ZP-08- and ZP-09-shaped files with the recomputed observed AUCs (one kind shifted if asked)."""
    z8, z9 = {}, {}
    for k in zx.KINDS:
        pt = zf.kind_figures(zn._of(data['sections'], k), DRAWS)['auc']['point']
        z8[k] = {'observed_auc': pt + (1e-6 if k == shift else 0.0), 'reading': f'zp08 reading of {k}', 'p': 0.01}
        z9[k] = {'reading': f'zp09 reading of {k}', 'p': 0.5}
    out = {}
    for key, kinds in (('zp08', z8), ('zp09', z9)):
        p = Path(t) / f'{key}-{name}.json'
        p.write_text(json.dumps({'kinds': kinds}), encoding='utf-8')
        out[key] = (p, hashlib.sha256(p.read_bytes()).hexdigest())
    return out


class SettingsTest(unittest.TestCase):
    def test_settings_and_seeds(self):
        self.assertEqual(zx.KINDS, zn.KINDS)
        self.assertEqual(zx.INDEX, zn.INDEX)
        self.assertEqual((zx.NULLS, zx.SETS, zx.SHUFFLES), (2000, 200, 399))
        self.assertEqual((zx.NULL_BASE, zx.POWER_BASE, zx.SHUFFLE_BASE, zx.STEP, zx.MULT),
                         (51000003, 52000003, 53000003, 100000, 400))
        self.assertAlmostEqual(zx.LEVEL, LEVEL)
        self.assertEqual(zx.ZP08_SHA256, 'b2c7902298da56b3b243c40ae63651202a7a3b2628570c2a5feaee698da22a39')
        self.assertEqual(zx.null_seed(3, 7), 51000003 + 300000 + 7)
        self.assertEqual(zx.power_seed(2, 9), 52000003 + 200000 + 9)
        self.assertEqual(zx.shuffle_seed(5, 199, 398), 53000003 + 500000 + 400 * 199 + 398)
        mine = [zx.null_seed(c, s) for c in range(6) for s in range(2000)]
        mine += [zx.power_seed(c, s) for c in range(6) for s in range(200)]
        mine += [zx.shuffle_seed(c, s, t) for c in range(6) for s in range(200) for t in range(399)]
        self.assertEqual(len(set(mine)), len(mine))
        self.assertEqual((min(mine), max(mine)), (51000003, 53580001))
        for lo, hi in ((0, 20500000), (31000003, 32500202), (41000003, 43580001)):
            self.assertFalse([x for x in mine if lo <= x <= hi], (lo, hi))
        # the earlier rows' actual bases lie inside those ranges
        for b in (zf.FOLD_SEED, zf.PLANT_SEED, zf.BOOT_SEED, zf.PERM_SEED, zf.POWER_SEED, zf.NULL_SEED):
            self.assertLess(b, 20500000)
        self.assertEqual((zn.NULL_BASE, zn.POWER_BASE), (31000003, 32000003))
        self.assertEqual((zg.NULL_BASE, zg.POWER_BASE, zg.SHUFFLE_BASE), (41000003, 42000003, 43000003))


class NullTest(unittest.TestCase):
    def test_null_auc_by_hand(self):
        secs = _world('physics', 6, 3, 11, forward=False)
        c, s = 4, 17
        k, fold = zn._prep(secs)
        rng = np.random.default_rng(51000003 + 100000 * c + s)
        sim = zg.shuffle(k, rng)
        it = zf.items(sim, fold, rng)
        hand = zf.auc(it['native_score'], it['plant_score'])
        self.assertEqual(zx.null_aucs(k, fold, c, 18)[s], hand)
        self.assertEqual(zx.null_aucs(k, fold, c, 18), zx.null_aucs(k, fold, c, 18))

    def test_power_set_by_hand(self):
        secs = _world('physics', 6, 3, 12)
        c, s, sh = 2, 1, 399
        k, fold = zn._prep(secs)
        rng = np.random.default_rng(52000003 + 100000 * c + s)
        sim = zf._simulate(k, rng, model=zf.fit(k))
        it = zf.items(sim, fold, rng)
        a = zf.auc(it['native_score'], it['plant_score'])
        aucs = []
        for t in range(sh):
            rng2 = np.random.default_rng(53000003 + 100000 * c + 400 * s + t)
            i2 = zf.items(zg.shuffle(sim, rng2), fold, rng2)
            aucs.append(zf.auc(i2['native_score'], i2['plant_score']))
        p = (1 + sum(x >= a for x in aucs)) / 400
        got = zx.power_sets(k, fold, c, 2, sh)
        self.assertEqual(got['aucs'][s], a)
        self.assertEqual(got['p'][s], p)
        self.assertEqual(got['power'], sum(q <= LEVEL for q in got['p']) / 2)

    def test_nan_stops(self):
        k, fold = zn._prep(_world('physics', 6, 3, 11, forward=False))
        with mock.patch.object(zf, 'auc', return_value=float('nan')):
            with self.assertRaises(SystemExit):
                zx.null_aucs(k, fold, 0, 3)
            with self.assertRaises(SystemExit):
                zx.power_sets(k, fold, 0, 2, 3)

    def test_calibration_composition_and_ordered(self):
        hits = 0
        for t in range(200):
            secs, fold = zn._prep(_world('computing', 6, 3, 7000 + t, forward=False, compose=True))
            rng = np.random.default_rng(800000 + t)
            it = zf.items(secs, fold, rng)
            a = zf.auc(it['native_score'], it['plant_score'])
            p = zx.own_p(secs, fold, a, [900000 + 400 * t + u for u in range(399)])
            hits += p <= zx.LEVEL
        self.assertLessEqual(hits, 7)
        secs, fold = zn._prep(_world('computing', 8, 4, 77))
        obs = zf.kind_figures(secs, 20)['auc']['point']
        p = zn.p_value(zx.null_aucs(secs, fold, 3, 399), obs)
        self.assertEqual(zx.reading('computing', p, 0.1), "the flag's AUC in computing is above shuffled order")

    def test_text_order_not_section_id(self):
        a = _world('physics', 6, 3, 9)
        b = [dict(s, start=-s['start']) for s in a]
        ka, fa = zn._prep(a)
        kb, fb = zn._prep(b)
        self.assertNotEqual(zx.null_aucs(ka, fa, 4, 5), zx.null_aucs(kb, fb, 4, 5))


class ReadingTest(unittest.TestCase):
    def test_each_case_in_order(self):
        self.assertEqual(zx.reading('physics', LEVEL, 0.1), "the flag's AUC in physics is above shuffled order")
        self.assertEqual(zx.reading('physics', 1 / 2001, 0.95), "the flag's AUC in physics is above shuffled order")
        self.assertEqual(zx.reading('physics', 0.01, 0.799), 'cannot tell at this size in physics')
        self.assertEqual(zx.reading('physics', 0.01, 0.8), "the flag's AUC in physics is not above shuffled order")
        self.assertEqual(zx.reading('physics', 0.5, 0.9), "the flag's AUC in physics is not above shuffled order")

    def r(self, *forms):
        out = {}
        for k, f in zip(zx.KINDS, forms):
            out[k] = {'A': zx.reading(k, 0.0001, 0.0), 'C': zx.reading(k, 0.5, 0.1), 'N': zx.reading(k, 0.5, 0.9)}[f]
        return zx.summary(out)

    def test_each_summary_form(self):
        self.assertEqual(self.r(*'NNNNNN'), 'above shuffled order in 0 of 6 kinds (none)')
        self.assertEqual(self.r(*'NNNCNN'), 'above shuffled order in 0 of 6 kinds (none); cannot tell: (computing)')
        self.assertEqual(self.r(*'ANNNNN'), 'above shuffled order in 1 of 6 kinds (engineering)')
        self.assertEqual(self.r(*'NANANA'), 'above shuffled order in 3 of 6 kinds (social-science, computing, top10)')
        self.assertEqual(self.r(*'ACNCAA'), 'above shuffled order in 3 of 6 kinds (engineering, physics, top10); '
                                            'cannot tell: (social-science, computing)')
        self.assertEqual(self.r(*'AAAAAA'), 'above shuffled order in 6 of 6 kinds (engineering, social-science, '
                                            'biology, computing, physics, top10)')
        self.assertEqual(self.r(*'CCCCCC'), 'above shuffled order in 0 of 6 kinds (none); cannot tell: '
                                            '(engineering, social-science, biology, computing, physics, top10)')

    def test_beside_on_hand_built_set(self):
        null = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        b = zx.beside(null, 0.04)
        self.assertAlmostEqual(b['null_mean'], 0.55)
        self.assertAlmostEqual(b['null_sd'], float(np.sqrt(0.0825)))
        self.assertAlmostEqual(b['null_quantiles']['q0.95'], 0.955)
        self.assertAlmostEqual(b['null_quantiles']['q0.99'], 0.991)
        self.assertAlmostEqual(b['null_quantiles'][f'q{1 - 0.05 / 6:g}'], 0.1 + 0.9 * (1 - 0.05 / 6))
        self.assertTrue(b['p_at_0.05'])
        self.assertFalse(zx.beside(null, 0.06)['p_at_0.05'])
        notes = zx.notes({'beside': b, 'power': 0.79})
        self.assertEqual(len(notes), 2)
        self.assertEqual(zx.notes({'beside': {'null_mean': 0.5}, 'power': 0.9}), [])


class CommandTest(unittest.TestCase):
    def test_two_thousand_nulls_stored_per_kind(self):
        data = {'sections': [s for c, k in enumerate(zx.KINDS) for s in _world(k, 5, 2, 300 + c, forward=False)]}
        with tempfile.TemporaryDirectory() as t:
            f = _files(t, data)
            with mock.patch.object(zx, 'power_sets', return_value={'aucs': [0.5], 'p': [1.0], 'power': 0.0}):
                res = zx.power_cmd(Path(t) / 'out', data=data, files=f, sets=1, shuffles=1, draws=DRAWS)
            stored = json.loads((Path(t) / 'out' / 'power.json').read_text())
        for k in zx.KINDS:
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
                zx.read_cmd(out, data=data, files=f, **kw)
            for k in (zx.KINDS[0], zx.KINDS[5]):  # power: observed differs from ZP-08's
                with self.assertRaises(SystemExit):
                    zx.power_cmd(out, data=data, files=_files(t, data, shift=k, name=k), **kw)
            for key in ('zp08', 'zp09'):  # power: a pin differs
                with self.assertRaises(SystemExit):
                    zx.power_cmd(out, data=data, files=dict(f, **{key: (f[key][0], 'f' * 64)}), **kw)
            with self.assertRaises(SystemExit):  # power: a file is missing
                zx.power_cmd(out, data=data, files=dict(f, zp09=(Path(t) / 'none.json', f['zp09'][1])), **kw)
            self.assertFalse((out / 'power.json').exists())
            pw = zx.power_cmd(out, data=data, files=f, **kw)
            self.assertEqual(pw['zp09_sha256'], f['zp09'][1])
            with self.assertRaises(SystemExit):  # power a second time
                zx.power_cmd(out, data=data, files=f, **kw)
            for other in (dict(kw, nulls=2000), dict(kw, sets=3), dict(kw, shuffles=399)):  # read: settings differ
                with self.assertRaises(SystemExit):
                    zx.read_cmd(out, data=data, files=f, **other)
            for key in ('zp08', 'zp09'):  # read: a pin differs
                with self.assertRaises(SystemExit):
                    zx.read_cmd(out, data=data, files=dict(f, **{key: (f[key][0], 'f' * 64)}), **kw)
            with self.assertRaises(SystemExit):  # read: observed differs from ZP-08's
                zx.read_cmd(out, data=data, files=_files(t, data, shift=zx.KINDS[2], name='r'), **kw)
            # read: power.json's observed differs from the recomputed one (ZP-08's file still agrees)
            orig = (out / 'power.json').read_text()
            bad = json.loads(orig)
            bad['kinds'][zx.KINDS[3]]['observed_auc'] += 1e-6
            (out / 'power.json').write_text(json.dumps(bad))
            with self.assertRaises(SystemExit):
                zx.read_cmd(out, data=data, files=f, **kw)
            # read: ZP-09's file changed since power (its digest differs from power.json's)
            f2 = _files(t, data, name='z')
            (f2['zp09'][0]).write_text(json.dumps({'kinds': {k: {'reading': 'x', 'p': 0.1} for k in zx.KINDS}}))
            f2 = dict(f, zp09=(f2['zp09'][0], hashlib.sha256(f2['zp09'][0].read_bytes()).hexdigest()))
            (out / 'power.json').write_text(orig)
            with self.assertRaises(SystemExit):
                zx.read_cmd(out, data=data, files=f2, **kw)
            self.assertFalse((out / 'results.json').exists())
            res = zx.read_cmd(out, data=data, files=f, **kw)
            with self.assertRaises(SystemExit):  # read a second time
                zx.read_cmd(out, data=data, files=f, **kw)
            self.assertEqual(list(res['readings']), list(zx.KINDS))
            self.assertEqual(res['power_sha256'], zs.sha256(out / 'power.json'))
            self.assertIn('LLM-built labels agreed by two readers; no expert judgment', res['built_by'])
            for k in zx.KINDS:
                kd = res['kinds'][k]
                null = pw['kinds'][k]['null']
                self.assertEqual(len(null), 30)
                self.assertEqual(kd['observed_auc'], pw['kinds'][k]['observed_auc'])
                self.assertEqual(kd['p'], zn.p_value(null, kd['observed_auc']))
                self.assertEqual(kd['power'], pw['kinds'][k]['power'])
                self.assertEqual(kd['reading'], zx.reading(k, kd['p'], kd['power']))
                self.assertEqual(kd['beside'], zx.beside(null, kd['p']))
                self.assertEqual((kd['zp08_reading'], kd['zp08_p']), (f'zp08 reading of {k}', 0.01))
                self.assertEqual((kd['zp09_reading'], kd['zp09_p']), (f'zp09 reading of {k}', 0.5))
            self.assertEqual(res['summary'], zx.summary(res['readings']))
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
                zx.power_cmd(out, data=data, files=f, nulls=20, sets=2, shuffles=5, draws=DRAWS)
                r = zx.read_cmd(out, data=data, files=f, nulls=20, sets=2, shuffles=5, draws=DRAWS)
                figs.append(json.dumps(zf._json({k: r[k] for k in ('readings', 'summary', 'kinds')})))
        self.assertEqual(figs[0], figs[1])


if __name__ == '__main__':
    unittest.main()
