"""ZP-11 (experiments/zone_flag_runs.py): synthetic tests, fixed seeds, invented zones, no corpus text, no network.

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
from experiments import zone_flag_null as zn
from experiments import zone_flag_runs as zr
from experiments import zone_flag_shuffle as zx
from experiments import zone_gap as zg
from experiments import zone_sequences as zs

LEVEL = 0.05 / 6


def _runs(z):
    return [(k, len(list(g))) for k, g in itertools.groupby(z)]


def _world(kind, docs, per_doc, seed, mode='ordered', keep=0.6):
    """Invented sections of one kind; 'start' is the text position, the section and document ids run against it.

    ordered: runs of ascending zones. persist: each paragraph keeps the previous zone with probability ``keep``,
    else takes one of the other 5 zones uniformly (sections of 2 to 8). random: independent zones."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(docs):
        doc = f'h{(997 * d) % 1000:03d}{kind[:2]}'
        for j in range(per_doc):
            if mode == 'ordered':
                ks = sorted(rng.choice(6, size=int(rng.integers(2, 5)), replace=False).tolist())
                z = [k for k in ks for _ in range(int(rng.integers(1, 3)))]
            elif mode == 'persist':
                n = int(rng.integers(2, 9))
                z = [int(rng.integers(0, 6))]
                for _ in range(n - 1):
                    if rng.random() < keep:
                        z.append(z[-1])
                    else:
                        z.append([x for x in range(6) if x != z[-1]][int(rng.integers(0, 5))])
            else:
                z = rng.integers(0, 6, int(rng.integers(3, 7))).tolist()
            out.append({'doc': doc, 'kind': kind, 'start': j, 'section': f's{9 - j}', 'zones': [int(x) for x in z]})
    return out


def _data(docs=6):
    secs = []
    for c, k in enumerate(zr.KINDS):
        secs += _world(k, docs, 3, 60 + c, mode='ordered' if c % 2 == 0 else 'random')
    secs.append({'doc': 'h001es', 'kind': 'essays', 'start': 0, 'section': 's9', 'zones': [0, 1, 2]})
    return {'sections': secs}


DRAWS = 40


def _files(t, data, shift=None, name='a'):
    """A ZP-10-shaped file with the recomputed observed AUCs (one kind shifted if asked)."""
    z10 = {}
    for k in zr.KINDS:
        pt = zf.kind_figures(zn._of(data['sections'], k), DRAWS)['auc']['point']
        z10[k] = {'observed_auc': pt + (1e-6 if k == shift else 0.0), 'reading': f'zp10 reading of {k}', 'p': 0.01}
    p = Path(t) / f'zp10-{name}.json'
    p.write_text(json.dumps({'kinds': z10}), encoding='utf-8')
    return {'zp10': (p, hashlib.sha256(p.read_bytes()).hexdigest())}


class RunShuffleTest(unittest.TestCase):
    def test_by_hand(self):
        sec = {'doc': 'h9', 'kind': 'physics', 'start': 3, 'section': 's1', 'zones': [2, 2, 0, 1, 1, 1, 0, 3]}
        rng = np.random.default_rng(5)
        got = zr.run_shuffle([sec], rng)[0]
        runs = [[2, 2], [0], [1, 1, 1], [0], [3]]
        hand = np.random.default_rng(5)
        while True:
            p = hand.permutation(5)
            if all(runs[p[i]][0] != runs[p[i + 1]][0] for i in range(4)):
                break
        self.assertEqual(got['zones'], [z for i in p for z in runs[i]])
        self.assertEqual(sorted(_runs(got['zones'])), sorted(_runs(sec['zones'])))
        self.assertEqual({k: v for k, v in got.items() if k != 'zones'},
                         {k: v for k, v in sec.items() if k != 'zones'})
        self.assertEqual(sec['zones'], [2, 2, 0, 1, 1, 1, 0, 3])  # input untouched

    def test_redraw(self):
        # runs 0,1,0: only orders with the two 0-runs apart qualify, i.e. the 1-run in the middle
        sec = {'doc': 'h9', 'start': 0, 'section': 's1', 'zones': [0, 0, 1, 0]}
        rng = np.random.default_rng(0)
        firsts = [np.random.default_rng(s).permutation(3).tolist() for s in range(40)]
        seed = next(s for s, p in enumerate(firsts) if p[1] != 1)  # a seed whose first draw is rejected
        got = zr.run_shuffle([sec], np.random.default_rng(seed))[0]['zones']
        self.assertEqual(_runs(got)[1], (1, 1))
        hand = np.random.default_rng(seed)
        n = 0
        while True:
            n += 1
            p = hand.permutation(3)
            if p[1] == 1:
                break
        self.assertGreater(n, 1)
        runs = [[0, 0], [1], [0]]
        self.assertEqual(got, [z for i in p for z in runs[i]])
        del rng

    def test_one_run_and_one_order_unchanged(self):
        for z in ([4, 4, 4], [1], [0, 1, 0, 1, 0]):
            sec = {'doc': 'h1', 'start': 0, 'section': 's2', 'zones': z, 'extra': 'kept'}
            for s in range(5):
                self.assertEqual(zr.run_shuffle([sec], np.random.default_rng(s))[0], sec)

    def test_one_run_consumes_nothing(self):
        a = np.random.default_rng(3)
        zr.run_shuffle([{'doc': 'h', 'start': 0, 'section': 's', 'zones': [1, 1]}], a)
        self.assertEqual(a.random(), np.random.default_rng(3).random())

    def test_draw_limit_stops(self):
        sec = {'doc': 'h', 'start': 0, 'section': 's', 'zones': [0, 1, 0, 1, 0, 2]}
        with mock.patch.object(zr, 'MAX_DRAWS', 1):
            with self.assertRaises(SystemExit):
                for s in range(50):
                    zr.run_shuffle([sec], np.random.default_rng(s))
        self.assertEqual(zr.MAX_DRAWS, 100000)

    def test_no_neighbouring_runs_and_same_runs(self):
        secs = _world('physics', 8, 4, 21, mode='persist')
        for s in range(30):
            for a, b in zip(secs, zr.run_shuffle(secs, np.random.default_rng(s))):
                r = _runs(b['zones'])
                self.assertTrue(all(r[i][0] != r[i + 1][0] for i in range(len(r) - 1)))
                self.assertEqual(sorted(r), sorted(_runs(a['zones'])))


class SettingsTest(unittest.TestCase):
    def test_settings_and_seeds(self):
        self.assertEqual(zr.KINDS, zn.KINDS)
        self.assertEqual(zr.INDEX, zn.INDEX)
        self.assertEqual((zr.NULLS, zr.SETS, zr.SHUFFLES), (2000, 200, 399))
        self.assertEqual((zr.NULL_BASE, zr.POWER_BASE, zr.SHUFFLE_BASE, zr.STEP, zr.MULT),
                         (61000003, 62000003, 63000003, 100000, 400))
        self.assertAlmostEqual(zr.LEVEL, LEVEL)
        self.assertEqual(zr.ZP10_SHA256, '2fd55e36a0d1a0414d044445782d25423d2fe2ec0846a9051a0f2c62607b505d')
        self.assertEqual(zr.null_seed(3, 7), 61000003 + 300000 + 7)
        self.assertEqual(zr.power_seed(2, 9), 62000003 + 200000 + 9)
        self.assertEqual(zr.shuffle_seed(5, 199, 398), 63000003 + 500000 + 400 * 199 + 398)
        mine = [zr.null_seed(c, s) for c in range(6) for s in range(2000)]
        mine += [zr.power_seed(c, s) for c in range(6) for s in range(200)]
        mine += [zr.shuffle_seed(c, s, t) for c in range(6) for s in range(200) for t in range(399)]
        self.assertEqual(len(set(mine)), len(mine))
        self.assertEqual((min(mine), max(mine)), (61000003, 63580001))
        for lo, hi in ((0, 20500000), (31000003, 32500202), (41000003, 43580001), (51000003, 53580001)):
            self.assertFalse([x for x in mine if lo <= x <= hi], (lo, hi))
        for b in (zf.FOLD_SEED, zf.PLANT_SEED, zf.BOOT_SEED, zf.PERM_SEED, zf.POWER_SEED, zf.NULL_SEED):
            self.assertLess(b, 20500000)
        self.assertEqual((zn.NULL_BASE, zn.POWER_BASE), (31000003, 32000003))
        self.assertEqual((zg.NULL_BASE, zg.POWER_BASE, zg.SHUFFLE_BASE), (41000003, 42000003, 43000003))
        self.assertEqual((zx.NULL_BASE, zx.POWER_BASE, zx.SHUFFLE_BASE), (51000003, 52000003, 53000003))
        self.assertIs(zr._checked, zx._checked)
        self.assertIs(zr._auc, zx._auc)
        self.assertIs(zr.beside, zx.beside)


class NullTest(unittest.TestCase):
    def test_null_auc_by_hand(self):
        k, fold = zn._prep(_world('physics', 6, 3, 11, mode='persist'))
        c, s = 4, 17
        rng = np.random.default_rng(61000003 + 100000 * c + s)
        sim = zr.run_shuffle(k, rng)
        it = zf.items(sim, fold, rng)
        hand = zf.auc(it['native_score'], it['plant_score'])
        self.assertEqual(zr.null_aucs(k, fold, c, 18)[s], hand)
        self.assertEqual(zr.null_aucs(k, fold, c, 18), zr.null_aucs(k, fold, c, 18))

    def test_power_set_by_hand(self):
        k, fold = zn._prep(_world('physics', 6, 3, 12))
        c, s, sh = 2, 1, 399
        rng = np.random.default_rng(62000003 + 100000 * c + s)
        sim = zf._simulate(k, rng, model=zf.fit(k))
        it = zf.items(sim, fold, rng)
        a = zf.auc(it['native_score'], it['plant_score'])
        aucs = []
        for t in range(sh):
            rng2 = np.random.default_rng(63000003 + 100000 * c + 400 * s + t)
            i2 = zf.items(zr.run_shuffle(sim, rng2), fold, rng2)
            aucs.append(zf.auc(i2['native_score'], i2['plant_score']))
        p = (1 + sum(x >= a for x in aucs)) / 400
        got = zr.power_sets(k, fold, c, 2, sh)
        self.assertEqual(got['aucs'][s], a)
        self.assertEqual(got['p'][s], p)
        self.assertEqual(got['power'], sum(q <= LEVEL for q in got['p']) / 2)

    def test_nan_stops(self):
        k, fold = zn._prep(_world('physics', 6, 3, 11, mode='random'))
        with mock.patch.object(zf, 'auc', return_value=float('nan')):
            with self.assertRaises(SystemExit):
                zr.null_aucs(k, fold, 0, 3)
            with self.assertRaises(SystemExit):
                zr.power_sets(k, fold, 0, 2, 3)

    def test_calibration_persistence_only_and_ordered(self):
        hits, half = 0, 0
        for t in range(200):
            secs, fold = zn._prep(_world('computing', 6, 3, 7000 + t, mode='persist'))
            rng = np.random.default_rng(800000 + t)
            it = zf.items(secs, fold, rng)
            a = zf.auc(it['native_score'], it['plant_score'])
            p = zr.own_p(secs, fold, a, [900000 + 400 * t + u for u in range(399)])
            hits += p <= zr.LEVEL
            half += p <= 0.5
        self.assertLessEqual(hits, 7)
        self.assertGreaterEqual(half, 60)
        secs, fold = zn._prep(_world('computing', 8, 4, 77))
        obs = zf.kind_figures(secs, 20)['auc']['point']
        p = zn.p_value(zr.null_aucs(secs, fold, 3, 399), obs)
        self.assertEqual(zr.reading('computing', p, 0.1), "the flag's AUC in computing is above run-shuffled order")

    def test_text_order_not_section_id(self):
        a = _world('physics', 6, 3, 9, mode='persist')
        b = [dict(s, start=-s['start']) for s in a]
        ka, fa = zn._prep(a)
        kb, fb = zn._prep(b)
        self.assertNotEqual(zr.null_aucs(ka, fa, 4, 5), zr.null_aucs(kb, fb, 4, 5))


class ReadingTest(unittest.TestCase):
    def test_each_case_in_order(self):
        A = "the flag's AUC in physics is above run-shuffled order"
        self.assertEqual(zr.reading('physics', LEVEL, 0.1), A)
        self.assertEqual(zr.reading('physics', 1 / 2001, 0.95), A)
        self.assertEqual(zr.reading('physics', 0.01, 0.799), 'cannot tell at this size in physics')
        self.assertEqual(zr.reading('physics', 0.01, 0.8),
                         "the flag's AUC in physics is not above run-shuffled order")
        self.assertEqual(zr.reading('physics', 0.5, 0.9), "the flag's AUC in physics is not above run-shuffled order")

    def r(self, *forms):
        out = {}
        for k, f in zip(zr.KINDS, forms):
            out[k] = {'A': zr.reading(k, 0.0001, 0.0), 'C': zr.reading(k, 0.5, 0.1), 'N': zr.reading(k, 0.5, 0.9)}[f]
        return zr.summary(out)

    def test_each_summary_form(self):
        self.assertEqual(self.r(*'NNNNNN'), 'above run-shuffled order in 0 of 6 kinds (none)')
        self.assertEqual(self.r(*'NNNCNN'),
                         'above run-shuffled order in 0 of 6 kinds (none); cannot tell: (computing)')
        self.assertEqual(self.r(*'ANNNNN'), 'above run-shuffled order in 1 of 6 kinds (engineering)')
        self.assertEqual(self.r(*'NANANA'),
                         'above run-shuffled order in 3 of 6 kinds (social-science, computing, top10)')
        self.assertEqual(self.r(*'ACNCAA'), 'above run-shuffled order in 3 of 6 kinds (engineering, physics, top10); '
                                            'cannot tell: (social-science, computing)')
        self.assertEqual(self.r(*'AAAAAA'), 'above run-shuffled order in 6 of 6 kinds (engineering, social-science, '
                                            'biology, computing, physics, top10)')
        self.assertEqual(self.r(*'CCCCCC'), 'above run-shuffled order in 0 of 6 kinds (none); cannot tell: '
                                            '(engineering, social-science, biology, computing, physics, top10)')

    def test_beside_on_hand_built_set(self):
        null = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        b = zr.beside(null, 0.04)
        self.assertAlmostEqual(b['null_mean'], 0.55)
        self.assertAlmostEqual(b['null_sd'], float(np.sqrt(0.0825)))
        self.assertAlmostEqual(b['null_quantiles']['q0.95'], 0.955)
        self.assertAlmostEqual(b['null_quantiles']['q0.99'], 0.991)
        self.assertTrue(b['p_at_0.05'])
        secs = [{'zones': z} for z in ([1, 1, 1], [0, 1], [0, 0, 1, 2], [3, 3, 3, 3], [1, 2, 1])]
        self.assertEqual(zr.runs_beside(secs), {'mean_runs_3plus': (1 + 3 + 1 + 3) / 4, 'one_run_share_3plus': 0.5})
        self.assertEqual(zr.notes({'beside': {'null_mean': 0.7}, 'power': 0.79}),
                         ['power 0.790 is within 0.06 of 0.8: not settled'])
        self.assertEqual(zr.notes({'beside': {'null_mean': 0.7}, 'power': 0.9}), [])


class CommandTest(unittest.TestCase):
    def test_two_thousand_nulls_stored_per_kind(self):
        data = {'sections': [s for c, k in enumerate(zr.KINDS) for s in _world(k, 5, 2, 300 + c, mode='random')]}
        with tempfile.TemporaryDirectory() as t:
            f = _files(t, data)
            with mock.patch.object(zr, 'power_sets', return_value={'aucs': [0.5], 'p': [1.0], 'power': 0.0}):
                res = zr.power_cmd(Path(t) / 'out', data=data, files=f, sets=1, shuffles=1, draws=DRAWS)
            stored = json.loads((Path(t) / 'out' / 'power.json').read_text())
        for k in zr.KINDS:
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
                zr.read_cmd(out, data=data, files=f, **kw)
            for k in (zr.KINDS[0], zr.KINDS[5]):  # power: observed differs from ZP-10's
                with self.assertRaises(SystemExit):
                    zr.power_cmd(out, data=data, files=_files(t, data, shift=k, name=k), **kw)
            with self.assertRaises(SystemExit):  # power: the pin differs
                zr.power_cmd(out, data=data, files={'zp10': (f['zp10'][0], 'f' * 64)}, **kw)
            with self.assertRaises(SystemExit):  # power: the file is missing
                zr.power_cmd(out, data=data, files={'zp10': (Path(t) / 'none.json', f['zp10'][1])}, **kw)
            self.assertFalse((out / 'power.json').exists())
            pw = zr.power_cmd(out, data=data, files=f, **kw)
            self.assertEqual(pw['zp10_sha256'], f['zp10'][1])
            with self.assertRaises(SystemExit):  # power a second time
                zr.power_cmd(out, data=data, files=f, **kw)
            for other in (dict(kw, nulls=2000), dict(kw, sets=3), dict(kw, shuffles=399)):  # read: settings differ
                with self.assertRaises(SystemExit):
                    zr.read_cmd(out, data=data, files=f, **other)
            with self.assertRaises(SystemExit):  # read: the pin differs
                zr.read_cmd(out, data=data, files={'zp10': (f['zp10'][0], 'f' * 64)}, **kw)
            with self.assertRaises(SystemExit):  # read: observed differs from ZP-10's
                zr.read_cmd(out, data=data, files=_files(t, data, shift=zr.KINDS[2], name='r'), **kw)
            orig = (out / 'power.json').read_text()
            bad = json.loads(orig)
            bad['kinds'][zr.KINDS[3]]['observed_auc'] += 1e-6
            (out / 'power.json').write_text(json.dumps(bad))
            with self.assertRaises(SystemExit):  # read: power.json's observed differs from the recomputed
                zr.read_cmd(out, data=data, files=f, **kw)
            bad = json.loads(orig)
            bad['settings']['set_multiplier'] = 401
            (out / 'power.json').write_text(json.dumps(bad))
            with self.assertRaises(SystemExit):  # read: power.json's settings differ
                zr.read_cmd(out, data=data, files=f, **kw)
            (out / 'power.json').write_text(orig)
            self.assertFalse((out / 'results.json').exists())
            res = zr.read_cmd(out, data=data, files=f, **kw)
            with self.assertRaises(SystemExit):  # read a second time
                zr.read_cmd(out, data=data, files=f, **kw)
            self.assertEqual(list(res['readings']), list(zr.KINDS))
            self.assertEqual(res['power_sha256'], zs.sha256(out / 'power.json'))
            self.assertIn('LLM-built labels agreed by two readers; no expert judgment', res['built_by'])
            for k in zr.KINDS:
                kd = res['kinds'][k]
                null = pw['kinds'][k]['null']
                self.assertEqual(len(null), 30)
                self.assertEqual(kd['observed_auc'], pw['kinds'][k]['observed_auc'])
                self.assertEqual(kd['p'], zn.p_value(null, kd['observed_auc']))
                self.assertEqual(kd['power'], pw['kinds'][k]['power'])
                self.assertEqual(kd['reading'], zr.reading(k, kd['p'], kd['power']))
                self.assertEqual({x: kd['beside'][x] for x in zx.beside(null, kd['p'])}, zx.beside(null, kd['p']))
                secs, _f = zn._prep(zn._of(data['sections'], k))
                self.assertEqual(kd['beside']['mean_runs_3plus'], zr.runs_beside(secs)['mean_runs_3plus'])
                self.assertEqual((kd['zp10_reading'], kd['zp10_p']), (f'zp10 reading of {k}', 0.01))
            self.assertEqual(res['summary'], zr.summary(res['readings']))
            text = (out / 'results.json.sha256').read_text().split()[0]
            self.assertEqual(text, zs.sha256(out / 'results.json'))
            self.assertEqual(json.loads((out / 'results.json').read_text())['readings'], res['readings'])

    def test_above_here_not_in_zp10_is_stated(self):
        kd = {'reading': zr.reading('physics', 0.0001, 0.1), 'zp10_reading': 'cannot tell at this size in physics'}
        self.assertTrue(zr.above_here_not_zp10(kd))
        kd['zp10_reading'] = "the flag's AUC in physics is above shuffled order"
        self.assertFalse(zr.above_here_not_zp10(kd))

    def test_same_seed_same_figures(self):
        data = _data()
        figs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as t:
                out = Path(t) / 'out'
                f = _files(t, data)
                zr.power_cmd(out, data=data, files=f, nulls=20, sets=2, shuffles=5, draws=DRAWS)
                r = zr.read_cmd(out, data=data, files=f, nulls=20, sets=2, shuffles=5, draws=DRAWS)
                figs.append(json.dumps(zf._json({k: r[k] for k in ('readings', 'summary', 'kinds')})))
        self.assertEqual(figs[0], figs[1])


if __name__ == '__main__':
    unittest.main()
