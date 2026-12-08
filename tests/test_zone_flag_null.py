"""ZP-08 (experiments/zone_flag_null.py): synthetic tests, fixed seeds, invented zones, no corpus text, no network.

Section ids are chosen so that their string order is not text order (D-057)."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import zone_flag as zf
from experiments import zone_flag_kinds as zk
from experiments import zone_flag_null as zn
from experiments import zone_sequences as zs

LEVEL = 0.05 / 6
SMALL = 239  # a smaller null for speed (p can still reach 1/240 < 0.05/6); the 2,000 case is tested on its own


def _world(kind, docs, per_doc, seed, forward=True, shares=None):
    """Invented sections of one kind; 'start' is the text position, the section and document ids run against it."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(docs):
        doc = f'h{(997 * d) % 1000:03d}{kind[:2]}'
        for j in range(per_doc):
            n = int(rng.integers(3, 7))
            if forward:
                z = sorted(rng.choice(6, size=n, replace=False).tolist())
            else:
                z = rng.choice(7, size=n, p=shares).tolist() if shares is not None else rng.integers(0, 7, n).tolist()
            out.append({'doc': doc, 'kind': kind, 'start': j, 'section': f's{9 - j}', 'zones': [int(x) for x in z]})
    return out


def _data(docs=6):
    secs = []
    for c, k in enumerate(zn.KINDS):
        secs += _world(k, docs, 3, 60 + c, forward=(c % 2 == 0))
    secs.append({'doc': 'h001es', 'kind': 'essays', 'start': 0, 'section': 's9', 'zones': [0, 1, 2]})
    return {'sections': secs}


def _stored(t, data, shift=None):
    """Two stored files shaped like ZP-05's and ZP-07's, with the recomputed point AUCs (one shifted if asked)."""
    paths = {}
    for name, ks in (('zp05', zn.KINDS[:2]), ('zp07', zn.KINDS[2:])):
        kinds = {}
        for k in ks:
            pt = zf.kind_figures(zn._of(data['sections'], k), 50)['auc']['point']
            if k == shift:
                pt += 1e-6
            kinds[k] = {'auc': {'point': pt}, 'reading': f'stored reading of {k}', 'independent_rate': 0.05}
        p = Path(t) / f'{name}.json'
        p.write_text(json.dumps({'kinds': kinds}), encoding='utf-8')
        paths[name] = (p, hashlib.sha256(p.read_bytes()).hexdigest())
    return paths


class SettingsTest(unittest.TestCase):
    def test_kind_indices_and_seeds(self):
        self.assertEqual(zn.KINDS, ('engineering', 'social-science', 'biology', 'computing', 'physics', 'top10'))
        self.assertEqual([zn.INDEX[k] for k in zn.KINDS], [0, 1, 2, 3, 4, 5])
        self.assertEqual((zn.NULLS, zn.SETS, zn.NULL_BASE, zn.POWER_BASE), (2000, 200, 31000003, 32000003))
        self.assertAlmostEqual(zn.LEVEL, LEVEL)
        self.assertEqual(zn.seed(zn.NULL_BASE, 3, 7), 31000003 + 300000 + 7)
        mine = {zn.seed(zn.NULL_BASE, c, s) for c in range(6) for s in range(zn.NULLS)}
        mine |= {zn.seed(zn.POWER_BASE, c, s) for c in range(6) for s in range(zn.SETS)}
        self.assertEqual(len(mine), 6 * (zn.NULLS + zn.SETS))
        # every seed type of ZP-05, ZP-06 and ZP-07: fixed seeds and the set seeds (kind cells 0..11, offset 5000)
        theirs = {zf.FOLD_SEED, zf.PLANT_SEED, zf.BOOT_SEED, zf.PERM_SEED}
        theirs |= {b + 10000 * c + s + e for b in (zf.POWER_SEED, zf.NULL_SEED) for c in range(12)
                   for s in range(zf.SETS) for e in (0, 5000)}
        self.assertLess(max(theirs), 20500000)
        self.assertFalse(mine & theirs)
        self.assertGreater(min(mine), 20500000)

    def test_data_function_keeps_all_six_kinds(self):
        data = _data()
        with mock.patch.object(zf, '_real_data', return_value=data), mock.patch.object(zk, 'check_counts') as cc:
            got = zn._real_data('root', 'out')
        cc.assert_called_once_with(data['sections'])
        for k in zn.KINDS:
            self.assertTrue(zn._of(got['sections'], k))
        self.assertEqual(len(got['sections']), len(data['sections']))

    def test_count_check_stops(self):
        with mock.patch.object(zf, '_real_data', return_value=_data()):
            with self.assertRaises(SystemExit):
                zn._real_data('root', 'out')


class NullTest(unittest.TestCase):
    def test_null_auc_by_hand(self):
        secs = _world('physics', 6, 3, 11, forward=False)
        c, s = 4, 17
        k = [x for x in zf.ordered(secs) if len(x['zones']) >= 2]
        _d, fold = zf.folds(k)
        cnt = np.bincount([x for q in k for x in q['zones']], minlength=7)
        shares = cnt / cnt.sum()
        rng = np.random.default_rng(31000003 + 100000 * c + s)
        sim = zf._simulate(k, rng, shares=shares)
        it = zf.items(sim, fold, rng)
        hand = zf.auc(it['native_score'], it['plant_score'])
        self.assertEqual(zn.null_aucs(secs, c, 18)[s], hand)
        self.assertEqual(zn.null_aucs(secs, c, 18), zn.null_aucs(secs, c, 18))

    def test_power_auc_by_hand(self):
        secs = _world('physics', 6, 3, 12)
        c, s = 2, 3
        k = [x for x in zf.ordered(secs) if len(x['zones']) >= 2]
        _d, fold = zf.folds(k)
        rng = np.random.default_rng(32000003 + 100000 * c + s)
        it = zf.items(zf._simulate(k, rng, model=zf.fit(k)), fold, rng)
        self.assertEqual(zn.power_aucs(secs, c, 4)[s], zf.auc(it['native_score'], it['plant_score']))

    def test_nan_stops(self):
        secs = _world('physics', 6, 3, 11, forward=False)
        with mock.patch.object(zf, 'auc', return_value=float('nan')):
            with self.assertRaises(SystemExit):
                zn.null_aucs(secs, 0, 3)
            with self.assertRaises(SystemExit):
                zn.power_aucs(secs, 0, 3)

    def test_p_on_hand_built_null(self):
        null = [0.5] * 1990 + [0.7] * 10
        self.assertEqual(zn.p_value(null, 0.7), 11 / 2001)  # ties count as >=
        self.assertEqual(zn.p_value(null, 0.70000001), 1 / 2001)  # the smallest p
        self.assertEqual(zn.p_value(null, 0.5), 2001 / 2001)
        self.assertEqual(zn.p_value(null, 0.6), 11 / 2001)
        self.assertEqual(zn.p_value([0.1, 0.2, 0.3], 0.2), 3 / 4)

    def test_calibration_independent_and_ordered(self):
        hits = 0
        for t in range(200):
            rng = np.random.default_rng(900 + t)
            shares = rng.dirichlet(np.ones(7))
            secs = _world('computing', 6, 3, 5000 + t, forward=False, shares=shares)
            obs = zf.kind_figures(secs, 20)['auc']['point']
            hits += zn.p_value(zn.null_aucs(secs, 3, SMALL), obs) <= zn.LEVEL
        self.assertLessEqual(hits, 7)
        secs = _world('computing', 8, 4, 77)
        obs = zf.kind_figures(secs, 20)['auc']['point']
        p = zn.p_value(zn.null_aucs(secs, 3, SMALL), obs)
        self.assertEqual(zn.reading('computing', p, 0.1), 'the flag\'s AUC in computing is above independent zones')


class ReadingTest(unittest.TestCase):
    def test_each_case_in_order(self):
        self.assertEqual(zn.reading('physics', LEVEL, 0.1), "the flag's AUC in physics is above independent zones")
        self.assertEqual(zn.reading('physics', 1 / 2001, 0.95), "the flag's AUC in physics is above independent zones")
        self.assertEqual(zn.reading('physics', 0.01, 0.799), 'cannot tell at this size in physics')
        self.assertEqual(zn.reading('physics', 0.01, 0.8), "the flag's AUC in physics is not above independent zones")
        self.assertEqual(zn.reading('physics', 0.5, 0.9), "the flag's AUC in physics is not above independent zones")

    def r(self, *forms):
        out = {}
        for k, f in zip(zn.KINDS, forms):
            out[k] = {'A': zn.reading(k, 0.0001, 0.0), 'C': zn.reading(k, 0.5, 0.1), 'N': zn.reading(k, 0.5, 0.9)}[f]
        return zn.summary(out)

    def test_each_summary_form(self):
        self.assertEqual(self.r(*'NNNNNN'), 'above independent zones in 0 of 6 kinds (none)')
        self.assertEqual(self.r(*'NNNCNN'), 'above independent zones in 0 of 6 kinds (none); cannot tell: (computing)')
        self.assertEqual(self.r(*'ANNNNN'), 'above independent zones in 1 of 6 kinds (engineering)')
        self.assertEqual(self.r(*'NANANA'),
                         'above independent zones in 3 of 6 kinds (social-science, computing, top10)')
        self.assertEqual(self.r(*'ACNCAA'), 'above independent zones in 3 of 6 kinds (engineering, physics, top10); '
                                            'cannot tell: (social-science, computing)')
        self.assertEqual(self.r(*'AAAAAA'), 'above independent zones in 6 of 6 kinds (engineering, social-science, '
                                            'biology, computing, physics, top10)')
        self.assertEqual(self.r(*'CCCCCC'), 'above independent zones in 0 of 6 kinds (none); cannot tell: '
                                            '(engineering, social-science, biology, computing, physics, top10)')


class CommandTest(unittest.TestCase):
    def test_two_thousand_nulls_stored_per_kind(self):
        data = {'sections': [s for c, k in enumerate(zn.KINDS) for s in _world(k, 5, 2, 300 + c, forward=False)]}
        with tempfile.TemporaryDirectory() as t:
            res = zn.power_cmd(Path(t) / 'out', data=data, sets=2)
            stored = json.loads((Path(t) / 'out' / 'power.json').read_text())
        for k in zn.KINDS:
            self.assertEqual(len(res['kinds'][k]['null']), 2000)
            self.assertEqual(len(stored['kinds'][k]['null']), 2000)
            self.assertTrue(all(np.isfinite(stored['kinds'][k]['null'])))
        self.assertEqual(stored['settings']['nulls'], 2000)

    def test_refusals_stops_and_results(self):
        data = _data()
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'out'
            st = _stored(t, data)
            with self.assertRaises(SystemExit):  # read without power's file
                zn.read_cmd(out, data=data, stored=st, nulls=30, sets=3, draws=50)
            pw = zn.power_cmd(out, data=data, nulls=30, sets=3)
            with self.assertRaises(SystemExit):  # power a second time
                zn.power_cmd(out, data=data, nulls=30, sets=3)
            with self.assertRaises(SystemExit):  # settings other than power's
                zn.read_cmd(out, data=data, stored=st, nulls=2000, sets=3, draws=50)
            with self.assertRaises(SystemExit):  # pinned hash differs
                bad = dict(st, zp07=(st['zp07'][0], 'f' * 64))
                zn.read_cmd(out, data=data, stored=bad, nulls=30, sets=3, draws=50)
            for k, name in ((zn.KINDS[0], 'zp05'), (zn.KINDS[1], 'zp05'), (zn.KINDS[2], 'zp07'), (zn.KINDS[5], 'zp07')):
                with tempfile.TemporaryDirectory() as t2:
                    shifted = _stored(t2, data, shift=k)
                    self.assertNotEqual(shifted[name][1], st[name][1])
                    with self.assertRaises(SystemExit):
                        zn.read_cmd(out, data=data, stored=shifted, nulls=30, sets=3, draws=50)
            self.assertFalse((out / 'results.json').exists())
            res = zn.read_cmd(out, data=data, stored=st, nulls=30, sets=3, draws=50)
            with self.assertRaises(SystemExit):  # read a second time
                zn.read_cmd(out, data=data, stored=st, nulls=30, sets=3, draws=50)
            self.assertEqual(list(res['readings']), list(zn.KINDS))
            self.assertEqual(res['power_sha256'], zs.sha256(out / 'power.json'))
            self.assertIn('LLM-built labels agreed by two readers; no expert judgment', res['built_by'])
            for k in zn.KINDS:
                kd = res['kinds'][k]
                null = pw['kinds'][k]['null']
                self.assertEqual(kd['p'], zn.p_value(null, kd['observed_auc']))
                self.assertEqual(kd['power'], pw['kinds'][k]['power'])
                self.assertEqual(kd['reading'], zn.reading(k, kd['p'], kd['power']))
                self.assertEqual(kd['stored_reading'], f'stored reading of {k}')
                self.assertEqual(kd['beside']['null_mean'], float(np.mean(null)))
                self.assertEqual(kd['beside']['null_sd'], float(np.std(null)))
                self.assertEqual(kd['beside']['null_quantiles']['q0.95'], float(np.quantile(null, 0.95)))
                self.assertEqual(kd['beside']['p_at_0.05'], kd['p'] <= 0.05)
                self.assertIn('paragraphs', kd['counts'])
            self.assertEqual(res['summary'], zn.summary(res['readings']))
            text = (out / 'results.json.sha256').read_text().split()[0]
            self.assertEqual(text, zs.sha256(out / 'results.json'))
            self.assertEqual(json.loads((out / 'results.json').read_text())['readings'], res['readings'])

    def test_same_seed_same_figures(self):
        data = _data()
        figs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as t:
                out = Path(t) / 'out'
                zn.power_cmd(out, data=data, nulls=20, sets=2)
                r = zn.read_cmd(out, data=data, stored=_stored(t, data), nulls=20, sets=2, draws=40)
                figs.append(json.dumps(zf._json({k: r[k] for k in ('readings', 'summary', 'kinds')})))
        self.assertEqual(figs[0], figs[1])

    def test_text_order_not_section_id(self):
        a = _world('physics', 6, 3, 9)
        b = [dict(s, start=-s['start']) for s in a]
        self.assertNotEqual(zn.null_aucs(a, 4, 5), zn.null_aucs(b, 4, 5))


if __name__ == '__main__':
    unittest.main()
