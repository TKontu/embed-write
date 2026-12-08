"""ZP-07 (experiments/zone_flag_kinds.py): synthetic tests, fixed seeds, invented zones, no corpus text, no network.

Section ids are chosen so that their string order is not text order (D-057)."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import zone_flag as zf
from experiments import zone_flag_kinds as zk
from experiments import zone_sequences as zs


def _world(kind, docs, per_doc, seed, forward=True):
    """Invented sections of one kind; 'start' is the text position, the section id runs backward against it."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(docs):
        doc = f'h{(997 * d) % 1000:03d}{kind[:2]}'
        for j in range(per_doc):
            n = int(rng.integers(3, 7))
            z = sorted(rng.choice(6, size=n, replace=False).tolist()) if forward else rng.integers(0, 7, n).tolist()
            out.append({'doc': doc, 'kind': kind, 'start': j, 'section': f's{9 - j}', 'zones': [int(x) for x in z]})
    return out


def _data(docs=6):
    secs = []
    for c, k in enumerate(zk.KINDS):
        secs += _world(k, docs, 3, 40 + c)
    return {'sections': secs}


class KindTest(unittest.TestCase):
    def test_kind_indices_and_seeds(self):
        self.assertEqual(zk.KINDS, ('biology', 'computing', 'physics', 'top10'))
        self.assertEqual([zk.kind_index(k) for k in zk.KINDS], [2, 3, 4, 5])
        seeds = lambda base, cs: {base + 10000 * c + s + e for c in cs for s in range(zf.SETS) for e in (0, 5000)}
        mine = seeds(zf.POWER_SEED, (2, 3, 4, 5)) | seeds(zf.NULL_SEED, (2, 3, 4, 5))
        theirs = seeds(zf.POWER_SEED, (0, 1, 10, 11)) | seeds(zf.NULL_SEED, (0, 1, 10, 11))
        self.assertFalse(mine & theirs)
        self.assertFalse(seeds(zf.POWER_SEED, (2, 3, 4, 5)) & seeds(zf.NULL_SEED, (2, 3, 4, 5)))

    def test_power_is_kind_power_with_kind_index(self):
        secs = _world('physics', 6, 2, 5)
        self.assertEqual(zk.power_of(secs, 'physics', sets=3, draws=40), zf.kind_power(secs, 4, 3, 40))

    def test_levels(self):
        self.assertEqual(zk.LEVEL, 98.75)
        self.assertEqual(zk.KEY, 'ci98.75')
        fig = zk.figures(_world('biology', 6, 3, 1), draws=200)
        for k in ('ci98.75', 'ci97.5', 'ci95'):
            self.assertEqual(len(fig['auc'][k]), 2)
        lo98, hi98 = fig['auc']['ci98.75']
        lo95, hi95 = fig['auc']['ci95']
        self.assertTrue(lo98 <= lo95 and hi95 <= hi98)


class ReadingTest(unittest.TestCase):
    def test_equals_zone_flag_reading_under_its_key(self):
        cases = [[0.61, 0.7], [0.55, 0.65], [0.55, 0.59], [0.5, 0.7], [0.45, 0.6], [0.6, 0.62]]
        for lohi in cases:
            for pw in (0.5, 0.9):
                for fp in (0.01, 0.06):
                    mine = zk.reading('computing', {'auc': {zk.KEY: lohi, zf.KEY: [0.0, 1.0]}}, pw, fp)
                    ref = zf.reading('computing', {'auc': {zf.KEY: lohi}}, pw, fp)
                    self.assertEqual(mine, ref)

    def test_rules_in_order(self):
        f = lambda lo, hi: {'auc': {zk.KEY: [lo, hi]}}
        self.assertEqual(zk.reading('physics', f(0.61, 0.7), 0.1, 0), 'the flag finds moved paragraphs in physics')
        self.assertEqual(zk.reading('physics', f(0.52, 0.65), 0.1, 0),
                         'the flag finds moved paragraphs weakly in physics; the interval includes 0.60')
        self.assertEqual(zk.reading('physics', f(0.52, 0.58), 0.1, 0), 'the flag finds moved paragraphs weakly in physics')
        self.assertEqual(zk.reading('physics', f(0.45, 0.7), 0.79, 0), 'cannot tell at this size in physics')
        self.assertEqual(zk.reading('physics', f(0.45, 0.7), 0.8, 0), 'the flag does not find moved paragraphs in physics')


class SummaryTest(unittest.TestCase):
    F = 'the flag finds moved paragraphs in {}'
    W = 'the flag finds moved paragraphs weakly in {}; the interval includes 0.60'
    C = 'cannot tell at this size in {}'
    N = 'the flag does not find moved paragraphs in {}'

    def s(self, *forms):
        return zk.summary({k: f.format(k) for k, f in zip(zk.KINDS, forms)})

    def test_each_case_and_order(self):
        F, W, C, N = self.F, self.W, self.C, self.N
        self.assertEqual(self.s(F, W, F, N), 'the flag carries to kinds with no shown order')
        self.assertEqual(self.s(F, W, F, W), 'the flag carries to kinds with no shown order')
        self.assertEqual(self.s(F, C, W, N), 'the flag carries to some kinds with no shown order (biology, physics)')
        self.assertEqual(self.s(C, C, C, W), 'the flag carries to some kinds with no shown order (top10)')
        self.assertEqual(self.s(N, C, N, N), 'cannot tell whether the flag carries')
        self.assertEqual(self.s(N, N, N, N), 'the flag does not carry to kinds with no shown order')

    def test_caveat_carried(self):
        r = {k: self.N.format(k) for k in zk.KINDS}
        r['computing'] += ' ' + zf.FP_CAVEAT
        r['top10'] += ' ' + zf.FP_CAVEAT
        self.assertEqual(zk.summary(r), 'the flag does not carry to kinds with no shown order '
                                        '(caveat: computing) (caveat: top10)')


class StopTest(unittest.TestCase):
    def test_fewer_than_five_documents_stops(self):
        with self.assertRaises(SystemExit):
            zk.figures(_world('biology', 4, 3, 1), draws=50)
        with self.assertRaises(SystemExit):
            zk.power_of(_world('biology', 4, 3, 1), 'biology', sets=2, draws=20)
        zk.figures(_world('biology', 5, 3, 1), draws=50)

    def test_changed_paragraph_count_stops(self):
        secs = []
        for k, n in zk.EXPECT.items():
            secs.append({'doc': 'd', 'kind': k, 'start': 0, 'zones': [0] * n})
        zk.check_counts(secs)
        secs[1]['zones'].append(1)
        with self.assertRaises(SystemExit):
            zk.check_counts(secs)
        secs[1]['zones'] = secs[1]['zones'][:-1] + []
        secs.append({'doc': 'e', 'kind': 'physics', 'start': 0, 'zones': [2]})  # a section of 1 does not count
        zk.check_counts(secs)

    def test_text_order_not_section_id(self):
        a = _world('physics', 6, 3, 9)
        b = [dict(s, start=-s['start']) for s in a]  # reversed text order, same ids
        self.assertNotEqual(json.dumps(zf._json(zk.figures(a, draws=100))),
                            json.dumps(zf._json(zk.figures(b, draws=100))))


class CommandTest(unittest.TestCase):
    def test_same_seed_same_figures(self):
        s = _world('top10', 7, 3, 21, forward=False)
        self.assertEqual(json.dumps(zf._json(zk.figures(s, draws=200))), json.dumps(zf._json(zk.figures(s, draws=200))))
        self.assertEqual(zk.power_of(s, 'top10', 2, 30), zk.power_of(s, 'top10', 2, 30))

    def test_refusals_and_results_hash(self):
        data = _data()
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'out'
            zp05 = Path(t) / 'zp05.json'
            zp05.write_text(json.dumps({'kinds': {k: {'auc': {'point': 0.6, zf.KEY: [0.5, 0.7], zf.KEY95: [0.52, 0.68]}}
                                                  for k in zf.KINDS}}), encoding='utf-8')
            digest = hashlib.sha256(zp05.read_bytes()).hexdigest()
            with self.assertRaises(SystemExit):
                zk.read_cmd(out, data=data, zp05=(zp05, digest), draws=100)
            zk.power_cmd(out, data=data, sets=2, draws=30)
            with self.assertRaises(SystemExit):
                zk.power_cmd(out, data=data, sets=2, draws=30)
            with self.assertRaises(SystemExit):
                zk.read_cmd(out, data=data, zp05=(zp05, 'f' * 64), draws=100)
            self.assertFalse((out / 'results.json').exists())
            res = zk.read_cmd(out, data=data, zp05=(zp05, digest), draws=100)
            with self.assertRaises(SystemExit):
                zk.read_cmd(out, data=data, zp05=(zp05, digest), draws=100)
            self.assertEqual(list(res['readings']), list(zk.KINDS))
            self.assertIn('summary', res)
            self.assertIn('LLM-built labels agreed by two readers; no expert judgment', res['built_by'])
            self.assertEqual(res['zp05_auc']['engineering']['point'], 0.6)
            self.assertEqual(res['kinds']['physics']['zp03_power'], 0.15)
            text = (out / 'results.json.sha256').read_text().split()[0]
            self.assertEqual(text, zs.sha256(out / 'results.json'))
            self.assertEqual(json.loads((out / 'results.json').read_text())['readings'], res['readings'])


if __name__ == '__main__':
    unittest.main()
