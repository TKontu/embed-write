"""ZP-06 (experiments/zone_flag_reader.py): synthetic tests, fixed seeds, invented zones, no corpus text, no network.

Section and paragraph ids are chosen so that their string order is not text order (D-057)."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import zone_flag as zf
from experiments import zone_flag_reader as zfr
from experiments import zone_sequences as zs

ZN = zs.ZONES  # names; index = zone number


def _world(docs, per_doc, seed, kind='engineering', pars=(3, 7)):
    """Invented ZP-01 setup: drawn [(key, [paragraphs])], secs {key: {'index', 'paragraphs'}}, areas, and two
    readers' labels that both give a strict forward order. Section ids run backward against text order and
    paragraph ids are listed out of their numeric order inside 'drawn'."""
    rng = np.random.default_rng(seed)
    drawn, secs, area, got = [], {}, {}, {'minimax': {}, 'deepseek': {}}
    for d in range(docs):
        doc = f'h{(997 * d) % 1000:03d}{kind[0]}'
        area[doc] = kind
        for j in range(per_doc):
            key = (doc, f's{9 - j}')  # 's9' first in text, 's8' second: string order is reversed
            n = int(rng.integers(*pars))
            plist = [10 * j + p for p in range(n)]
            secs[key] = {'index': j, 'paragraphs': plist}
            drawn.append((key, list(reversed(plist))))
            zones = sorted(rng.choice(6, size=n, replace=False).tolist())
            for p, z in zip(plist, zones):
                got['minimax'][(key, p)] = ZN[z]
                got['deepseek'][(key, p)] = ZN[z]
    return drawn, secs, area, got


class ReaderSectionsTest(unittest.TestCase):
    def setUp(self):
        k1, k2 = ('dB', 's9'), ('dB', 's2')  # text order: s9 (index 0), then s2 (index 1)
        self.secs = {k1: {'index': 0, 'paragraphs': [1, 2, 3, 4]}, k2: {'index': 1, 'paragraphs': [5, 6, 7]}}
        self.drawn = [(k2, [7, 5, 6]), (k1, [4, 1, 2, 3])]
        self.area = {'dB': 'engineering'}
        self.got = {'minimax': {(k1, 1): 'frame', (k1, 2): 'method', (k1, 3): 'findings', (k1, 4): None,
                                (k2, 5): 'grounding', (k2, 6): 'other', (k2, 7): 'verdict'},
                    'deepseek': {(k1, 1): 'frame', (k1, 3): 'method', (k1, 4): 'verdict',
                                 (k2, 5): 'grounding', (k2, 6): 'other', (k2, 7): None}}

    def test_keeps_disputed_and_unanswered_by_other_drops_own_unanswered(self):
        s = zfr.reader_sections(self.drawn, self.secs, self.got, 'minimax', self.area, {})
        by = {x['start']: x for x in s['sections']}
        # s9: par 2 unanswered by deepseek kept, par 3 zoned otherwise kept, par 4 unanswered by minimax dropped
        self.assertEqual(by[0]['zones'], [ZN.index('frame'), ZN.index('method'), ZN.index('findings')])
        self.assertEqual(by[0]['agreed'], [True, False, False])
        self.assertEqual(by[1]['zones'], [ZN.index('grounding'), ZN.index('other'), ZN.index('verdict')])
        self.assertEqual(by[1]['agreed'], [True, True, False])
        d = zfr.reader_sections(self.drawn, self.secs, self.got, 'deepseek', self.area, {})
        byd = {x['start']: x for x in d['sections']}
        self.assertEqual(byd[0]['zones'], [ZN.index('frame'), ZN.index('method'), ZN.index('verdict')])
        self.assertEqual(byd[1]['zones'], [ZN.index('grounding'), ZN.index('other')])
        self.assertEqual(s['labels'], 6)
        self.assertEqual(d['labels'], 5)

    def test_text_position_is_index_not_section_id(self):
        s = zfr.reader_sections(self.drawn, self.secs, self.got, 'minimax', self.area, {})
        first, second = zf.ordered(s['sections'])
        self.assertEqual((first['start'], first['zones'][0]), (0, ZN.index('frame')))    # section 's9'
        self.assertEqual((second['start'], second['zones'][0]), (1, ZN.index('grounding')))  # section 's2'

    def test_answer_outside_list_stops(self):
        self.got['deepseek'][(('dB', 's9'), 2)] = 'conclusion'
        with self.assertRaises(SystemExit):
            zfr.reader_sections(self.drawn, self.secs, self.got, 'deepseek', self.area, {})
        zfr.reader_sections(self.drawn, self.secs, self.got, 'minimax', self.area, {})  # other reader plays no part

    def test_agreed_native_share_by_hand(self):
        s = zfr.reader_sections(self.drawn, self.secs, self.got, 'minimax', self.area, {})['sections']
        # natives: s9 3 paragraphs (1 agreed), s2 3 paragraphs (2 agreed) -> 3 of 6
        self.assertAlmostEqual(zfr.agreed_native_share(s), 0.5)
        s2 = [dict(x, zones=x['zones'][:2], agreed=x['agreed'][:2]) for x in s]  # sections of 2: no natives
        self.assertIsNone(zfr.agreed_native_share(s2))


class CellTest(unittest.TestCase):
    def test_cell_index_and_seeds(self):
        self.assertEqual(zfr.cell_index('minimax', 'engineering'), 0)
        self.assertEqual(zfr.cell_index('minimax', 'social-science'), 1)
        self.assertEqual(zfr.cell_index('deepseek', 'engineering'), 10)
        self.assertEqual(zfr.cell_index('deepseek', 'social-science'), 11)
        self.assertEqual(zfr.cell_name('deepseek', 'social-science'), "social-science with deepseek-v4-flash's zones")
        self.assertEqual(zfr.cell_name('minimax', 'engineering'), "engineering with MiniMax-M3's zones")
        seeds = {c: {zf.POWER_SEED + 10000 * c + s for s in range(zf.SETS)} |
                 {zf.POWER_SEED + 10000 * c + s + 5000 for s in range(zf.SETS)} for c in (0, 1, 10, 11)}
        nulls = {c: {zf.NULL_SEED + 10000 * c + s for s in range(zf.SETS)} |
                 {zf.NULL_SEED + 10000 * c + s + 5000 for s in range(zf.SETS)} for c in (0, 1, 10, 11)}
        allp = set().union(*seeds.values())
        alln = set().union(*nulls.values())
        self.assertFalse(allp & alln)
        self.assertEqual(len(allp), 4 * 2 * zf.SETS)

    def test_same_labels_give_zone_flag_figures(self):
        drawn, secs, area, got = _world(20, 3, 7)
        a = zfr.reader_sections(drawn, secs, got, 'minimax', area, {})['sections']
        b = zfr.reader_sections(drawn, secs, got, 'deepseek', area, {})['sections']
        fa, fb = zfr.cell_figures(a, draws=300), zfr.cell_figures(b, draws=300)
        ref = zf.kind_figures([{k: v for k, v in s.items() if k != 'agreed'} for s in a], draws=300)
        for f in (fa, fb):
            self.assertEqual(json.dumps(zf._json({k: f[k] for k in ref}), sort_keys=True),
                             json.dumps(zf._json(ref), sort_keys=True))
            self.assertEqual(f['agreed_native_share'], 1.0)

    def test_same_seed_same_figures(self):
        drawn, secs, area, got = _world(15, 3, 11)
        s = zfr.reader_sections(drawn, secs, got, 'minimax', area, {})['sections']
        self.assertEqual(json.dumps(zf._json(zfr.cell_figures(s, draws=200))),
                         json.dumps(zf._json(zfr.cell_figures(s, draws=200))))
        p1 = zfr.cell_power(s, 'deepseek', 'engineering', sets=3, draws=50)
        p2 = zfr.cell_power(s, 'deepseek', 'engineering', sets=3, draws=50)
        self.assertEqual(p1, p2)
        self.assertEqual(p1, zf.kind_power(s, 10, 3, 50))


class SummaryTest(unittest.TestCase):
    F_ = 'the flag finds moved paragraphs in K with R\'s zones'
    W_ = 'the flag finds moved paragraphs weakly in K with R\'s zones; the interval includes 0.60'
    C_ = 'cannot tell at this size in K with R\'s zones'
    N_ = 'the flag does not find moved paragraphs in K with R\'s zones'

    def s(self, a, b):
        return zfr.summary('engineering', {'minimax': a, 'deepseek': b})

    def test_each_case_and_order(self):
        self.assertEqual(self.s(self.F_, self.W_), 'holds with one reader\'s zones in engineering')
        self.assertEqual(self.s(self.F_, self.C_), 'holds with one of the two readers in engineering (MiniMax-M3)')
        self.assertEqual(self.s(self.N_, self.W_),
                         'holds with one of the two readers in engineering (deepseek-v4-flash)')
        self.assertEqual(self.s(self.C_, self.N_), 'cannot tell with one reader\'s zones in engineering')
        self.assertEqual(self.s(self.C_, self.C_), 'cannot tell with one reader\'s zones in engineering')
        self.assertEqual(self.s(self.N_, self.N_), 'does not hold with one reader\'s zones in engineering')

    def test_caveat_carried(self):
        out = self.s(self.F_ + ' ' + zf.FP_CAVEAT, self.W_)
        self.assertTrue(out.startswith('holds with one reader\'s zones in engineering'))
        self.assertIn(zf.FP_CAVEAT, out)
        self.assertIn('MiniMax-M3', out)
        self.assertNotIn(zf.FP_CAVEAT, self.s(self.F_, self.W_))

    def test_reading_uses_zone_flag_rule_with_cell_name(self):
        fig = {'auc': {zf.KEY: [0.55, 0.65]}}
        self.assertEqual(zf.reading(zfr.cell_name('minimax', 'engineering'), fig, 0.9, 0.0),
                         "the flag finds moved paragraphs weakly in engineering with MiniMax-M3's zones; "
                         'the interval includes 0.60')


def _data(seed=3):
    secs = []
    for kind, s0 in (('engineering', 0), ('social-science', 1)):
        drawn, ss, area, got = _world(12, 3, seed + s0, kind)
        got['deepseek'][(drawn[0][0], drawn[0][1][0])] = None
        for r in zfr.READERS:
            for x in zfr.reader_sections(drawn, ss, got, r, area, {})['sections']:
                secs.append(dict(x, reader=r))
    return {'sections': secs}


class CommandTest(unittest.TestCase):
    def test_refusals_and_results_hash(self):
        data = _data()
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'out'
            zp05 = Path(t) / 'zp05.json'
            zp05.write_text(json.dumps({'kinds': {k: {'auc': {'point': 0.6, zf.KEY: [0.5, 0.7], zf.KEY95: [0.52, 0.68]}}
                                                  for k in zf.KINDS}}), encoding='utf-8')
            digest = hashlib.sha256(zp05.read_bytes()).hexdigest()
            with self.assertRaises(SystemExit):
                zfr.read_cmd(out, data=data, zp05=(zp05, digest), draws=100)
            zfr.power_cmd(out, data=data, sets=2, draws=30)
            with self.assertRaises(SystemExit):
                zfr.power_cmd(out, data=data, sets=2, draws=30)
            with self.assertRaises(SystemExit):
                zfr.read_cmd(out, data=data, zp05=(zp05, 'f' * 64), draws=100)
            self.assertFalse((out / 'results.json').exists())
            res = zfr.read_cmd(out, data=data, zp05=(zp05, digest), draws=100)
            with self.assertRaises(SystemExit):
                zfr.read_cmd(out, data=data, zp05=(zp05, digest), draws=100)
            self.assertEqual(set(res['readings']), {'0', '1', '10', '11'})
            self.assertEqual(set(res['summaries']), set(zf.KINDS))
            self.assertIn('LLM-built labels, one reader each', ' '.join(res['limits']))
            c = res['cells']['11']
            self.assertEqual((c['reader'], c['kind']), ('deepseek', 'social-science'))
            self.assertAlmostEqual(c['auc_minus_zp05'], c['auc']['point'] - 0.6)
            text = (out / 'results.json.sha256').read_text().split()[0]
            self.assertEqual(text, zs.sha256(out / 'results.json'))
            self.assertEqual(json.loads((out / 'results.json').read_text())['readings'], res['readings'])


if __name__ == '__main__':
    unittest.main()
