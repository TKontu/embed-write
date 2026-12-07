"""Synthetic tests for SQ-02 (experiments.zone_sequences_kinds); fixed seeds, no corpus data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import zone_sequences as zs
from experiments import zone_sequences_kinds as zk

ORDER = list(zs.ZONES)


def fixed(rng, n):
    return [ORDER[i % 7] for i in range(n)]


def independent(rng, n):
    return [zs.ZONES[int(i)] for i in rng.integers(0, 7, size=n)]


def weak(rng, n):
    """Mostly independent zones; a mild pull towards the fixed order."""
    return [ORDER[i % 7] if rng.random() < 0.25 else zs.ZONES[int(rng.integers(0, 7))] for i in range(n)]


def _kind(area, make, n_docs, per_doc, seed, lo=4, hi=9):
    rng = np.random.default_rng(seed)
    out = []
    for d in range(n_docs):
        for s in range(per_doc):
            z = make(rng, int(rng.integers(lo, hi)))
            out.append({'doc_key': f'{area}{d:02d}', 'section_key': f'{area}{d:02d}s{s}', 'area': area,
                        'minimax': {'zones': list(z)}, 'deepseek': {'zones': list(z)}})
    return out


FAST = dict(sims=40, sim_draws=300, sim_perms=40)


class KindTests(unittest.TestCase):
    def test_order_planted_in_one_kind_is_found_only_there(self):
        secs = (_kind('a', fixed, 8, 2, 1) + _kind('b', independent, 7, 2, 2) + _kind('c', independent, 6, 2, 3))
        res = {k: zk.analyse_kind(secs, k, **FAST) for k in ('a', 'b', 'c')}
        self.assertEqual(res['a']['reading']['label'], 'zone order is regular within a')
        for k in ('b', 'c'):
            self.assertTrue(res[k]['reading']['kill'])
            self.assertNotIn('regular', res[k]['reading']['label'])

    def test_independent_zones_are_killed(self):
        secs = _kind('b', independent, 8, 2, 7)
        r = zk.analyse_kind(secs, 'b', **FAST)['reading']
        self.assertTrue(r['kill'])

    def test_too_small_kind_reads_cannot_tell(self):
        secs = _kind('s', weak, 5, 1, 11, lo=3, hi=5)
        res = zk.analyse_kind(secs, 's', **FAST)
        self.assertTrue(res['reading']['kill'])
        self.assertTrue(any(res['power'][r] < 0.5 for r in zs.READERS))
        self.assertEqual(res['reading']['label'], 'cannot tell at this size within s')

    def test_reading_rule(self):
        ok = {'gain_a': {zk.CI_KEY: [0.1, 0.5]}, 'gain_b': {zk.CI_KEY: [0.01, 0.2]}}
        bad = {'gain_a': {zk.CI_KEY: [-0.1, 0.5]}, 'gain_b': {zk.CI_KEY: [0.01, 0.2]}}
        neg = {'gain_a': {zk.CI_KEY: [-0.5, -0.1]}, 'gain_b': {zk.CI_KEY: [0.01, 0.2]}}
        hi, lo = {'minimax': 0.9, 'deepseek': 0.6}, {'minimax': 0.9, 'deepseek': 0.4}
        lab = lambda per, p: zk.reading('K', per, p)['label']
        self.assertEqual(lab({'minimax': ok, 'deepseek': ok}, lo), 'zone order is regular within K')
        self.assertEqual(lab({'minimax': ok, 'deepseek': bad}, hi), 'no zone order shown within K')
        self.assertEqual(lab({'minimax': bad, 'deepseek': ok}, lo), 'cannot tell at this size within K')
        self.assertTrue(lab({'minimax': neg, 'deepseek': ok}, hi).startswith('ambiguous'))

    def test_no_document_on_both_sides_of_a_fit(self):
        secs = _kind('a', fixed, 5, 2, 1) + _kind('b', fixed, 5, 2, 2)
        kind = zk.kind_sections(secs, 'a')
        for held, train in zs.folds(kind):
            hd = {s['doc_key'] for s in held}
            self.assertEqual(len(hd), 1)
            self.assertFalse(hd & {s['doc_key'] for s in train})
            self.assertTrue(all(s['area'] == 'a' for s in train))

    def test_sq01_figures_reproduced_by_shared_functions(self):
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from test_zone_sequences import _sections, independent as ind
        r = zs.analyse(_sections(ind, seed=5), dev_doc_keys=set())['readers']['minimax']
        self.assertAlmostEqual(r['gain_a']['value'], -0.10291560209373483, places=12)
        self.assertAlmostEqual(r['gain_a']['ci95'][0], -0.19561750528181274, places=12)
        self.assertAlmostEqual(r['gain_b']['ci95'][1], 0.07630544434096682, places=12)
        self.assertEqual(set(r['gain_a']), {'value', 'ci95'})

    def test_levels_and_counts(self):
        docs = zs._doc_sums(_kind('a', fixed, 5, 2, 1), 'minimax', 'minimax', perms=20)
        f = zs.figures(docs, levels=(95.0, zk.LEVEL))
        for g in ('gain_a', 'gain_b'):
            self.assertLessEqual(f[g][zk.CI_KEY][0], f[g]['ci95'][0])
            self.assertGreaterEqual(f[g][zk.CI_KEY][1], f[g]['ci95'][1])
        secs = _kind('a', fixed, 5, 2, 1) + _kind('b', fixed, 2, 1, 2)
        c = zk.kind_counts(secs)
        self.assertEqual(c['a']['sections'], 10)
        self.assertEqual(zk.kinds_read(c), ['a'])

    def test_power_is_order_independent(self):
        secs = _kind('a', weak, 5, 2, 4)
        a = zk.power(zk.kind_sections(secs, 'a'), 'minimax', sims=10, draws=200, perms=20)
        b = zk.power(zk.kind_sections(secs, 'a'), 'minimax', sims=10, draws=200, perms=20)
        self.assertEqual(a, b)
        self.assertTrue(0.0 <= a <= 1.0)

    def test_cli_checks_sha_and_refuses_existing_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'sequences.jsonl'
            p.write_text(json.dumps({'header': {}}) + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                zk.main(['--sequences', str(p), '--out', str(Path(tmp) / 'o')])
            with self.assertRaises(SystemExit):
                zk.main(['--sequences', str(p), '--out', tmp, '--expected-sha256', zs.sha256(p)])
            with self.assertRaises(SystemExit):  # counts differ from the frozen ones
                zk.main(['--sequences', str(p), '--out', str(Path(tmp) / 'o'), '--expected-sha256', zs.sha256(p)])
            self.assertFalse((Path(tmp) / 'o').exists())


if __name__ == '__main__':
    unittest.main()
