"""Synthetic tests for SQ-01 (experiments.zone_sequences); fixed seeds, no corpus data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import zone_sequences as zs

READERS = ('minimax', 'deepseek')


def _sections(make, n_docs=25, per_doc=2, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for d in range(n_docs):
        for s in range(per_doc):
            n = int(rng.integers(4, 9))
            z = make(rng, n)
            out.append({'doc_key': f'd{d:02d}', 'section_key': f'd{d:02d}s{s}',
                        'minimax': {'zones': list(z)}, 'deepseek': {'zones': list(z)},
                        'agreed': {'zones': list(z)}})
    return out


def fixed(rng, n):
    order = ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other']
    return [order[i % 7] for i in range(n)]


def independent(rng, n):
    return [zs.ZONES[int(i)] for i in rng.integers(0, 7, size=n)]


class ZoneSequenceTests(unittest.TestCase):
    def test_fixed_order_gives_both_gains_above_zero(self):
        res = zs.analyse(_sections(fixed), dev_doc_keys=set())
        for r in READERS:
            for g in ('gain_a', 'gain_b'):
                fig = res['readers'][r][g]
                self.assertGreater(fig['value'], 0)
                self.assertGreater(fig['ci95'][0], 0)
        self.assertEqual(res['reading']['label'], 'zone order is regular')

    def test_independent_zones_give_intervals_including_zero(self):
        # Gain (b) is exchangeable under independence and its interval includes 0. Gain (a) is biased below 0
        # (the transition model has more parameters than the unigram model), so its interval may lie wholly
        # below 0; what must hold is that no gain is shown above 0 and the reading is never "regular".
        res = zs.analyse(_sections(independent, seed=7), dev_doc_keys=set())
        for r in READERS:
            self.assertTrue(zs.includes_zero(res['readers'][r]['gain_b']['ci95']))
            for g in ('gain_a', 'gain_b'):
                self.assertLessEqual(res['readers'][r][g]['ci95'][0], 0)
        self.assertNotEqual(res['reading']['label'], 'zone order is regular')

    def test_no_document_on_both_sides_of_a_split(self):
        secs = _sections(fixed)
        for held, train in zs.folds(secs):
            held_docs = {s['doc_key'] for s in held}
            self.assertEqual(len(held_docs), 1)
            self.assertFalse(held_docs & {s['doc_key'] for s in train})
            self.assertEqual(len(held) + len(train), len(secs))

    def test_both_models_score_the_same_paragraphs(self):
        secs = _sections(independent, seed=3)
        held, train = next(iter(zs.folds(secs)))
        trans = zs.fit_transition([s['minimax']['zones'] for s in train])
        uni = zs.fit_unigram([s['minimax']['zones'] for s in train])
        for s in held:
            z = s['minimax']['zones']
            t, u = zs.score_transition(trans, z), zs.score_unigram(uni, z)
            self.assertEqual(len(t), len(z))
            self.assertEqual(len(u), len(z))
            self.assertTrue(all(v < 0 for v in list(t) + list(u)))

    def test_smoothed_models_are_distributions(self):
        trans = zs.fit_transition([['frame', 'verdict']])
        self.assertTrue(np.allclose(trans.sum(axis=1), 1.0))
        self.assertEqual(trans.shape, (8, 7))
        uni = zs.fit_unigram([['frame', 'verdict']])
        self.assertAlmostEqual(float(uni.sum()), 1.0)
        self.assertAlmostEqual(float(uni[zs.ZONES.index('frame')]), 1.5 / 5.5)

    def test_permutations_keep_zone_counts(self):
        rng = np.random.default_rng(zs.SEED)
        z = ['frame', 'frame', 'method', 'verdict', 'other']
        for p in zs.permutations(z, 50, rng):
            self.assertEqual(sorted(p), sorted(z))

    def test_reading_rule(self):
        ok = {'gain_a': {'ci95': [0.1, 0.5]}, 'gain_b': {'ci95': [0.01, 0.2]}}
        bad = {'gain_a': {'ci95': [0.1, 0.5]}, 'gain_b': {'ci95': [-0.01, 0.2]}}
        self.assertFalse(zs.reading({'minimax': ok, 'deepseek': ok})['kill'])
        for pair in ({'minimax': bad, 'deepseek': ok}, {'minimax': ok, 'deepseek': bad}):
            r = zs.reading(pair)
            self.assertTrue(r['kill'])
            self.assertEqual(r['label'], 'no zone order shown')
        self.assertTrue(zs.includes_zero([0.0, 0.3]))
        neg = {'gain_a': {'ci95': [-0.5, -0.1]}, 'gain_b': {'ci95': [0.01, 0.2]}}
        r = zs.reading({'minimax': neg, 'deepseek': ok})
        self.assertFalse(r['kill'])
        self.assertTrue(r['ambiguous_below_zero'])
        self.assertEqual(r['label'], 'ambiguous: an interval lies wholly below 0')

    def test_reader_order_does_not_change_figures(self):
        secs = _sections(independent, seed=5)
        a = zs.analyse(secs, dev_doc_keys=set(), readers=('minimax', 'deepseek'))
        b = zs.analyse(secs, dev_doc_keys=set(), readers=('deepseek', 'minimax'))
        self.assertEqual(a['readers']['minimax'], b['readers']['minimax'])

    def test_cli_checks_sha_and_refuses_existing_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'sequences.jsonl'
            p.write_text(json.dumps({'header': {}}) + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit):
                zs.main(['--sequences', str(p), '--out', str(Path(tmp) / 'o')])
            with self.assertRaises(SystemExit):
                zs.main(['--sequences', str(p), '--out', tmp, '--expected-sha256', zs.sha256(p)])


if __name__ == '__main__':
    unittest.main()
