"""EP-27: one distinctness rule, frozen before the run (synthetic data only; no corpus)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import epistemic_distinct as dd
from experiments import epistemic_stats as es

A, B = 'dim_a', 'dim_b'


def synthetic(seed=0, leak=0.0, past_shift=0.0, n=6000, docs=20):
    """Two judged dimensions, two named rival features, a word count; ``leak`` moves B's group on A's score."""
    rng = np.random.default_rng(seed)
    doc = rng.integers(0, docs, n)
    words = rng.integers(8, 40, n)
    kind = rng.choice(['a_high', 'a_low', 'b_high', 'b_low', 'free'], n, p=[.12, .12, .12, .12, .52])
    past, neg = rng.random(n) < .12, rng.random(n) < .12
    marks = {A: {'high': kind == 'a_high', 'low': kind == 'a_low'}, B: {'high': kind == 'b_high', 'low': kind == 'b_low'}}
    for m in marks.values():
        m['marked'] = m['high'] | m['low']
    sa = rng.normal(size=n) + 1.2 * marks[A]['high'] - 1.2 * marks[A]['low'] + leak * marks[B]['high'] + past_shift * past
    sb = rng.normal(size=n) + 1.2 * marks[B]['high'] - 1.2 * marks[B]['low']
    return {'scores': {A: sa, B: sb}, 'marks': marks, 'features': {'past': past, 'negation': neg},
            'doc': doc, 'words': words}


class RuleTest(unittest.TestCase):
    draws = es.document_draws(20, 200, 1)

    def answers(self, data, variant):
        got = dd.rule_table(**dd.variant_inputs(variant, data), draws=self.draws)
        return {d: v['answer'] for d, v in got.items()}

    def test_distinct_under_every_published_variant(self):
        data = synthetic()
        for v in dd.SYNTHETIC_VARIANTS:
            with self.subTest(variant=v):
                self.assertEqual(self.answers(data, v), {A: 'distinct', B: 'distinct'})

    def test_not_distinct_under_every_published_variant(self):
        data = synthetic(leak=2.0)
        for v in dd.SYNTHETIC_VARIANTS:
            with self.subTest(variant=v):
                self.assertEqual(self.answers(data, v)[A], 'not distinct')

    def test_named_rival_feature_counts(self):
        data = synthetic(past_shift=2.5)
        self.assertEqual(self.answers(data, 'frozen')[A], 'not distinct')
        got = dd.rule_table(**dd.variant_inputs('frozen', data), draws=self.draws)
        self.assertEqual(got[A]['column']['other'], 'past')

    def test_one_reference_for_all(self):
        data = synthetic()
        inp = dd.variant_inputs('frozen', data)
        ref = inp['reference']
        for m in data['marks'].values():
            self.assertFalse((ref & m['marked']).any())
        for f in data['features'].values():
            self.assertFalse((ref & f).any())

    def test_reference_without_wide_family(self):
        data = synthetic()
        wide = np.zeros(len(data['doc']), bool)
        wide[::7] = True
        data['marks'][B]['free'] = ~data['marks'][B]['marked'] & ~wide
        self.assertFalse((dd.variant_inputs('frozen', data)['reference'] & wide).any())

    def test_rival_group_without_sentences_marked_on_judged(self):
        data = synthetic(leak=2.0)
        # every sentence of B's high group also marked on A: the rival group empties and A has no rival from B
        data['marks'][A]['marked'] = data['marks'][A]['marked'] | data['marks'][B]['high']
        got = dd.rule_table(**dd.variant_inputs('frozen', data), draws=self.draws)
        self.assertNotEqual(got[A]['column']['other'], f'{B} high')

    def test_too_few(self):
        data = synthetic(n=600)
        got = dd.rule_table(**dd.variant_inputs('frozen', data), draws=self.draws)
        self.assertEqual({v['answer'] for v in got.values()}, {'too few'})


class FreezeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        t = self.tmp
        (t / 'units').mkdir()
        (t / 'units' / 'units.json').write_text('{"documents": 2}')
        (t / 'units' / 'units-sentence.jsonl').write_text('{}\n')
        (t / 'vec').mkdir()
        np.save(t / 'vec' / 'vectors-sentence.npy', np.zeros((2, 3), np.float32))
        (t / 'vec' / 'vectors-sentence.json').write_text('{}')
        (t / 'ep17').mkdir()
        np.save(t / 'ep17' / 'pair-vectors.npy', np.zeros((2, 3), np.float32))
        (t / 'ep17' / 'pair-vectors.json').write_text('{}')
        sha = dd.ec.sha256
        (t / 'ep17' / 'freeze.json').write_text(json.dumps({
            'vectors': {'sentence': sha(t / 'vec' / 'vectors-sentence.npy')},
            'pair_vectors': {'ep17 pair-vectors.npy': sha(t / 'ep17' / 'pair-vectors.npy'),
                             'ep17 pair-vectors.json': sha(t / 'ep17' / 'pair-vectors.json')}}))
        self.code = t / 'code.py'
        self.code.write_text('x = 1\n')
        self.paths = {'out': t / 'out', 'units': t / 'units', 'vectors': t / 'vec', 'ep17': t / 'ep17'}
        (t / 'out').mkdir()
        self.patch = mock.patch.object(dd, 'code_files', lambda: {'code.py': sha(self.code)})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_run_refuses_without_freeze(self):
        with self.assertRaises(SystemExit) as e:
            dd.run(self.paths)
        self.assertIn('freeze', str(e.exception))

    def test_freeze_then_check(self):
        dd.freeze(self.paths)
        self.assertIn('rule', dd.check_freeze(self.paths))

    def test_refuses_when_rule_differs(self):
        dd.freeze(self.paths)
        with mock.patch.object(dd, 'RULE', dd.RULE | {'least': 1}), self.assertRaises(SystemExit) as e:
            dd.check_freeze(self.paths)
        self.assertIn('rule', str(e.exception))

    def test_refuses_when_code_differs(self):
        dd.freeze(self.paths)
        self.code.write_text('x = 2\n')
        with self.assertRaises(SystemExit) as e:
            dd.run(self.paths)
        self.assertIn('code', str(e.exception))

    def test_refuses_when_inputs_differ(self):
        dd.freeze(self.paths)
        np.save(self.tmp / 'vec' / 'vectors-sentence.npy', np.ones((2, 3), np.float32))
        with self.assertRaises(SystemExit) as e:
            dd.check_freeze(self.paths)
        self.assertIn('vectors', str(e.exception))

    def test_freeze_refuses_vectors_other_than_ep17(self):
        np.save(self.tmp / 'vec' / 'vectors-sentence.npy', np.ones((2, 3), np.float32))
        with self.assertRaises(SystemExit):
            dd.freeze(self.paths)
        self.assertFalse((self.tmp / 'out' / 'freeze.json').exists())

    def test_freeze_refuses_twice(self):
        dd.freeze(self.paths)
        with self.assertRaises(SystemExit):
            dd.freeze(self.paths)


if __name__ == '__main__':
    unittest.main()
