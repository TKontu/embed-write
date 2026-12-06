"""EP-43 critic, version 2: reply parsing, label derivation, part B, readings, call log; synthetic, offline."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_critic2 as c2
from experiments.trial_provider import TrialProviderError


class Parse(unittest.TestCase):
    def test_derives_the_three_labels(self):
        self.assertEqual(c2.parse('{"claim": false, "grounds": [1]}', 4, 2),
                         {'claim': False, 'grounds': [], 'label': 'not_a_claim'})
        self.assertEqual(c2.parse('{"claim": true, "grounds": []}', 4, 2)['label'], 'grounds_not_given')
        got = c2.parse('Step 1 ... {"claim": true, "grounds": [3, "self", 0]}', 4, 2)
        self.assertEqual(got, {'claim': True, 'grounds': [0, 3, 'self'], 'label': 'grounds_given'})

    def test_marked_index_is_self_and_out_of_range_dropped(self):
        got = c2.parse('{"claim": true, "grounds": [2, 9, "4"]}', 4, 2)
        self.assertEqual(got['grounds'], ['self'])
        self.assertEqual(c2.parse('{"claim": true, "grounds": [9]}', 4, 2)['label'], 'grounds_not_given')
        self.assertEqual(c2.parse('{"claim": "yes", "grounds": ["1"]}', 4, 2)['grounds'], [1])

    def test_unparsable(self):
        self.assertIsNone(c2.parse('grounds_given', 4, 2))
        self.assertIsNone(c2.parse('{"claim": "maybe"}', 4, 2))
        self.assertIsNone(c2.parse('', 4, 2))

    def test_last_object_wins(self):
        self.assertEqual(c2.parse('{"claim": false} then {"claim": true, "grounds": [1]}', 3, 0)['label'],
                         'grounds_given')


class Passage(unittest.TestCase):
    def test_split_and_render(self):
        units, at = c2.split_passage('a.\n>>> b. <<<\nc.')
        self.assertEqual((units, at), (['a.', 'b.', 'c.'], 1))
        text = c2.render(units, at)
        self.assertIn('[1] >>> b. <<<', text)
        self.assertIn('[0] a.', text)
        self.assertIn('Sentence [1] is marked', text)

    def test_remove_never_the_marked_unit(self):
        self.assertEqual(c2.remove(['a', 'b', 'c', 'd'], 2, [0, 3]), (['b', 'c'], 1))
        with self.assertRaises(ValueError):
            c2.remove(['a', 'b'], 1, [1])

    def test_prompt_has_no_example_from_a_corpus_and_formats(self):
        self.assertNotIn('{passage}', c2.render(['x'], 0))
        self.assertEqual(c2.PROMPT_VERSION, 2)


def _items(n=40, units=5):
    return [{'item': f'u{i}', 'row': i, 'doc': i % 8, 'units': [f's{j}' for j in range(units)], 'at': 2}
            for i in range(n)]


class PartB(unittest.TestCase):
    def test_plan_counts_and_controls(self):
        items = _items(40)
        labels = {}
        for i, it in enumerate(items):
            if i < 10:
                labels[(it['item'], 'minimax', 'full')] = {'label': 'grounds_given', 'grounds': ['self']}
            elif i < 30:
                labels[(it['item'], 'minimax', 'full')] = {'label': 'grounds_given', 'grounds': [1]}
            elif i < 35:
                labels[(it['item'], 'minimax', 'full')] = {'label': 'grounds_given', 'grounds': [0, 1, 3]}
            else:
                labels[(it['item'], 'minimax', 'full')] = {'label': 'grounds_not_given', 'grounds': []}
        plan = c2.b_plan(items, labels, seed=1, limit=15)
        m = plan['minimax']
        self.assertEqual((m['grounds_given'], m['self_only'], m['left_out'], m['named']), (35, 10, 5, 20))
        self.assertEqual(len(m['tested']), 15)
        for item, named, control in m['tested']:
            self.assertNotIn(2, control)
            self.assertFalse(set(named) & set(control))
            self.assertEqual(len(named), len(control))
        self.assertEqual(len(m['jobs']), 30)
        self.assertEqual(plan, c2.b_plan(items, labels, seed=1, limit=15))
        self.assertEqual(plan['deepseek']['named'], 0)

    def test_readings(self):
        self.assertEqual(c2.reading_b(30, 0.6, 0.3), 'DEPENDS ON ITS GROUNDS')
        self.assertEqual(c2.reading_b(29, 0.9, 0.1), 'NOT DECIDED')
        self.assertEqual(c2.reading_b(50, 0.39, 0.0), 'FAILS')
        self.assertEqual(c2.reading_b(50, 0.7, 0.56), 'FAILS')
        self.assertEqual(c2.reading_b(50, 0.7, 0.5), 'NOT DECIDED')
        self.assertEqual(c2.reading_a(0.39, 0.3), 'DOES NOT AGREE')
        self.assertEqual(c2.reading_a(0.6, 0.5), 'AGREES')
        self.assertEqual(c2.reading_a(0.65, 0.49), 'NOT YET')
        self.assertEqual(c2.reading_a(0.4, 0.3), 'NOT YET')

    def test_shares_and_part_b(self):
        items = _items(40)
        labels = {(it['item'], p, 'full'): {'label': 'grounds_given', 'grounds': [1]} for it in items
                  for p in c2.MODELS}
        rep = {}
        for it in items:
            for p in c2.MODELS:
                rep[(it['item'], p, 'named_removed')] = {'label': 'grounds_not_given'}
                rep[(it['item'], p, 'control_removed')] = {'label': 'grounds_given'}
        got = c2.part_b(items, labels, rep)
        self.assertEqual(got['minimax']['tested'], 40)
        self.assertEqual(got['minimax']['named'], 1.0)
        self.assertEqual(got['minimax']['reading'], 'DEPENDS ON ITS GROUNDS')
        self.assertEqual(got['minimax']['self_only_share'], 0.0)


class PartA(unittest.TestCase):
    def test_agreement_and_two_way(self):
        items = _items(40)
        labels = {}
        cycle = c2.LABELS
        for i, it in enumerate(items):
            labels[(it['item'], 'minimax', 'full')] = {'label': cycle[i % 3], 'grounds': []}
            labels[(it['item'], 'deepseek', 'full')] = {'label': cycle[i % 3], 'grounds': []}
        got = c2.part_a(items, labels)
        self.assertAlmostEqual(got['three_way']['kappa'], 1.0)
        self.assertEqual(got['reading'], 'AGREES')
        self.assertAlmostEqual(got['two_way']['kappa'], 1.0)
        self.assertEqual(c2.two_way(['not_a_claim', 'grounds_not_given']), ['grounds_given', 'grounds_not_given'])


class Fake:
    def __init__(self, replies, model_id='fake'):
        self.replies, self.model_id, self.calls = list(replies), model_id, 0

    def __call__(self, prompt, temperature=None):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class Calls(unittest.TestCase):
    def test_log_resume_retry_and_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'log.jsonl'
            jobs = [{'item': f'u{i}', 'provider': 'minimax', 'condition': 'full', 'units': ['a', 'b'], 'at': 0}
                    for i in range(3)]
            fake = Fake([TrialProviderError('x'), '{"claim": true, "grounds": [1]}', '{"claim": false}'])
            got = c2.run_calls(jobs, {'minimax': fake}, log, 'h', max_calls=3)
            self.assertEqual((got['calls'], got['answered'], got['stopped_at_cap']), (3, 2, True))
            again = c2.run_calls(jobs, {'minimax': Fake(['{"claim": true, "grounds": []}'])}, log, 'h', max_calls=4)
            self.assertEqual((again['calls'], again['answered']), (4, 3))
            labels = {k[0]: v['label'] for k, v in c2.replies(log, 'h').items()}
            self.assertEqual(labels, {'u0': 'grounds_given', 'u1': 'not_a_claim', 'u2': 'grounds_not_given'})


class Freeze(unittest.TestCase):
    def test_once_and_before_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'sample.jsonl').write_text(json.dumps(_items(1)[0]) + '\n')
            from experiments import epistemic_critic as ec
            (out / 'sample.json').write_text(json.dumps({'sample_sha256': ec.file_sha(out / 'sample.jsonl')}))
            got = c2.freeze(out)
            self.assertEqual(got['rule_a'], c2.RULE_A)
            self.assertEqual(got['prior_calls'], {'smoke': 0, 'develop': 0})
            with self.assertRaises(SystemExit):
                c2.freeze(out)
            self.assertEqual(c2.check_frozen(out)['prompt_sha256'], c2._sha(c2.PROMPT))


class DevSet(unittest.TestCase):
    def test_stratified_and_seeded(self):
        items = _items(200)
        labels = {}
        for i, it in enumerate(items):
            a, b = (('grounds_given', 'grounds_not_given') if i < 60 else
                    ('not_a_claim', 'grounds_not_given') if i < 90 else ('grounds_given', 'grounds_given'))
            labels[(it['item'], 'minimax')], labels[(it['item'], 'deepseek')] = a, b
        got = c2.dev_set(items, labels, 1, 100)
        self.assertEqual(len(got), 100)
        self.assertEqual(sum(int(it['item'][1:]) < 60 for it in got), 40)
        self.assertEqual(sum(60 <= int(it['item'][1:]) < 90 for it in got), 15)
        self.assertEqual(got, c2.dev_set(items, labels, 1, 100))


if __name__ == '__main__':
    unittest.main()
