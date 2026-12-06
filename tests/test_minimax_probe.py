"""MV-13 probe: counter and arm plan with a fake model; no provider call, no corpus text."""
import json
import tempfile
import unittest
from pathlib import Path

from experiments import minimax_probe as mp
from experiments import moves_zones as mz
from experiments.trial_provider import TrialProviderError


class CounterTest(unittest.TestCase):
    def test_refuses_attempt_41_and_persists(self):
        with tempfile.TemporaryDirectory() as d:
            c = mp.FileCounter(Path(d) / 'counter.json')
            self.assertEqual([c.take() for _ in range(40)], [True] * 40)
            self.assertFalse(c.take())
            again = mp.FileCounter(Path(d) / 'counter.json')  # a second process sees the same count
            self.assertEqual(again.used(), 40)
            self.assertFalse(again.take())
            self.assertEqual(json.loads((Path(d) / 'counter.json').read_text())['used'], 40)


class PlanTest(unittest.TestCase):
    def test_plan_sizes_and_same_sections(self):
        sizes = [12, 4, 30, 10, 11, 25, 19, 14, 40, 22]
        a = mp.arm_plan('A', sizes)
        self.assertEqual(len(a), 8)
        self.assertNotIn(1, [i for i, _ in a])
        self.assertTrue(all(c == (0, 5) for _, c in a))
        c = mp.arm_plan('C', sizes)
        self.assertEqual([i for i, _ in c], list(range(8)))
        self.assertTrue(all(ch == (0, 1) for _, ch in c))
        self.assertEqual(mp.arm_plan('D', sizes), a)

    def test_plan_refuses_too_few_sections(self):
        with self.assertRaises(SystemExit):
            mp.arm_plan('A', [3] * 10)

    def test_arms_within_cap(self):
        self.assertLessEqual(len(mp.ARMS) * mp.CALLS_PER_ARM, mp.CAP)
        self.assertEqual(mp.ARMS['A']['settings'], mz.SETTINGS['minimax'])


class RunArmTest(unittest.TestCase):
    def _run(self, model, cap=40, used=0, arm='A'):
        with tempfile.TemporaryDirectory() as d:
            c = mp.FileCounter(Path(d) / 'counter.json', cap=cap)
            for _ in range(used):
                c.take()
            logged = []
            plan = mp.arm_plan(arm, [10] * 10)
            recs = mp.run_arm(arm, plan, lambda i, ch: f'p{i}', model, c, logged.append,
                              lambda r, n: mz.parse_labels(r, n, ['describe']), clock=lambda: 0.0, now=lambda: 't')
            return recs, logged, c.used()

    def test_outcome_kinds_and_counting(self):
        replies = iter(['1. describe\n2. describe\n3. describe\n4. describe\n5. describe',
                        '[1]: describe', 'trunc', 'fail'] * 2)

        def model(prompt, temperature=None):
            r = next(replies)
            if r == 'trunc':
                raise TrialProviderError('minimax trial reply truncated or empty')
            if r == 'fail':
                raise TrialProviderError('minimax trial request failed')
            return r
        recs, logged, used = self._run(model)
        self.assertEqual(used, 8)
        self.assertEqual(recs, logged)
        kinds = sorted(r['outcome'] for r in recs)
        self.assertEqual(kinds, ['answered'] * 2 + ['request failed'] * 2 + ['truncated or empty'] * 2
                         + ['unparsed'] * 2)

    def test_cap_refuses_without_calling(self):
        calls = []

        def model(prompt, temperature=None):
            calls.append(prompt)
            return '1. describe'
        recs, _, used = self._run(model, cap=40, used=37)
        self.assertEqual(len(calls), 3)
        self.assertEqual(used, 40)
        self.assertEqual(sum(r['outcome'] == 'refused at cap' for r in recs), 5)

    def test_dot_display(self):
        view = {'heading': 'H', 'paragraphs': [{'text': 'Alpha one. Beta two.', 'frame': ['Alpha one.', 'Beta two.']}]}
        text = mp.render_dot(view, (1, 2))
        self.assertIn('1. Beta two.', text)
        self.assertNotIn('[', text)


if __name__ == '__main__':
    unittest.main()
