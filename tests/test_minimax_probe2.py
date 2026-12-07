"""MV-14 probe: plan, closed MV-13 folder, counter, failure meta logged; fake model, no provider call."""
import tempfile
import unittest
from pathlib import Path

from experiments import minimax_probe as mp
from experiments import minimax_probe2 as mp2
from experiments import moves_zones as mz
from experiments.trial_provider import TrialProviderError

SIZES = [29, 13, 12, 10, 12, 26, 13, 29, 10, 37]


class Probe2Test(unittest.TestCase):
    def test_plan_first_and_second_chunk(self):
        f = mp2.plan('F', SIZES)
        self.assertEqual(f, [(i, (0, 5)) for i in range(8)])
        self.assertEqual(mp2.plan('G2', SIZES), [(i, (5, 10)) for i in range(8)])
        with self.assertRaises(SystemExit):
            mp2.plan('H2', [9] * 10)

    def test_mv13_closed(self):
        self.assertTrue(set(mp2.ARMS).isdisjoint(mp.ARMS))
        with self.assertRaises(SystemExit):
            mp2.check_out('/x/output/moves/minimax-probe-r313')
        with self.assertRaises(SystemExit):
            mp2.check_out('/x/output/moves/minimax-probe-r313/')
        with self.assertRaises(SystemExit):
            mp2.main(['--root', '/r', '--run', '/r', '--out', '/x/minimax-probe-r313', '--arm', 'A',
                      '--shape', 'base', '--reason', 'r'])

    def test_check_out_refuses_mv13_component_and_a_run_folder(self):
        with tempfile.TemporaryDirectory() as t:
            for out in (Path(t) / 'minimax-probe-r313' / 'sub', Path(t) / 'minimax-probe-r313' / 'a' / '..' / 'b'):
                with self.subTest(out=out), self.assertRaises(SystemExit) as cm:
                    mp2.main(['--root', t, '--run', t, '--out', str(out), '--arm', 'F', '--shape', 'base',
                              '--reason', 'r'])
                self.assertIn('MV-13', str(cm.exception.code))
            run = Path(t) / 'run'
            run.mkdir()
            (run / 'freeze.json').write_text('{}')
            with self.assertRaises(SystemExit) as cm:
                mp2.main(['--root', t, '--run', t, '--out', str(run), '--arm', 'F', '--shape', 'base',
                          '--reason', 'r'])
            self.assertIn('freeze.json', str(cm.exception.code))
            self.assertEqual(mp2.check_out(Path(t) / 'fresh'), Path(t) / 'fresh')

    def test_criterion_and_shapes(self):
        self.assertIn('15 of 16', mp2.__doc__)
        self.assertIn('15 of 16', mp2.CRITERION)
        self.assertEqual(mp2.SHAPES['base'][0], mz.SETTINGS['minimax'])
        self.assertEqual(mp2.CAP, 40)

    def test_run_logs_meta_and_cap(self):
        class Model:
            last_reply_meta = last_failure_meta = None
            n = 0

            def __call__(self, prompt, temperature=None):
                self.n += 1
                if self.n % 2:
                    self.last_failure_meta = {'kind': 'length', 'reasoning_tokens': 4090}
                    raise TrialProviderError('minimax trial reply truncated or empty')
                self.last_reply_meta = {'finish_reason': 'stop'}
                return '\n'.join(f'{k}. describe' for k in range(1, 6))
        with tempfile.TemporaryDirectory() as d:
            c = mp.FileCounter(Path(d) / 'counter.json', cap=mp2.CAP)
            for _ in range(36):
                c.take()
            logged, sleeps = [], []
            recs = mp2.run('F', 'base', mp2.plan('F', SIZES), lambda i, ch: 'p', Model(), c, logged.append,
                           lambda r, n: mz.parse_labels(r, n, ['describe']), pause=10.0, clock=lambda: 0.0,
                           sleep=sleeps.append, now=lambda: 't')
            self.assertEqual(c.used(), 40)
            self.assertFalse(c.take())
        self.assertEqual(mp2.summarise(recs), {'truncated or empty': 2, 'answered': 2, 'refused at cap': 4})
        self.assertEqual(recs[0]['failure_meta']['kind'], 'length')
        self.assertEqual(recs[1]['meta'], {'finish_reason': 'stop'})
        self.assertEqual(len(sleeps), 7)


if __name__ == '__main__':
    unittest.main()
