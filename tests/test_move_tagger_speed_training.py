"""MV-55's passes with a small random encoder on invented sections; no time is judged.

Skipped in the gate's Python, which has no training library; run in the training environment and reported apart, never
as a gate pass::

    /work/embed-write-train/venv/bin/python -m unittest tests.test_move_tagger_speed_training
"""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_tagger_speed as s
from tests.test_move_tagger import small_tokenizer
from tests.test_move_tagger_speed import invented
from tests.test_move_tagger_training import HERE, before, small_encoder, units

if HERE:
    import torch


@unittest.skipUnless(HERE, 'no training library here; run in the training environment')
class PassTests(unittest.TestCase):
    def check_batches(self, device, precisions, off):
        engine = s.tagger.Engine(small_encoder, device)
        some = [u for n in (3, 12, 7) for u in units(1, before, n, sentences=n)]
        for precision in precisions:
            net = engine._net(1).to(device).eval()
            if precision == s.HALF:
                net.encoder.to(torch.bfloat16)
            one, many = engine.probabilities(net, some, precision=precision), s.batched(net, some, precision, device)
            self.assertEqual([x.shape for x in many], [(3, 9), (12, 9), (7, 9)])
            for a, b in zip(one, many, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-5 if precision == s.FULL else off)

    def test_a_batch_gives_what_single_sections_give(self):
        self.check_batches('cpu', [s.FULL], 0)

    @unittest.skipUnless(HERE and torch.cuda.is_available(), 'no card in this lease')
    def test_a_batch_gives_the_same_on_a_card_in_every_precision(self):
        self.check_batches('cuda', [s.AUTOCAST, s.FULL, s.HALF], .03)

    def test_every_series_of_every_precision_runs(self):
        machines = {'cpu-1': s._cpu(1)} | ({'gpu.a2000': s._card('')} if torch.cuda.is_available() else {})
        texts = {i: x for i, x in enumerate(invented()) if len(x[0]) < 12}
        longest = max(texts, key=lambda i: len(texts[i][0]))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            small_tokenizer().save(str(folder/'tokenizer.json'))
            first = s.tagger.Engine(small_encoder, 'cpu')
            first.save(first._net(1), folder/s.WEIGHTS)
            for name, machine in machines.items():
                engine = s.tagger.Engine(small_encoder, 'cuda' if machine['card'] is not None else 'cpu')
                with mock.patch.object(s, 'MV36', folder), mock.patch.object(s.tagger, 'MODEL_DIR', folder), \
                        mock.patch.object(s, '_engine', lambda _: engine), \
                        mock.patch.dict(s.MACHINES, {name: machine | dict(section_repeats=2, report_repeats=1)}):
                    for precision in machine['precisions']:
                        got = s.measure(name, precision, texts, list(texts), longest, list(texts)[:4])
                        self.assertTrue(got['all_numbers'])
                        self.assertEqual({k: len(x) for k, x in got['sections'].items()},
                                         dict.fromkeys(list(texts)[:4], 2))
                        self.assertEqual({k: len(x) for k, x in got['report'].items()},
                                         {'one at a time': 1, 'batches': 1})


if __name__ == '__main__':
    unittest.main()
