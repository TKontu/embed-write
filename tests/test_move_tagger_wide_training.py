"""MV-47's schedule, its stalled rule and its whole ``fit`` with a small random encoder on invented sections.

The gate's Python has no training library, so there this file is skipped; it is run in the training environment under a
lease for a card and reported apart, never as a gate pass::

    /work/embed-write-train/venv/bin/python -m unittest tests.test_move_tagger_wide_training
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_tagger_wide as w
from tests.test_move_tagger import material, small_tokenizer
from tests.test_move_tagger_training import HERE, before, small_encoder, units

if HERE:
    import torch

own = w.tagger


@unittest.skipUnless(HERE, 'no training library here; run in the training environment')
class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.engine = own.Engine(small_encoder, 'cpu')

    def test_the_rates_are_those_of_a_schedule_of_24_epochs(self):
        seen, step = [], torch.optim.AdamW.step

        def spy(optimiser, *a, **k):
            seen.append(optimiser.param_groups[0]['lr'])
            return step(optimiser, *a, **k)
        with mock.patch.object(torch.optim.AdamW, 'step', spy):
            self.engine.train(units(5, before, 1), 'soft', 3e-4, 47001, 4)
        # three updates an epoch, 72 in all, the first 8 of them warm-up
        want = [3e-4 * min((i + 1) / 8, (72 - i) / 64) for i in range(12)]
        np.testing.assert_allclose(seen, want)

    def test_the_class_share_loss_is_the_epoch_loss_of_that_constant_answer(self):
        data = units(7, before, 1)
        data[3]['soft'][2:] = 0  # sentences without a target
        shares = np.concatenate([u['soft'] for u in data]).sum(0)
        shares /= shares.sum()
        logits = torch.log(torch.tensor(shares, dtype=torch.float32).clamp_min(1e-30))

        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))

            def forward(self, ids, marks, precision):
                return logits.expand(len(marks), -1) + self.anchor * 0
        with mock.patch.object(self.engine, '_net', lambda seed: Constant()):
            _, info = self.engine.train(data, 'soft', 1e-4, 47001, 1)
        self.assertAlmostEqual(info['losses'][0], w.class_share_loss(data), 5)

    def test_a_model_that_learns_is_not_stalled_and_one_that_cannot_move_is(self):
        data = units(40, before, 1)
        base = w.class_share_loss(data)
        for rate, stalled in ((3e-3, False), (1e-9, True)):
            with self.subTest(rate):
                _, info = self.engine.train(data, 'soft', rate, 47001, 5)
                self.assertIs(w.stalled(info, base), stalled)


@unittest.skipUnless(HERE and torch.cuda.is_available(), 'no card in this lease')
class CardTests(unittest.TestCase):
    """``fit``'s own order with real training on a card: searches, final models, the stop and the restart."""

    def test_the_whole_fit_on_a_card(self):
        rows, texts, L = material(documents=10)
        plan = own.assemble(rows, texts, L, small_tokenizer())
        engine = own.Engine(small_encoder, 'cuda')
        self.assertEqual(engine.precision, 'bfloat16 autocast')
        kept = own._model

        def stops(*a, **k):
            if a[4] == 'final-2-47002':
                raise KeyboardInterrupt
            return kept(*a, **k)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(own, '_engine', lambda: engine), \
                mock.patch.dict(os.environ, GQ_LEASE='invented'), mock.patch.dict(w.SETTINGS, stalled_share=9.), \
                contextlib.redirect_stderr(io.StringIO()) as said:
            # random labels: whether a model stalls is not asked here, so none is called stalled
            out = Path(tmp)
            (out/'smoke.json').write_text(json.dumps(dict(finite=True, freeze_sha256='x')))
            with mock.patch.object(own, '_model', stops), self.assertRaises(KeyboardInterrupt):
                w._fit(plan, out, 'x')
            stood = {p.name: p.stat().st_mtime_ns for p in out.glob('*-*.*')}
            self.assertFalse((out/'predictions.npz').exists())
            got = w._fit(plan, out, 'x')
            self.assertEqual({k: (out/k).stat().st_mtime_ns for k in stood}, stood)
            self.assertEqual((got['complete'], got['final_models'], got['search_models']), (True, 15, 15))
            with np.load(out/'predictions.npz') as stored:
                final = stored['final']
            self.assertTrue(np.isfinite(final).all())
            np.testing.assert_allclose(final.sum(2), 1, atol=1e-5)
            line = json.loads((out/'search-0-0-47000.json').read_bytes())
            self.assertEqual((len(line['kappa']), len(line['losses'])), (24, 24))
        self.assertEqual(len(said.getvalue().splitlines()), 30)


if __name__ == '__main__':
    unittest.main()
