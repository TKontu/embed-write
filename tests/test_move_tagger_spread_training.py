"""MV-50's scaled schedule and one whole fit job with a small random encoder on invented sections.

Skipped in the gate's Python, which has no training library; run in the training environment under a lease for a card
and reported apart, never as a gate pass::

    /work/embed-write-train/venv/bin/python -m unittest tests.test_move_tagger_spread_training
"""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_tagger_spread as s
from tests.test_move_tagger import material, small_tokenizer
from tests.test_move_tagger_training import HERE, before, small_encoder, units

if HERE:
    import torch


@unittest.skipUnless(HERE, 'no training library here; run in the training environment')
class ScheduleTests(unittest.TestCase):
    def test_a_quarter_of_the_sections_gets_the_rates_of_the_whole(self):
        step, rates = torch.optim.AdamW.step, {}
        for sections in (16, 4):
            def spy(optimiser, *a, **k):
                rates.setdefault(sections, []).append(optimiser.param_groups[0]['lr'])
                return step(optimiser, *a, **k)
            with mock.patch.object(torch.optim.AdamW, 'step', spy), s.schedule(s.scaled(12, 16, sections)):
                s.own.Engine(small_encoder, 'cpu').train(units(sections, before, 1), 'soft', 1e-4, 50100,
                                                         s.scaled(10, 16, sections))
        self.assertEqual(len(rates[16]), 80)
        np.testing.assert_array_equal(rates[4], rates[16])


@unittest.skipUnless(HERE and torch.cuda.is_available(), 'no card in this lease')
class CardTests(unittest.TestCase):
    def test_a_job_is_fitted_stopped_and_taken_up_again(self):
        plan = s.own.assemble(*material(documents=10)[:3], small_tokenizer())
        plan.chosen = [(1e-4, 2)] * 5
        engine, kept = s.own.Engine(small_encoder, 'cuda'), s.own._model

        def stops(*a, **k):
            if a[4].startswith('share-50-2'):
                raise KeyboardInterrupt
            return kept(*a, **k)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(s.OUT, {'MV-50': Path(tmp)}), \
                mock.patch.object(s.own, '_engine', lambda: engine), mock.patch.dict(os.environ, GQ_LEASE='invented'), \
                mock.patch.object(s.wide, 'stalled', lambda *a: False), \
                contextlib.redirect_stderr(io.StringIO()) as said:
            with mock.patch.object(s.own, '_model', stops), self.assertRaises(KeyboardInterrupt):
                s._fit(plan, 'x', [0])
            folder = Path(tmp)/'draw-0'
            stood = {p.name: p.stat().st_mtime_ns for p in folder.glob('share-*')}
            self.assertEqual(len(stood), 14)
            self.assertEqual(s._fit(plan, 'x', [0]), dict(complete=[0], models=15))
            self.assertEqual({k: (folder/k).stat().st_mtime_ns for k in stood}, stood)
            for cell in s.cells([0]):
                line, = s._cell(plan, 'x', cell, weights=True)
                self.assertTrue(line['finite'])
        self.assertEqual(len(said.getvalue().splitlines()), 15)


if __name__ == '__main__':
    unittest.main()
