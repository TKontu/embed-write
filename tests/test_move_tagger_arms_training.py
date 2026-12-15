"""One job of MV-52 and of MV-53 with a small random encoder on invented sections, on the CPU.

Skipped in the gate's Python, which has no training library; run in the training environment and reported apart, never
as a gate pass::

    /work/embed-write-train/venv/bin/python -m unittest tests.test_move_tagger_arms_training
"""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from experiments import move_tagger_arms as a
from tests.test_move_tagger import material
from tests.test_move_tagger_arms import tokenizer
from tests.test_move_tagger_training import HERE, small_encoder


@unittest.skipUnless(HERE, 'no training library here; run in the training environment')
class JobTests(unittest.TestCase):
    def test_a_job_is_fitted_taken_up_again_and_predicted_once_all_stand(self):
        for row, searched in (('MV-52', 15), ('MV-53', 0)):
            plan = a.own.assemble(*material(documents=10)[:3], tokenizer())
            plan.chosen, arm = [(1e-4, 2)] * 5, a.ARMS[row]
            if row == 'MV-53':
                for u in plan.units:
                    u |= a.marked(tokenizer(), 'lid', plan.sections[u['section']]['texts'])
            engine = arm.tagger.Engine(small_encoder, 'cpu')
            with self.subTest(row), tempfile.TemporaryDirectory() as tmp, mock.patch.dict(a.OUT, {row: Path(tmp)}), \
                    mock.patch.object(arm.tagger, '_engine', lambda: engine), \
                    mock.patch.object(arm, 'stalled', lambda *x: False), \
                    mock.patch.dict(os.environ, GQ_LEASE='invented'), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(a._fit(row, plan, 'x', [0, 1, 2]), dict(complete=[0, 1, 2], final_models=9))
                with self.assertRaisesRegex(SystemExit, 'absent'):
                    a._predict(row, plan, 'x')
                stood = {p.name: p.stat().st_mtime_ns for p in Path(tmp).glob('*-*.*')}
                a._fit(row, plan, 'x', [0, 1, 2, 3, 4])
                self.assertEqual({k: (Path(tmp)/k).stat().st_mtime_ns for k in stood}, stood)
                self.assertEqual(len(list(Path(tmp).glob('search-*.json'))), searched)
                self.assertEqual(a._predict(row, plan, 'x'), dict(complete=True, short_folds=[]))
                self.assertTrue((Path(tmp)/'predictions.npz').is_file())


@unittest.skipUnless(HERE and a.LARGE_DIR.is_dir() and a.own.MODEL_DIR.is_dir(), 'no published weights here')
class WeightTests(unittest.TestCase):
    def test_each_row_trains_the_encoder_it_names(self):
        self.assertEqual([a.ARMS[row].tagger.published_encoder().config.hidden_size for row in a.GATES], [1024, 768])


if __name__ == '__main__':
    unittest.main()
