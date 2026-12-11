import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import placement_recovery, public_roles, public_roles_fit


class PublicRolesFitTests(unittest.TestCase):
    def test_minimum_matches_long_small_step_on_scores(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(80, 4))
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        y = rng.integers(0, 3, len(X))
        W, b, info = public_roles_fit.minimise(X, y, 3)
        ref_W, ref_b = placement_recovery._fit_softmax(X, y, 3, lr=0.05, iters=10000)
        self.assertTrue(info['converged'])
        np.testing.assert_allclose(X @ W + b, X @ ref_W + ref_b, rtol=0, atol=1e-4)
        scores = X @ W + b
        log_z = np.logaddexp.reduce(scores, axis=1)
        loss = np.mean(log_z - scores[np.arange(len(y)), y]) + 0.005 * (W * W).sum()
        residual = (np.exp(scores - log_z[:, None]) - np.eye(3)[y]) / len(y)
        grad_max = max(np.abs(X.T @ residual + 0.01 * W).max(), abs(residual.sum(0)).max())
        self.assertAlmostEqual(info['objective'], loss)
        self.assertAlmostEqual(info['gradient_max'], grad_max)
        self.assertLessEqual(grad_max, 1e-5)

    def test_capped_fit_takes_precedence_over_the_figures(self):
        X = np.arange(12.0).reshape(-1, 1)
        _, _, info = public_roles_fit.minimise(X, np.arange(12) % 3, 3, max_iter=1)
        self.assertEqual(info['iterations'], 1)
        self.assertFalse(info['converged'])
        self.assertGreater(info['gradient_max'], 1e-5)
        for arm in 'ABC':
            fits = {key: {'converged': key != arm} for key in 'ABC'}
            self.assertEqual(public_roles_fit.reading(fits, 0.8, 0.4, 0.3),
                             'not decided: the fit did not converge')

    def test_frozen_thresholds_and_open_interval(self):
        fits = {arm: {'converged': True} for arm in 'ABC'}
        cases = [
            (0.50, 0.10, 0.00001, 'the converged probe carries role on human labels'),
            (0.49999, 0.10, 0.01, 'not decided'),
            (0.50, 0.09999, 0.01, 'not decided'),
            (0.50, 0.10, 0.0, 'not decided'),
            (0.29999, 0.0, -0.02, 'the converged probe does not recover the human label'),
            (0.30, 0.04999, -0.02, 'on abstracts the vectors add nothing to position and length'),
            (0.30, 0.05, -0.02, 'not decided'),
        ]
        for k, diff, lower, expected in cases:
            with self.subTest(k=k, diff=diff, lower=lower):
                self.assertEqual(public_roles_fit.reading(fits, k, diff, lower), expected)

    def test_existing_result_refused_before_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            result = out / 'fit.json'
            result.write_text('existing')
            with self.assertRaisesRegex(SystemExit, 'fit.json exists'):
                public_roles_fit.run(out, model_dir=out)
            self.assertEqual(result.read_text(), 'existing')

    def test_bad_data_and_encoder_refused_before_loading(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            for split in public_roles.SPLITS:
                (out / f'{split}.jsonl').write_text('invented')
            with self.assertRaisesRegex(SystemExit, 'sha256'):
                public_roles_fit.run(out, model_dir=out)
            for name in public_roles.ENCODER_FILES:
                (out / name).write_text('invented encoder')
            (out / 'freeze.json').write_text(json.dumps({'encoder_sha256': {}}))
            hashes = {s: public_roles.sha256(out / f'{s}.jsonl') for s in public_roles.SPLITS}
            with patch.dict(public_roles.SHA256, hashes), self.assertRaisesRegex(SystemExit, 'encoder'):
                public_roles_fit.run(out, model_dir=out)
            self.assertFalse((out / 'fit.json').exists())

    def test_import_preserves_frozen_module_bytes(self):
        self.assertEqual(hashlib.sha256(Path(public_roles.__file__).read_bytes()).hexdigest(),
                         'f56ec8fe669d428492e41fbc65d87d76b7b7c2c2b5a9c8f0c845c8507c55e06a')


    def test_invented_run_records_all_fits_and_paired_dev_intervals(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            labs = public_roles.LABELS
            abstract = {'sentences': [f'word {i}' for i in range(5)], 'labels': labs, 'confs': [1] * 5}
            sizes = {'train': 5, 'dev': 3, 'test': 2}
            for split, size in sizes.items():
                (out / f'{split}.jsonl').write_text((json.dumps(abstract) + '\n') * size)
            hashes = {s: public_roles.sha256(out / f'{s}.jsonl') for s in sizes}
            for name in public_roles.ENCODER_FILES:
                (out / name).write_text('invented encoder')
            frozen = {name: public_roles.sha256(out / name) for name in public_roles.ENCODER_FILES}
            (out / 'freeze.json').write_text(json.dumps({'encoder_sha256': frozen}))

            def vectors(encoder, texts):
                return np.eye(5)[[int(t.split()[-1]) for t in texts]]

            with patch.dict(public_roles.SHA256, hashes), patch.object(public_roles_fit.epistemic_corpus, 'bge_m3'), \
                    patch.object(public_roles_fit.epistemic_corpus, 'vectors', side_effect=vectors):
                public_roles_fit.run(out, model_dir=out)
            result = json.loads((out / 'fit.json').read_text())
            self.assertEqual(set(result['fits']), {'0.01', '0.1', '0.001', 'fit_predict'})
            for name, fits in result['fits'].items():
                for arm in 'ABC':
                    self.assertEqual(result['dev'][name]['predictions'][arm], labs * 3)
                    self.assertIn('gradient_max', fits[arm])
                    if name != 'fit_predict':
                        self.assertTrue(fits[arm]['converged'])
            self.assertEqual(result['test']['predictions']['C'], labs * 2)
            self.assertEqual(result['dev']['0.01']['figures']['C-A']['interval'], [0.0, 0.0])
            self.assertEqual(result['reading'], 'on abstracts the vectors add nothing to position and length')
