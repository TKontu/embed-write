"""EP-24 contract tests; all vectors and texts are synthetic."""
import copy
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_dims as dims
from experiments import epistemic_directions as directions


def encoding():
    return dict(model_sha256={'synthetic': 'a' * 64}, tokenizer='synthetic-v1',
                prefix='', pooling='mean', normalization='l2', dimensions=2,
                dtype='float32', unit_kind=None)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('experiments.epistemic_projection'),
                             'EP-24 projection contract is missing')
        self.p = importlib.import_module('experiments.epistemic_projection')
        self.e = encoding()
        self.v = np.array([[.6, .8], [0, 1], [1, 0]], dtype=np.float32)
        self.d = directions.direction([[1, 0], [1, 1]])

    def project(self, **kw):
        args = dict(unit_kind='sentence', encoding=self.e, direction_encoding=self.e)
        args.update(kw)
        return self.p.project_sentence_direction(self.v, self.d, **args)

    def test_sentences_and_windows_equal_legacy_dot_product(self):
        with tempfile.TemporaryDirectory() as folder:
            for kind in ('sentence', 'window2', 'window3'):
                np.save(Path(folder) / f'vectors-{kind}.npy', self.v)
                expected = dims.project(folder, kind, self.d[None])[:, 0]
                np.testing.assert_array_equal(self.project(unit_kind=kind), expected)

    def test_other_kinds_and_non_sentence_directions_refused(self):
        for kind in ('clause', 'block', 'window4', ''):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.project(unit_kind=kind)
        with self.assertRaises(ValueError):
            self.project(direction_kind='window2')

    def test_each_encoding_component_must_match(self):
        changes = dict(model_sha256={'synthetic': 'b' * 64}, tokenizer='other', prefix='query:',
                       pooling='cls', normalization='none', dimensions=3, dtype='float64',
                       unit_kind='sentence')
        for key, value in changes.items():
            other = {**self.e, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.project(direction_encoding=other)
        with self.assertRaises(ValueError):
            self.project(encoding={}, direction_encoding={})

    def test_kind_sensitive_encoding_cannot_cross_kinds(self):
        e = {**self.e, 'unit_kind': 'sentence'}
        with self.assertRaises(ValueError):
            self.project(unit_kind='window2', encoding=e, direction_encoding=e)

    def test_invalid_vector_shape_dtype_and_nonfinite_refused(self):
        for vectors in (self.v[:, :1], self.v.astype(np.float64), self.v * np.nan):
            with self.subTest(shape=vectors.shape), self.assertRaises(ValueError):
                self.p.project_sentence_direction(vectors, self.d, unit_kind='sentence',
                                                   encoding=self.e, direction_encoding=self.e)

    def test_no_unit_similarity_interface(self):
        for name in ('cosine', 'similarity', 'dot'):
            self.assertFalse(hasattr(self.p, name))
        from service.vectors import Level, LevelVector, cosine, CrossLevelError
        with self.assertRaises(CrossLevelError):
            cosine(LevelVector(Level.SENTENCE, (1, 0)), LevelVector(Level.BLOCK, (1, 0)))

    def test_new_vector_metadata_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'vectors-window2.npy'
            meta = self.p.write_new_vectors(path, self.v, unit_kind='window2',
                                           encoding=self.e, pair_source='synthetic-pairs-sha256')
            before = path.read_bytes()
            self.assertEqual(json.loads(path.with_suffix('.json').read_text()), meta)
            self.assertEqual(meta['unit_kind'], 'window2')
            self.assertEqual(meta['pair_source'], 'synthetic-pairs-sha256')
            self.assertEqual(meta['encoding'], self.e)
            np.testing.assert_array_equal(np.load(path), self.v)
            with self.assertRaises(FileExistsError):
                self.p.write_new_vectors(path, self.v, unit_kind='window2',
                                         encoding=self.e, pair_source='other')
            self.assertEqual(path.read_bytes(), before)
            legacy = Path(folder) / 'legacy.npy'
            legacy.with_suffix('.json').write_text('{"legacy": true}')
            with self.assertRaises(FileExistsError):
                self.p.write_new_vectors(legacy, self.v, unit_kind='sentence',
                                         encoding=self.e, pair_source='other')
            self.assertFalse(legacy.exists())

    def test_reuse_identity_exact_text_and_kind_sensitive_path(self):
        key = self.p.reuse_key('synthetic text', self.e, unit_kind='sentence')
        self.assertEqual(key, self.p.reuse_key('synthetic text', copy.deepcopy(self.e), unit_kind='window2'))
        self.assertNotEqual(key, self.p.reuse_key('synthetic text ', self.e, unit_kind='sentence'))
        self.assertNotEqual(key, self.p.reuse_key('synthetic text', {**self.e, 'prefix': 'x'}, unit_kind='sentence'))
        with self.assertRaises(ValueError):
            self.p.reuse_key('synthetic text', {**self.e, 'unit_kind': 'sentence'}, unit_kind='window2')

    def test_same_statistic_on_member_means_with_frozen_bound(self):
        sentences = np.array([0., 0., 1., 1.])
        members = [[0, 1], [2, 3]]
        # Nonlinear statistic: mean of signs must be computed AFTER member averaging.
        figure = lambda scores: float(np.mean(scores > .5))
        for windows, material in (([1., 1.], True), ([0., 1.], False)):
            result = self.p.compare_window_figure(windows, sentences, members,
                                                  unit_kind='window2', figure=figure, bound=.1)
            self.assertEqual(result['member_mean_figure'], .5)
            self.assertEqual(result['material'], material)
            self.assertEqual(result['usable'], not material)
        result = self.p.compare_window_figure([.2], [0., 0., 0.], [[0, 1, 2]],
                                              unit_kind='window3', figure=np.mean, bound=.2)
        self.assertFalse(result['material'])

    def test_invalid_bound_members_or_undefined_figure_refused(self):
        args = dict(unit_kind='window2', figure=np.mean, bound=.1)
        for bound in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.p.compare_window_figure([0.], [0., 1.], [[0, 1]], **{**args, 'bound': bound})
        for members in ([[0]], [[0, 0]], [[0, -1]], [[0, 2]], [[0., 1.]], []):
            with self.subTest(members=members), self.assertRaises(ValueError):
                self.p.compare_window_figure([0.], [0., 1.], members, **args)
        with self.assertRaises(ValueError):
            self.p.compare_window_figure([0.], [0., 1.], [[0, 1]],
                                          **{**args, 'figure': lambda _: float('nan')})
