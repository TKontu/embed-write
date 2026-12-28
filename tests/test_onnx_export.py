"""Unit tests for PT-05 ONNX export, offline CPU inference, and latency benchmark."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from analysis.calibration import IsotonicCalibration, TemperatureScaling, save_calibrator
from analysis.classifier_head import LogisticRegression, MLP
from analysis.onnx_export import (
    BenchmarkResult,
    OnnxClassifier,
    OnnxExportMetadata,
    benchmark_inference,
    export_onnx,
    main,
    validate_sentence_batch,
)
from service.vectors import CrossLevelError, Level, LevelVector


def _synthetic_dataset(dim: int = 8, num_labels: int = 3, per_label: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = [f"move_{i}" for i in range(num_labels)]
    centroids = rng.normal(0.0, 2.0, size=(num_labels, dim))
    rows = []
    vectors = {}
    idx = 0
    for label_idx, label in enumerate(labels):
        for j in range(per_label):
            node_id = f"n{idx}"
            doc_id = f"d{j % 4}"
            vec = (centroids[label_idx] + rng.normal(0.0, 0.4, size=dim)).tolist()
            rows.append((node_id, doc_id, label, "llm"))
            vectors[node_id] = vec
            idx += 1
    return rows, vectors, labels


def _fitted_logreg(dim: int = 8, num_labels: int = 3, seed: int = 0):
    rows, vectors, _ = _synthetic_dataset(dim=dim, num_labels=num_labels, seed=seed)
    model = LogisticRegression(seed=seed, epochs=40, learning_rate=0.5).fit(rows, vectors)
    return model, rows, vectors


def _fitted_mlp(dim: int = 8, num_labels: int = 3, hidden: int = 12, seed: int = 0):
    rows, vectors, _ = _synthetic_dataset(dim=dim, num_labels=num_labels, seed=seed)
    model = MLP(seed=seed, epochs=40, learning_rate=0.3, hidden=hidden).fit(rows, vectors)
    return model, rows, vectors


def _manual_768_model(kind: str, dim: int = 768, num_labels: int = 10, hidden: int = 32, seed: int = 7):
    """Construct a deterministic realistic-scale 768-dim fitted model quickly without slow pure-Python GD."""
    rng = np.random.default_rng(seed)
    labels = [f"move_{i:02d}" for i in range(num_labels)]
    if kind == "logreg":
        model = LogisticRegression(seed=seed)
        model.labels = labels
        model.dim = dim
        model.params = {
            "w": rng.normal(0.0, 0.05, size=(num_labels, dim)).tolist(),
            "b": rng.normal(0.0, 0.1, size=(num_labels,)).tolist(),
        }
        return model
    if kind == "mlp":
        model = MLP(seed=seed, hidden=hidden)
        model.labels = labels
        model.dim = dim
        model.params = {
            "w1": rng.normal(0.0, 0.05, size=(hidden, dim)).tolist(),
            "b1": rng.normal(0.0, 0.1, size=(hidden,)).tolist(),
            "w2": rng.normal(0.0, 0.05, size=(num_labels, hidden)).tolist(),
            "b2": rng.normal(0.0, 0.1, size=(num_labels,)).tolist(),
        }
        return model
    raise ValueError(kind)


class TestOnnxExportParity(unittest.TestCase):
    def test_logreg_export_and_parity(self):
        model, rows, vectors = _fitted_logreg()
        raw_vecs = [vectors[row[0]] for row in rows]
        expected_probs = model.predict_proba(rows, vectors)
        expected_preds = model.predict(rows, vectors)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "logreg.onnx"
            meta = export_onnx(model, out_path)
            self.assertIsInstance(meta, OnnxExportMetadata)
            self.assertEqual(meta.kind, "logreg")
            self.assertEqual(meta.labels, tuple(model.labels))
            self.assertEqual(meta.dim, model.dim)
            self.assertEqual(meta.opset_version, 17)
            self.assertIsNone(meta.calibrator_method)
            self.assertGreater(meta.size_bytes, 0)
            self.assertTrue(out_path.exists())

            clf = OnnxClassifier.load(out_path)
            self.assertEqual(clf.kind, "logreg")
            self.assertEqual(clf.labels, tuple(model.labels))
            self.assertEqual(clf.dim, model.dim)

            got_probs = clf.predict_proba(raw_vecs)
            got_preds = clf.predict(raw_vecs)
            self.assertEqual(got_preds, expected_preds)
            max_diff = max(
                abs(a - b)
                for row_a, row_b in zip(expected_probs, got_probs)
                for a, b in zip(row_a, row_b)
            )
            self.assertLessEqual(max_diff, 1e-5)

            # predict_one parity
            label, conf, probs = clf.predict_one(raw_vecs[0])
            self.assertEqual(label, expected_preds[0])
            self.assertAlmostEqual(conf, max(probs), places=7)
            self.assertLessEqual(max(abs(a - b) for a, b in zip(expected_probs[0], probs)), 1e-5)

            # Empty batch returns empty list
            self.assertEqual(clf.predict_proba([]), [])
            self.assertEqual(clf.predict([]), [])

    def test_mlp_export_and_parity(self):
        model, rows, vectors = _fitted_mlp()
        raw_vecs = [vectors[row[0]] for row in rows]
        expected_probs = model.predict_proba(rows, vectors)
        expected_preds = model.predict(rows, vectors)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "mlp.onnx"
            meta = export_onnx(model, out_path)
            self.assertEqual(meta.kind, "mlp")

            clf = OnnxClassifier.load(out_path)
            got_probs = clf.predict_proba(raw_vecs)
            got_preds = clf.predict(raw_vecs)
            self.assertEqual(got_preds, expected_preds)
            max_diff = max(
                abs(a - b)
                for row_a, row_b in zip(expected_probs, got_probs)
                for a, b in zip(row_a, row_b)
            )
            self.assertLessEqual(max_diff, 1e-5)

            label, conf, probs = clf.predict_one(raw_vecs[-1])
            self.assertEqual(label, expected_preds[-1])
            self.assertAlmostEqual(conf, max(probs), places=7)
            self.assertLessEqual(max(abs(a - b) for a, b in zip(expected_probs[-1], probs)), 1e-5)

    def test_temperature_scaling_baked_into_onnx_parity(self):
        for builder in (_fitted_logreg, _fitted_mlp):
            model, rows, vectors = builder()
            raw_vecs = [vectors[row[0]] for row in rows]
            base_probs = model.predict_proba(rows, vectors)
            calibrator = TemperatureScaling(temperature=1.75)
            expected_probs = calibrator.apply(base_probs)

            with tempfile.TemporaryDirectory() as tmp:
                out_path = Path(tmp) / f"{model.kind}_temp.onnx"
                meta = export_onnx(model, out_path, calibrator=calibrator)
                self.assertEqual(meta.calibrator_method, "temperature")

                clf = OnnxClassifier.load(out_path)
                self.assertEqual(clf.calibrator_method, "temperature")
                got_probs = clf.predict_proba(raw_vecs)
                max_diff = max(
                    abs(a - b)
                    for row_a, row_b in zip(expected_probs, got_probs)
                    for a, b in zip(row_a, row_b)
                )
                self.assertLessEqual(max_diff, 1e-5)

                _, _, one_probs = clf.predict_one(raw_vecs[0])
                self.assertLessEqual(
                    max(abs(a - b) for a, b in zip(expected_probs[0], one_probs)), 1e-5
                )

    def test_isotonic_calibration_via_metadata_parity(self):
        model, rows, vectors = _fitted_mlp()
        raw_vecs = [vectors[row[0]] for row in rows]
        base_probs = model.predict_proba(rows, vectors)
        label_idx = {label: i for i, label in enumerate(model.labels)}
        ys = [label_idx[row[2]] for row in rows]
        calibrator = IsotonicCalibration().fit(base_probs, ys)
        expected_probs = calibrator.apply(base_probs)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "mlp_iso.onnx"
            meta = export_onnx(model, out_path, calibrator=calibrator)
            self.assertEqual(meta.calibrator_method, "isotonic")

            clf = OnnxClassifier.load(out_path)
            self.assertEqual(clf.calibrator_method, "isotonic")
            got_probs = clf.predict_proba(raw_vecs)
            max_diff = max(
                abs(a - b)
                for row_a, row_b in zip(expected_probs, got_probs)
                for a, b in zip(row_a, row_b)
            )
            self.assertLessEqual(max_diff, 1e-5)

            _, _, one_probs = clf.predict_one(raw_vecs[0])
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(expected_probs[0], one_probs)), 1e-5
            )


class TestInvariantI2AndValidation(unittest.TestCase):
    def setUp(self):
        self.model, self.rows, self.vectors = _fitted_logreg()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.out_path = Path(self.tmpdir.name) / "logreg.onnx"
        export_onnx(self.model, self.out_path)
        self.clf = OnnxClassifier.load(self.out_path)
        self.sample_vec = self.vectors[self.rows[0][0]]

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_invariant_i2_level_checks(self):
        # Non-sentence level parameter rejected
        for bad_level in ("block", "section", "paragraph", Level.BLOCK, Level.SECTION):
            with self.assertRaises(CrossLevelError):
                self.clf.predict_proba([self.sample_vec], level=bad_level)
            with self.assertRaises(CrossLevelError):
                self.clf.predict([self.sample_vec], level=bad_level)
            with self.assertRaises(CrossLevelError):
                self.clf.predict_one(self.sample_vec, level=bad_level)

        # Sentence LevelVector accepted
        sent_lv = LevelVector(Level.SENTENCE, tuple(self.sample_vec))
        probs_raw = self.clf.predict_proba([self.sample_vec])
        probs_lv = self.clf.predict_proba([sent_lv])
        self.assertEqual(probs_lv, probs_raw)
        self.assertEqual(self.clf.predict_one(sent_lv), self.clf.predict_one(self.sample_vec))

        # Block and section LevelVectors rejected with CrossLevelError
        block_lv = LevelVector(Level.BLOCK, tuple(self.sample_vec))
        section_lv = LevelVector(Level.SECTION, tuple(self.sample_vec))
        with self.assertRaises(CrossLevelError):
            self.clf.predict_proba([block_lv])
        with self.assertRaises(CrossLevelError):
            self.clf.predict([section_lv])
        with self.assertRaises(CrossLevelError):
            self.clf.predict_one(block_lv)

    def test_inference_input_validation_errors(self):
        # Wrong dimension / empty vector
        with self.assertRaises(ValueError):
            self.clf.predict_one([])
        with self.assertRaises(ValueError):
            self.clf.predict_one(self.sample_vec[:-1])
        with self.assertRaises(ValueError):
            self.clf.predict_proba([self.sample_vec + [0.0]])

        # NaN and Inf rejected
        nan_vec = [math.nan] + self.sample_vec[1:]
        inf_vec = [math.inf] + self.sample_vec[1:]
        with self.assertRaises(ValueError):
            self.clf.predict_one(nan_vec)
        with self.assertRaises(ValueError):
            self.clf.predict_proba([inf_vec])

        # Boolean elements rejected
        bool_vec = [True] + self.sample_vec[1:]
        with self.assertRaises(ValueError):
            self.clf.predict_one(bool_vec)
        with self.assertRaises(ValueError):
            self.clf.predict_proba([np.array([True] * self.model.dim)])

    def test_validate_sentence_batch_and_2d_ndarray_fast_path(self):
        dim = self.model.dim
        raw_vecs = [self.vectors[row[0]] for row in self.rows[:6]]
        arr_f32 = np.asarray(raw_vecs, dtype=np.float32)
        arr_f64 = np.asarray(raw_vecs, dtype=np.float64)
        lvs = [LevelVector(Level.SENTENCE, tuple(v)) for v in raw_vecs]

        # Valid 2D float32 / float64 / list-of-lists / LevelVector parity
        b_f32 = validate_sentence_batch(arr_f32, dim, level="sentence")
        b_f64 = validate_sentence_batch(arr_f64, dim, level=Level.SENTENCE)
        b_list = validate_sentence_batch(raw_vecs, dim, level="sentence")
        b_lv = validate_sentence_batch(lvs, dim, level="sentence")
        for batch in (b_f32, b_f64, b_list, b_lv):
            self.assertIsInstance(batch, np.ndarray)
            self.assertEqual(batch.dtype, np.float32)
            self.assertEqual(batch.shape, (len(raw_vecs), dim))
            self.assertTrue(batch.flags["C_CONTIGUOUS"])
            np.testing.assert_array_equal(batch, arr_f32)

        # Empty (0, dim) ndarray and empty list
        empty_arr = validate_sentence_batch(np.empty((0, dim), dtype=np.float32), dim)
        self.assertEqual(empty_arr.shape, (0, dim))
        self.assertEqual(empty_arr.dtype, np.float32)
        empty_list = validate_sentence_batch([], dim)
        self.assertEqual(empty_list.shape, (0, dim))
        self.assertEqual(empty_list.dtype, np.float32)

        # Bit-for-bit predict_proba parity across 2D float32, float64, list-of-lists, LevelVector
        probs_list = self.clf.predict_proba(raw_vecs)
        probs_f32 = self.clf.predict_proba(arr_f32)
        probs_f64 = self.clf.predict_proba(arr_f64)
        probs_lv = self.clf.predict_proba(lvs)
        self.assertEqual(probs_f32, probs_list)
        self.assertEqual(probs_f64, probs_list)
        self.assertEqual(probs_lv, probs_list)
        self.assertEqual(self.clf.predict_proba(np.empty((0, dim), dtype=np.float32)), [])

        # I2 CrossLevelError on bad level or non-sentence LevelVector
        for bad_level in ("block", "section", Level.BLOCK, Level.SECTION):
            with self.assertRaises(CrossLevelError):
                validate_sentence_batch(arr_f32, dim, level=bad_level)
            with self.assertRaises(CrossLevelError):
                self.clf.predict_proba(arr_f32, level=bad_level)
        with self.assertRaises(CrossLevelError):
            validate_sentence_batch([LevelVector(Level.BLOCK, tuple(raw_vecs[0]))], dim)
        with self.assertRaises(CrossLevelError):
            validate_sentence_batch([raw_vecs[0], LevelVector(Level.SECTION, tuple(raw_vecs[1]))], dim)

        # Reject non-2D arrays, wrong dim, bool/object/complex dtypes, NaN/Inf, float64->float32 overflow
        with self.assertRaises(ValueError):
            validate_sentence_batch(arr_f32[0], dim)  # 1D
        with self.assertRaises(ValueError):
            validate_sentence_batch(arr_f32.reshape(2, 3, dim), dim)  # 3D
        with self.assertRaises(ValueError):
            validate_sentence_batch(np.zeros((2, dim + 1), dtype=np.float32), dim)
        with self.assertRaises(ValueError):
            validate_sentence_batch(np.ones((2, dim), dtype=np.bool_), dim)
        with self.assertRaises(ValueError):
            validate_sentence_batch(np.array([["a"] * dim], dtype=object), dim)
        with self.assertRaises(ValueError):
            validate_sentence_batch(np.zeros((2, dim), dtype=np.complex64), dim)

        nan_arr = arr_f32.copy()
        nan_arr[1, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_sentence_batch(nan_arr, dim)
        inf_arr = arr_f64.copy()
        inf_arr[0, 1] = np.inf
        with self.assertRaises(ValueError):
            validate_sentence_batch(inf_arr, dim)
        overflow_arr = arr_f64.copy()
        overflow_arr[0, 0] = 1e300
        with self.assertRaises(ValueError):
            validate_sentence_batch(overflow_arr, dim)

        # Reject bool / NaN / wrong-dim inside list-of-lists
        bad_bool_list = [list(raw_vecs[0]), [True] + list(raw_vecs[1][1:])]
        with self.assertRaises(ValueError):
            validate_sentence_batch(bad_bool_list, dim)
        bad_nan_list = [list(raw_vecs[0]), [math.nan] + list(raw_vecs[1][1:])]
        with self.assertRaises(ValueError):
            validate_sentence_batch(bad_nan_list, dim)
        with self.assertRaises(ValueError):
            validate_sentence_batch([raw_vecs[0], raw_vecs[1][:-1]], dim)

    def test_export_validation_errors(self):
        out = Path(self.tmpdir.name) / "bad.onnx"

        # Unfitted model
        with self.assertRaises(ValueError):
            export_onnx(LogisticRegression(), out)
        with self.assertRaises(ValueError):
            export_onnx(MLP(), out)

        # Unsupported model type
        with self.assertRaises(ValueError):
            export_onnx({"not": "a model"}, out)

        # Unsupported calibrator type
        with self.assertRaises(ValueError):
            export_onnx(self.model, out, calibrator={"method": "temperature"})

        # Invalid temperature
        for bad_t in (0.0, -1.0, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                export_onnx(self.model, out, calibrator=TemperatureScaling(temperature=bad_t))

        # Unfitted isotonic calibrator
        with self.assertRaises(ValueError):
            export_onnx(self.model, out, calibrator=IsotonicCalibration())

        # Non-finite weight
        bad_model, _, _ = _fitted_logreg()
        bad_model.params["w"][0][0] = math.nan
        with self.assertRaises(ValueError):
            export_onnx(bad_model, out)

        # Bad weight shape
        bad_shape, _, _ = _fitted_logreg()
        bad_shape.params["b"] = [0.0]
        with self.assertRaises(ValueError):
            export_onnx(bad_shape, out)


class TestBenchmarkAndCli(unittest.TestCase):
    def test_benchmark_768_dim_under_5ms_both_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("logreg", "mlp"):
                model = _manual_768_model(kind, dim=768, num_labels=10, hidden=32)
                out_path = Path(tmp) / f"{kind}_768.onnx"
                export_onnx(model, out_path, calibrator=TemperatureScaling(1.2))
                clf = OnnxClassifier.load(out_path, intra_op_num_threads=1)
                result = benchmark_inference(
                    clf, n_sentences=200, warmup=20, seed=0, threshold_ms=5.0
                )
                self.assertIsInstance(result, BenchmarkResult)
                self.assertEqual(result.kind, kind)
                self.assertEqual(result.dim, 768)
                self.assertEqual(result.num_labels, 10)
                self.assertEqual(result.n_sentences, 200)
                self.assertEqual(result.warmup, 20)
                self.assertLess(result.median_ms, 5.0)
                self.assertLess(result.p95_ms, 5.0)
                self.assertTrue(result.passed)
                as_dict = result.to_dict()
                self.assertEqual(as_dict["kind"], kind)
                self.assertTrue(as_dict["passed"])

    def test_cli_end_to_end_with_calibrator_and_benchmark(self):
        model = _manual_768_model("mlp", dim=768, num_labels=10, hidden=32)
        calibrator = TemperatureScaling(temperature=1.4)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.json"
            cal_path = Path(tmp) / "cal.json"
            onnx_path = Path(tmp) / "model.onnx"
            model.save(model_path)
            save_calibrator(calibrator, cal_path)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "--model", str(model_path),
                    "--calibrator", str(cal_path),
                    "--out", str(onnx_path),
                    "--benchmark",
                    "--n-sentences", "50",
                    "--warmup", "10",
                    "--seed", "42",
                    "--threshold-ms", "5.0",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(onnx_path.exists())
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["export"]["kind"], "mlp")
            self.assertEqual(payload["export"]["calibrator_method"], "temperature")
            self.assertTrue(payload["benchmark"]["passed"])
            self.assertLess(payload["benchmark"]["median_ms"], 5.0)
            self.assertLess(payload["benchmark"]["p95_ms"], 5.0)


class TestLazyImportAndStreamingScale(unittest.TestCase):
    def test_i9_lazy_imports_no_heavy_modules_on_import(self):
        code = (
            "import sys, analysis.onnx_export; "
            "bad = {'torch', 'transformers', 'numpy', 'onnxruntime'} & set(sys.modules); "
            "assert not bad, f'unexpected eager imports: {sorted(bad)}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_iter_predict_proba_validation_parity_and_chunk_i2(self):
        model, rows, vectors = _fitted_mlp(dim=8, num_labels=3, hidden=12, seed=1)
        raw_vecs = [vectors[row[0]] for row in rows]
        base_probs = model.predict_proba(rows, vectors)
        label_idx = {label: i for i, label in enumerate(model.labels)}
        calibrator = IsotonicCalibration().fit(base_probs, [label_idx[row[2]] for row in rows])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "mlp_iso.onnx"
            export_onnx(model, out_path, calibrator=calibrator)
            clf = OnnxClassifier.load(out_path)

            expected = clf.predict_proba(raw_vecs)

            # Invalid batch_size rejected eagerly
            for bad_bs in (0, -1, True, False, 1.5, "16"):
                with self.assertRaises(ValueError):
                    clf.iter_predict_proba(raw_vecs, batch_size=bad_bs)
                with self.assertRaises(ValueError):
                    clf.predict_proba(raw_vecs, batch_size=bad_bs)

            # Invalid level rejected eagerly
            for bad_level in ("block", "section", Level.BLOCK, Level.SECTION):
                with self.assertRaises(CrossLevelError):
                    clf.iter_predict_proba(raw_vecs, level=bad_level)

            # Bit-for-bit parity across chunk sizes and input types (list, generator, 2D ndarray)
            arr_f32 = np.asarray(raw_vecs, dtype=np.float32)
            for bs in (1, 5, 7, 64):
                streamed_list = list(clf.iter_predict_proba(raw_vecs, batch_size=bs))
                streamed_gen = list(clf.iter_predict_proba((v for v in raw_vecs), batch_size=bs))
                streamed_arr = list(clf.iter_predict_proba(arr_f32, batch_size=bs))
                batched = clf.predict_proba(raw_vecs, batch_size=bs)
                self.assertEqual(streamed_list, expected)
                self.assertEqual(streamed_gen, expected)
                self.assertEqual(streamed_arr, expected)
                self.assertEqual(batched, expected)

            # Empty inputs
            self.assertEqual(list(clf.iter_predict_proba([], batch_size=4)), [])
            self.assertEqual(
                list(clf.iter_predict_proba(np.empty((0, model.dim), dtype=np.float32), batch_size=4)),
                [],
            )

            # I2 enforced on every chunk (second chunk has a block LevelVector)
            def _bad_second_chunk():
                for v in raw_vecs[:4]:
                    yield LevelVector(Level.SENTENCE, tuple(v))
                yield LevelVector(Level.BLOCK, tuple(raw_vecs[4]))

            with self.assertRaises(CrossLevelError):
                list(clf.iter_predict_proba(_bad_second_chunk(), batch_size=2))

    def test_overflow_and_non_finite_rejected_before_float32_cast(self):
        model, rows, vectors = _fitted_logreg(dim=8, num_labels=3, seed=2)
        sample = list(vectors[rows[0][0]])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "logreg.onnx"
            export_onnx(model, out_path)
            clf = OnnxClassifier.load(out_path)

            for bad_val in (1e308, -1e308, math.nan, math.inf, -math.inf):
                bad_list = [bad_val] + sample[1:]
                bad_1d = np.array(bad_list, dtype=np.float64)
                bad_2d = np.array([sample, bad_list], dtype=np.float64)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with self.assertRaises(ValueError):
                        validate_sentence_batch([sample, bad_list], model.dim)
                    with self.assertRaises(ValueError):
                        validate_sentence_batch(bad_2d, model.dim)
                    with self.assertRaises(ValueError):
                        clf.predict_one(bad_list)
                    with self.assertRaises(ValueError):
                        clf.predict_one(bad_1d)
                    overflow_warnings = [
                        w for w in caught if issubclass(w.category, RuntimeWarning)
                    ]
                    self.assertEqual(
                        overflow_warnings,
                        [],
                        msg=f"unexpected RuntimeWarning for {bad_val!r}: {overflow_warnings}",
                    )

    def test_streaming_100k_sentences_scale_and_parity(self):
        dim = 16
        num_labels = 5
        n_total = 100_000
        batch_size = 2048
        model = _manual_768_model("logreg", dim=dim, num_labels=num_labels, seed=11)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "logreg_16.onnx"
            export_onnx(model, out_path, calibrator=TemperatureScaling(1.25))
            clf = OnnxClassifier.load(out_path, intra_op_num_threads=1)

            def _gen_vectors(n: int):
                for i in range(n):
                    base = ((i % 97) - 48) * 0.02
                    yield [base + ((i + j) % 13) * 0.01 for j in range(dim)]

            t0 = time.perf_counter()
            count = 0
            first_slice_streamed = []
            for probs in clf.iter_predict_proba(_gen_vectors(n_total), batch_size=batch_size):
                if count < 5000:
                    first_slice_streamed.append(probs)
                self.assertEqual(len(probs), num_labels)
                total = sum(probs)
                self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs))
                self.assertLessEqual(abs(total - 1.0), 1e-5)
                count += 1
            elapsed = time.perf_counter() - t0

            self.assertEqual(count, n_total)
            self.assertLess(elapsed, 10.0, msg=f"100k streaming took {elapsed:.2f}s")

            # Exact parity against predict_proba on a multi-chunk slice (5000 > 2048)
            slice_vecs = list(_gen_vectors(5000))
            expected_multi_chunk = clf.predict_proba(slice_vecs, batch_size=batch_size)
            self.assertEqual(first_slice_streamed, expected_multi_chunk)

            # Exact parity against single-shot predict_proba on a sub-chunk slice
            expected_single = clf.predict_proba(slice_vecs[:500])
            self.assertEqual(first_slice_streamed[:500], expected_single)


if __name__ == "__main__":
    unittest.main()
