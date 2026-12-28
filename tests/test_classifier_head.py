"""PT-02 tests; all vectors and labels are LLM-built synthetic, linearly separable fixtures."""

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest

from analysis.classifier_head import evaluate, load_model, load_vectors, make_model
from analysis.label_store import CandidateLabelStore
from service.vectors import CrossLevelError, Level, LevelVector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = ["claim", "method", "result"]
DIM = 6


def vector_for(label, rng):
    v = [rng.gauss(0.0, 0.3) for _ in range(DIM)]
    v[LABELS.index(label)] += 3.0
    return v


def synthetic(n_docs=20, per_doc=6, seed=1):
    rng = random.Random(seed)
    rows, vectors = [], {}
    for d in range(n_docs):
        for s in range(per_doc):
            node, label = f"d{d}-s{s}", LABELS[s % 3]
            rows.append((node, f"doc{d}", label, "slow_layer"))
            vectors[node] = vector_for(label, rng)
    train = [r for r in rows if int(r[1][3:]) < n_docs * 3 // 4]
    held = [r for r in rows if int(r[1][3:]) >= n_docs * 3 // 4]
    return train, held, vectors


FAST = {"epochs": 30}


class ClassifierHeadTests(unittest.TestCase):
    def test_both_models_separate_held_out(self):
        train, held, vectors = synthetic()
        for name in ("logreg", "mlp"):
            model = make_model(name, seed=0, **FAST).fit(train, vectors)
            report = evaluate(model, held, vectors)
            self.assertGreaterEqual(report["macro_f1"], 0.9, name)
            self.assertEqual(report["examples"], len(held))
            self.assertEqual(report["documents"], 5)

    def test_deterministic_for_seed(self):
        train, held, vectors = synthetic()
        for name in ("logreg", "mlp"):
            a = make_model(name, seed=4, **FAST).fit(train, vectors)
            b = make_model(name, seed=4, **FAST).fit(train, vectors)
            self.assertEqual(a.params, b.params)
            self.assertEqual(a.predict_proba(held, vectors), b.predict_proba(held, vectors))

    def test_unseen_label_scores_zero(self):
        train, held, vectors = synthetic()
        vectors["extra"] = [0.0] * DIM
        held = held + [("extra", "doc99", "background", "expert")]
        model = make_model("logreg", **FAST).fit(train, vectors)
        report = evaluate(model, held, vectors)
        row = report["per_label"]["background"]
        self.assertEqual((row["f1"], row["support"], row["seen_in_train"]), (0.0, 1, False))
        self.assertEqual(len(report["per_label"]), 4)

    def test_missing_or_missized_vector_names_node(self):
        train, _, vectors = synthetic()
        del vectors[train[3][0]]
        with self.assertRaisesRegex(ValueError, train[3][0]):
            make_model("logreg", **FAST).fit(train, vectors)
        train, _, vectors = synthetic()
        vectors[train[2][0]] = [1.0] * (DIM + 1)
        with self.assertRaisesRegex(ValueError, train[2][0]):
            make_model("mlp", **FAST).fit(train, vectors)
        model = make_model("logreg", **FAST).fit(*synthetic()[::2])
        with self.assertRaisesRegex(ValueError, "odd"):
            model.predict([("odd", "d", "claim", "x")], {"odd": [1.0]})
        with self.assertRaisesRegex(ValueError, "odd"):
            model.predict([("odd", "d", "claim", "x")], lambda n: None)

    def test_save_load_round_trip(self):
        train, held, vectors = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("logreg", "mlp"):
                model = make_model(name, seed=2, **FAST).fit(train, vectors)
                path = os.path.join(tmp, f"{name}.json")
                model.save(path)
                loaded = load_model(path)
                self.assertEqual(loaded.predict_proba(held, vectors),
                                 model.predict_proba(held, vectors))

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            make_model("forest")

    def test_cli_end_to_end(self):
        rng = random.Random(5)
        with tempfile.TemporaryDirectory() as tmp:
            labels = os.path.join(tmp, "labels.jsonl")
            docs = os.path.join(tmp, "docs.jsonl")
            vecs = os.path.join(tmp, "vectors.jsonl")
            out = os.path.join(tmp, "model.json")
            store = CandidateLabelStore(labels)
            with open(docs, "w") as dfh, open(vecs, "w") as vfh:
                for d in range(20):
                    for s in range(3):
                        node, label = f"d{d}-s{s}", LABELS[s]
                        store.append(node, label, "m1", 1)
                        dfh.write(json.dumps({"node_id": node, "document_id": f"doc{d}"}) + "\n")
                        vfh.write(json.dumps({"node_id": node,
                                              "vector": vector_for(label, rng)}) + "\n")
                vfh.write(json.dumps({"node_id": "unlabelled", "vector": [0.0]}) + "\n")
            proc = subprocess.run(
                [sys.executable, "-m", "analysis.classifier_head", "--labels", labels,
                 "--documents", docs, "--vectors", vecs, "--model", "mlp", "--seed", "1",
                 "--held-out", "0.3", "--out", out],
                cwd=ROOT, capture_output=True, text=True, check=True)
            report = json.loads(proc.stdout)
            held = report["held_out"]
            self.assertIn("macro_f1", held)
            self.assertGreater(held["documents"], 0)
            self.assertEqual(sum(v["support"] for v in held["per_label"].values()),
                             held["examples"])
            self.assertEqual(report["train"]["documents"] + held["documents"], 20)
            self.assertEqual(load_model(out).kind, "mlp")

    def test_numpy_stdlib_parity_logreg_and_mlp(self):
        train, held, vectors = synthetic(n_docs=16, per_doc=6, seed=11)
        cfg = {"seed": 7, "epochs": 12, "batch_size": 13, "learning_rate": 0.4,
               "l2": 1e-3, "hidden": 8}

        def max_abs_diff(a, b):
            if isinstance(a, list):
                self.assertEqual(len(a), len(b))
                return max((max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
            return abs(a - b)

        for name in ("logreg", "mlp"):
            np_model = make_model(name, _use_numpy=True, **cfg).fit(train, vectors)
            py_model = make_model(name, _use_numpy=False, **cfg).fit(train, vectors)
            self.assertEqual(np_model.labels, py_model.labels)
            self.assertEqual(np_model.dim, py_model.dim)
            self.assertEqual(set(np_model.params), set(py_model.params))
            for key in py_model.params:
                diff = max_abs_diff(np_model.params[key], py_model.params[key])
                self.assertLessEqual(diff, 1e-10, f"{name} param {key} diff={diff}")
            np_probs = np_model.predict_proba(held, vectors)
            py_probs = py_model.predict_proba(held, vectors)
            prob_diff = max_abs_diff(np_probs, py_probs)
            self.assertLessEqual(prob_diff, 1e-10, f"{name} predict_proba diff={prob_diff}")
            self.assertEqual(np_model.predict(held, vectors), py_model.predict(held, vectors))
            self.assertEqual(np_model.predict_proba([], vectors), [])
            self.assertEqual(py_model.predict_proba([], vectors), [])

    def test_json_types_and_onnx_compatibility(self):
        from analysis.onnx_export import OnnxClassifier, export_onnx

        train, held, vectors = synthetic(n_docs=12, per_doc=6, seed=3)

        def assert_plain_python(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    self.assertIs(type(k), str)
                    assert_plain_python(v)
            elif isinstance(obj, list):
                self.assertIs(type(obj), list)
                for item in obj:
                    assert_plain_python(item)
            else:
                self.assertIn(type(obj), (int, float, str, bool, type(None)))

        with tempfile.TemporaryDirectory() as tmp:
            for name in ("logreg", "mlp"):
                model = make_model(name, seed=2, **FAST).fit(train, vectors)
                payload = model.to_dict()
                assert_plain_python(payload)
                self.assertNotIn("_use_numpy", payload["config"])
                probs = model.predict_proba(held, vectors)
                assert_plain_python(probs)

                json_path = os.path.join(tmp, f"{name}.json")
                model.save(json_path)
                loaded = load_model(json_path)
                assert_plain_python(loaded.to_dict())
                self.assertEqual(loaded.predict_proba(held, vectors), probs)

                onnx_path = os.path.join(tmp, f"{name}.onnx")
                export_onnx(model, onnx_path)
                onnx_clf = OnnxClassifier.load(onnx_path)
                onnx_probs = onnx_clf.predict_proba([vectors[r[0]] for r in held])
                self.assertEqual(len(onnx_probs), len(probs))
                for p_ref, p_onnx in zip(probs, onnx_probs):
                    for a, b in zip(p_ref, p_onnx):
                        self.assertAlmostEqual(a, b, places=5)

    def test_i9_no_top_level_numpy_torch_transformers(self):
        code = (
            "import sys, analysis.classifier_head; "
            "assert 'numpy' not in sys.modules "
            "and 'torch' not in sys.modules "
            "and 'transformers' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_vectorized_mlp_speed_sanity(self):
        rng = random.Random(19)
        dim = 128
        n_rows = 600
        rows, vectors = [], {}
        for i in range(n_rows):
            node = f"n{i}"
            label = LABELS[i % len(LABELS)]
            rows.append((node, f"doc{i // 20}", label, "slow_layer"))
            v = [rng.gauss(0.0, 0.2) for _ in range(dim)]
            v[LABELS.index(label)] += 2.0
            vectors[node] = v
        t0 = time.perf_counter()
        m1 = make_model("mlp", seed=3, epochs=5, hidden=16, batch_size=32).fit(rows, vectors)
        p1 = m1.predict_proba(rows[:64], vectors)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0, f"vectorized 600x128 5-ep MLP took {elapsed:.3f}s")
        m2 = make_model("mlp", seed=3, epochs=5, hidden=16, batch_size=32).fit(rows, vectors)
        self.assertEqual(m1.params, m2.params)
        self.assertEqual(p1, m2.predict_proba(rows[:64], vectors))

    def test_i2_level_vector_guard(self):
        train, held, vectors = synthetic(n_docs=8, per_doc=6, seed=13)
        sent_vectors = {k: LevelVector(Level.SENTENCE, tuple(v)) for k, v in vectors.items()}
        for name in ("logreg", "mlp"):
            model = make_model(name, seed=0, **FAST).fit(train, sent_vectors)
            probs = model.predict_proba(held, sent_vectors)
            self.assertEqual(len(probs), len(held))
            for bad_level in (Level.BLOCK, Level.SECTION):
                bad_vecs = dict(sent_vectors)
                bad_vecs[train[0][0]] = LevelVector(bad_level, tuple(vectors[train[0][0]]))
                with self.assertRaises(CrossLevelError):
                    make_model(name, seed=0, **FAST).fit(train, bad_vecs)
                bad_held_vecs = dict(sent_vectors)
                bad_held_vecs[held[0][0]] = LevelVector(bad_level, tuple(vectors[held[0][0]]))
                with self.assertRaises(CrossLevelError):
                    model.predict_proba(held, bad_held_vecs)

    def test_vector_rejects_bool_nan_inf_naming_node(self):
        train, held, vectors = synthetic(n_docs=8, per_doc=6, seed=17)
        model = make_model("logreg", seed=0, **FAST).fit(train, vectors)
        bad_values = [
            [True] + [0.0] * (DIM - 1),
            [False] + [0.0] * (DIM - 1),
            [float("nan")] + [0.0] * (DIM - 1),
            [float("inf")] + [0.0] * (DIM - 1),
            [float("-inf")] + [0.0] * (DIM - 1),
        ]
        for bad_vec in bad_values:
            with self.subTest(bad_vec=bad_vec[0]):
                bad_train_vecs = dict(vectors)
                bad_train_vecs[train[1][0]] = bad_vec
                with self.assertRaisesRegex(ValueError, train[1][0]):
                    make_model("logreg", seed=0, **FAST).fit(train, bad_train_vecs)
                bad_held_vecs = dict(vectors)
                bad_held_vecs[held[0][0]] = bad_vec
                with self.assertRaisesRegex(ValueError, held[0][0]):
                    model.predict_proba(held, bad_held_vecs)

    def test_invalid_hyperparameters_raise_value_error(self):
        bad_kwargs_list = [
            {"seed": True},
            {"seed": False},
            {"seed": 1.5},
            {"epochs": True},
            {"epochs": 0},
            {"epochs": -3},
            {"epochs": 2.5},
            {"batch_size": True},
            {"batch_size": 0},
            {"batch_size": -1},
            {"hidden": True},
            {"hidden": 0},
            {"hidden": -4},
            {"learning_rate": True},
            {"learning_rate": 0},
            {"learning_rate": -0.1},
            {"learning_rate": float("nan")},
            {"learning_rate": float("inf")},
            {"l2": True},
            {"l2": -1e-5},
            {"l2": float("nan")},
            {"l2": float("inf")},
        ]
        for bad_kwargs in bad_kwargs_list:
            for name in ("logreg", "mlp"):
                with self.subTest(model=name, kwargs=bad_kwargs):
                    with self.assertRaises(ValueError):
                        make_model(name, **bad_kwargs)

    def test_unfitted_predict_proba_invalid_batch_size_and_load_vectors_str_guard(self):
        train, held, vectors = synthetic(n_docs=8, per_doc=6, seed=21)
        for name in ("logreg", "mlp"):
            unfitted = make_model(name, seed=0, **FAST)
            with self.assertRaisesRegex(ValueError, "fitted"):
                unfitted.predict_proba(held, vectors)
            fitted = unfitted.fit(train, vectors)
            for bad_bs in (0, -1, True, False, 1.5, "16"):
                with self.subTest(model=name, predict_batch_size=bad_bs):
                    with self.assertRaises(ValueError):
                        fitted.predict_proba(held, vectors, predict_batch_size=bad_bs)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "vecs.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"node_id": "n1", "vector": [1.0, 2.0]}) + "\n")
            with self.assertRaises(TypeError):
                load_vectors(path, "n1")
            with self.assertRaises(TypeError):
                load_vectors(path, b"n1")

    def test_predict_proba_chunked_parity(self):
        train, held, vectors = synthetic(n_docs=16, per_doc=6, seed=23)
        for name in ("logreg", "mlp"):
            model = make_model(name, seed=2, **FAST).fit(train, vectors)
            full_probs = model.predict_proba(held, vectors, predict_batch_size=4096)
            chunked_probs = model.predict_proba(held, vectors, predict_batch_size=7)
            self.assertEqual(len(chunked_probs), len(full_probs))
            self.assertEqual(chunked_probs, full_probs)
            self.assertEqual(
                model.predict(held, vectors, predict_batch_size=7),
                model.predict(held, vectors),
            )

    def test_predict_proba_100k_sentence_chunked_scale(self):
        dim = 16
        n_rows = 100_000
        rng = random.Random(29)
        train_rows, train_vecs = [], {}
        for i in range(60):
            node = f"tr{i}"
            label = LABELS[i % len(LABELS)]
            train_rows.append((node, f"doc{i // 10}", label, "slow_layer"))
            v = [rng.gauss(0.0, 0.2) for _ in range(dim)]
            v[LABELS.index(label)] += 2.5
            train_vecs[node] = v

        # Precompute a small pool of deterministic vectors cycled via callable lookup
        # so the 100k stream does not materialize 100k distinct vector lists in RAM.
        pool = [
            [math.sin(k * 0.37 + j * 0.13) for j in range(dim)]
            for k in range(32)
        ]

        def lookup(node_id):
            return pool[int(node_id) & 31]

        for name in ("logreg", "mlp"):
            model = make_model(name, seed=5, epochs=10, hidden=16, batch_size=32).fit(
                train_rows, train_vecs
            )
            row_gen = ((str(i), "doc0", "claim", "slow_layer") for i in range(n_rows))
            t0 = time.perf_counter()
            probs = model.predict_proba(row_gen, lookup, predict_batch_size=4096)
            elapsed = time.perf_counter() - t0
            self.assertEqual(len(probs), n_rows)
            self.assertLess(elapsed, 10.0, f"{name} 100k predict_proba took {elapsed:.3f}s")
            for idx in (0, 1, 4095, 4096, 50_000, n_rows - 1):
                p = probs[idx]
                self.assertEqual(len(p), len(LABELS))
                self.assertAlmostEqual(sum(p), 1.0, places=9)
                self.assertTrue(all(0.0 <= v <= 1.0 for v in p))


if __name__ == "__main__":
    unittest.main()
