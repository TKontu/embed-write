"""PT-04 tests; all probabilities, vectors and labels are LLM-built synthetic fixtures."""

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest

from analysis.calibration import (IsotonicCalibration, TemperatureScaling, ece, load_calibrator,
                                  make_calibrator, reliability, save_calibrator, split_held_out)
from analysis.label_store import CandidateLabelStore
from tests.test_classifier_head import LABELS, vector_for

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    return [v / sum(e) for v in e]


def _sample(p, rng):
    r, acc = rng.random(), 0.0
    for i, v in enumerate(p):
        acc += v
        if r < acc:
            return i
    return len(p) - 1


def synthetic(n=4000, sharpen=3.0, seed=7):
    """Labels drawn from true probs; reported probs are sharpened (over-confident) if sharpen>1."""
    rng = random.Random(seed)
    probs, labels = [], []
    for _ in range(n):
        logits = [rng.gauss(0.0, 1.0) for _ in range(3)]
        labels.append(_sample(_softmax(logits), rng))
        probs.append(_softmax([v * sharpen for v in logits]))
    return probs, labels


class CalibrationTest(unittest.TestCase):
    def test_temperature_fits_above_one_and_lowers_ece(self):
        probs, labels = synthetic()
        cal = TemperatureScaling().fit(probs, labels)
        self.assertGreater(cal.temperature, 1.0)
        self.assertAlmostEqual(cal.temperature, 3.0, delta=0.5)
        self.assertLess(ece(cal.apply(probs), labels), ece(probs, labels) / 2)

    def test_isotonic_lowers_ece(self):
        probs, labels = synthetic()
        fit_p, fit_y = probs[:2000], labels[:2000]
        test_p, test_y = synthetic(seed=8)
        cal = make_calibrator("isotonic").fit(fit_p, fit_y)
        after = cal.apply(test_p)
        self.assertLess(ece(after, test_y), ece(test_p, test_y) / 2)
        for p in after:
            self.assertAlmostEqual(sum(p), 1.0, places=9)

    def test_calibrated_data_ece_near_zero_and_bins_sum(self):
        probs, labels = synthetic(n=20000, sharpen=1.0, seed=3)
        self.assertLess(ece(probs, labels), 0.02)
        table = reliability(probs, labels, bins=15)
        self.assertEqual(len(table), 15)
        self.assertEqual(sum(b["count"] for b in table), 20000)

    def test_deterministic(self):
        probs, labels = synthetic()
        for method in ("temperature", "isotonic"):
            a = make_calibrator(method).fit(probs, labels).to_dict()
            b = make_calibrator(method).fit(probs, labels).to_dict()
            self.assertEqual(a, b)
        rows = [(f"n{i}", f"doc{i % 9}", "claim", "x") for i in range(30)]
        self.assertEqual(split_held_out(rows, 4), split_held_out(rows, 4))

    def test_save_load_round_trip(self):
        probs, labels = synthetic(n=500)
        with tempfile.TemporaryDirectory() as tmp:
            for method in ("temperature", "isotonic"):
                cal = make_calibrator(method).fit(probs, labels)
                path = os.path.join(tmp, f"{method}.json")
                save_calibrator(cal, path)
                loaded = load_calibrator(path)
                self.assertIsInstance(loaded, type(cal))
                self.assertEqual(loaded.apply(probs[:20]), cal.apply(probs[:20]))

    def test_unknown_method_and_unseen_label(self):
        with self.assertRaises(ValueError):
            make_calibrator("platt")
        # None marks a held-out label the model never saw: skipped by NLL, incorrect in ECE.
        cal = TemperatureScaling().fit([[0.9, 0.1], [0.8, 0.2]], [0, None])
        self.assertGreater(cal.temperature, 0.0)
        self.assertEqual(reliability([[0.9, 0.1]], [None], bins=2)[1]["accuracy"], 0.0)
        IsotonicCalibration().fit([[0.9, 0.1]], [None])

    def test_isotonic_validation_and_bisect_edge_cases(self):
        # Unfitted calibrator raises ValueError on _map and apply.
        empty = IsotonicCalibration()
        with self.assertRaises(ValueError):
            empty._map(0.5)
        with self.assertRaises(ValueError):
            empty.apply([[0.7, 0.3]])

        # Mismatched lengths, non-monotonic xs, non-finite or bool values rejected.
        bad_init_cases = [
            ([0.1, 0.5], [0.2]),
            ([0.1], None),
            (None, [0.2]),
            ([0.5, 0.2], [0.3, 0.7]),
            ([0.1, float("nan")], [0.2, 0.8]),
            ([0.1, 0.5], [0.2, float("inf")]),
            ([0.1, float("-inf")], [0.2, 0.8]),
            ([True, 0.5], [0.2, 0.8]),
            ([0.1, 0.5], [False, 0.8]),
        ]
        for xs, ys in bad_init_cases:
            with self.subTest(xs=xs, ys=ys), self.assertRaises(ValueError):
                IsotonicCalibration(xs, ys)
            with self.subTest(from_dict=(xs, ys)), self.assertRaises(ValueError):
                IsotonicCalibration.from_dict({"xs": xs, "ys": ys})

        # Duplicate xs safety and exact boundary clamping.
        dup = IsotonicCalibration([0.1, 0.5, 0.5, 0.9], [0.2, 0.4, 0.6, 0.8])
        self.assertEqual(dup._map(0.0), 0.2)
        self.assertEqual(dup._map(0.1), 0.2)
        self.assertAlmostEqual(dup._map(0.3), 0.3, places=12)
        self.assertAlmostEqual(dup._map(0.5), 0.4, places=12)
        self.assertAlmostEqual(dup._map(0.7), 0.7, places=12)
        self.assertEqual(dup._map(0.9), 0.8)
        self.assertEqual(dup._map(1.0), 0.8)

        # Single-point calibrator clamps everywhere.
        single = IsotonicCalibration([0.5], [0.6])
        self.assertEqual(single._map(0.0), 0.6)
        self.assertEqual(single._map(0.5), 0.6)
        self.assertEqual(single._map(1.0), 0.6)

    def test_temperature_validation(self):
        for bad in (0, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "1.0"):
            with self.subTest(temperature=bad), self.assertRaises(ValueError):
                TemperatureScaling(bad)
            with self.subTest(from_dict=bad), self.assertRaises(ValueError):
                TemperatureScaling.from_dict({"temperature": bad})

    def test_100k_example_scale_under_10s(self):
        n = 100_000
        rng = random.Random(100_000)
        # Build 100k deterministic over-confident 3-class probabilities and binary-consistent labels.
        probs = []
        labels = []
        for i in range(n):
            # Deterministic confidence in [0.4, 0.98], true accuracy slightly lower (~0.85 * conf).
            top_c = 0.4 + 0.58 * ((i * 2654435761 % 10000) / 10000.0)
            rem = (1.0 - top_c) * 0.5
            probs.append([top_c, rem, rem])
            labels.append(0 if rng.random() < (0.85 * top_c) else 1)

        t0 = time.perf_counter()
        iso = IsotonicCalibration().fit(probs, labels)
        iso_after = iso.apply(probs)
        iso_ece_before = ece(probs, labels, bins=10)
        iso_ece_after = ece(iso_after, labels, bins=10)
        temp = TemperatureScaling(1.5)
        temp_after = temp.apply(probs)
        temp_table = reliability(temp_after, labels, bins=10)
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 10.0, f"100k scale test took {elapsed:.3f}s (>= 10s)")
        self.assertLess(iso_ece_after, iso_ece_before)
        self.assertEqual(sum(b["count"] for b in temp_table), n)
        # Monotonicity invariant on fitted isotonic calibrator.
        self.assertEqual(len(iso.xs), len(iso.ys))
        self.assertGreater(len(iso.xs), 0)
        for i in range(1, len(iso.xs)):
            self.assertGreaterEqual(iso.xs[i], iso.xs[i - 1])
            self.assertGreaterEqual(iso.ys[i], iso.ys[i - 1])
        # Probability simplex invariant on a sample of calibrated outputs.
        for p in (iso_after[0], iso_after[n // 2], iso_after[-1], temp_after[0], temp_after[-1]):
            self.assertAlmostEqual(sum(p), 1.0, places=9)

    def test_cli_end_to_end(self):
        rng = random.Random(5)
        with tempfile.TemporaryDirectory() as tmp:
            labels = os.path.join(tmp, "labels.jsonl")
            docs = os.path.join(tmp, "docs.jsonl")
            vecs = os.path.join(tmp, "vectors.jsonl")
            model = os.path.join(tmp, "model.json")
            cal = os.path.join(tmp, "cal.json")
            store = CandidateLabelStore(labels)
            with open(docs, "w") as dfh, open(vecs, "w") as vfh:
                for d in range(30):
                    for s in range(3):
                        node, label = f"d{d}-s{s}", LABELS[s]
                        store.append(node, label, "m1", 1)
                        dfh.write(json.dumps({"node_id": node, "document_id": f"doc{d}"}) + "\n")
                        vfh.write(json.dumps({"node_id": node,
                                              "vector": vector_for(label, rng)}) + "\n")
            common = ["--labels", labels, "--documents", docs, "--vectors", vecs,
                      "--seed", "1", "--held-out", "0.4"]
            subprocess.run([sys.executable, "-m", "analysis.classifier_head", *common,
                            "--out", model], cwd=ROOT, capture_output=True, check=True)
            for method in ("temperature", "isotonic"):
                proc = subprocess.run(
                    [sys.executable, "-m", "analysis.calibration", "--model", model, *common,
                     "--method", method, "--bins", "5", "--out", cal],
                    cwd=ROOT, capture_output=True, text=True, check=True)
                report = json.loads(proc.stdout)
                self.assertIn("ece_before", report)
                self.assertIn("ece_after", report)
                self.assertEqual(len(report["reliability_before"]), 5)
                self.assertEqual(sum(b["count"] for b in report["reliability_after"]),
                                 report["report"]["examples"])
                self.assertGreater(report["report"]["documents"], 0)
                self.assertIn("shared_split", report)
                self.assertEqual(load_calibrator(cal).method, method)


if __name__ == "__main__":
    unittest.main()
