"""Tests for LY-01 / PT-05 production serve-bundle FastPath adapter (analysis/bundle_fast_path.py).

Runs in Gate Python (stdlib + numpy only) with zero torch dependency and zero
dependency on the private 1.58 GB weights.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from analysis.bundle_fast_path import (
    D191_MARK_THRESHOLD_OVERRIDES,
    BundleMetadata,
    BundlePrediction,
    apply_mark_thresholds,
    benchmark_bundle_gpu,
    calibrate_role_logits,
    iter_predict_bundle_texts,
    load_bundle_metadata,
    main as bundle_cli_main,
    make_bundle_fast_path_classifier,
    predict_bundle_texts,
)
from analysis.fast_path import DirtyNode, FastPath
from analysis.reconcile_layers import LayerReconciler
from analysis.signal_gates import default_flags
from analysis.signals import Signal
from analysis.visibility import VisibilityPolicy

REPO = Path(__file__).resolve().parents[1]

ROLE_CLASSES = (
    "propose_or_recommend",
    "state_limitation_or_caveat",
    "compare_or_contrast",
    "define_or_classify",
    "describe_method_or_procedure",
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "provide_background_or_context",
    "other",
)

MARKS = (
    "hedged",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "causal_or_explanatory",
    "signposting_or_metadiscourse",
    "states_own_conclusion",
)


def _write_synthetic_bundle(
    root: Path,
    *,
    role_accept_tau: float | None = 0.7301686230853879,
    role_temperature: float = 1.7187544612595582,
    states_own_conclusion_threshold: float = 0.45,
    schema: str = "mv135-production-bundle/1",
) -> Path:
    bundle_dir = root / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": schema,
        "row": "MV-135",
        "roles": list(ROLE_CLASSES[:-1]),
        "role_classes": list(ROLE_CLASSES),
        "marks": list(MARKS),
        "heads": ["role", *MARKS],
        "encoder": {"kind": "hf", "attention": "sdpa", "precision": "bf16"},
        "input": {"max_tokens": 2048, "include_heading_and_para_marks": False},
        "dropout": 0.1,
        "bundle_sha256": "a" * 64,
    }
    calibration = {
        "schema": schema,
        "temperatures": {
            "role": role_temperature,
            "hedged": 1.2365,
            "cites_source": 1.3185,
            "quantified": 1.2373,
            "evaluative": 1.2998,
            "comparative_or_contrastive": 1.2256,
            "causal_or_explanatory": 1.3026,
            "signposting_or_metadiscourse": 1.3884,
            "states_own_conclusion": 1.4230,
        },
        "role_accept_tau": role_accept_tau,
        "mark_thresholds": {
            "hedged": 0.40,
            "cites_source": 0.45,
            "quantified": 0.425,
            "evaluative": 0.375,
            "comparative_or_contrastive": 0.375,
            "causal_or_explanatory": 0.40,
            "signposting_or_metadiscourse": 0.375,
            "states_own_conclusion": states_own_conclusion_threshold,
        },
    }
    (bundle_dir / "bundle_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    (bundle_dir / "calibration.json").write_text(
        json.dumps(calibration), encoding="utf-8"
    )
    return bundle_dir


def _enable_flags(*kinds: str):
    flags = default_flags()
    for k in kinds:
        flags[k] = replace(flags[k], enabled=True)
    return flags


class ZeroTorchImportTest(unittest.TestCase):
    def test_module_loads_without_torch(self):
        code = (
            "import sys; "
            "import analysis.bundle_fast_path as m; "
            "assert 'torch' not in sys.modules, 'torch must not be imported at load time'; "
            "assert 'transformers' not in sys.modules, 'transformers must not be imported at load time'; "
            "assert m.D191_MARK_THRESHOLD_OVERRIDES == {'states_own_conclusion': 0.50}"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_i9_lazy_import_hygiene_excludes_heavy_ml_and_numpy(self):
        code = (
            "import sys; "
            "import analysis.bundle_fast_path as m; "
            "forbidden = {'numpy', 'torch', 'transformers', 'onnxruntime'}; "
            "loaded = sorted(forbidden & set(sys.modules)); "
            "assert not loaded, f'unexpected eager imports: {loaded}'; "
            "assert m.BUNDLE_SCHEMA == 'mv135-production-bundle/1'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class LoadBundleMetadataTest(unittest.TestCase):
    def test_loads_valid_bundle_and_applies_d191_override_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)
            self.assertIsInstance(meta, BundleMetadata)
            self.assertEqual(meta.schema, "mv135-production-bundle/1")
            self.assertEqual(meta.bundle_sha256, "a" * 64)
            self.assertEqual(meta.role_classes, ROLE_CLASSES)
            self.assertEqual(meta.marks, MARKS)
            self.assertAlmostEqual(meta.temperatures["role"], 1.7187544612595582)
            self.assertAlmostEqual(meta.role_accept_tau, 0.7301686230853879)
            self.assertEqual(D191_MARK_THRESHOLD_OVERRIDES, {"states_own_conclusion": 0.50})
            self.assertAlmostEqual(meta.mark_thresholds["states_own_conclusion"], 0.50)
            self.assertAlmostEqual(meta.mark_thresholds["hedged"], 0.40)
            self.assertEqual(dict(meta.applied_overrides), {"states_own_conclusion": 0.50})
            # Immutable mappings
            with self.assertRaises(TypeError):
                meta.mark_thresholds["hedged"] = 0.9  # type: ignore[index]
            with self.assertRaises(TypeError):
                meta.temperatures["role"] = 1.0  # type: ignore[index]

    def test_can_disable_d191_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp), states_own_conclusion_threshold=0.45)
            meta = load_bundle_metadata(bdir, apply_d191_overrides=False)
            self.assertAlmostEqual(meta.mark_thresholds["states_own_conclusion"], 0.45)
            self.assertEqual(dict(meta.applied_overrides), {})

    def test_rejects_wrong_schema_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp), schema="wrong-schema/99")
            with self.assertRaises(ValueError):
                load_bundle_metadata(bdir)

        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            cal_path = bdir / "calibration.json"
            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            del cal["temperatures"]["role"]
            cal_path.write_text(json.dumps(cal), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_bundle_metadata(bdir)

    def test_allows_null_role_accept_tau(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp), role_accept_tau=None)
            meta = load_bundle_metadata(bdir)
            self.assertIsNone(meta.role_accept_tau)


class CalibrateRoleLogitsTest(unittest.TestCase):
    def test_temperature_17188_and_tau_07302_accept_and_abstain(self):
        temp = 1.7188
        tau = 0.7302
        # Strong peak -> accepted
        strong_logits = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0])
        probs, best_idx, conf, accepted = calibrate_role_logits(
            strong_logits, temperature=temp, tau=tau
        )
        self.assertEqual(probs.shape, (9,))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=12)
        self.assertEqual(best_idx, 5)
        self.assertAlmostEqual(conf, float(probs[5]), places=12)
        self.assertGreaterEqual(conf, tau)
        self.assertTrue(accepted)

        # Moderate peak -> softened below tau by T=1.7188 -> abstained
        moderate_logits = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0])
        probs2, best_idx2, conf2, accepted2 = calibrate_role_logits(
            moderate_logits, temperature=temp, tau=tau
        )
        self.assertEqual(best_idx2, 5)
        self.assertLess(conf2, tau)
        self.assertFalse(accepted2)

    def test_null_tau_always_abstains(self):
        logits = np.array([100.0, -100.0, -100.0])
        probs, best_idx, conf, accepted = calibrate_role_logits(
            logits, temperature=1.0, tau=None
        )
        self.assertEqual(best_idx, 0)
        self.assertAlmostEqual(conf, 1.0, places=12)
        self.assertFalse(accepted)

    def test_numerical_stability_with_large_logits(self):
        logits = np.array([1000.0, 999.0, 998.0])
        probs, best_idx, conf, accepted = calibrate_role_logits(
            logits, temperature=1.7188, tau=0.5
        )
        self.assertTrue(np.all(np.isfinite(probs)))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=12)
        self.assertEqual(best_idx, 0)
        self.assertTrue(math.isfinite(conf))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            calibrate_role_logits(np.array([1.0, 2.0]), temperature=0.0, tau=0.5)
        with self.assertRaises(ValueError):
            calibrate_role_logits(np.array([1.0, np.nan]), temperature=1.0, tau=0.5)
        with self.assertRaises(ValueError):
            calibrate_role_logits(np.array([1.0, 2.0]), temperature=1.0, tau=1.5)


class ApplyMarkThresholdsTest(unittest.TestCase):
    def test_scalar_logits_and_two_class_logits(self):
        temps = {"hedged": 1.25, "states_own_conclusion": 1.423}
        thrs = {"hedged": 0.40, "states_own_conclusion": 0.50}
        # Scalar logit: z=0.0 -> p=0.50 -> positive for both (0.50 >= 0.40 and 0.50 >= 0.50)
        res_scalar = apply_mark_thresholds(
            {"hedged": 0.0, "states_own_conclusion": 0.0},
            temperatures=temps,
            thresholds=thrs,
            is_logits=True,
        )
        self.assertAlmostEqual(res_scalar["hedged"]["p"], 0.5, places=12)
        self.assertTrue(res_scalar["hedged"]["positive"])
        self.assertAlmostEqual(res_scalar["hedged"]["threshold"], 0.40)
        self.assertAlmostEqual(res_scalar["states_own_conclusion"]["p"], 0.5, places=12)
        self.assertTrue(res_scalar["states_own_conclusion"]["positive"])
        self.assertAlmostEqual(res_scalar["states_own_conclusion"]["threshold"], 0.50)

        # Two-class logits [no, yes]: [0.2, -0.2] -> p_yes < 0.50 -> negative for states_own_conclusion (0.50)
        # but with T=1.423, diff=-0.4 -> sigmoid(-0.4/1.423) ~= 0.4302 -> positive at 0.40, negative at 0.50
        res_pair = apply_mark_thresholds(
            {"hedged": [0.2, -0.2], "states_own_conclusion": [0.2, -0.2]},
            temperatures=temps,
            thresholds=thrs,
            is_logits=True,
        )
        self.assertTrue(res_pair["hedged"]["positive"])
        self.assertFalse(res_pair["states_own_conclusion"]["positive"])
        self.assertLess(res_pair["states_own_conclusion"]["p"], 0.50)

    def test_probabilities_mode(self):
        temps = {"hedged": 1.0, "states_own_conclusion": 1.0}
        thrs = {"hedged": 0.40, "states_own_conclusion": 0.50}
        res = apply_mark_thresholds(
            {"hedged": 0.42, "states_own_conclusion": 0.48},
            temperatures=temps,
            thresholds=thrs,
            is_logits=False,
        )
        self.assertAlmostEqual(res["hedged"]["p"], 0.42, places=6)
        self.assertTrue(res["hedged"]["positive"])
        self.assertAlmostEqual(res["states_own_conclusion"]["p"], 0.48, places=6)
        self.assertFalse(res["states_own_conclusion"]["positive"])

    def test_two_class_probabilities_with_temperature_scaling(self):
        temps = {"hedged": 1.5}
        thrs = {"hedged": 0.40}
        res = apply_mark_thresholds(
            {"hedged": [0.2, 0.8]},
            temperatures=temps,
            thresholds=thrs,
            is_logits=False,
        )
        # T > 1 softens 0.8 toward 0.5, still well above 0.40
        self.assertGreater(res["hedged"]["p"], 0.5)
        self.assertLess(res["hedged"]["p"], 0.8)
        self.assertTrue(res["hedged"]["positive"])


class FastPathIntegrationTest(unittest.TestCase):
    def _mock_score_fn(self, texts: list[str]) -> dict[str, np.ndarray]:
        n = len(texts)
        role_logits = np.zeros((n, len(ROLE_CLASSES)), dtype=np.float64)
        for i in range(n):
            role_logits[i, i % len(ROLE_CLASSES)] = 5.5
        marks = {m: np.tile(np.array([-1.0, 1.0]), (n, 1)) for m in MARKS}
        return {"role": role_logits, "marks": marks}

    def test_fast_path_respects_i6_default_off_and_emits_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)
            classify_fn = make_bundle_fast_path_classifier(
                self._mock_score_fn,
                metadata=meta,
                method_ref="mv135p-r313/bundle",
                clock=lambda: "2026-12-24T00:00:00Z",
            )

            nodes = [
                DirtyNode(node_id="s0", text="Synthetic sentence zero.", section_id="sec1"),
                DirtyNode(node_id="s1", text="Synthetic sentence one.", section_id="sec1"),
            ]

            # 1. Default flags (I6): move is OFF -> nothing emitted or reconciled
            reconciler_off = LayerReconciler()
            fp_off = FastPath(
                embed_fn=lambda ns: None,
                classify_fn=classify_fn,
                reconciler=reconciler_off,
            )
            res_off = fp_off.on_dirty(nodes)
            self.assertEqual(res_off.emitted, ())
            self.assertEqual(res_off.visible, ())
            self.assertEqual(res_off.reconciled, {})

            # 2. Flag enabled + gate_passed visibility: emits I4-compliant provisional Signals
            reconciler_on = LayerReconciler()
            visibility = VisibilityPolicy.from_rates({"move": 0.05}, gate_passed=True)
            fp_on = FastPath(
                embed_fn=lambda ns: None,
                classify_fn=classify_fn,
                reconciler=reconciler_on,
                flags=_enable_flags("move"),
                visibility=visibility,
            )
            res_on = fp_on.on_dirty(nodes)
            self.assertEqual(len(res_on.emitted), 2)
            self.assertEqual(len(res_on.visible), 2)
            self.assertLess(res_on.elapsed_ms, 100.0)
            for idx, sig in enumerate(res_on.emitted):
                self.assertIsInstance(sig, Signal)
                self.assertEqual(sig.node_id, f"s{idx}")
                self.assertEqual(sig.level, "sentence")
                self.assertEqual(sig.kind, "move")
                self.assertEqual(sig.value, ROLE_CLASSES[idx])
                self.assertEqual(sig.layer, "provisional")
                self.assertEqual(sig.method_ref, "mv135p-r313/bundle")
                self.assertEqual(sig.computed_at, "2026-12-24T00:00:00Z")
                self.assertGreater(sig.confidence, 0.0)
                self.assertLessEqual(sig.confidence, 1.0)

    def test_predict_bundle_texts_returns_structured_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)
            preds = predict_bundle_texts(
                ["First invented sentence.", "Second invented sentence."],
                self._mock_score_fn,
                metadata=meta,
                node_ids=["n0", "n1"],
            )
            self.assertEqual(len(preds), 2)
            self.assertIsInstance(preds[0], BundlePrediction)
            self.assertEqual(preds[0].node_id, "n0")
            self.assertEqual(preds[0].role_label, ROLE_CLASSES[0])
            self.assertTrue(preds[0].role_accepted)
            self.assertAlmostEqual(preds[0].marks["states_own_conclusion"]["threshold"], 0.50)
            self.assertTrue(preds[0].marks["states_own_conclusion"]["positive"])

    def test_empty_nodes_and_sequence_score_fn_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)
            calls: list[list[str]] = []

            def seq_score_fn(texts: list[str]):
                calls.append(texts)
                return [
                    {
                        "role": [0.0] * (len(ROLE_CLASSES) - 1) + [4.0],
                        "marks": {m: [-1.0, 2.0] for m in MARKS},
                    }
                    for _ in texts
                ]

            classify_fn = make_bundle_fast_path_classifier(
                seq_score_fn,
                metadata=meta,
                method_ref="mv135p-r313/bundle",
                clock=lambda: "2026-12-24T00:00:00Z",
            )
            self.assertEqual(classify_fn((), None), ())
            self.assertEqual(calls, [])

            sigs = classify_fn((DirtyNode(node_id="x0", text="Invented text."),), None)
            self.assertEqual(len(sigs), 1)
            self.assertEqual(sigs[0].value, "other")
            self.assertEqual(len(calls), 1)

    def test_extract_batch_logits_rejects_zero_d_mark_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)

            def scalar_mark_score_fn(texts: list[str]):
                role_logits = np.zeros((len(texts), len(ROLE_CLASSES)), dtype=np.float64)
                return {"role": role_logits, "marks": {"hedged": 0.5}}

            with self.assertRaises(ValueError):
                predict_bundle_texts(
                    ["Invented sentence."],
                    scalar_mark_score_fn,
                    metadata=meta,
                )


class ChunkedStreamingTest(unittest.TestCase):
    def _deterministic_score_fn(self, calls: list[int]):
        n_roles = len(ROLE_CLASSES)

        def score_fn(texts: list[str]) -> dict[str, np.ndarray]:
            calls.append(len(texts))
            n = len(texts)
            role_logits = np.zeros((n, n_roles), dtype=np.float64)
            mark_pair = np.zeros((n, 2), dtype=np.float64)
            for i, text in enumerate(texts):
                key = sum(ord(ch) for ch in text)
                role_logits[i, key % n_roles] = 4.5
                role_logits[i, (key + 1) % n_roles] = 1.0
                mark_pair[i, 0] = -0.5 if (key % 2 == 0) else 0.8
                mark_pair[i, 1] = 1.2 if (key % 2 == 0) else -0.4
            marks = {m: mark_pair.copy() for m in MARKS}
            return {"role": role_logits, "marks": marks}

        return score_fn

    def test_iter_and_chunked_predict_parity_and_chunk_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)
            texts = [f"Invented synthetic sentence number {i}." for i in range(11)]
            node_ids = [f"doc_s{i}" for i in range(11)]

            unchunked_calls: list[int] = []
            expected = predict_bundle_texts(
                texts,
                self._deterministic_score_fn(unchunked_calls),
                metadata=meta,
                node_ids=node_ids,
            )
            self.assertEqual(unchunked_calls, [11])

            iter_calls: list[int] = []
            streamed = tuple(
                iter_predict_bundle_texts(
                    (t for t in texts),
                    self._deterministic_score_fn(iter_calls),
                    metadata=meta,
                    node_ids=(nid for nid in node_ids),
                    batch_size=4,
                )
            )
            self.assertEqual(iter_calls, [4, 4, 3])
            self.assertEqual(streamed, expected)

            chunked_calls: list[int] = []
            chunked = predict_bundle_texts(
                texts,
                self._deterministic_score_fn(chunked_calls),
                metadata=meta,
                node_ids=node_ids,
                batch_size=4,
            )
            self.assertEqual(chunked_calls, [4, 4, 3])
            self.assertEqual(chunked, expected)

            # Default node_ids parity when node_ids=None
            expected_default_ids = predict_bundle_texts(
                texts,
                self._deterministic_score_fn([]),
                metadata=meta,
            )
            streamed_default_ids = tuple(
                iter_predict_bundle_texts(
                    (t for t in texts),
                    self._deterministic_score_fn([]),
                    metadata=meta,
                    batch_size=3,
                )
            )
            self.assertEqual(streamed_default_ids, expected_default_ids)
            self.assertEqual([p.node_id for p in streamed_default_ids], [f"node_{i}" for i in range(11)])

    def test_make_bundle_fast_path_classifier_chunked_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)
            nodes = tuple(
                DirtyNode(node_id=f"s{i}", text=f"Synthetic line {i}.", section_id="sec0")
                for i in range(9)
            )
            fixed_clock = lambda: "2026-12-28T00:00:00Z"

            single_calls: list[int] = []
            clf_single = make_bundle_fast_path_classifier(
                self._deterministic_score_fn(single_calls),
                metadata=meta,
                method_ref="mv135p-r313/bundle",
                clock=fixed_clock,
            )
            sigs_single = clf_single(nodes, None)
            self.assertEqual(single_calls, [9])

            chunk_calls: list[int] = []
            clf_chunked = make_bundle_fast_path_classifier(
                self._deterministic_score_fn(chunk_calls),
                metadata=meta,
                method_ref="mv135p-r313/bundle",
                clock=fixed_clock,
                batch_size=4,
            )
            sigs_chunked = clf_chunked(nodes, None)
            self.assertEqual(chunk_calls, [4, 4, 1])
            self.assertEqual(sigs_chunked, sigs_single)

            with self.assertRaises(ValueError):
                make_bundle_fast_path_classifier(
                    self._deterministic_score_fn([]),
                    metadata=meta,
                    method_ref="mv135p-r313/bundle",
                    batch_size=0,
                )
            with self.assertRaises(ValueError):
                make_bundle_fast_path_classifier(
                    self._deterministic_score_fn([]),
                    metadata=meta,
                    method_ref="mv135p-r313/bundle",
                    batch_size=True,
                )

    def test_iter_and_predict_input_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)
            score_fn = self._deterministic_score_fn([])

            for bad_bs in (0, -1, True, False, 1.5, "4"):
                with self.assertRaises(ValueError):
                    iter_predict_bundle_texts(["a"], score_fn, metadata=meta, batch_size=bad_bs)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    predict_bundle_texts(["a"], score_fn, metadata=meta, batch_size=bad_bs)  # type: ignore[arg-type]

            for bad_texts in ("bare string", b"bare bytes", ""):
                with self.assertRaises(TypeError):
                    iter_predict_bundle_texts(bad_texts, score_fn, metadata=meta)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    predict_bundle_texts(bad_texts, score_fn, metadata=meta)  # type: ignore[arg-type]

            for bad_ids in ("s0", b"s0", ""):
                with self.assertRaises(TypeError):
                    iter_predict_bundle_texts(["a"], score_fn, metadata=meta, node_ids=bad_ids)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    predict_bundle_texts(["a"], score_fn, metadata=meta, node_ids=bad_ids)  # type: ignore[arg-type]

            # Length mismatch on sized sequences and on streaming generators (shorter & longer)
            with self.assertRaises(ValueError):
                list(iter_predict_bundle_texts(["a", "b"], score_fn, metadata=meta, node_ids=["n0"], batch_size=2))
            with self.assertRaises(ValueError):
                list(iter_predict_bundle_texts((x for x in ["a", "b", "c"]), score_fn, metadata=meta, node_ids=(x for x in ["n0", "n1"]), batch_size=2))
            with self.assertRaises(ValueError):
                list(iter_predict_bundle_texts((x for x in ["a", "b"]), score_fn, metadata=meta, node_ids=(x for x in ["n0", "n1", "n2"]), batch_size=2))

    def test_streaming_10k_sentences_bounded_batch_and_wall_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            meta = load_bundle_metadata(bdir)
            total_n = 10_000
            batch_size = 512
            max_seen_batch = 0
            n_roles = len(ROLE_CLASSES)

            def fast_score_fn(texts: list[str]) -> dict[str, np.ndarray]:
                nonlocal max_seen_batch
                n = len(texts)
                if n > max_seen_batch:
                    max_seen_batch = n
                idx = np.arange(n, dtype=np.int64) % n_roles
                role_logits = np.zeros((n, n_roles), dtype=np.float64)
                role_logits[np.arange(n), idx] = 5.0
                return {"role": role_logits}

            t0 = time.perf_counter()
            count = 0
            last_id = ""
            text_gen = (f"Synthetic streaming item {i}." for i in range(total_n))
            for pred in iter_predict_bundle_texts(
                text_gen,
                fast_score_fn,
                metadata=meta,
                batch_size=batch_size,
            ):
                count += 1
                last_id = pred.node_id
            elapsed = time.perf_counter() - t0

            self.assertEqual(count, total_n)
            self.assertEqual(last_id, f"node_{total_n - 1}")
            self.assertLessEqual(max_seen_batch, batch_size)
            self.assertGreater(max_seen_batch, 0)
            self.assertLess(elapsed, 10.0, msg=f"10k streaming took {elapsed:.2f}s >= 10s")


class BenchmarkPathGuardTest(unittest.TestCase):
    def test_refuses_tracked_repo_output_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = _write_synthetic_bundle(Path(tmp))
            tracked_path = REPO / "analysis" / "should_never_be_written.json"
            with self.assertRaises(ValueError):
                benchmark_bundle_gpu(bdir, tracked_path)
            self.assertFalse(tracked_path.exists())

            root_path = REPO / "bench_live.json"
            with self.assertRaises(ValueError):
                benchmark_bundle_gpu(bdir, root_path)
            self.assertFalse(root_path.exists())

            rc = bundle_cli_main(["bench", "--bundle", str(bdir), "--out", str(root_path)])
            self.assertEqual(rc, 2)
            self.assertFalse(root_path.exists())


if __name__ == "__main__":
    unittest.main()
