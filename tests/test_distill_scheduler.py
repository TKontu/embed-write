"""Unit tests for DS-03/DS-04 scheduled distillation runner (D-170, D-191).

Offline, stdlib + numpy + onnxruntime tests using synthetic embeddings and
LLM-built consensus labels only (zero private corpus data, zero network calls).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
from pathlib import Path

from analysis.classifier_head import make_model
from analysis.disagreement_monitor import DisagreementMonitor
from analysis.distill_scheduler import (
    DistillConfig,
    DistillRunRecord,
    _iter_candidates,
    _lookup_vector,
    _resolve_d170_winners,
    main as cli_main,
    run_distillation_cycle,
)
from analysis.label_store import CandidateLabelStore
from analysis.onnx_export import OnnxClassifier, export_onnx
from analysis.signals import BANNED_WORDS, Signal
from service.vectors import CrossLevelError, Level, LevelVector


def _signal(
    layer: str,
    *,
    node_id: str = "s1",
    level: str = "sentence",
    kind: str = "move",
    value: object = "claim",
    confidence: float = 0.85,
) -> Signal:
    return Signal(
        node_id=node_id,
        level=level,
        kind=kind,
        value=value,
        confidence=confidence,
        method_ref="synthetic-test",
        layer=layer,
        computed_at="2026-12-24T00:00:00Z",
    )


def _walk_strings(obj: object) -> list[str]:
    strings: list[str] = []
    if isinstance(obj, str):
        strings.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            strings.extend(_walk_strings(k))
            strings.extend(_walk_strings(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            strings.extend(_walk_strings(item))
    return strings


def _synthetic_dataset(n_docs: int = 20):
    """Build a linearly separable synthetic 3-class dataset across n_docs documents.

    Each document has 3 sentences (one per class: claim, evidence, method)
    with clean, well-separated 4-D embeddings.
    """
    class_vectors = {
        "claim": [3.0, -1.0, -1.0, 0.2],
        "evidence": [-1.0, 3.0, -1.0, -0.2],
        "method": [-1.0, -1.0, 3.0, 0.1],
    }
    labels_order = ("claim", "evidence", "method")
    document_of: dict[str, str] = {}
    vectors: dict[str, list[float]] = {}
    candidates: list[dict[str, object]] = []
    ts = 100.0
    for d in range(n_docs):
        doc_id = f"doc-{d:03d}"
        for idx, label in enumerate(labels_order):
            node_id = f"{doc_id}-s{idx}"
            document_of[node_id] = doc_id
            base = class_vectors[label]
            # Small deterministic per-document offset that preserves separability.
            offset = ((d % 5) - 2) * 0.05
            vectors[node_id] = [base[0] + offset, base[1] - offset, base[2], base[3]]
            candidates.append(
                {
                    "node_id": node_id,
                    "label": label,
                    "source": "llm_consensus",
                    "model_version": "consensus-synthetic-v1",
                    "timestamp": ts,
                }
            )
            ts += 1.0
    return candidates, document_of, vectors


class DistillSchedulerTests(unittest.TestCase):
    def test_full_cycle_llm_consensus_only_adopts_and_exports_verified_onnx(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=20)
        cfg = DistillConfig(
            retrain_id="distill-consensus-001",
            model_type="logreg",
            seed=0,
            held_out_fraction=0.25,
            min_reference_samples=3,
            max_f1_drop=0.0,
            calibrate_temperature=True,
            export_onnx_on_adopt=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            record = run_distillation_cycle(
                config=cfg,
                candidates=candidates,
                document_of=document_of,
                vectors=vectors,
                baseline_model=None,
                out_dir=out_dir,
            )

            self.assertIsInstance(record, DistillRunRecord)
            self.assertTrue(record.adopted)
            self.assertEqual(record.retrain_id, "distill-consensus-001")
            self.assertEqual(record.reference_provenance, "llm_built")
            self.assertEqual(record.expert_count, 0)
            self.assertGreaterEqual(record.consensus_count, 3)
            self.assertEqual(record.evaluated_count, record.consensus_count)
            self.assertAlmostEqual(record.baseline_macro_f1, 0.0)
            self.assertAlmostEqual(record.candidate_macro_f1, 1.0)
            self.assertAlmostEqual(record.f1_delta, 1.0)
            self.assertGreater(record.train_examples, 0)
            self.assertGreater(record.held_out_examples, 0)
            self.assertGreater(record.train_documents, 0)
            self.assertGreater(record.held_out_documents, 0)

            # ONNX exported and sha256 matches file bytes
            self.assertIsNotNone(record.onnx_path)
            onnx_file = Path(record.onnx_path)  # type: ignore[arg-type]
            self.assertTrue(onnx_file.is_file())
            expected_sha = hashlib.sha256(onnx_file.read_bytes()).hexdigest()
            self.assertEqual(record.onnx_sha256, expected_sha)

            # Exported ONNX loads cleanly in OnnxClassifier and predicts accurately
            clf = OnnxClassifier.load(onnx_file, intra_op_num_threads=1)
            self.assertEqual(clf.kind, "logreg")
            self.assertEqual(clf.calibrator_method, "temperature")
            sample_nodes = [c["node_id"] for c in candidates[:6]]
            expected_labels = [c["label"] for c in candidates[:6]]
            preds = clf.predict([vectors[n] for n in sample_nodes], level="sentence")
            self.assertEqual(preds, expected_labels)

            # Atomic JSON run record written to out_dir
            json_file = out_dir / "distill-consensus-001.json"
            self.assertTrue(json_file.is_file())
            saved = json.loads(json_file.read_text(encoding="utf-8"))
            self.assertEqual(saved, record.to_payload())

    def test_mixed_expert_and_llm_consensus_precedence_and_provenance(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=20)
        # Add an expert override on one node in every doc (same label as consensus for
        # train consistency, plus an earlier slow_layer noise record on the same node
        # to verify expert > llm_consensus > slow_layer).
        extra = [
            {
                "node_id": "doc-000-s0",
                "label": "method",
                "source": "slow_layer",
                "model_version": "slow-v1",
                "timestamp": 9999.0,
            },
            {
                "node_id": "doc-000-s0",
                "label": "claim",
                "source": "expert",
                "timestamp": 1.0,
            },
        ]
        # Also ensure at least one held-out node has an expert record by overriding
        # one sentence in several documents.
        for d in range(0, 20, 4):
            extra.append(
                {
                    "node_id": f"doc-{d:03d}-s0",
                    "label": "claim",
                    "source": "expert",
                    "timestamp": 5.0,
                }
            )
            # Also add a conflicting consensus record with higher timestamp that must lose to expert.
            extra.append(
                {
                    "node_id": f"doc-{d:03d}-s0",
                    "label": "evidence",
                    "source": "llm_consensus",
                    "model_version": "consensus-synthetic-v2",
                    "timestamp": 5000.0,
                }
            )

        cfg = DistillConfig(
            retrain_id="distill-mixed-001",
            model_type="mlp",
            seed=1,
            held_out_fraction=0.3,
            min_reference_samples=3,
            hidden_size=8,
            epochs=120,
        )
        with tempfile.TemporaryDirectory() as tmp:
            record = run_distillation_cycle(
                config=cfg,
                candidates=candidates + extra,
                document_of=document_of,
                vectors=vectors,
                out_dir=tmp,
            )
            self.assertTrue(record.adopted)
            self.assertEqual(record.reference_provenance, "mixed_llm_built")
            self.assertGreater(record.expert_count, 0)
            self.assertGreater(record.consensus_count, 0)
            self.assertEqual(
                record.evaluated_count,
                record.expert_count + record.consensus_count,
            )
            self.assertAlmostEqual(record.candidate_macro_f1, 1.0)
            self.assertIsNotNone(record.onnx_path)
            clf = OnnxClassifier.load(record.onnx_path)  # type: ignore[arg-type]
            self.assertEqual(clf.kind, "mlp")

    def test_regression_rejection_writes_no_onnx_and_preserves_existing_model(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=20)
        # Train a strong baseline on the clean dataset first.
        train_rows = [
            (str(c["node_id"]), document_of[str(c["node_id"])], str(c["label"]), "llm_consensus")
            for c in candidates
        ]
        strong_pt02 = make_model("logreg", seed=0, epochs=200, learning_rate=0.5).fit(
            train_rows, vectors
        )

        # Now corrupt training vectors/labels? Better: build a dataset where training docs
        # have inverted labels so the newly trained candidate performs badly on held-out
        # while the strong baseline gets macro-F1 == 1.0 on held-out.
        # Identify which docs land in train vs held-out for seed=0, held_out_fraction=0.25.
        from analysis.training_set import build_training_set

        split = build_training_set(
            [
                {
                    "node_id": c["node_id"],
                    "label": c["label"],
                    "source": "slow_layer",
                    "model_version": "tmp",
                    "timestamp": c["timestamp"],
                }
                for c in candidates
            ],
            document_of,
            held_out_fraction=0.25,
            seed=0,
        )
        train_node_ids = {row[0] for row in split["train"]}
        rotate = {"claim": "evidence", "evidence": "method", "method": "claim"}
        corrupted_candidates = []
        for c in candidates:
            item = dict(c)
            if item["node_id"] in train_node_ids:
                item["label"] = rotate[str(item["label"])]
            corrupted_candidates.append(item)

        before_mon = DisagreementMonitor(window_size=20, clock=lambda: 1.0)
        before_mon.observe(
            _signal("provisional", node_id="s1", value="claim"),
            _signal("confirmed", node_id="s1", value="evidence"),
            "h1",
        )
        after_mon = DisagreementMonitor(window_size=20, clock=lambda: 2.0)
        after_mon.observe(
            _signal("provisional", node_id="s1", value="claim"),
            _signal("confirmed", node_id="s1", value="claim"),
            "h1",
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            active_onnx = out_dir / "active.onnx"
            export_onnx(strong_pt02, active_onnx)
            active_bytes_before = active_onnx.read_bytes()
            baseline_clf = OnnxClassifier.load(active_onnx)

            cfg = DistillConfig(
                retrain_id="distill-regress-001",
                model_type="logreg",
                seed=0,
                held_out_fraction=0.25,
                min_reference_samples=3,
                max_f1_drop=0.0,
            )
            record = run_distillation_cycle(
                config=cfg,
                candidates=corrupted_candidates,
                document_of=document_of,
                vectors=vectors,
                baseline_model=baseline_clf,
                out_dir=out_dir,
                before_monitor=before_mon,
                after_monitor=after_mon,
            )

            self.assertFalse(record.adopted)
            self.assertLess(record.f1_delta, 0.0)
            self.assertAlmostEqual(record.baseline_macro_f1, 1.0)
            self.assertLess(record.candidate_macro_f1, 1.0)
            self.assertIsNone(record.onnx_path)
            self.assertIsNone(record.onnx_sha256)
            # Candidate ONNX was NOT written
            self.assertFalse((out_dir / "distill-regress-001.onnx").exists())
            # Existing active ONNX is completely untouched
            self.assertEqual(active_onnx.read_bytes(), active_bytes_before)
            # DriftReport emitted with adopted == False
            self.assertEqual(record.drift_report["retrain_id"], "distill-regress-001")
            self.assertFalse(record.drift_report["adopted"])
            self.assertAlmostEqual(record.drift_report["kinds"]["move"]["delta"], -1.0)
            # JSON run record still written atomically
            self.assertTrue((out_dir / "distill-regress-001.json").is_file())

    def test_insufficient_reference_samples_rejected_cleanly(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=10)
        cfg = DistillConfig(
            retrain_id="distill-insufficient-001",
            seed=0,
            held_out_fraction=0.2,
            min_reference_samples=500,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            record = run_distillation_cycle(
                config=cfg,
                candidates=candidates,
                document_of=document_of,
                vectors=vectors,
                out_dir=out_dir,
            )
            self.assertFalse(record.adopted)
            self.assertEqual(record.evaluated_count, 0)
            self.assertIsNone(record.onnx_path)
            self.assertIsNone(record.onnx_sha256)
            self.assertFalse((out_dir / "distill-insufficient-001.onnx").exists())
            self.assertIn("insufficient reference labels", record.reason)

    def test_drift_report_and_run_record_payload_are_i8_clean(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=16)
        before_mon = DisagreementMonitor(window_size=20, clock=lambda: 1.0)
        # 2 disagreements out of 4 -> 0.5
        before_mon.observe(_signal("provisional", node_id="s1", value="claim"), _signal("confirmed", node_id="s1", value="claim"), "h1")
        before_mon.observe(_signal("provisional", node_id="s2", value="claim"), _signal("confirmed", node_id="s2", value="evidence"), "h2")
        before_mon.observe(_signal("provisional", node_id="s3", value="method"), _signal("confirmed", node_id="s3", value="method"), "h3")
        before_mon.observe(_signal("provisional", node_id="s4", value="claim"), _signal("confirmed", node_id="s4", value="method"), "h4")

        after_mon = DisagreementMonitor(window_size=20, clock=lambda: 2.0)
        # 1 disagreement out of 4 -> 0.25
        after_mon.observe(_signal("provisional", node_id="s1", value="claim"), _signal("confirmed", node_id="s1", value="claim"), "h1")
        after_mon.observe(_signal("provisional", node_id="s2", value="evidence"), _signal("confirmed", node_id="s2", value="evidence"), "h2")
        after_mon.observe(_signal("provisional", node_id="s3", value="method"), _signal("confirmed", node_id="s3", value="method"), "h3")
        after_mon.observe(_signal("provisional", node_id="s4", value="claim"), _signal("confirmed", node_id="s4", value="method"), "h4")

        cfg = DistillConfig(retrain_id="distill-i8-001", seed=0, held_out_fraction=0.25)
        record = run_distillation_cycle(
            config=cfg,
            candidates=candidates,
            document_of=document_of,
            vectors=vectors,
            before_monitor=before_mon,
            after_monitor=after_mon,
        )
        payload = record.to_payload()
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)

        # Verify drift delta accurately captured
        move_drift = payload["drift_report"]["kinds"]["move"]
        self.assertAlmostEqual(move_drift["before_rate"], 0.5)
        self.assertAlmostEqual(move_drift["after_rate"], 0.25)
        self.assertAlmostEqual(move_drift["delta"], -0.25)

        # Strict I8 check: no banned words anywhere in payload keys or string values
        for text in _walk_strings(payload):
            lowered = text.lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(
                    banned,
                    lowered,
                    msg=f"I8 violation: banned word {banned!r} found in {text!r}",
                )

    def test_streams_from_candidate_label_store_and_additional_candidates(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=16)
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "labels.jsonl"
            store = CandidateLabelStore(str(store_path))
            # Put slow_layer records into CandidateLabelStore; consensus records via candidates
            for c in candidates:
                store.append(
                    str(c["node_id"]),
                    "claim",  # noisy slow_layer label that must lose to llm_consensus
                    "slow-v1",
                    10.0,
                )
            cfg = DistillConfig(retrain_id="distill-store-001", seed=0, held_out_fraction=0.25)
            record = run_distillation_cycle(
                config=cfg,
                label_store=store,
                candidates=candidates,
                document_of=document_of,
                vectors=vectors,
            )
            self.assertTrue(record.adopted)
            self.assertEqual(record.reference_provenance, "llm_built")
            self.assertAlmostEqual(record.candidate_macro_f1, 1.0)

    def test_cli_round_trip_in_temp_dir_and_refuses_tracked_repo_path(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=20)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels_path = root / "labels.jsonl"
            docs_path = root / "documents.jsonl"
            vecs_path = root / "vectors.jsonl"
            out_dir = root / "distill_out"

            with labels_path.open("w", encoding="utf-8") as fh:
                for c in candidates:
                    fh.write(json.dumps(c) + "\n")
            with docs_path.open("w", encoding="utf-8") as fh:
                for node_id, doc_id in document_of.items():
                    fh.write(json.dumps({"node_id": node_id, "document_id": doc_id}) + "\n")
            with vecs_path.open("w", encoding="utf-8") as fh:
                for node_id, vec in vectors.items():
                    fh.write(json.dumps({"node_id": node_id, "vector": vec}) + "\n")

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                rc = cli_main(
                    [
                        "--labels",
                        str(labels_path),
                        "--documents",
                        str(docs_path),
                        "--vectors",
                        str(vecs_path),
                        "--out",
                        str(out_dir),
                        "--retrain-id",
                        "cli-run-001",
                        "--model",
                        "logreg",
                        "--seed",
                        "0",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertTrue(payload["adopted"])
            self.assertEqual(payload["retrain_id"], "cli-run-001")
            self.assertEqual(payload["reference_provenance"], "llm_built")
            self.assertTrue((out_dir / "cli-run-001.onnx").is_file())
            self.assertTrue((out_dir / "cli-run-001.json").is_file())

            # Re-run CLI with the exported ONNX as --baseline-model
            stdout_buf2 = io.StringIO()
            with redirect_stdout(stdout_buf2):
                rc2 = cli_main(
                    [
                        "--labels",
                        str(labels_path),
                        "--documents",
                        str(docs_path),
                        "--vectors",
                        str(vecs_path),
                        "--out",
                        str(out_dir),
                        "--baseline-model",
                        str(out_dir / "cli-run-001.onnx"),
                        "--retrain-id",
                        "cli-run-002",
                        "--model",
                        "logreg",
                        "--seed",
                        "0",
                    ]
                )
            self.assertEqual(rc2, 0)
            payload2 = json.loads(stdout_buf2.getvalue())
            self.assertTrue(payload2["adopted"])
            self.assertAlmostEqual(payload2["f1_delta"], 0.0)

            # CLI refuses tracked repo paths outside output/
            repo_analysis_dir = Path(__file__).resolve().parent.parent / "analysis"
            stderr_buf = io.StringIO()
            with redirect_stderr(stderr_buf):
                rc_bad = cli_main(
                    [
                        "--labels",
                        str(labels_path),
                        "--documents",
                        str(docs_path),
                        "--vectors",
                        str(vecs_path),
                        "--out",
                        str(repo_analysis_dir),
                        "--retrain-id",
                        "cli-bad-path",
                    ]
                )
            self.assertNotEqual(rc_bad, 0)
            self.assertFalse((repo_analysis_dir / "cli-bad-path.json").exists())
            self.assertFalse((repo_analysis_dir / "cli-bad-path.onnx").exists())

    def test_config_and_record_are_frozen_and_validated(self) -> None:
        cfg = DistillConfig(retrain_id="r1")
        with self.assertRaises(FrozenInstanceError):
            cfg.retrain_id = "r2"  # type: ignore[misc]

        with self.assertRaises(ValueError):
            DistillConfig(retrain_id="")
        with self.assertRaises(ValueError):
            DistillConfig(retrain_id="../escape")
        with self.assertRaises(ValueError):
            DistillConfig(retrain_id="r1", model_type="svm")
        with self.assertRaises(ValueError):
            DistillConfig(retrain_id="r1", min_reference_samples=0)
        with self.assertRaises(ValueError):
            DistillConfig(retrain_id="r1", max_f1_drop=-0.1)

    def test_empty_training_split_rejected_cleanly_and_record_is_frozen(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=6)
        cfg = DistillConfig(
            retrain_id="distill-empty-train",
            seed=0,
            held_out_fraction=1.0,
            min_reference_samples=1,
        )
        record = run_distillation_cycle(
            config=cfg,
            candidates=candidates,
            document_of=document_of,
            vectors=vectors,
        )
        self.assertFalse(record.adopted)
        self.assertEqual(record.train_examples, 0)
        self.assertGreater(record.held_out_examples, 0)
        self.assertEqual(record.reference_provenance, "llm_built")
        self.assertIsNone(record.onnx_path)
        with self.assertRaises(FrozenInstanceError):
            record.adopted = True  # type: ignore[misc]

    def test_max_f1_drop_tolerance_and_pt02_baseline_model(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=20)
        train_rows = [
            (str(c["node_id"]), document_of[str(c["node_id"])], str(c["label"]), "llm_consensus")
            for c in candidates
        ]
        strong_pt02 = make_model("logreg", seed=0, epochs=200, learning_rate=0.5).fit(
            train_rows, vectors
        )
        # Same dataset -> candidate matches strong PT-02 baseline (f1_delta == 0.0).
        cfg = DistillConfig(
            retrain_id="distill-pt02-baseline",
            seed=0,
            held_out_fraction=0.25,
            min_reference_samples=3,
            max_f1_drop=0.05,
        )
        record = run_distillation_cycle(
            config=cfg,
            candidates=candidates,
            document_of=document_of,
            vectors=vectors,
            baseline_model=strong_pt02,
        )
        self.assertTrue(record.adopted)
        self.assertAlmostEqual(record.f1_delta, 0.0)

    def test_bare_string_or_bytes_candidates_rejected(self) -> None:
        _, document_of, vectors = _synthetic_dataset(n_docs=4)
        cfg = DistillConfig(retrain_id="distill-bad-candidates")
        for bad in ("bad", b"bad", bytearray(b"bad")):
            with self.subTest(bad_type=type(bad).__name__):
                with self.assertRaises(TypeError):
                    list(_iter_candidates(None, bad))  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    run_distillation_cycle(
                        config=cfg,
                        candidates=bad,  # type: ignore[arg-type]
                        document_of=document_of,
                        vectors=vectors,
                    )

    def test_lookup_vector_level_vector_i2_and_parity(self) -> None:
        sentence_lv = LevelVector(Level.SENTENCE, (1.5, -2.0, 0.25))
        block_lv = LevelVector(Level.BLOCK, (1.5, -2.0, 0.25))
        section_lv = LevelVector(Level.SECTION, (1.5, -2.0, 0.25))

        plain = _lookup_vector({"n1": (1.5, -2.0, 0.25)}, "n1")
        unwrapped = _lookup_vector({"n1": sentence_lv}, "n1")
        self.assertEqual(unwrapped, plain)
        self.assertEqual(unwrapped, [1.5, -2.0, 0.25])

        for bad_level, lv in ((Level.BLOCK, block_lv), (Level.SECTION, section_lv)):
            with self.subTest(level=bad_level.name):
                with self.assertRaises(CrossLevelError):
                    _lookup_vector({"n-bad": lv}, "n-bad")

    def test_run_distillation_cycle_level_vector_i2_parity_and_rejection(self) -> None:
        candidates, document_of, vectors = _synthetic_dataset(n_docs=16)
        cfg = DistillConfig(
            retrain_id="distill-i2-parity",
            model_type="logreg",
            seed=0,
            held_out_fraction=0.25,
            min_reference_samples=3,
        )
        plain_record = run_distillation_cycle(
            config=cfg,
            candidates=candidates,
            document_of=document_of,
            vectors=vectors,
        )
        sentence_vectors = {
            nid: LevelVector(Level.SENTENCE, tuple(vals))
            for nid, vals in vectors.items()
        }
        lv_record = run_distillation_cycle(
            config=cfg,
            candidates=candidates,
            document_of=document_of,
            vectors=sentence_vectors,
        )
        self.assertEqual(lv_record.to_payload(), plain_record.to_payload())

        for bad_level in (Level.BLOCK, Level.SECTION):
            with self.subTest(level=bad_level.name):
                bad_vectors = {
                    nid: LevelVector(bad_level, tuple(vals))
                    for nid, vals in vectors.items()
                }
                with self.assertRaises(CrossLevelError):
                    run_distillation_cycle(
                        config=cfg,
                        candidates=candidates,
                        document_of=document_of,
                        vectors=bad_vectors,
                    )

    def test_lookup_vector_rejects_bare_bytes_bool_and_non_finite(self) -> None:
        for bad in ("1234", b"1234", bytearray(b"1234")):
            with self.subTest(bad_type=type(bad).__name__):
                with self.assertRaises((TypeError, ValueError)) as ctx:
                    _lookup_vector({"node-str": bad}, "node-str")  # type: ignore[dict-item]
                self.assertIn("node-str", str(ctx.exception))

        bad_cases = (
            ("node-bool", [1.0, True, 0.5]),
            ("node-nan", [1.0, math.nan, 0.5]),
            ("node-inf", [1.0, math.inf, 0.5]),
            ("node-ninf", [1.0, -math.inf, 0.5]),
        )
        for node_id, vec in bad_cases:
            with self.subTest(node_id=node_id):
                with self.assertRaises(ValueError) as ctx:
                    _lookup_vector({node_id: vec}, node_id)
                self.assertIn(node_id, str(ctx.exception))

    def test_i9_import_hygiene_clean_subprocess(self) -> None:
        code = (
            "import sys, analysis.distill_scheduler; "
            "bad = {'torch', 'transformers'} & set(sys.modules); "
            "assert not bad, f'unexpected modules: {sorted(bad)}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_resolve_d170_winners_100k_streaming_scale(self) -> None:
        # 100,000 streamed records across 50,000 unique nodes:
        # - For each node i in [0, 50_000):
        #   * Even i: slow_layer (ts=200) followed by llm_consensus (ts=100)
        #     -> llm_consensus must win by D-170 precedence despite older timestamp.
        #   * Odd i: llm_consensus (ts=100, label="claim") followed by
        #     llm_consensus (ts=200, label="evidence")
        #     -> newer llm_consensus timestamp must win.
        n_nodes = 50_000

        def _stream():
            for i in range(n_nodes):
                nid = f"n-{i:05d}"
                if i % 2 == 0:
                    yield {
                        "node_id": nid,
                        "label": "method",
                        "source": "slow_layer",
                        "model_version": "slow-v1",
                        "timestamp": 200.0,
                    }
                    yield {
                        "node_id": nid,
                        "label": "claim",
                        "source": "llm_consensus",
                        "model_version": "consensus-v1",
                        "timestamp": 100.0,
                    }
                else:
                    yield {
                        "node_id": nid,
                        "label": "claim",
                        "source": "llm_consensus",
                        "model_version": "consensus-v1",
                        "timestamp": 100.0,
                    }
                    yield {
                        "node_id": nid,
                        "label": "evidence",
                        "source": "llm_consensus",
                        "model_version": "consensus-v2",
                        "timestamp": 200.0,
                    }

        t0 = time.perf_counter()
        winners = _resolve_d170_winners(_stream())
        elapsed = time.perf_counter() - t0

        self.assertEqual(len(winners), n_nodes)
        self.assertLess(elapsed, 10.0, msg=f"100k streaming resolve took {elapsed:.3f}s")

        # Verify precedence & timestamp outcomes and strict D-170 provenance
        even_rec = winners["n-00000"]
        self.assertEqual(even_rec["source"], "llm_consensus")
        self.assertEqual(even_rec["label"], "claim")
        self.assertNotEqual(even_rec["source"], "expert")

        odd_rec = winners["n-00001"]
        self.assertEqual(odd_rec["source"], "llm_consensus")
        self.assertEqual(odd_rec["label"], "evidence")
        self.assertEqual(odd_rec["model_version"], "consensus-v2")
        self.assertNotEqual(odd_rec["source"], "expert")

        # Spot-check last node too and verify zero winners are mislabelled as expert
        self.assertEqual(winners["n-49999"]["label"], "evidence")
        self.assertTrue(all(rec["source"] == "llm_consensus" for rec in winners.values()))


if __name__ == "__main__":
    unittest.main()
