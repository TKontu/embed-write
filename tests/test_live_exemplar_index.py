"""Unit tests for EX-01 / EX-02 live 128-dim document-centered PCA exemplar index."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import random
import stat
import subprocess
import sys
import tempfile
import unittest

from analysis.exemplar_index import DEFAULT_PCA_DIMS
from analysis.live_exemplar_index import (
    DEFAULT_CAUTIOUS_TAU,
    FORBIDDEN_I8_KEY_TOKENS,
    ablate_modernbert_exemplar_index,
    build_and_benchmark_exemplar_index,
    main,
    normalize_section_type,
    score_modernbert_public_ood,
    validate_public_input_path,
    validate_safe_out_dir,
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _make_synthetic_dataset(
    root: Path,
    *,
    n_docs: int = 12,
    sents_per_doc: int = 8,
    dim: int = 16,
    label_source: str = "llm_consensus",
    seed: int = 7,
) -> tuple[Path, Path]:
    """Create a synthetic public-only distill + public.jsonl fixture under root/output/."""
    rng = random.Random(seed)
    distill_dir = root / "output" / "distill-synth"
    public_path = root / "output" / "moves" / "synth" / "public.jsonl"

    labels_rows: list[dict[str, object]] = []
    docs_rows: list[dict[str, object]] = []
    vec_rows: list[dict[str, object]] = []
    public_rows: list[dict[str, object]] = []

    moves = ["provide_background_or_context", "report_finding_or_observation"]
    headings = ["1. Introduction", "4. Experimental Results"]

    # Create base move prototypes so cosine neighbours are meaningful
    move_bases = {
        m: [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for m in moves
    }

    for d_idx in range(n_docs):
        doc_id = f"arxiv_cs__2612.{10000 + d_idx}"
        doc_shift = [rng.gauss(0.0, 0.5) for _ in range(dim)]
        for sec_idx, heading in enumerate(headings):
            sec_id = f"sec-{sec_idx + 1}"
            public_rows.append(
                {
                    "doc": doc_id,
                    "section": sec_id,
                    "area": "arxiv_cs",
                    "use": "main",
                    "heading": heading,
                    "source": "arxiv",
                    "paragraphs": [{"text": f"Synthetic placeholder {d_idx}-{sec_idx}."}],
                }
            )
            per_sec = sents_per_doc // len(headings)
            for s_idx in range(per_sec):
                node_id = f"{doc_id}__{sec_id}__p0000__s{s_idx:04d}"
                move = moves[(sec_idx + s_idx) % len(moves)]
                base = move_bases[move]
                raw = [
                    base[j] + doc_shift[j] + rng.gauss(0.0, 0.15)
                    for j in range(dim)
                ]
                norm = math.sqrt(sum(x * x for x in raw))
                vec = [x / norm for x in raw]
                labels_rows.append(
                    {
                        "node_id": node_id,
                        "label": move,
                        "source": label_source,
                        "model_version": "synth-bundle:0000",
                        "timestamp": 1700000000.0,
                    }
                )
                docs_rows.append({"node_id": node_id, "document_id": doc_id})
                vec_rows.append({"node_id": node_id, "vector": vec})

    _write_jsonl(distill_dir / "labels.jsonl", labels_rows)
    _write_jsonl(distill_dir / "documents.jsonl", docs_rows)
    _write_jsonl(distill_dir / "vectors.jsonl", vec_rows)
    _write_jsonl(public_path, public_rows)
    return distill_dir, public_path


def _iter_all_keys(obj: object) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_iter_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_iter_all_keys(item))
    return keys


class TestGuardsAndNormalization(unittest.TestCase):
    def test_no_torch_imported(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys, analysis.live_exemplar_index; "
            "bad = [m for m in ('torch', 'transformers', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'I9 violation: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")

    def test_normalize_section_type(self) -> None:
        self.assertEqual(normalize_section_type("1. Introduction"), "introduction")
        self.assertEqual(normalize_section_type("Related Work"), "background")
        self.assertEqual(normalize_section_type("3.2 Problem Formulation"), "methods")
        self.assertEqual(normalize_section_type("Numerical Results"), "results")
        self.assertEqual(normalize_section_type("Discussion and Limitations"), "discussion")
        self.assertEqual(normalize_section_type("Conclusions"), "conclusion")
        self.assertEqual(normalize_section_type("PART II. (Part 2)"), "body")
        self.assertEqual(normalize_section_type(""), "body")
        self.assertEqual(normalize_section_type(None), "body")

    def test_validate_public_input_path_rejects_private_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for token in ("corpus", "private", "test_half", "mv33", "annotations", ".env"):
                bad = root / "output" / token / "labels.jsonl"
                bad.parent.mkdir(parents=True, exist_ok=True)
                bad.write_text("{}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_public_input_path(bad)

            outside = root / "not_out" / "labels.jsonl"
            outside.parent.mkdir(parents=True, exist_ok=True)
            outside.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(outside)

    def test_validate_safe_out_dir_rejects_tracked_repo_and_private_tokens(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "analysis")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "docs" / "discovery")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for token in ("corpus", "private", "test_half", "mv33", "annotations", ".env"):
                with self.assertRaises(ValueError):
                    validate_safe_out_dir(root / "output" / token)
            ok_dir = validate_safe_out_dir(root / "output" / "ex01-test")
            self.assertEqual(ok_dir, (root / "output" / "ex01-test").resolve())


class TestBuildAndBenchmark(unittest.TestCase):
    def test_end_to_end_pca_index_benchmark_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distill_dir, public_path = _make_synthetic_dataset(
                root, n_docs=14, sents_per_doc=8, dim=16, seed=42
            )
            out_dir = root / "output" / "ex01-synth"

            summary = build_and_benchmark_exemplar_index(
                distill_dir=distill_dir,
                public_jsonl=public_path,
                out_dir=out_dir,
                n_components=8,
                n_queries=20,
                limit=5,
                max_per_document=2,
                held_out_fraction=0.25,
                seed=0,
            )

            # Atomic JSON summary exists and matches returned payload
            summary_path = out_dir / "ex01_summary.json"
            self.assertTrue(summary_path.is_file())
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, summary)

            # Provenance and invariants (I2, I6, I8, I9)
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["level"], "sentence")
            self.assertFalse(summary["signal_flags_changed"])
            self.assertTrue(summary["unwired_by_design"])
            self.assertFalse(summary["scale_bound_100k_tested"])
            self.assertIn("LLM-built", summary["basis"])

            # I8 check: no forbidden quality/score/coherence/correct keys
            all_keys = _iter_all_keys(summary)
            for key in all_keys:
                low = key.lower()
                for bad in FORBIDDEN_I8_KEY_TOKENS:
                    self.assertNotIn(
                        bad,
                        low,
                        f"Forbidden I8 token {bad!r} found in summary key {key!r}",
                    )

            # Zero raw text leaked into summary
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("Synthetic placeholder", raw_json)

            # PCA compression and dimensions
            pca_info = summary["pca"]
            self.assertEqual(pca_info["input_dim"], 16)
            self.assertEqual(pca_info["output_dim"], 8)
            self.assertTrue(pca_info["center_by_document"])
            self.assertAlmostEqual(pca_info["compression_ratio"], 2.0)
            self.assertGreaterEqual(pca_info["fit_seconds"], 0.0)
            self.assertEqual(pca_info["float32_bytes_per_vector_full"], 16 * 4)
            self.assertEqual(pca_info["float32_bytes_per_vector_pca"], 8 * 4)

            # Retrieval checks: 0 leaks, 0 diversity violations, valid overlap@5 & latency
            bench = summary["benchmark"]
            self.assertGreater(bench["queries_evaluated"], 0)
            self.assertEqual(bench["same_document_leaks"], 0)
            self.assertEqual(bench["diversity_violations"], 0)
            self.assertEqual(bench["limit"], 5)
            self.assertEqual(bench["max_per_document"], 2)

            overlap = bench["overlap_at_k"]
            self.assertGreaterEqual(overlap["mean"], 0.0)
            self.assertLessEqual(overlap["mean"], 1.0)
            self.assertGreater(overlap["non_empty_queries"], 0)

            for arm in ("pca", "full"):
                lat = bench["latency_ms"][arm]
                self.assertGreaterEqual(lat["min_ms"], 0.0)
                self.assertGreaterEqual(lat["median_ms"], lat["min_ms"])
                self.assertGreaterEqual(lat["p95_ms"], lat["median_ms"])
                self.assertGreaterEqual(lat["max_ms"], lat["p95_ms"])

    def test_refuses_expert_labels_to_enforce_llm_built_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distill_dir, public_path = _make_synthetic_dataset(
                root, n_docs=6, sents_per_doc=4, dim=8, label_source="expert"
            )
            out_dir = root / "output" / "ex01-expert-reject"
            with self.assertRaises(ValueError):
                build_and_benchmark_exemplar_index(
                    distill_dir=distill_dir,
                    public_jsonl=public_path,
                    out_dir=out_dir,
                    n_components=4,
                    n_queries=5,
                )

    def test_cli_entrypoint_writes_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distill_dir, public_path = _make_synthetic_dataset(
                root, n_docs=10, sents_per_doc=6, dim=12, seed=11
            )
            out_dir = root / "output" / "ex01-cli"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(
                    [
                        "--distill-dir",
                        str(distill_dir),
                        "--public-jsonl",
                        str(public_path),
                        "--out-dir",
                        str(out_dir),
                        "--pca-dims",
                        "6",
                        "--n-queries",
                        "10",
                        "--limit",
                        "5",
                        "--max-per-document",
                        "2",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "ex01_summary.json").is_file())
            cli_out = json.loads(buf.getvalue())
            self.assertEqual(cli_out["same_document_leaks"], 0)
            self.assertEqual(cli_out["diversity_violations"], 0)
            self.assertEqual(DEFAULT_PCA_DIMS, 128)

    def test_refuses_forbidden_public_metadata(self) -> None:
        for field, bad_val in (
            ("use", "test_half"),
            ("source", "private"),
            ("doc", "my_corpus_doc_1"),
        ):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                distill_dir, public_path = _make_synthetic_dataset(
                    root, n_docs=6, sents_per_doc=4, dim=8
                )
                rows = [
                    json.loads(line)
                    for line in public_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                rows[0][field] = bad_val
                _write_jsonl(public_path, rows)
                with self.assertRaises(ValueError):
                    build_and_benchmark_exemplar_index(
                        distill_dir=distill_dir,
                        public_jsonl=public_path,
                        out_dir=root / "output" / "ex01-bad-meta",
                        n_components=4,
                        n_queries=5,
                    )


class _DeterministicMockPrediction:
    def __init__(self, role_label: str, role_confidence: float, active_marks: list[str]) -> None:
        self.role_label = role_label
        self.role_confidence = role_confidence
        self.marks = {
            m: {"active": True, "prob": 0.9} for m in active_marks
        }


class _DeterministicMockScorer:
    """Offline zero-torch stand-in for ModernBertFastPathScorer."""

    def __init__(self, label_map: dict[str, tuple[str, float, list[str]]] | None = None) -> None:
        self.model_version = "mock-modernbert:v1"
        self.device = "cpu"
        self.precision = "fp32"
        self.model_load_seconds = 0.01
        self.operating_point = "strict_5pct"
        self.calls: list[tuple[str, str, int, bool]] = []
        self._label_map = label_map or {}

    def score_section(
        self,
        section_id: str,
        nodes: list[object],
        *,
        section_heading: str = "",
        dirty_node_ids: object = None,
        live: bool = True,
    ) -> dict[str, _DeterministicMockPrediction]:
        del dirty_node_ids
        self.calls.append((section_id, section_heading, len(nodes), live))
        out: dict[str, _DeterministicMockPrediction] = {}
        for idx, node in enumerate(nodes):
            nid = getattr(node, "node_id")
            if nid in self._label_map:
                lbl, conf, marks = self._label_map[nid]
            else:
                lbl = (
                    "provide_background_or_context"
                    if idx % 2 == 0
                    else "report_finding_or_observation"
                )
                conf = 0.91 if idx % 2 == 0 else 0.62
                marks = ["cites_source"] if idx % 2 == 0 else []
            out[nid] = _DeterministicMockPrediction(lbl, conf, marks)
        return out


class TestModernBertScoreAndAblation(unittest.TestCase):
    def test_fresh_process_i9_import_isolation(self) -> None:
        code = (
            "import sys, analysis.live_exemplar_index; "
            "bad = [m for m in ('torch', 'transformers', 'onnxruntime', 'numpy') "
            "if m in sys.modules]; "
            "assert not bad, bad; "
            "print('I9_OK')"
        )
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")
        self.assertIn("I9_OK", proc.stdout)

    def test_score_modernbert_atomic_0600_zero_prose_and_tracked_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _, public_path = _make_synthetic_dataset(
                root, n_docs=4, sents_per_doc=4, dim=8, seed=13
            )
            # Add multi-sentence frame on paragraph so node_id generation matches distill-r313
            rows = [
                json.loads(line)
                for line in public_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for r_i, row in enumerate(rows):
                row["paragraphs"] = [
                    {
                        "frame": [
                            f"UNIQUE_PROSE_SENT_A_{r_i}.",
                            f"UNIQUE_PROSE_SENT_B_{r_i}.",
                        ],
                        "text": f"UNIQUE_PROSE_SENT_A_{r_i}. UNIQUE_PROSE_SENT_B_{r_i}.",
                    }
                ]
            _write_jsonl(public_path, rows)

            out_dir = root / "output" / "ex01-mb-score"
            mock_scorer = _DeterministicMockScorer()
            payload = score_modernbert_public_ood(
                public_jsonl=public_path,
                out_dir=out_dir,
                scorer=mock_scorer,
                gq_lease_id="lease-test-gpu",
            )

            out_file = out_dir / "modernbert_predictions.json"
            self.assertTrue(out_file.is_file())
            self.assertEqual(stat.S_IMODE(out_file.stat().st_mode), 0o600)

            raw = out_file.read_text(encoding="utf-8")
            self.assertNotIn("UNIQUE_PROSE_SENT", raw)
            loaded = json.loads(raw)
            self.assertEqual(loaded, payload)

            # Deterministic key sorting and exact counts (4 docs * 2 sections * 2 sents = 16)
            preds = payload["predictions"]
            self.assertEqual(len(preds), 16)
            self.assertEqual(list(preds.keys()), sorted(preds.keys()))
            for entry in preds.values():
                self.assertEqual(
                    set(entry.keys()),
                    {"role_label", "role_confidence", "active_marks"},
                )

            # Full-section scoring (live=False) called for every section
            self.assertEqual(len(mock_scorer.calls), 8)
            self.assertTrue(all(live is False for _, _, _, live in mock_scorer.calls))

            self.assertEqual(payload["gq_lease_id"], "lease-test-gpu")
            self.assertEqual(payload["documents"], 4)
            self.assertEqual(payload["sentences"], 16)
            self.assertIn("input_sha256", payload)
            self.assertIn("throughput_s_per_1k_sentences", payload)
            self.assertIn("section_latency_ms", payload)

            # I8 key check
            for key in _iter_all_keys(payload):
                for bad in FORBIDDEN_I8_KEY_TOKENS:
                    self.assertNotIn(bad, key.lower(), f"Forbidden I8 token {bad!r} in {key!r}")

            # Fail-closed tracked-repo output path guard
            repo_root = Path(__file__).resolve().parents[1]
            with self.assertRaises(ValueError):
                score_modernbert_public_ood(
                    public_jsonl=public_path,
                    out_dir=repo_root / "analysis",
                    scorer=mock_scorer,
                )

    def test_ablate_modernbert_4_arms_exact_precision_tau_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            distill_dir, public_path = _make_synthetic_dataset(
                root, n_docs=15, sents_per_doc=8, dim=16, seed=99
            )
            out_dir = root / "output" / "ex01-mb-ablate"

            # Read ground-truth teacher labels & doc map from synthetic distill_dir
            teacher_by_id: dict[str, str] = {}
            for line in (distill_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    teacher_by_id[rec["node_id"]] = rec["label"]
            doc_by_id: dict[str, str] = {}
            for line in (distill_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    doc_by_id[rec["node_id"]] = rec["document_id"]

            other_move = {
                "provide_background_or_context": "report_finding_or_observation",
                "report_finding_or_observation": "provide_background_or_context",
            }

            # Deterministic ONNX predictor: flips every label -> exact 0.0 teacher-move precision
            sorted_ids = sorted(teacher_by_id.keys())
            onnx_pred_map = {
                nid: other_move[teacher_by_id[nid]]
                for nid in sorted_ids
            }

            def mock_onnx_predictor(node_ids: list[str], vectors: list[tuple[float, ...]]) -> dict[str, str]:
                self.assertEqual(len(node_ids), len(vectors))
                return {nid: onnx_pred_map[nid] for nid in node_ids}

            # Deterministic ModernBERT predictions:
            # Keep exact teacher labels (high conf 0.90 >= 0.7302) on exactly 2 train documents,
            # and flip labels (low conf 0.50 < 0.7302) on all remaining documents.
            # With limit=3 and max_per_document=1:
            #   - arm_teacher_labels:          precision == 1.0, hit_rate_full_k == 1.0
            #   - arm_onnx_fast_labels:        precision == 0.0
            #   - arm_modernbert_fast_labels:  2 true-move docs + 1 flipped doc -> exact precision == 2/3
            #   - arm_modernbert_cautious_tau: only the 2 high-conf true-move docs kept ->
            #                                  exact precision == 1.0, hit_rate_at_least_1 == 1.0,
            #                                  hit_rate_full_k == 0.0 (precision/coverage trade-off)
            from analysis.training_set import build_training_set

            split_check = build_training_set(
                [
                    {
                        "node_id": nid,
                        "label": lbl,
                        "source": "slow_layer",
                        "model_version": "synth:1",
                        "timestamp": 1700000000.0,
                    }
                    for nid, lbl in teacher_by_id.items()
                ],
                doc_by_id,
                held_out_fraction=0.2,
                seed=0,
            )
            train_doc_ids = sorted({row[1] for row in split_check["train"]})
            good_train_docs = set(train_doc_ids[:2])

            mb_preds: dict[str, dict[str, object]] = {}
            for nid in sorted_ids:
                if doc_by_id[nid] in good_train_docs:
                    mb_preds[nid] = {
                        "role_label": teacher_by_id[nid],
                        "role_confidence": 0.90,
                        "active_marks": ["cites_source"],
                    }
                else:
                    mb_preds[nid] = {
                        "role_label": other_move[teacher_by_id[nid]],
                        "role_confidence": 0.50,
                        "active_marks": [],
                    }

            preds_path = out_dir / "modernbert_predictions.json"
            preds_path.parent.mkdir(parents=True, exist_ok=True)
            preds_path.write_text(
                json.dumps(
                    {
                        "basis": "LLM-built synthetic",
                        "predictions": mb_preds,
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            os.chmod(preds_path, 0o600)

            summary = ablate_modernbert_exemplar_index(
                distill_dir=distill_dir,
                public_jsonl=public_path,
                predictions_path=preds_path,
                out_dir=out_dir,
                n_components=8,
                limit=3,
                max_per_document=1,
                tau=DEFAULT_CAUTIOUS_TAU,
                held_out_fraction=0.2,
                seed=0,
                onnx_predictor=mock_onnx_predictor,
                gq_lease_id="lease-test-cpu",
            )

            out_file = out_dir / "ablation_summary.json"
            self.assertTrue(out_file.is_file())
            self.assertEqual(stat.S_IMODE(out_file.stat().st_mode), 0o600)
            raw = out_file.read_text(encoding="utf-8")
            self.assertNotIn("Synthetic placeholder", raw)
            self.assertEqual(json.loads(raw), summary)

            # I8 / D-197 check
            for key in _iter_all_keys(summary):
                for bad in FORBIDDEN_I8_KEY_TOKENS:
                    self.assertNotIn(bad, key.lower(), f"Forbidden I8 token {bad!r} in {key!r}")

            # Split & invariants
            self.assertEqual(summary["dataset"]["train_held_out_doc_overlap"], 0)
            self.assertEqual(summary["dataset"]["id_alignment_exact"], True)
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["tau"], DEFAULT_CAUTIOUS_TAU)
            self.assertTrue(summary["invariants"]["i2_cross_level_error_verified"])
            self.assertTrue(summary["invariants"]["i6_move_default_off"])
            self.assertTrue(summary["invariants"]["i6_all_flags_default_off"])
            self.assertTrue(summary["invariants"]["i8_no_aggregate_keys_verified"])

            arms = summary["arms"]
            self.assertEqual(
                set(arms.keys()),
                {
                    "arm_teacher_labels",
                    "arm_onnx_fast_labels",
                    "arm_modernbert_fast_labels",
                    "arm_modernbert_cautious_tau",
                },
            )

            n_train = summary["dataset"]["train_passages"]
            n_held = summary["dataset"]["held_out_passages"]
            for arm_name, arm in arms.items():
                self.assertEqual(arm["queries_evaluated"], n_held, arm_name)
                self.assertEqual(arm["same_document_leaks"], 0, arm_name)
                self.assertEqual(arm["max_per_document_violations"], 0, arm_name)
                self.assertGreater(arm["unique_moves_indexed"], 0, arm_name)
                self.assertGreater(arm["hit_rate_at_least_1"], 0.0, arm_name)
                self.assertGreaterEqual(arm["latency_ms"]["median_ms"], 0.0)
                self.assertGreaterEqual(arm["latency_ms"]["p95_ms"], arm["latency_ms"]["median_ms"])

            # Exact precision & cautious filtering verification
            self.assertAlmostEqual(
                arms["arm_teacher_labels"]["top3_teacher_move_precision"], 1.0, places=6
            )
            self.assertAlmostEqual(
                arms["arm_onnx_fast_labels"]["top3_teacher_move_precision"], 0.0, places=6
            )
            self.assertAlmostEqual(
                arms["arm_modernbert_fast_labels"]["top3_teacher_move_precision"],
                2.0 / 3.0,
                places=5,
            )
            self.assertAlmostEqual(
                arms["arm_modernbert_cautious_tau"]["top3_teacher_move_precision"], 1.0, places=6
            )
            self.assertAlmostEqual(
                arms["arm_modernbert_cautious_tau"]["hit_rate_at_least_1"], 1.0, places=6
            )
            self.assertAlmostEqual(
                arms["arm_modernbert_cautious_tau"]["hit_rate_full_k"], 0.0, places=6
            )
            self.assertAlmostEqual(
                arms["arm_modernbert_fast_labels"]["hit_rate_full_k"], 1.0, places=6
            )
            self.assertLess(
                arms["arm_modernbert_cautious_tau"]["indexed_passages"],
                arms["arm_modernbert_fast_labels"]["indexed_passages"],
            )
            self.assertEqual(arms["arm_teacher_labels"]["indexed_passages"], n_train)
            self.assertEqual(arms["arm_onnx_fast_labels"]["indexed_passages"], n_train)
            self.assertEqual(arms["arm_modernbert_fast_labels"]["indexed_passages"], n_train)
            self.assertGreater(
                arms["arm_modernbert_fast_labels"]["top3_teacher_move_precision"],
                arms["arm_onnx_fast_labels"]["top3_teacher_move_precision"],
            )

            # Fail-closed ID alignment mismatch check
            bad_preds_path = out_dir / "bad_predictions.json"
            bad_preds = dict(mb_preds)
            bad_preds.pop(sorted_ids[0])
            bad_preds_path.write_text(json.dumps({"predictions": bad_preds}), encoding="utf-8")
            with self.assertRaises(ValueError):
                ablate_modernbert_exemplar_index(
                    distill_dir=distill_dir,
                    public_jsonl=public_path,
                    predictions_path=bad_preds_path,
                    out_dir=out_dir,
                    n_components=8,
                    onnx_predictor=mock_onnx_predictor,
                )

            # Fail-closed tracked-repo output guard
            repo_root = Path(__file__).resolve().parents[1]
            with self.assertRaises(ValueError):
                ablate_modernbert_exemplar_index(
                    distill_dir=distill_dir,
                    public_jsonl=public_path,
                    predictions_path=preds_path,
                    out_dir=repo_root / "docs" / "discovery",
                    n_components=8,
                    onnx_predictor=mock_onnx_predictor,
                )


if __name__ == "__main__":
    unittest.main()
