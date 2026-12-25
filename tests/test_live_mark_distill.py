"""Unit tests for DS-03 live 8-mark distillation pipeline (analysis/live_mark_distill.py).

Offline tests using synthetic public-JSONL fixtures and synthetic 16-dim embeddings
(zero private corpus text, zero GPU deps, zero network).
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import MappingProxyType

from analysis.bundle_fast_path import BundleMetadata
from analysis.live_mark_distill import (
    ALL_G04_MARKS,
    main as cli_main,
    prepare_mark_dataset,
    run_live_mark_distillation,
)
from analysis.signals import BANNED_WORDS, registered_kinds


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


def _synthetic_bundle_metadata(tmp_dir: Path) -> BundleMetadata:
    temps = {
        "role": 1.7188,
        "hedged": 1.2365,
        "cites_source": 1.3185,
        "quantified": 1.2373,
        "evaluative": 1.2998,
        "comparative_or_contrastive": 1.2256,
        "causal_or_explanatory": 1.3026,
        "signposting_or_metadiscourse": 1.3884,
        "states_own_conclusion": 1.4230,
    }
    thresholds = {
        "hedged": 0.4,
        "cites_source": 0.45,
        "quantified": 0.425,
        "evaluative": 0.375,
        "comparative_or_contrastive": 0.375,
        "causal_or_explanatory": 0.4,
        "signposting_or_metadiscourse": 0.375,
        "states_own_conclusion": 0.5,
    }
    return BundleMetadata(
        schema="mv135-production-bundle/1",
        bundle_dir=tmp_dir,
        bundle_sha256="a1b2c3d4e5f6" + "0" * 52,
        manifest_sha256="b" * 64,
        calibration_sha256="c" * 64,
        role_classes=("claim", "evidence", "method", "other"),
        marks=ALL_G04_MARKS,
        temperatures=MappingProxyType(temps),
        role_accept_tau=0.7302,
        mark_thresholds=MappingProxyType(thresholds),
        applied_overrides=MappingProxyType({"states_own_conclusion": 0.5}),
        encoder=MappingProxyType({"attention": "sdpa"}),
        input_config=MappingProxyType({"max_tokens": 2048}),
        dropout=0.1,
    )


def _write_synthetic_public_and_vectors(
    pub_path: Path,
    vectors_dir: Path,
    *,
    n_docs: int = 16,
    dim: int = 16,
) -> list[str]:
    """Write synthetic public.jsonl + matching documents.jsonl & 16-dim vectors.jsonl."""
    pub_path.parent.mkdir(parents=True, exist_ok=True)
    vectors_dir.mkdir(parents=True, exist_ok=True)
    templates = [
        "Perhaps modular bounds may stabilize convergence under noise.",
        "We therefore conclude that the proposed schedule reduces variance by 12 percent.",
        "Previous work by Smith et al. compared two baseline schedules.",
        "This section outlines the deterministic partitioning procedure.",
    ]
    raw_texts: list[str] = []
    doc_records: list[dict[str, str]] = []
    vec_records: list[dict[str, object]] = []

    with pub_path.open("w", encoding="utf-8") as fh:
        for d in range(n_docs):
            doc_id = f"arxiv_cs__synth_{d:03d}"
            section_id = "sec-1"
            frame = [f"{t} (case {d})" for t in templates]
            raw_texts.extend(frame)
            row = {
                "doc": doc_id,
                "section": section_id,
                "area": "arxiv_cs",
                "use": "main",
                "heading": "Introduction",
                "source": "arxiv",
                "paragraphs": [{"text": " ".join(frame), "frame": frame}],
            }
            fh.write(json.dumps(row) + "\n")
            for s_idx, text in enumerate(frame):
                node_id = f"{doc_id}__{section_id}__p0000__s{s_idx:04d}"
                doc_records.append({"node_id": node_id, "document_id": doc_id})
                jitter = ((d % 5) - 2) * 0.02
                vec = [0.05 * ((i + d + s_idx) % 3 - 1) for i in range(dim)]
                if "Perhaps" in text:
                    vec[0] = 1.2 + jitter
                    vec[1] = -0.8
                else:
                    vec[0] = -0.8 + jitter
                if "conclude" in text:
                    vec[2] = 1.2 + jitter
                    vec[3] = -0.7
                else:
                    vec[2] = -0.7 + jitter
                if "Smith" in text:
                    vec[4] = 1.1 + jitter
                if "12 percent" in text:
                    vec[5] = 1.1 + jitter
                if "section outlines" in text:
                    vec[6] = 1.1 + jitter
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                vec_records.append(
                    {"node_id": node_id, "vector": [round(v / norm, 6) for v in vec]}
                )

    with (vectors_dir / "documents.jsonl").open("w", encoding="utf-8") as fh:
        for rec in doc_records:
            fh.write(json.dumps(rec) + "\n")
    with (vectors_dir / "vectors.jsonl").open("w", encoding="utf-8") as fh:
        for rec in vec_records:
            fh.write(json.dumps(rec) + "\n")
    return raw_texts


def _synthetic_score_marks_fn(texts: list[str]) -> dict[str, list[list[float]]]:
    """Return deterministic 2-class [no, yes] logits for all 8 G-04 marks."""
    out: dict[str, list[list[float]]] = {m: [] for m in ALL_G04_MARKS}
    for idx, text in enumerate(texts):
        # hedged: positive on "Perhaps"
        out["hedged"].append([-2.0, 2.5] if "Perhaps" in text else [2.5, -2.0])
        # cites_source: positive on "Smith"
        out["cites_source"].append([-2.0, 2.4] if "Smith" in text else [2.4, -2.0])
        # quantified: positive on "12 percent"
        out["quantified"].append([-2.0, 2.4] if "12 percent" in text else [2.4, -2.0])
        # evaluative: positive on "reduces"
        out["evaluative"].append([-1.8, 2.0] if "reduces" in text else [2.2, -1.8])
        # comparative_or_contrastive: positive on "compared"
        out["comparative_or_contrastive"].append(
            [-1.8, 2.2] if "compared" in text else [2.2, -1.8]
        )
        # causal_or_explanatory: positive on "therefore"
        out["causal_or_explanatory"].append(
            [-1.8, 2.1] if "therefore" in text else [2.1, -1.8]
        )
        # signposting_or_metadiscourse: positive on "section outlines"
        out["signposting_or_metadiscourse"].append(
            [-1.8, 2.3] if "section outlines" in text else [2.3, -1.8]
        )
        # states_own_conclusion: test D-191 threshold=0.50 boundary explicitly.
        # For "conclude" sentences: strong positive -> p_yes > 0.80 (present).
        # For "Perhaps" sentences: logit diff = -0.17 -> p_yes = sigmoid(-0.17 / 1.423) ~= 0.470
        #   which is >= 0.45 (old threshold) but < 0.50 (D-191 override -> absent).
        if "conclude" in text:
            out["states_own_conclusion"].append([-2.0, 2.5])
        elif "Perhaps" in text:
            out["states_own_conclusion"].append([0.17, 0.0])
        else:
            out["states_own_conclusion"].append([2.5, -2.0] if idx % 2 == 0 else [2.0, -2.2])
    return out


class LiveMarkDistillTests(unittest.TestCase):
    def test_i9_module_imports_without_heavy_ml_or_numpy(self) -> None:
        code = (
            "import sys, analysis.live_mark_distill; "
            "bad = [m for m in ('torch', 'transformers', 'safetensors', 'onnxruntime', 'numpy') "
            "if m in sys.modules]; "
            "assert not bad, f'unexpected heavy imports at module load: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_public_input_and_tracked_output_guards(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = _synthetic_bundle_metadata(root)
            vectors_dir = root / "output" / "vectors"
            out_dir = root / "output" / "marks-out"

            # Private / corpus / test_half input paths must be refused
            for bad_name in ("corpus", "private", "test_half"):
                bad_pub = root / "output" / bad_name / "public.jsonl"
                bad_pub.parent.mkdir(parents=True, exist_ok=True)
                bad_pub.write_text("{}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    prepare_mark_dataset(
                        public_jsonl=bad_pub,
                        vectors_dir=vectors_dir,
                        out_dir=out_dir,
                        bundle_metadata=meta,
                        score_marks_fn=_synthetic_score_marks_fn,
                    )

            # Tracked repository output path must be refused
            good_pub = root / "output" / "moves" / "public.jsonl"
            _write_synthetic_public_and_vectors(good_pub, vectors_dir, n_docs=4)
            with self.assertRaises(ValueError):
                prepare_mark_dataset(
                    public_jsonl=good_pub,
                    vectors_dir=vectors_dir,
                    out_dir=repo_root / "analysis" / "illegal_marks_out",
                    bundle_metadata=meta,
                    score_marks_fn=_synthetic_score_marks_fn,
                )

            # CLI also refuses tracked repo output path
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = cli_main(
                    [
                        "run",
                        "--data-dir",
                        str(out_dir),
                        "--vectors-dir",
                        str(vectors_dir),
                        "--out",
                        str(repo_root / "docs" / "illegal_marks_out"),
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("refus", buf_err.getvalue().lower())

    def test_prepare_mark_dataset_schema_d191_threshold_and_alignment_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pub_path = root / "output" / "moves" / "public.jsonl"
            vectors_dir = root / "output" / "distill-base"
            out_dir = root / "output" / "distill-marks"
            raw_texts = _write_synthetic_public_and_vectors(pub_path, vectors_dir, n_docs=6)
            meta = _synthetic_bundle_metadata(root)

            summary = prepare_mark_dataset(
                public_jsonl=pub_path,
                vectors_dir=vectors_dir,
                out_dir=out_dir,
                bundle_metadata=meta,
                score_marks_fn=_synthetic_score_marks_fn,
            )

            self.assertEqual(summary["bundle_sha256"], meta.bundle_sha256)
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertTrue((out_dir / "prepare_marks_summary.json").is_file())

            # Verify all 8 mark label JSONL files and schema
            expected_mv = f"mv135p-r313-bundle:{meta.bundle_sha256[:12]}"
            for mark in ALL_G04_MARKS:
                lbl_path = out_dir / f"labels_{mark}.jsonl"
                self.assertTrue(lbl_path.is_file(), f"missing {lbl_path}")
                rows = [
                    json.loads(line)
                    for line in lbl_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(len(rows), 24)
                prev_ts = -1.0
                for row in rows:
                    self.assertIn(row["label"], ("present", "absent"))
                    self.assertEqual(row["source"], "llm_consensus")
                    self.assertEqual(row["model_version"], expected_mv)
                    self.assertGreater(row["timestamp"], prev_ts)
                    prev_ts = row["timestamp"]

                m_info = summary["marks"][mark]
                self.assertEqual(m_info["present_count"] + m_info["absent_count"], 24)
                self.assertAlmostEqual(
                    m_info["positive_rate"], m_info["present_count"] / 24.0, places=5
                )
                self.assertEqual(m_info["threshold"], meta.mark_thresholds[mark])
                self.assertEqual(m_info["temperature"], meta.temperatures[mark])
                self.assertEqual(len(m_info["sha256"]), 64)

            # D-191 threshold check: states_own_conclusion=0.50 excludes p~=0.470 ("Perhaps")
            # so only the 6 "conclude" sentences are present (not 12).
            self.assertEqual(summary["marks"]["states_own_conclusion"]["threshold"], 0.5)
            self.assertEqual(summary["marks"]["states_own_conclusion"]["present_count"], 6)
            self.assertEqual(summary["marks"]["states_own_conclusion"]["absent_count"], 18)

            # Zero raw text in prepare_marks_summary.json
            summary_blob = (out_dir / "prepare_marks_summary.json").read_text(encoding="utf-8")
            for snippet in ("Perhaps modular bounds", "Smith et al.", "reduces variance"):
                self.assertNotIn(snippet, summary_blob)
            self.assertGreater(len(raw_texts), 0)

            # Node alignment mismatch must raise ValueError
            bad_vec_dir = root / "output" / "distill-mismatch"
            bad_vec_dir.mkdir(parents=True, exist_ok=True)
            (bad_vec_dir / "documents.jsonl").write_text(
                json.dumps({"node_id": "wrong_node", "document_id": "wrong_doc"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                prepare_mark_dataset(
                    public_jsonl=pub_path,
                    vectors_dir=bad_vec_dir,
                    out_dir=root / "output" / "distill-marks-bad",
                    bundle_metadata=meta,
                    score_marks_fn=_synthetic_score_marks_fn,
                )

    def test_run_live_mark_distillation_end_to_end_offline(self) -> None:
        registry_before = registered_kinds()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pub_path = root / "output" / "moves" / "public.jsonl"
            vectors_dir = root / "output" / "distill-base"
            out_dir = root / "output" / "distill-marks"
            _write_synthetic_public_and_vectors(pub_path, vectors_dir, n_docs=16, dim=16)
            meta = _synthetic_bundle_metadata(root)

            prepare_mark_dataset(
                public_jsonl=pub_path,
                vectors_dir=vectors_dir,
                out_dir=out_dir,
                bundle_metadata=meta,
                score_marks_fn=_synthetic_score_marks_fn,
            )

            subset = ("hedged", "states_own_conclusion")
            summary = run_live_mark_distillation(
                data_dir=out_dir,
                vectors_dir=vectors_dir,
                out_dir=out_dir,
                run_prefix="unit-marks",
                marks=subset,
                seed=0,
                held_out_fraction=0.25,
                min_reference_samples=4,
                epochs=25,
                bench_sentences=30,
                bench_warmup=5,
                threshold_ms=5.0,
            )

            self.assertTrue((out_dir / "distill_marks_summary.json").is_file())
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertIn("basis", summary)

            for mark in subset:
                m_res = summary["marks"][mark]
                rec = m_res["record"]
                self.assertTrue(rec["adopted"])
                self.assertEqual(rec["reference_provenance"], "llm_built")
                self.assertEqual(rec["expert_count"], 0)
                self.assertIsNotNone(rec["onnx_path"])
                self.assertTrue(Path(rec["onnx_path"]).is_file())
                self.assertEqual(len(rec["onnx_sha256"]), 64)

                pm = m_res["present_metrics"]
                for key in ("precision", "recall", "f1", "support"):
                    self.assertIn(key, pm)
                self.assertGreater(pm["support"], 0)

                cal = m_res["calibration"]
                self.assertGreaterEqual(cal["ece_before"], 0.0)
                self.assertGreaterEqual(cal["ece_after"], 0.0)
                self.assertGreater(cal["temperature"], 0.0)

                drift = m_res["drift_report"]
                self.assertIn("move", drift["kinds"])
                self.assertGreater(drift["kinds"]["move"]["before_total"], 0)
                self.assertGreater(drift["kinds"]["move"]["after_total"], 0)

                bench = m_res["onnx_benchmark"]
                self.assertTrue(bench["passed"])
                self.assertLess(bench["median_ms"], 5.0)

            comb = summary["combined_benchmark"]
            self.assertEqual(comb["n_marks"], len(subset))
            self.assertIn("combined_8mark_median_ms", comb)
            self.assertIn("combined_8mark_p95_ms", comb)
            self.assertIn("combined_8mark_max_ms", comb)
            self.assertTrue(comb["under_5ms_median"])
            self.assertTrue(comb["under_5ms_p95"])

            # I8 check: zero banned aggregate quality words and zero raw text
            all_text = " ".join(_walk_strings(summary)).lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, all_text)
            for snippet in ("perhaps modular bounds", "smith et al.", "reduces variance"):
                self.assertNotIn(snippet, all_text)

        # Signals registry was not mutated
        self.assertEqual(registered_kinds(), registry_before)


if __name__ == "__main__":
    unittest.main()
