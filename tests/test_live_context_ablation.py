"""Tests for PT-03 live context-features ablation runner (LLM-built synthetic fixtures)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from analysis.label_store import CandidateLabelStore
from analysis.live_context_ablation import (
    CANONICAL_SECTION_TYPES,
    build_context_jsonl,
    main,
    normalize_section_type,
    run_context_ablation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_I8_KEYS = frozenset(
    {
        "quality_score",
        "coherence_score",
        "overall_score",
        "document_score",
        "aggregate_score",
        "grade",
    }
)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def _build_synthetic_fixture(
    root: Path,
    *,
    n_docs: int = 16,
    dim: int = 8,
    seed: int = 7,
) -> tuple[Path, Path, Path]:
    """Create synthetic public.jsonl and distill data dir under root/output/."""
    rng = random.Random(seed)
    public_path = root / "output" / "moves" / "public.jsonl"
    data_dir = root / "output" / "distill"
    out_dir = root / "output" / "pt03"
    data_dir.mkdir(parents=True, exist_ok=True)

    section_specs = [
        ("sec-1", "Introduction"),
        ("sec-2", "Methods and Model"),
        ("sec-3", "Experimental Results"),
        ("sec-4", "Conclusion"),
    ]

    public_rows: list[dict] = []
    doc_rows: list[dict] = []
    vec_rows: list[dict] = []
    store = CandidateLabelStore(str(data_dir / "labels.jsonl"))

    ts = 1700000000.0
    for d in range(n_docs):
        doc_id = f"arxiv_cs__2612.{10000 + d}"
        for sec_id, heading in section_specs:
            # Two paragraphs of 2 sentences each = 4 sentences per section.
            paragraphs = []
            sec_vecs: list[list[float]] = []
            sec_labels: list[str] = []
            for p_idx in range(2):
                frame = []
                for s_idx in range(2):
                    node_id = f"{doc_id}__{sec_id}__p{p_idx:04d}__s{s_idx:04d}"
                    # Make label depend on own vector + section + neighbour signal.
                    if heading.startswith("Methods"):
                        label = "describe_method_or_procedure"
                        base_vec = [1.5 if i == 0 else rng.gauss(0.0, 0.2) for i in range(dim)]
                    elif heading.startswith("Experimental"):
                        label = "report_finding_or_observation"
                        base_vec = [1.5 if i == 1 else rng.gauss(0.0, 0.2) for i in range(dim)]
                    elif heading.startswith("Conclusion"):
                        label = "propose_or_recommend"
                        base_vec = [1.5 if i == 2 else rng.gauss(0.0, 0.2) for i in range(dim)]
                    else:
                        label = "provide_background_or_context"
                        base_vec = [1.5 if i == 3 else rng.gauss(0.0, 0.2) for i in range(dim)]
                    frame.append(f"Synthetic sentence {d}-{sec_id}-{p_idx}-{s_idx}.")
                    sec_vecs.append(base_vec)
                    sec_labels.append(label)
                    doc_rows.append({"node_id": node_id, "document_id": doc_id})
                    vec_rows.append({"node_id": node_id, "vector": base_vec})
                    store.append(
                        node_id,
                        label,
                        "mv135p-synthetic:000000000000",
                        ts,
                    )
                    ts += 0.001
                paragraphs.append({"frame": frame, "text": " ".join(frame)})
            public_rows.append(
                {
                    "doc": doc_id,
                    "section": sec_id,
                    "heading": heading,
                    "use": "ood_eval",
                    "source": "arxiv",
                    "area": "cs",
                    "paragraphs": paragraphs,
                }
            )

    _write_jsonl(public_path, public_rows)
    _write_jsonl(data_dir / "documents.jsonl", doc_rows)
    _write_jsonl(data_dir / "vectors.jsonl", vec_rows)
    return public_path, data_dir, out_dir


def _assert_no_forbidden_keys(obj: object, forbidden: frozenset[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in forbidden:
                raise AssertionError(f"forbidden I8 key found: {k!r}")
            _assert_no_forbidden_keys(v, forbidden)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item, forbidden)


class NormalizeSectionTypeTest(unittest.TestCase):
    def test_maps_canonical_headings_deterministically(self) -> None:
        cases = {
            "Abstract": "abstract",
            "Introduction": "introduction",
            "INTRODUCTION": "introduction",
            "Problem Formulation": "introduction",
            "Related Work": "related_work",
            "RELATED WORKS": "related_work",
            "Background and related work": "related_work",
            "Methods": "methods",
            "MAIN METHOD": "methods",
            "Methodology": "methods",
            "Algorithms": "methods",
            "Results": "results",
            "Main Results": "results",
            "Experiments": "results",
            "Numerical Results": "results",
            "Evaluation": "results",
            "Discussion": "discussion",
            "Limitations": "discussion",
            "Limitations and planned work": "discussion",
            "Conclusion": "conclusion",
            "Conclusions": "conclusion",
            "Conclusion and Future Work": "conclusion",
            "Section 1 (Part 3)": "other",
            "CHAPTER IV. NATURAL SELECTION. (Part 9)": "other",
            "Data Availability": "other",
            "Code and data availability": "other",
            "Acknowledgment": "other",
            "Technical Appendix": "other",
            "": "other",
        }
        for heading, expected in cases.items():
            got = normalize_section_type(heading)
            self.assertIn(got, CANONICAL_SECTION_TYPES)
            self.assertEqual(got, expected, msg=f"heading={heading!r}")

    def test_handles_none_and_whitespace(self) -> None:
        self.assertEqual(normalize_section_type(None), "other")
        self.assertEqual(normalize_section_type("   "), "other")


class ContextBuilderAndGuardsTest(unittest.TestCase):
    def test_build_context_jsonl_emits_exact_pt03_records_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, data_dir, out_dir = _build_synthetic_fixture(root, n_docs=4, dim=6)
            ctx_path = out_dir / "context.jsonl"
            stats = build_context_jsonl(
                public_jsonl=public_path,
                documents_jsonl=data_dir / "documents.jsonl",
                out_path=ctx_path,
            )
            self.assertTrue(ctx_path.is_file())
            self.assertEqual(stats["records"], 4 * 4 * 4)
            self.assertEqual(stats["documents"], 4)
            self.assertEqual(stats["sections"], 16)

            with (data_dir / "documents.jsonl").open(encoding="utf-8") as fh:
                doc_records = [json.loads(line) for line in fh]
            with ctx_path.open(encoding="utf-8") as fh:
                ctx_records = [json.loads(line) for line in fh]

            self.assertEqual(len(ctx_records), len(doc_records))
            self.assertEqual(
                [r["node_id"] for r in ctx_records],
                [r["node_id"] for r in doc_records],
            )
            for rec in ctx_records:
                self.assertEqual(
                    set(rec.keys()),
                    {"node_id", "document_id", "section_id", "section_type", "index"},
                )
                self.assertIn(rec["section_type"], CANONICAL_SECTION_TYPES)
                self.assertIsInstance(rec["index"], int)
                self.assertGreaterEqual(rec["index"], 0)
            # First section of first doc has 4 sentences indexed 0..3.
            first_sec = ctx_records[:4]
            self.assertEqual([r["index"] for r in first_sec], [0, 1, 2, 3])
            self.assertEqual(first_sec[0]["section_type"], "introduction")

    def test_refuses_forbidden_input_and_output_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, data_dir, out_dir = _build_synthetic_fixture(root, n_docs=2, dim=4)

            # Forbidden token in input path
            bad_pub = root / "output" / "private_corpus" / "public.jsonl"
            bad_pub.parent.mkdir(parents=True, exist_ok=True)
            bad_pub.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_context_jsonl(
                    public_jsonl=bad_pub,
                    documents_jsonl=data_dir / "documents.jsonl",
                    out_path=out_dir / "context.jsonl",
                )

            # Input outside output/
            outside_pub = root / "not_out" / "public.jsonl"
            outside_pub.parent.mkdir(parents=True, exist_ok=True)
            outside_pub.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_context_jsonl(
                    public_jsonl=outside_pub,
                    documents_jsonl=data_dir / "documents.jsonl",
                    out_path=out_dir / "context.jsonl",
                )

            # Forbidden output path inside tracked repo outside output/
            with self.assertRaises(ValueError):
                build_context_jsonl(
                    public_jsonl=public_path,
                    documents_jsonl=data_dir / "documents.jsonl",
                    out_path=REPO_ROOT / "analysis" / "bad_context.jsonl",
                )

            # Forbidden metadata value ('test_half') inside public.jsonl
            bad_meta_pub = root / "output" / "moves" / "bad_meta.jsonl"
            _write_jsonl(
                bad_meta_pub,
                [
                    {
                        "doc": "arxiv_cs__2612.99999",
                        "section": "sec-1",
                        "heading": "Introduction",
                        "use": "test_half",
                        "source": "arxiv",
                        "paragraphs": [{"frame": ["Sentence."]}],
                    }
                ],
            )
            with self.assertRaises(ValueError):
                build_context_jsonl(
                    public_jsonl=bad_meta_pub,
                    documents_jsonl=data_dir / "documents.jsonl",
                    out_path=out_dir / "context.jsonl",
                )


class LiveContextAblationRunnerTest(unittest.TestCase):
    def test_four_arm_ablation_logreg_and_mlp_atomic_json_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, data_dir, out_dir = _build_synthetic_fixture(root, n_docs=15, dim=6)
            had_torch = "torch" in sys.modules
            summary = run_context_ablation(
                public_jsonl=public_path,
                data_dir=data_dir,
                out_dir=out_dir,
                seed=0,
                held_out_fraction=0.2,
                margin=0.0,
                logreg_epochs=5,
                mlp_epochs=5,
                hidden_size=4,
                workers=1,
            )

            summary_path = out_dir / "ablation_summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertTrue((out_dir / "context.jsonl").is_file())

            disk_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(disk_summary["reference_provenance"], "llm_built")
            self.assertEqual(disk_summary["expert_count"], 0)
            self.assertIn("LLM-built", disk_summary["basis"])
            self.assertTrue(disk_summary["offline"])
            self.assertEqual(disk_summary["embedding_dim"], 6)
            if not had_torch:
                self.assertNotIn("torch", sys.modules)
            code = (
                "import sys, analysis.live_context_ablation; "
                "bad = [m for m in ('torch', 'transformers', 'onnxruntime') if m in sys.modules]; "
                "assert not bad, f'I9 violation: {bad}'"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")

            _assert_no_forbidden_keys(disk_summary, _FORBIDDEN_I8_KEYS)

            expected_arms = ("baseline", "section_only", "neighbours_only", "both")
            for model_name in ("logreg", "mlp"):
                self.assertIn(model_name, disk_summary["models"])
                model_block = disk_summary["models"][model_name]
                self.assertEqual(set(model_block["arms"].keys()), set(expected_arms))
                base_arm = model_block["arms"]["baseline"]
                self.assertEqual(base_arm["feature_dim"], 6)
                self.assertEqual(base_arm["delta_vs_baseline"], 0.0)
                self.assertEqual(base_arm["verdict"], "baseline")
                self.assertGreaterEqual(base_arm["wall_time_s"], 0.0)
                self.assertTrue(base_arm["per_move_f1"])

                sec_arm = model_block["arms"]["section_only"]
                n_types = len(sec_arm["section_types"])
                self.assertGreater(n_types, 0)
                self.assertEqual(sec_arm["feature_dim"], 6 + n_types)
                self.assertIn(sec_arm["verdict"], ("keep", "drop"))

                nb_arm = model_block["arms"]["neighbours_only"]
                self.assertEqual(nb_arm["feature_dim"], 18)
                self.assertIn(nb_arm["verdict"], ("keep", "drop"))

                both_arm = model_block["arms"]["both"]
                self.assertEqual(both_arm["feature_dim"], 18 + n_types)
                self.assertIn(both_arm["verdict"], ("keep", "drop"))

                # Delta consistency check
                for arm_name in ("section_only", "neighbours_only", "both"):
                    arm = model_block["arms"][arm_name]
                    expected_delta = arm["held_out_macro_f1"] - base_arm["held_out_macro_f1"]
                    self.assertAlmostEqual(arm["delta_vs_baseline"], expected_delta, places=6)
                    expected_verdict = "keep" if expected_delta > 0.0 else "drop"
                    self.assertEqual(arm["verdict"], expected_verdict)

            # Also verify no raw sentence text leaked into summary JSON.
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("Synthetic sentence", raw_json)
            self.assertEqual(summary["models"]["logreg"]["arms"]["baseline"]["held_out_macro_f1"],
                             disk_summary["models"]["logreg"]["arms"]["baseline"]["held_out_macro_f1"])

    def test_parallel_workers_match_sequential_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, data_dir, _ = _build_synthetic_fixture(root, n_docs=12, dim=6)
            out1 = root / "output" / "pt03_seq"
            out2 = root / "output" / "pt03_par"
            s1 = run_context_ablation(
                public_jsonl=public_path,
                data_dir=data_dir,
                out_dir=out1,
                logreg_epochs=4,
                mlp_epochs=4,
                hidden_size=4,
                workers=1,
            )
            s2 = run_context_ablation(
                public_jsonl=public_path,
                data_dir=data_dir,
                out_dir=out2,
                logreg_epochs=4,
                mlp_epochs=4,
                hidden_size=4,
                workers=2,
            )
            for model_name in ("logreg", "mlp"):
                for arm_name in ("baseline", "section_only", "neighbours_only", "both"):
                    a1 = s1["models"][model_name]["arms"][arm_name]
                    a2 = s2["models"][model_name]["arms"][arm_name]
                    self.assertEqual(a1["held_out_macro_f1"], a2["held_out_macro_f1"])
                    self.assertEqual(a1["delta_vs_baseline"], a2["delta_vs_baseline"])
                    self.assertEqual(a1["verdict"], a2["verdict"])
                    self.assertEqual(a1["per_move_f1"], a2["per_move_f1"])

    def test_accepts_llm_consensus_source_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, data_dir, out_dir = _build_synthetic_fixture(root, n_docs=10, dim=4)
            labels_path = data_dir / "labels.jsonl"
            # Rewrite source from slow_layer to llm_consensus (matching output/distill-r313/labels.jsonl)
            rewritten = []
            for line in labels_path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                rec["source"] = "llm_consensus"
                rewritten.append(rec)
            _write_jsonl(labels_path, rewritten)

            summary = run_context_ablation(
                public_jsonl=public_path,
                data_dir=data_dir,
                out_dir=out_dir,
                logreg_epochs=3,
                mlp_epochs=3,
                hidden_size=4,
                workers=1,
            )
            self.assertEqual(summary["reference_provenance"], "llm_built")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(
                summary["split"]["train"]["documents"] + summary["split"]["held_out"]["documents"],
                10,
            )

    def test_cli_entrypoint_runs_end_to_end(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, data_dir, out_dir = _build_synthetic_fixture(root, n_docs=10, dim=4)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(
                    [
                        "--public-jsonl",
                        str(public_path),
                        "--data-dir",
                        str(data_dir),
                        "--out-dir",
                        str(out_dir),
                        "--logreg-epochs",
                        "3",
                        "--mlp-epochs",
                        "3",
                        "--hidden-size",
                        "4",
                        "--workers",
                        "1",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["reference_provenance"], "llm_built")
            self.assertTrue((out_dir / "ablation_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
