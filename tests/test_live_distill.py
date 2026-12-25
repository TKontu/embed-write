"""Unit tests for DS-03 live corpus distillation pipeline (analysis/live_distill.py).

Offline, stdlib + numpy + onnxruntime tests using synthetic public-JSONL fixtures
and synthetic embeddings (zero private corpus text, zero GPU deps, zero network).
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import MappingProxyType

from analysis.bundle_fast_path import BundleMetadata
from analysis.live_distill import (
    load_public_sentences,
    main as cli_main,
    prepare_dataset,
    run_live_distillation,
    validate_label_source,
    validate_public_input_path,
    validate_safe_out_dir,
)
from analysis.signals import BANNED_WORDS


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
    return BundleMetadata(
        schema="mv135-production-bundle/1",
        bundle_dir=tmp_dir,
        bundle_sha256="a" * 64,
        manifest_sha256="b" * 64,
        calibration_sha256="c" * 64,
        role_classes=("claim", "evidence", "method", "other"),
        marks=("hedged",),
        temperatures=MappingProxyType({"role": 1.7188, "hedged": 1.25}),
        role_accept_tau=0.7302,
        mark_thresholds=MappingProxyType({"hedged": 0.4}),
        applied_overrides=MappingProxyType({}),
        encoder=MappingProxyType({"attention": "sdpa"}),
        input_config=MappingProxyType({"max_tokens": 2048}),
        dropout=0.1,
    )


def _write_synthetic_public_jsonl(path: Path, n_docs: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    templates = [
        ("We argue that modular bounds stabilize convergence.", "claim"),
        ("Table 2 shows a 14 percent reduction in variance across five seeds.", "evidence"),
        ("We partition each sample by document hash before fitting.", "method"),
    ]
    with path.open("w", encoding="utf-8") as fh:
        for d in range(n_docs):
            row = {
                "doc": f"arxiv_cs__synth_{d:03d}",
                "section": "sec-1",
                "area": "arxiv_cs",
                "use": "main",
                "heading": "Introduction",
                "source": "arxiv",
                "paragraphs": [
                    {
                        "text": " ".join(t[0] for t in templates),
                        "frame": [f"{t[0]} (case {d})" for t in templates],
                    }
                ],
            }
            fh.write(json.dumps(row) + "\n")


def _synthetic_embed_fn(texts: list[str]) -> list[list[float]]:
    vecs: list[list[float]] = []
    for idx, text in enumerate(texts):
        offset = ((idx % 5) - 2) * 0.03
        if "argue" in text:
            vecs.append([0.9 + offset, -0.3, -0.3, 0.1])
        elif "Table 2" in text:
            vecs.append([-0.3, 0.9 + offset, -0.3, -0.1])
        else:
            vecs.append([-0.3, -0.3, 0.9 + offset, 0.05])
    return vecs


def _synthetic_score_fn(texts: list[str]) -> dict[str, list[list[float]]]:
    role_logits: list[list[float]] = []
    for text in texts:
        if "argue" in text:
            role_logits.append([4.2, -1.0, -1.0, -1.5])
        elif "Table 2" in text:
            role_logits.append([-1.0, 4.2, -1.0, -1.5])
        else:
            role_logits.append([-1.0, -1.0, 4.2, -1.5])
    return {"role": role_logits}


class LiveDistillTests(unittest.TestCase):
    def test_module_imports_without_torch_or_transformers(self) -> None:
        code = (
            "import sys, analysis.live_distill; "
            "bad = [m for m in ('torch', 'transformers', 'safetensors', 'tokenizers') if m in sys.modules]; "
            "assert not bad, f'unexpected GPU imports at module load: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_d170_provenance_refuses_expert_source(self) -> None:
        self.assertEqual(validate_label_source("llm_consensus"), "llm_consensus")
        self.assertEqual(validate_label_source("slow_layer"), "slow_layer")
        with self.assertRaises(ValueError):
            validate_label_source("expert")
        with self.assertRaises(ValueError):
            validate_label_source("human")

    def test_public_input_path_validation_refuses_non_output_and_private_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Outside output/ must be refused
            outside = root / "public.jsonl"
            outside.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(outside)

            # Private / corpus / test_half paths must be refused even under output/
            for bad_name in ("corpus", "private", "test_half", "mv33"):
                bad_path = root / "output" / bad_name / "public.jsonl"
                bad_path.parent.mkdir(parents=True, exist_ok=True)
                bad_path.write_text("{}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_public_input_path(bad_path)

            # Clean output/ path is accepted
            good_path = root / "output" / "moves" / "public.jsonl"
            good_path.parent.mkdir(parents=True, exist_ok=True)
            good_path.write_text("{}\n", encoding="utf-8")
            self.assertEqual(validate_public_input_path(good_path), good_path.resolve())

    def test_tracked_repo_path_write_refusal(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "analysis" / "bad_out")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "docs" / "bad_out")
        # output/ inside repo is allowed
        ok = validate_safe_out_dir(repo_root / "output" / "distill-unit-test")
        self.assertEqual(ok, (repo_root / "output" / "distill-unit-test").resolve())

    def test_load_public_sentences_verifies_use_and_doc_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pub = Path(tmp) / "output" / "public.jsonl"
            _write_synthetic_public_jsonl(pub, n_docs=4)
            sentences, stats = load_public_sentences(pub)
            self.assertEqual(len(sentences), 12)
            self.assertEqual(stats["documents"], 4)
            self.assertEqual(stats["sentences"], 12)

            # Missing use or forbidden test_half must raise ValueError
            bad_use = Path(tmp) / "output" / "bad_use.jsonl"
            bad_use.write_text(
                json.dumps(
                    {
                        "doc": "arxiv_cs__001",
                        "section": "sec-1",
                        "use": "test_half",
                        "paragraphs": [{"text": "Hello world.", "frame": ["Hello world."]}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_public_sentences(bad_use)

    def test_end_to_end_prepare_and_cpu_distill_cycle_with_synthetic_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pub_path = root / "output" / "moves" / "public.jsonl"
            out_dir = root / "output" / "distill-test"
            _write_synthetic_public_jsonl(pub_path, n_docs=15)
            meta = _synthetic_bundle_metadata(root)

            prep_summary = prepare_dataset(
                input_path=pub_path,
                out_dir=out_dir,
                label_source="llm_consensus",
                bundle_metadata=meta,
                embed_fn=_synthetic_embed_fn,
                score_fn=_synthetic_score_fn,
            )
            self.assertEqual(prep_summary["reference_provenance"], "llm_built")
            self.assertEqual(prep_summary["counts"]["documents"], 15)
            self.assertEqual(prep_summary["counts"]["sentences"], 45)
            self.assertTrue((out_dir / "labels.jsonl").is_file())
            self.assertTrue((out_dir / "documents.jsonl").is_file())
            self.assertTrue((out_dir / "vectors.jsonl").is_file())
            self.assertTrue((out_dir / "prepare_summary.json").is_file())

            # Run two-cycle CPU distillation (logreg bootstrap + mlp candidate vs logreg ONNX)
            distill_summary = run_live_distillation(
                data_dir=out_dir,
                out_dir=out_dir,
                run_prefix="unit-r313",
                seed=0,
                held_out_fraction=0.25,
                min_reference_samples=3,
                max_f1_drop=0.0,
                logreg_epochs=30,
                mlp_epochs=25,
                hidden_size=8,
                bench_sentences=30,
                bench_warmup=5,
                threshold_ms=5.0,
            )

            self.assertTrue((out_dir / "distill_summary.json").is_file())
            cycle_lr = distill_summary["cycles"]["logreg_bootstrap"]
            cycle_mlp = distill_summary["cycles"]["mlp_candidate"]

            # Bootstrap adopts and exports ONNX with strict D-170 provenance
            self.assertTrue(cycle_lr["record"]["adopted"])
            self.assertEqual(cycle_lr["record"]["reference_provenance"], "llm_built")
            self.assertEqual(cycle_lr["record"]["expert_count"], 0)
            self.assertGreater(cycle_lr["record"]["consensus_count"], 0)
            self.assertIsNotNone(cycle_lr["record"]["onnx_path"])
            self.assertTrue(Path(cycle_lr["record"]["onnx_path"]).is_file())

            # Calibration ECE metrics present and finite
            cal_lr = cycle_lr["calibration"]
            self.assertGreaterEqual(cal_lr["ece_before"], 0.0)
            self.assertGreaterEqual(cal_lr["ece_after"], 0.0)
            self.assertGreater(cal_lr["temperature"], 0.0)

            # Second cycle evaluates MLP against logreg ONNX baseline and emits DS-04 drift report
            self.assertEqual(cycle_mlp["record"]["reference_provenance"], "llm_built")
            self.assertEqual(cycle_mlp["record"]["expert_count"], 0)
            self.assertIn("move", cycle_mlp["drift_report"]["kinds"])
            move_drift = cycle_mlp["drift_report"]["kinds"]["move"]
            self.assertGreater(move_drift["before_total"], 0)
            self.assertGreater(move_drift["after_total"], 0)

            # ONNX CPU benchmark on real dataset vectors passes < 5.0 ms/sentence
            bench = distill_summary["onnx_benchmark"]["logreg"]
            self.assertTrue(bench["passed"])
            self.assertLess(bench["median_ms"], 5.0)
            self.assertLess(bench["p95_ms"], 5.0)

            # I8 check: no banned aggregate quality words in summary payload
            all_text = " ".join(_walk_strings(distill_summary)).lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, all_text)

    def test_cli_refuses_tracked_repo_output_path(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            rc = cli_main(
                [
                    "run",
                    "--data-dir",
                    str(repo_root / "output" / "nonexistent"),
                    "--out",
                    str(repo_root / "analysis" / "illegal_dir"),
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("refus", buf_err.getvalue().lower())


if __name__ == "__main__":
    unittest.main()
