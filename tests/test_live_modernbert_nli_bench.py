"""Unit tests for analysis.live_modernbert_nli_bench (R313/A839, LY-01, D-206 Part 1.4)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from typing import Any

from analysis.signals import BANNED_WORDS, lint_non_directive_label


def _make_fake_bench_payload(
    *,
    scale: int,
    peak_vram_mb: float = 4120.5,
    median_ms: float = 185.25,
    p95_ms: float = 212.5,
    max_ms: float = 225.0,
    cold_initial_ms: float = 310.75,
    move_gated_off: bool = True,
    i4_all_valid: bool = True,
    i8_d197_all_clean: bool = True,
    source_coverage_confirmed_layer: bool = True,
    single_embed_call_per_request: bool = True,
    extra_stage_key: str | None = None,
) -> dict[str, Any]:
    stages: dict[str, dict[str, float]] = {
        "embed_ms": {"mean_ms": 20.1, "median_ms": 19.5, "p95_ms": 24.0, "max_ms": 25.0},
        "classify_ms": {"mean_ms": 26.2, "median_ms": 25.4, "p95_ms": 29.0, "max_ms": 30.0},
        "redundancy_ms": {"mean_ms": 2.1, "median_ms": 2.0, "p95_ms": 2.5, "max_ms": 2.7},
        "contextual_density_ms": {"mean_ms": 34.0, "median_ms": 33.2, "p95_ms": 38.0, "max_ms": 40.0},
        "cross_section_consistency_ms": {"mean_ms": 58.0, "median_ms": 56.5, "p95_ms": 66.0, "max_ms": 70.0},
        "section_pacing_ms": {"mean_ms": 0.6, "median_ms": 0.55, "p95_ms": 0.8, "max_ms": 0.9},
        "source_coverage_ms": {"mean_ms": 40.0, "median_ms": 39.1, "p95_ms": 45.0, "max_ms": 48.0},
        "marks_ms": {"mean_ms": 0.08, "median_ms": 0.07, "p95_ms": 0.1, "max_ms": 0.12},
    }
    if extra_stage_key is not None:
        stages[extra_stage_key] = {"mean_ms": 1.0, "median_ms": 1.0, "p95_ms": 1.0, "max_ms": 1.0}

    return {
        "schema": "ly01-live-onnx-service-bench/1",
        "basis": "LLM-built / synthetic benchmark (provisional)",
        "offline": True,
        "fast_classifier": "modernbert-hf",
        "embedder": "bge-m3",
        "device": "cuda",
        "scale_sentences": scale,
        "n_sentences": scale,
        "cold_initial_ms": cold_initial_ms,
        "peak_vram_mb": peak_vram_mb,
        "latency_ms": {
            "mean_ms": median_ms + 3.0,
            "median_ms": median_ms,
            "p95_ms": p95_ms,
            "max_ms": max_ms,
            "target_ms": 100.0,
        },
        "stage_breakdown_ms": stages,
        "gate_verification": {
            "http_status": 200,
            "batch_size": scale,
            "total_signals_per_request": 20 + scale,
            "emitted_kinds": [
                "contextual_density",
                "cross_section_consistency",
                "mark",
                "redundancy",
                "section_pacing",
                "source_coverage",
            ],
            "move_gated_off_under_i6": move_gated_off,
            "i4_all_valid": i4_all_valid,
            "i8_d197_all_clean": i8_d197_all_clean,
            "source_coverage_confirmed_layer": source_coverage_confirmed_layer,
            "single_embed_call_per_request": single_embed_call_per_request,
        },
        "cache_stats": {
            "embed_cache": {
                "hits": scale * 10,
                "misses": scale + 13,
                "embed_calls": 14,
                "evictions": 0,
                "size": scale + 13,
                "max_entries": 16384,
            },
            "section_cache": {
                "hits": 52,
                "misses": 18,
                "evictions": 0,
                "size": 18,
                "max_sections": 512,
                "forward_calls": 18,
                "windowed_calls": 0,
            },
        },
    }


class TestImportIsolation(unittest.TestCase):
    """I9: analysis.live_modernbert_nli_bench must be stdlib-only at import time."""

    def test_import_does_not_load_ml_or_numpy(self) -> None:
        code = (
            "import sys; "
            "import analysis.live_modernbert_nli_bench; "
            "bad = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'unexpected top-level imports: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class TestValidateOutputDir(unittest.TestCase):
    """Output path safety guard refuses tracked repo dirs and private tokens."""

    def test_refuses_tracked_repo_paths_outside_output(self) -> None:
        from analysis.live_modernbert_nli_bench import validate_output_dir

        repo_root = Path(__file__).resolve().parents[1]
        for bad in (
            repo_root / "docs" / "discovery",
            repo_root / "analysis" / "tmp_out",
            repo_root,
        ):
            with self.assertRaises(ValueError):
                validate_output_dir(bad)

    def test_refuses_forbidden_private_tokens(self) -> None:
        from analysis.live_modernbert_nli_bench import validate_output_dir

        with self.assertRaises(ValueError):
            validate_output_dir(Path("/tmp/test_half_bench"))
        with self.assertRaises(ValueError):
            validate_output_dir(Path("/tmp/private_corpus_out"))

    def test_allows_repo_output_and_tmp_dirs(self) -> None:
        from analysis.live_modernbert_nli_bench import validate_output_dir

        repo_root = Path(__file__).resolve().parents[1]
        ok_repo = validate_output_dir(repo_root / "output" / "ly01-modernbert-nli-test")
        self.assertEqual(ok_repo, (repo_root / "output" / "ly01-modernbert-nli-test").resolve())

        with tempfile.TemporaryDirectory() as tmp:
            ok_tmp = validate_output_dir(Path(tmp) / "bench_out")
            self.assertEqual(ok_tmp, (Path(tmp) / "bench_out").resolve())


class TestSummarizeScaleRun(unittest.TestCase):
    """summarize_scale_run enforces VRAM threshold, I4/I6 invariants, and I8 hygiene."""

    def test_vram_limit_boundary_pass_and_fail(self) -> None:
        from analysis.live_modernbert_nli_bench import VRAM_LIMIT_MB, summarize_scale_run

        self.assertEqual(VRAM_LIMIT_MB, 5500.0)
        at_limit = summarize_scale_run(12, _make_fake_bench_payload(scale=12, peak_vram_mb=5500.0))
        self.assertTrue(at_limit["vram_under_limit"])
        self.assertEqual(at_limit["peak_vram_mb"], 5500.0)
        self.assertEqual(at_limit["scale_sentences"], 12)
        self.assertEqual(at_limit["warm_e2e_median_ms"], 185.25)
        self.assertEqual(at_limit["warm_e2e_p95_ms"], 212.5)
        self.assertEqual(at_limit["warm_e2e_max_ms"], 225.0)
        self.assertEqual(at_limit["cold_e2e_ms"], 310.75)
        self.assertEqual(at_limit["signals_per_request"], 32)
        self.assertTrue(at_limit["move_gated_off_under_i6"])
        self.assertTrue(at_limit["i4_all_valid"])
        self.assertTrue(at_limit["i8_d197_all_clean"])
        self.assertTrue(at_limit["source_coverage_confirmed_layer"])
        self.assertTrue(at_limit["single_embed_call_per_request"])
        self.assertIn("embed_ms", at_limit["stage_medians_ms"])
        self.assertIn("hits", at_limit["embed_cache_stats"])
        self.assertIn("hits", at_limit["section_cache_stats"])

        over_limit = summarize_scale_run(30, _make_fake_bench_payload(scale=30, peak_vram_mb=5500.01))
        self.assertFalse(over_limit["vram_under_limit"])

    def test_rejects_missing_or_invalid_invariant_fields(self) -> None:
        from analysis.live_modernbert_nli_bench import summarize_scale_run

        missing_i4 = _make_fake_bench_payload(scale=12)
        del missing_i4["gate_verification"]["i4_all_valid"]
        with self.assertRaises(ValueError):
            summarize_scale_run(12, missing_i4)

        non_bool_i6 = _make_fake_bench_payload(scale=12)
        non_bool_i6["gate_verification"]["move_gated_off_under_i6"] = "yes"
        with self.assertRaises(ValueError):
            summarize_scale_run(12, non_bool_i6)

        missing_vram = _make_fake_bench_payload(scale=12)
        missing_vram["peak_vram_mb"] = None
        with self.assertRaises(ValueError):
            summarize_scale_run(12, missing_vram)

    def test_emits_zero_i8_banned_keys_and_rejects_banned_stage_key(self) -> None:
        from analysis.live_modernbert_nli_bench import summarize_scale_run

        clean = summarize_scale_run(12, _make_fake_bench_payload(scale=12))
        blob = json.dumps(clean, sort_keys=True)
        lint_non_directive_label(blob)
        for banned in BANNED_WORDS:
            self.assertNotIn(banned, blob.lower())

        poisoned = _make_fake_bench_payload(scale=12, extra_stage_key="quality_score_ms")
        with self.assertRaises(ValueError):
            summarize_scale_run(12, poisoned)


class TestRunCoresidentScaleSuiteAndCli(unittest.TestCase):
    """run_coresident_scale_suite delegates exact flags, writes 0o600 atomic JSONs, and parses CLI."""

    def test_suite_passes_exact_kwargs_and_writes_0600_atomic_outputs(self) -> None:
        from analysis.live_modernbert_nli_bench import (
            DEFAULT_HF_MODEL_DIR,
            DEFAULT_PACING_ENVELOPE,
            DEFAULT_SCALES,
            run_coresident_scale_suite,
        )

        self.assertEqual(DEFAULT_HF_MODEL_DIR, Path("/work/embed-write/output/hf-rhetorical-moves-v1"))
        self.assertEqual(
            DEFAULT_PACING_ENVELOPE,
            Path("/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json"),
        )
        self.assertEqual(DEFAULT_SCALES, (12, 30, 60))

        recorded_calls: list[dict[str, Any]] = []

        def fake_bench(**kwargs: Any) -> dict[str, Any]:
            recorded_calls.append(dict(kwargs))
            scale = int(kwargs["scale_sentences"])
            return _make_fake_bench_payload(
                scale=scale,
                peak_vram_mb=4200.0 + scale * 5.0,
                median_ms=120.0 + scale * 2.0,
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "suite_out"
            summary = run_coresident_scale_suite(
                out_dir=out_dir,
                scales=(12, 30, 60),
                warmup=3,
                repeats=10,
                device="cuda",
                benchmark_fn=fake_bench,
            )

            self.assertEqual([c["scale_sentences"] for c in recorded_calls], [12, 30, 60])
            for call in recorded_calls:
                self.assertEqual(call["fast_classifier"], "modernbert-hf")
                self.assertEqual(Path(call["hf_model_dir"]), DEFAULT_HF_MODEL_DIR)
                self.assertEqual(call["embedder"], "bge-m3")
                self.assertEqual(call["device"], "cuda")
                self.assertIs(call["enable_contextual_density"], True)
                self.assertIs(call["enable_cross_section_consistency"], True)
                self.assertIs(call["enable_section_pacing"], True)
                self.assertEqual(Path(call["pacing_envelope_path"]), DEFAULT_PACING_ENVELOPE)
                self.assertIs(call["enable_source_coverage"], True)
                self.assertIs(call["enable_marks"], True)
                self.assertIs(call["enable_nli"], True)
                self.assertEqual(call["warmup"], 3)
                self.assertEqual(call["repeats"], 10)

            self.assertEqual(summary["basis"], "llm_built_synthetic_provisional")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertTrue(summary["all_vram_under_5500_mb"])
            self.assertTrue(summary["all_invariants_clean"])

            for scale in (12, 30, 60):
                per_file = out_dir / f"bench_summary_modernbert_nli_{scale}.json"
                self.assertTrue(per_file.is_file())
                mode = stat.S_IMODE(os.stat(per_file).st_mode)
                self.assertEqual(mode, 0o600)
                expected_sha = hashlib.sha256(per_file.read_bytes()).hexdigest()
                self.assertEqual(summary["per_scale_sha256"][str(scale)], expected_sha)

            combined = out_dir / "summary.json"
            self.assertTrue(combined.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(combined).st_mode), 0o600)
            loaded = json.loads(combined.read_text(encoding="utf-8"))
            self.assertEqual(loaded["basis"], "llm_built_synthetic_provisional")
            self.assertEqual(loaded["expert_count"], 0)
            self.assertEqual(loaded["cost_usd"], 0.0)
            self.assertEqual(len(loaded["runs"]), 3)

    def test_suite_flags_failed_invariants_and_over_vram(self) -> None:
        from analysis.live_modernbert_nli_bench import run_coresident_scale_suite

        def bad_bench(**kwargs: Any) -> dict[str, Any]:
            scale = int(kwargs["scale_sentences"])
            return _make_fake_bench_payload(
                scale=scale,
                peak_vram_mb=5600.0 if scale == 60 else 4100.0,
                move_gated_off=(scale != 30),
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "suite_fail"
            summary = run_coresident_scale_suite(
                out_dir=out_dir,
                scales=(12, 30, 60),
                benchmark_fn=bad_bench,
            )
            self.assertFalse(summary["all_vram_under_5500_mb"])
            self.assertFalse(summary["all_invariants_clean"])

    def test_isolated_subprocess_retries_with_methods_first_on_dirty_edit_p1_exit(self) -> None:
        from unittest import mock

        from analysis import live_modernbert_nli_bench as mod

        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
            calls.append(list(cmd))
            if "--_worker-reorder-methods-first" not in cmd:
                return subprocess.CompletedProcess(
                    cmd,
                    mod._DIRTY_EDIT_P1_EXIT_CODE,
                    stdout="",
                    stderr=mod._DIRTY_EDIT_P1_ERR,
                )
            out_idx = cmd.index("--_worker-raw-out") + 1
            raw_path = Path(cmd[out_idx])
            raw_path.write_text(
                json.dumps(_make_fake_bench_payload(scale=12, peak_vram_mb=4100.0)),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "iso_fallback"
            with mock.patch.object(mod.subprocess, "run", side_effect=fake_run):
                summary = mod.run_coresident_scale_suite(
                    out_dir=out_dir,
                    scales=(12,),
                    benchmark_fn=None,
                )
            self.assertEqual(len(calls), 2)
            self.assertNotIn("--_worker-reorder-methods-first", calls[0])
            self.assertIn("--_worker-reorder-methods-first", calls[1])
            self.assertEqual(
                summary["runs"][0]["scale_dirty_edit_workaround"],
                mod._DIRTY_EDIT_WORKAROUND_TAG,
            )
            self.assertTrue(summary["all_vram_under_5500_mb"])
            self.assertTrue(summary["all_invariants_clean"])

    def test_cli_parser_defaults_and_overrides(self) -> None:
        from analysis.live_modernbert_nli_bench import (
            DEFAULT_HF_MODEL_DIR,
            DEFAULT_PACING_ENVELOPE,
            build_parser,
        )

        parser = build_parser()
        args = parser.parse_args(["--out-dir", "/tmp/bench-dir"])
        self.assertEqual(args.out_dir, Path("/tmp/bench-dir"))
        self.assertEqual(args.scales, [12, 30, 60])
        self.assertEqual(args.warmup, 3)
        self.assertEqual(args.repeats, 10)
        self.assertEqual(args.device, "cuda")
        self.assertEqual(args.hf_model_dir, DEFAULT_HF_MODEL_DIR)
        self.assertEqual(args.pacing_envelope_json, DEFAULT_PACING_ENVELOPE)

        custom = parser.parse_args(
            [
                "--out-dir",
                "/tmp/custom-dir",
                "--scales",
                "12",
                "60",
                "--warmup",
                "1",
                "--repeats",
                "4",
                "--device",
                "cpu",
                "--hf-model-dir",
                "/tmp/hf",
                "--pacing-envelope-json",
                "/tmp/env.json",
            ]
        )
        self.assertEqual(custom.scales, [12, 60])
        self.assertEqual(custom.warmup, 1)
        self.assertEqual(custom.repeats, 4)
        self.assertEqual(custom.device, "cpu")
        self.assertEqual(custom.hf_model_dir, Path("/tmp/hf"))
        self.assertEqual(custom.pacing_envelope_json, Path("/tmp/env.json"))
        self.assertIs(args.enable_async_nli, False)

        async_args = parser.parse_args(["--out-dir", "/tmp/bench-dir", "--enable-async-nli"])
        self.assertIs(async_args.enable_async_nli, True)

    def test_run_worker_guards_missing_raw_out_and_disallowed_parent_dir(self) -> None:
        from analysis.live_modernbert_nli_bench import _run_worker, build_parser, main

        parser = build_parser()
        missing_out = parser.parse_args(["--out-dir", "/tmp/x", "--_worker-scale", "12"])
        with self.assertRaises(ValueError):
            _run_worker(missing_out)

        rc = main(["--out-dir", "/tmp/x", "--_worker-scale", "12"])
        self.assertEqual(rc, 2)

        repo_root = Path(__file__).resolve().parents[1]
        bad_parent = parser.parse_args(
            [
                "--out-dir",
                "/tmp/x",
                "--_worker-scale",
                "12",
                "--_worker-raw-out",
                str(repo_root / "docs" / "disallowed.json"),
            ]
        )
        with self.assertRaises(ValueError):
            _run_worker(bad_parent)

    def test_suite_propagates_enable_async_nli_and_summarizes_async_fields(self) -> None:
        from analysis.live_modernbert_nli_bench import run_coresident_scale_suite

        recorded: list[dict[str, Any]] = []

        def fake_bench(**kwargs: Any) -> dict[str, Any]:
            recorded.append(dict(kwargs))
            scale = int(kwargs["scale_sentences"])
            payload = _make_fake_bench_payload(scale=scale, peak_vram_mb=4050.0, median_ms=48.0, p95_ms=62.0)
            payload["enable_async_nli"] = True
            payload["confirmed_cache_hit_latency_ms"] = {
                "mean_ms": 42.0,
                "median_ms": 41.5,
                "p95_ms": 49.0,
                "max_ms": 51.0,
            }
            payload["async_nli_stats"] = {
                "submitted": 14,
                "completed": 2,
                "cache_hits": 10,
                "cache_misses": 14,
                "stale_discards": 12,
                "in_flight": 0,
                "cache_size": 2,
                "max_entries": 128,
                "evictions": 0,
                "errors": 0,
            }
            return payload

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_coresident_scale_suite(
                out_dir=Path(tmp) / "async_out",
                scales=(12,),
                enable_async_nli=True,
                benchmark_fn=fake_bench,
            )
            self.assertIs(recorded[0]["enable_async_nli"], True)
            self.assertIs(summary["enable_async_nli"], True)
            self.assertEqual(summary["runs"][0]["confirmed_cache_hit_median_ms"], 41.5)
            self.assertEqual(summary["runs"][0]["async_nli_stats"]["stale_discards"], 12)
            self.assertTrue(summary["all_invariants_clean"])


class TestPublicOodBenchmarkMode(unittest.TestCase):
    """R313/A845: public-OOD path guard, streaming loader, CLI flags, and counts-only OOD suite."""

    def test_validate_public_ood_path_refuses_private_and_allows_public_or_tmp(self) -> None:
        from analysis.live_modernbert_nli_bench import validate_public_ood_path

        repo_root = Path(__file__).resolve().parents[1]
        for bad in (
            Path("/tmp/test_half/sections.jsonl"),
            Path("/tmp/private_corpus/sections.jsonl"),
            Path("/tmp/mv33_eval/sections.jsonl"),
            repo_root / "corpus" / "sections.jsonl",
            repo_root / "docs" / "sections.jsonl",
            Path("/etc/passwd"),
        ):
            with self.assertRaises(ValueError, msg=f"expected refusal for {bad}"):
                validate_public_ood_path(bad)

        ok_ood = validate_public_ood_path(
            Path("/work/embed-write/output/public-ood-eval/sections.jsonl")
        )
        self.assertEqual(
            ok_ood,
            Path("/work/embed-write/output/public-ood-eval/sections.jsonl").resolve(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_file = Path(tmp) / "sections.jsonl"
            tmp_file.write_text("", encoding="utf-8")
            self.assertEqual(validate_public_ood_path(tmp_file), tmp_file.resolve())

    def test_load_public_ood_documents_streams_groups_sorts_filters_and_caps(self) -> None:
        from analysis.live_modernbert_nli_bench import load_public_ood_documents

        def _make_section_row(doc: str, sec: str, heading: str, sents: list[str]) -> str:
            return json.dumps(
                {
                    "doc": doc,
                    "section": sec,
                    "heading": heading,
                    "paragraphs": [{"paragraph": 0, "text": " ".join(sents)}],
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "sections.jsonl"
            lines = [
                # Unsorted order; doc_z should come after doc_a
                _make_section_row(
                    "doc_z",
                    "intro",
                    "Introduction",
                    [
                        "First unique sentence in doc Z introduction section.",
                        "Second unique sentence in doc Z introduction section.",
                        "Third unique sentence in doc Z introduction section.",
                        "Fourth unique sentence in doc Z introduction section.",
                    ],
                ),
                _make_section_row(
                    "doc_z",
                    "methods",
                    "Methods",
                    [
                        "Fifth unique sentence in doc Z methods section.",
                        "Sixth unique sentence in doc Z methods section.",
                        "Seventh unique sentence in doc Z methods section.",
                        "Eighth unique sentence in doc Z methods section.",
                    ],
                ),
                # Single-section doc -> must be skipped
                _make_section_row(
                    "doc_one_sec",
                    "only",
                    "Only Section",
                    [f"Sentence {i} in single section document for skipping." for i in range(8)],
                ),
                # Too few sentences (< 6) -> must be skipped
                _make_section_row(
                    "doc_short",
                    "s1",
                    "Short One",
                    ["First short doc sentence.", "Second short doc sentence."],
                ),
                _make_section_row(
                    "doc_short",
                    "s2",
                    "Short Two",
                    ["Third short doc sentence.", "Fourth short doc sentence."],
                ),
                # Valid doc_a (should sort first)
                _make_section_row(
                    "doc_a",
                    "s1",
                    "Background",
                    [f"Doc A background sentence number {i} with enough words." for i in range(5)],
                ),
                _make_section_row(
                    "doc_a",
                    "s2",
                    "Results",
                    [f"Doc A results sentence number {i} with enough words." for i in range(5)],
                ),
                # Valid doc_m (should sort second, excluded when max_docs=2 -> actually doc_a, doc_m selected, doc_z excluded)
                _make_section_row(
                    "doc_m",
                    "s1",
                    "Overview",
                    [f"Doc M overview sentence number {i} with enough words." for i in range(4)],
                ),
                _make_section_row(
                    "doc_m",
                    "s2",
                    "Discussion",
                    [f"Doc M discussion sentence number {i} with enough words." for i in range(4)],
                ),
            ]
            jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            docs = load_public_ood_documents(jsonl, max_docs=2, max_sentences_per_doc=7)
            self.assertEqual(len(docs), 2)
            self.assertEqual([d["doc_id"] for d in docs], ["doc_a", "doc_m"])

            # doc_a has 10 sentences total, capped at 7, preserving both sections (5 + 2)
            self.assertEqual(docs[0]["sentence_count"], 7)
            self.assertEqual(docs[0]["section_count"], 2)
            self.assertEqual(len(docs[0]["items"]), 7)
            self.assertEqual(docs[0]["items"][0]["section_id"], "s1")
            self.assertEqual(docs[0]["items"][0]["section_heading"], "Background")
            self.assertEqual(docs[0]["items"][5]["section_id"], "s2")
            self.assertEqual(docs[0]["items"][5]["section_heading"], "Results")
            self.assertEqual(len({it["id"] for it in docs[0]["items"]}), 7)

            # doc_m has 8 sentences total, capped at 7 (4 + 3)
            self.assertEqual(docs[1]["sentence_count"], 7)
            self.assertEqual(docs[1]["section_count"], 2)
            # Node IDs must be disjoint across documents even when section_ids match
            ids_0 = {it["id"] for it in docs[0]["items"]}
            ids_1 = {it["id"] for it in docs[1]["items"]}
            self.assertTrue(ids_0.isdisjoint(ids_1))

    def test_cli_parser_ood_flags_defaults_and_overrides(self) -> None:
        from analysis.live_modernbert_nli_bench import build_parser

        parser = build_parser()
        default_args = parser.parse_args(["--out-dir", "/tmp/bench-dir"])
        self.assertIsNone(default_args.ood_sections_jsonl)
        self.assertEqual(default_args.ood_max_docs, 5)
        self.assertEqual(default_args.ood_max_sentences, 60)

        ood_args = parser.parse_args(
            [
                "--out-dir",
                "/tmp/ood-out",
                "--ood-sections-jsonl",
                "/work/embed-write/output/public-ood-eval/sections.jsonl",
                "--ood-max-docs",
                "3",
                "--ood-max-sentences",
                "45",
                "--enable-async-nli",
            ]
        )
        self.assertEqual(
            ood_args.ood_sections_jsonl,
            Path("/work/embed-write/output/public-ood-eval/sections.jsonl"),
        )
        self.assertEqual(ood_args.ood_max_docs, 3)
        self.assertEqual(ood_args.ood_max_sentences, 45)
        self.assertIs(ood_args.enable_async_nli, True)

    def test_run_public_ood_suite_writes_strictly_counts_only_0600_json(self) -> None:
        from analysis.live_modernbert_nli_bench import run_public_ood_suite

        secret_prose = "QUARTZ_CALIBRATION_PROSE_TOKEN_NEVER_WRITE_TO_JSON"
        secret_heading = "UNIQUE_HEADING_TOKEN_NEVER_WRITE"
        secret_doc_title = "SECRET_OOD_DOC_TITLE_TOKEN"

        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "sections.jsonl"
            out_dir = Path(tmp) / "ood_out"
            rows = [
                {
                    "doc": f"{secret_doc_title}_1",
                    "section": "sec_a",
                    "heading": f"{secret_heading}_A",
                    "paragraphs": [
                        {
                            "paragraph": 0,
                            "text": " ".join(
                                f"{secret_prose} sentence A{i} measured on bench."
                                for i in range(4)
                            ),
                        }
                    ],
                },
                {
                    "doc": f"{secret_doc_title}_1",
                    "section": "sec_b",
                    "heading": f"{secret_heading}_B",
                    "paragraphs": [
                        {
                            "paragraph": 0,
                            "text": " ".join(
                                f"{secret_prose} sentence B{i} measured on bench."
                                for i in range(4)
                            ),
                        }
                    ],
                },
            ]
            jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            def fake_ood_runner(
                docs: tuple[dict[str, Any], ...], **_kwargs: Any
            ) -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                for d in docs:
                    out.append(
                        {
                            "doc_index": d["doc_index"],
                            "doc_id_sha256": d["doc_id_sha256"],
                            "section_count": d["section_count"],
                            "sentence_count": d["sentence_count"],
                            "cold_e2e_ms": 180.5,
                            "warm_e2e_median_ms": 42.1,
                            "warm_e2e_p95_ms": 51.3,
                            "warm_e2e_max_ms": 54.0,
                            "confirmed_cache_hit_median_ms": 19.2,
                            "confirmed_cache_hit_p95_ms": 22.8,
                            "stage_medians_ms": {
                                "embed_ms": 12.0,
                                "classify_ms": 18.0,
                                "redundancy_ms": 1.2,
                                "contextual_density_ms": 1.1,
                                "cross_section_consistency_ms": 2.4,
                                "section_pacing_ms": 0.4,
                                "source_coverage_ms": 1.8,
                                "marks_ms": 0.1,
                            },
                            "peak_vram_mb": 4088.5,
                            "vram_limit_mb": 5500.0,
                            "vram_under_limit": True,
                            "signals_per_request": 14,
                            "emitted_kinds": [
                                "contextual_density",
                                "mark",
                                "section_pacing",
                                "source_coverage",
                            ],
                            "move_gated_off_under_i6": True,
                            "i4_all_valid": True,
                            "i8_d197_all_clean": True,
                            "d198_all_symmetric": True,
                            "d199_paired_context_valid": True,
                            "stw_signal_v2_valid": True,
                            "source_coverage_confirmed_layer": True,
                            "single_embed_call_per_request": True,
                            "async_nli_stats": {
                                "submitted": 14,
                                "completed": 1,
                                "cache_hits": 10,
                                "cache_misses": 14,
                                "stale_discards": 13,
                                "in_flight": 0,
                                "cache_size": 1,
                                "max_entries": 128,
                                "evictions": 0,
                                "errors": 0,
                            },
                        }
                    )
                return out

            summary = run_public_ood_suite(
                sections_jsonl=jsonl,
                out_dir=out_dir,
                max_docs=5,
                max_sentences_per_doc=60,
                enable_async_nli=True,
                ood_runner_fn=fake_ood_runner,
            )

            self.assertTrue(summary["all_vram_under_5500_mb"])
            self.assertTrue(summary["all_invariants_clean"])
            self.assertEqual(summary["total_errors"], 0)
            self.assertEqual(summary["total_stale_discards"], 13)
            self.assertEqual(summary["total_cache_hits"], 10)
            self.assertIn("host_loadavg", summary)
            self.assertEqual(len(summary["host_loadavg"]), 3)
            self.assertEqual(summary["doc_count"], 1)

            summary_path = out_dir / "summary.json"
            doc_path = out_dir / "bench_summary_ood_doc_00.json"
            self.assertTrue(summary_path.is_file())
            self.assertTrue(doc_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(doc_path).st_mode), 0o600)

            for artifact in (summary_path, doc_path):
                raw = artifact.read_text(encoding="utf-8")
                self.assertNotIn(secret_prose, raw)
                self.assertNotIn(secret_heading, raw)
                self.assertNotIn(secret_doc_title, raw)
                lint_non_directive_label(raw)
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, raw.lower())

    def test_verify_ood_batch_response_validates_signal_v2_and_invariants(self) -> None:
        from analysis.live_modernbert_nli_bench import _verify_ood_batch_response
        from analysis.signal_contract import SignalProvenance, build_signal_v2

        sc_sig = build_signal_v2(
            node_id="s1",
            level="document",
            kind="source_coverage",
            subkind="unaddressed_source_item",
            label="Unaddressed source fact",
            confidence=0.88,
            method_ref="d192/source_coverage",
            layer="confirmed",
            provenance=SignalProvenance(
                basis="llm_built",
                expert_count=0,
            ),
            observation="unaddressed",
            section_id="sec1",
            section_heading="Methods",
            computed_at="2026-12-27T00:00:00Z",
        )
        payload = {"results": [{"id": "s1", "result": {"signals": [sc_sig]}}]}
        ver = _verify_ood_batch_response(
            200,
            payload,
            ["s1"],
            expect_confirmed_nli=True,
            single_embed_call_per_request=True,
        )
        self.assertTrue(ver["move_gated_off_under_i6"])
        self.assertTrue(ver["i4_all_valid"])
        self.assertTrue(ver["i8_d197_all_clean"])
        self.assertTrue(ver["d198_all_symmetric"])
        self.assertTrue(ver["d199_paired_context_valid"])
        self.assertTrue(ver["stw_signal_v2_valid"])
        self.assertTrue(ver["source_coverage_confirmed_layer"])
        self.assertTrue(ver["single_embed_call_per_request"])

    def test_accumulate_ood_verification_preserves_early_invariant_failure(self) -> None:
        from analysis.live_modernbert_nli_bench import _accumulate_ood_verification

        cold = {
            "signals_per_request": 4,
            "emitted_kinds": ["redundancy", "source_coverage"],
            "move_gated_off_under_i6": True,
            "i4_all_valid": True,
            "i8_d197_all_clean": False,  # early failure on cold pass
            "d198_all_symmetric": True,
            "d199_paired_context_valid": True,
            "stw_signal_v2_valid": True,
            "source_coverage_confirmed_layer": True,
            "single_embed_call_per_request": True,
        }
        warmup = {
            "signals_per_request": 5,
            "emitted_kinds": ["redundancy", "source_coverage"],
            "move_gated_off_under_i6": True,
            "i4_all_valid": True,
            "i8_d197_all_clean": True,
            "d198_all_symmetric": False,  # early failure on warmup pass
            "d199_paired_context_valid": True,
            "stw_signal_v2_valid": True,
            "source_coverage_confirmed_layer": True,
            "single_embed_call_per_request": True,
        }
        final_clean = {
            "signals_per_request": 6,
            "emitted_kinds": ["mark", "redundancy", "source_coverage"],
            "move_gated_off_under_i6": True,
            "i4_all_valid": True,
            "i8_d197_all_clean": True,
            "d198_all_symmetric": True,
            "d199_paired_context_valid": True,
            "stw_signal_v2_valid": True,
            "source_coverage_confirmed_layer": True,
            "single_embed_call_per_request": True,
        }
        acc = _accumulate_ood_verification(None, cold)
        acc = _accumulate_ood_verification(acc, warmup)
        acc = _accumulate_ood_verification(acc, final_clean)
        self.assertFalse(acc["i8_d197_all_clean"])
        self.assertFalse(acc["d198_all_symmetric"])
        self.assertTrue(acc["move_gated_off_under_i6"])
        self.assertTrue(acc["i4_all_valid"])
        self.assertEqual(acc["signals_per_request"], 6)
        self.assertEqual(acc["emitted_kinds"], ["mark", "redundancy", "source_coverage"])

    def test_run_ood_worker_accumulates_invariants_and_records_stage_timings_without_async_nli(self) -> None:
        import argparse
        import json
        from unittest.mock import patch
        import analysis.live_modernbert_nli_bench as bench
        import service.live_analysis_server as las

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ood_jsonl = tmp_path / "public_ood_sections.jsonl"
            records = [
                {
                    "doc_id": "ood-doc-001",
                    "section_id": "intro",
                    "section_heading": "Introduction",
                    "text": (
                        "First neutral sentence in introduction. "
                        "Second neutral sentence in introduction. "
                        "Third neutral sentence in introduction."
                    ),
                },
                {
                    "doc_id": "ood-doc-001",
                    "section_id": "methods",
                    "section_heading": "Methods",
                    "text": (
                        "First neutral sentence in methods. "
                        "Second neutral sentence in methods. "
                        "Third neutral sentence in methods."
                    ),
                },
            ]
            ood_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            raw_out = tmp_path / "ood_raw.json"

            captured_stage_timings: list[object] = []
            post_call_idx = {"n": 0}

            class _FakeService:
                address = ("127.0.0.1", 12345)
                async_nli = None

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            class _FakeHandler:
                def shutdown(self):
                    return None

            def fake_build_service(**kwargs):
                captured_stage_timings.append(kwargs.get("stage_timings"))
                return _FakeService(), _FakeHandler()

            def fake_post_batch(_host, _port, items):
                post_call_idx["n"] += 1
                # First (cold) request fails I6 by leaking a "move" signal; later requests are clean.
                if post_call_idx["n"] == 1:
                    sigs = [
                        {
                            "node_id": items[0]["id"],
                            "level": "sentence",
                            "kind": "move",
                            "value": "report_finding",
                            "confidence": 0.9,
                            "method_ref": "fast/test",
                            "layer": "provisional",
                            "computed_at": "2026-12-27T00:00:00Z",
                        }
                    ]
                else:
                    sigs = [
                        {
                            "node_id": items[0]["id"],
                            "level": "document",
                            "kind": "source_coverage",
                            "value": {
                                "schema_version": "stw.signal/v2",
                                "subkind": "unaddressed_source_item",
                                "label": "Unaddressed source fact",
                                "observation": "unaddressed",
                                "provenance": {"basis": "llm_built", "expert_count": 0},
                            },
                            "confidence": 0.88,
                            "method_ref": "d192/source_coverage",
                            "layer": "confirmed",
                            "computed_at": "2026-12-27T00:00:00Z",
                        }
                    ]
                # Simulate timed_embed being called once per request via stage_timings
                if captured_stage_timings and isinstance(captured_stage_timings[-1], dict):
                    captured_stage_timings[-1]["embed_ms"] = 1.25
                    captured_stage_timings[-1]["contextual_density_ms"] = 2.5
                return 200, {
                    "results": [
                        {"id": it["id"], "result": {"signals": sigs if i == 0 else []}}
                        for i, it in enumerate(items)
                    ]
                }

            class _FakeEmbed:
                model_id = "fake-bge"
                cache = None

                def __call__(self, nodes):
                    return [[1.0, 0.0] for _ in nodes]

                def cache_stats(self):
                    return {}

                def peak_vram_mb(self):
                    return 1234.5

            args = argparse.Namespace(
                _worker_raw_out=raw_out,
                ood_sections_jsonl=ood_jsonl,
                ood_max_docs=1,
                ood_max_sentences=12,
                pacing_envelope_json=tmp_path / "env.json",
                hf_model_dir=tmp_path / "hf",
                device="cpu",
                enable_async_nli=False,
                warmup=1,
                repeats=2,
            )

            with (
                patch.object(las, "load_pacing_envelope", return_value=object()),
                patch.object(las, "make_section_pacing_detector", return_value=lambda _n: ()),
                patch.object(las, "ModernBertFastPathScorer", return_value=object()),
                patch.object(
                    las,
                    "make_modernbert_move_and_marks_adapters",
                    return_value=(lambda _n, _e: [], lambda _n, _v: ()),
                ),
                patch.object(las, "make_objective_redundancy_detector", return_value=lambda _n, _e: []),
                patch.object(las, "make_bge_m3_embedder", return_value=_FakeEmbed()),
                patch.object(las, "wrap_embedder_with_cache", side_effect=lambda fn, **_kw: fn),
                patch.object(las, "load_local_nli_scorer", return_value=(lambda _p, _h: {}, {})),
                patch.object(las, "embed_source_facts", return_value=()),
                patch.object(las, "build_live_analysis_service", side_effect=fake_build_service),
                patch.object(las, "_post_loopback_batch", side_effect=fake_post_batch),
            ):
                rc = bench._run_ood_worker(args)
            self.assertEqual(rc, 0)
            self.assertEqual(len(captured_stage_timings), 1)
            self.assertIsNotNone(
                captured_stage_timings[0],
                "stage_timings must be passed even when enable_async_nli=False",
            )
            payload = json.loads(raw_out.read_text(encoding="utf-8"))
            doc0 = payload["docs"][0]
            self.assertFalse(
                doc0["move_gated_off_under_i6"],
                "early I6 move violation on cold pass must not be masked by clean final request",
            )
            self.assertEqual(doc0["stage_medians_ms"]["contextual_density_ms"], 2.5)


class TestD192ModernbertProfileBench(unittest.TestCase):
    """R313/A861: --d192-modernbert-profile orchestration, counts-only 0o600 JSON, and CLI."""

    def test_validate_public_ood_path_allows_public_moves_jsonl(self) -> None:
        from analysis.live_modernbert_nli_bench import validate_public_ood_path

        p = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
        self.assertEqual(validate_public_ood_path(p), p.resolve())

    def test_cli_parser_d192_modernbert_profile_flag(self) -> None:
        from analysis.live_modernbert_nli_bench import build_parser

        parser = build_parser()
        default_args = parser.parse_args(["--out-dir", "/tmp/out"])
        self.assertIs(default_args.d192_modernbert_profile, False)

        prof_args = parser.parse_args(["--d192-modernbert-profile"])
        self.assertIs(prof_args.d192_modernbert_profile, True)

    def test_run_d192_modernbert_profile_suite_orchestration_counts_only_0600(self) -> None:
        from analysis.live_modernbert_nli_bench import run_d192_modernbert_profile_suite

        secret_prose = "UNIQUE_OOD_PROSE_NEVER_ECHOED_IN_SUMMARY_861"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pub_jsonl = tmp_path / "public.jsonl"
            env_json = tmp_path / "pacing_envelope_roles.json"
            out_dir = tmp_path / "out_profile"
            env_json.write_text('{"schema_version": 1, "min_support": 3, "sections": {}}\n', encoding="utf-8")

            rows = []
            for d_idx in range(5):
                for sec in ("intro", "methods", "results"):
                    rows.append(
                        json.dumps(
                            {
                                "doc": f"pub-doc-{d_idx:02d}",
                                "section": sec,
                                "heading": sec.title(),
                                "paragraphs": [
                                    f"{secret_prose} doc {d_idx} section {sec} first sentence. "
                                    f"Second analytical measurement sentence in {sec} for doc {d_idx}."
                                ],
                            }
                        )
                    )
            pub_jsonl.write_text("\n".join(rows) + "\n", encoding="utf-8")

            seen_profiles: list[str] = []

            def fake_profile_runner(
                *,
                profile_name: str,
                docs: tuple[dict[str, object], ...],
                consistency_claim_roles: bool,
                **_kwargs: object,
            ) -> dict[str, object]:
                seen_profiles.append(profile_name)
                csc_per_doc = 4 if consistency_claim_roles else 2
                return {
                    "profile_name": profile_name,
                    "consistency_claim_roles": consistency_claim_roles,
                    "consistency_filters": {
                        "target_roles": (
                            [
                                "report_finding_or_observation",
                                "explain_mechanism_or_cause",
                                "propose_or_recommend",
                                "state_limitation_or_caveat",
                                "define_or_classify",
                            ]
                            if consistency_claim_roles
                            else ["report_finding_or_observation", "report_finding"]
                        ),
                        "target_marks": ["states_own_conclusion"],
                        "widened_claim_roles": consistency_claim_roles,
                    },
                    "doc_count": len(docs),
                    "peak_vram_mb": 4210.5,
                    "vram_limit_mb": 5500.0,
                    "vram_under_limit": True,
                    "warm_e2e_median_ms": 115.2,
                    "warm_e2e_p95_ms": 148.6,
                    "confirmed_cache_hit_median_ms": 44.1,
                    "confirmed_cache_hit_p95_ms": 62.3,
                    "async_nli_totals": {
                        "submitted": 50,
                        "completed": 5,
                        "cache_hits": 50,
                        "cache_misses": 50,
                        "stale_discards": 45,
                        "errors": 0,
                    },
                    "signal_counts": {
                        "cross_section_consistency_total": csc_per_doc * len(docs),
                        "cross_section_consistency_numerical": 1 * len(docs),
                        "cross_section_consistency_factual": (csc_per_doc - 1) * len(docs),
                        "section_pacing_total": 3 * len(docs),
                        "section_pacing_length_outside_envelope": 1 * len(docs),
                        "section_pacing_role_share_outside_envelope": 2 * len(docs),
                    },
                    "all_invariants_clean": True,
                    "docs": [
                        {
                            "doc_index": int(d["doc_index"]),  # type: ignore[arg-type]
                            "doc_id_sha256": str(d["doc_id_sha256"]),
                            "section_count": int(d["section_count"]),  # type: ignore[arg-type]
                            "sentence_count": int(d["sentence_count"]),  # type: ignore[arg-type]
                            "peak_vram_mb": 4210.5,
                            "vram_under_limit": True,
                            "warm_e2e_median_ms": 115.2,
                            "warm_e2e_p95_ms": 148.6,
                            "confirmed_cache_hit_median_ms": 44.1,
                            "confirmed_cache_hit_p95_ms": 62.3,
                            "cross_section_consistency_total": csc_per_doc,
                            "section_pacing_total": 3,
                            "section_pacing_role_share_outside_envelope": 2,
                            "all_invariants_clean": True,
                        }
                        for d in docs
                    ],
                }

            summary = run_d192_modernbert_profile_suite(
                public_jsonl=pub_jsonl,
                pacing_envelope_roles_path=env_json,
                out_dir=out_dir,
                max_docs=5,
                max_sentences_per_doc=60,
                warmup=1,
                repeats=2,
                device="cpu",
                profile_runner_fn=fake_profile_runner,
            )

            self.assertEqual(seen_profiles, ["baseline", "widened_claim_roles"])
            self.assertTrue(summary["all_vram_under_5500_mb"])
            self.assertTrue(summary["all_invariants_clean"])
            self.assertEqual(summary["total_errors"], 0)
            self.assertEqual(summary["doc_count"], 5)
            self.assertIn("input_sha256", summary)
            self.assertIn("public_jsonl", summary["input_sha256"])
            self.assertIn("pacing_envelope_roles_json", summary["input_sha256"])
            self.assertEqual(
                summary["delta"]["cross_section_consistency_total_delta"],
                10,
            )
            self.assertEqual(
                summary["profiles"]["baseline"]["signal_counts"][
                    "section_pacing_role_share_outside_envelope"
                ],
                10,
            )

            summary_path = out_dir / "d192_profile_summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            raw = summary_path.read_text(encoding="utf-8")
            self.assertNotIn(secret_prose, raw)
            lint_non_directive_label(raw)
            for banned in BANNED_WORDS:
                self.assertNotIn(banned, raw.lower())

    def test_cli_parser_gpu_claim_vram_budget_and_out_flags(self) -> None:
        from analysis.live_modernbert_nli_bench import VRAM_LIMIT_MB, build_parser

        parser = build_parser()
        default_args = parser.parse_args(["--d192-modernbert-profile"])
        self.assertIsNone(default_args.gpu_claim)
        self.assertEqual(default_args.vram_budget_mb, VRAM_LIMIT_MB)
        self.assertIsNone(default_args.out)

        custom_args = parser.parse_args(
            [
                "--d192-modernbert-profile",
                "--gpu-claim",
                "gpu.a2000:6GB",
                "--vram-budget-mb",
                "5500",
                "--out",
                "/tmp/d209_a2000_profile_summary.json",
            ]
        )
        self.assertEqual(custom_args.gpu_claim, "gpu.a2000:6GB")
        self.assertEqual(custom_args.vram_budget_mb, 5500.0)
        self.assertEqual(custom_args.out, Path("/tmp/d209_a2000_profile_summary.json"))

    def test_run_d192_modernbert_profile_suite_propagates_gpu_claim_vram_budget_and_custom_out(
        self,
    ) -> None:
        from analysis.live_modernbert_nli_bench import run_d192_modernbert_profile_suite

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pub_jsonl = tmp_path / "public.jsonl"
            env_json = tmp_path / "pacing_envelope_roles.json"
            out_dir = tmp_path / "out_profile"
            custom_out = out_dir / "d209_a2000_profile_summary.json"
            env_json.write_text(
                '{"schema_version": 1, "min_support": 3, "sections": {}}\n',
                encoding="utf-8",
            )
            rows = []
            for d_idx in range(2):
                for sec in ("intro", "methods", "results"):
                    rows.append(
                        json.dumps(
                            {
                                "doc": f"pub-doc-{d_idx:02d}",
                                "section": sec,
                                "heading": sec.title(),
                                "paragraphs": [
                                    f"First analytical sentence in {sec} for doc {d_idx}. "
                                    f"Second analytical sentence in {sec} for doc {d_idx}."
                                ],
                            }
                        )
                    )
            pub_jsonl.write_text("\n".join(rows) + "\n", encoding="utf-8")

            def fake_profile_runner(
                *,
                profile_name: str,
                docs: tuple[dict[str, object], ...],
                consistency_claim_roles: bool,
                vram_budget_mb: float = 5500.0,
                **_kwargs: object,
            ) -> dict[str, object]:
                peak_mb = 4771.54
                return {
                    "profile_name": profile_name,
                    "consistency_claim_roles": consistency_claim_roles,
                    "consistency_filters": {
                        "target_roles": ["report_finding_or_observation"],
                        "target_marks": ["states_own_conclusion"],
                        "widened_claim_roles": consistency_claim_roles,
                    },
                    "doc_count": len(docs),
                    "cuda_device_name": "NVIDIA RTX A2000 12GB",
                    "peak_vram_mb": peak_mb,
                    "peak_allocated_vram_mb": peak_mb,
                    "peak_reserved_vram_mb": 5120.0,
                    "vram_limit_mb": vram_budget_mb,
                    "vram_budget_mb": vram_budget_mb,
                    "vram_under_limit": peak_mb <= vram_budget_mb,
                    "within_vram_budget": peak_mb <= vram_budget_mb,
                    "warm_e2e_median_ms": 210.5,
                    "warm_e2e_p95_ms": 280.4,
                    "confirmed_cache_hit_median_ms": 24.2,
                    "confirmed_cache_hit_p95_ms": 38.7,
                    "async_nli_totals": {
                        "submitted": 16,
                        "completed": 4,
                        "cache_hits": 10,
                        "cache_misses": 16,
                        "stale_discards": 12,
                        "errors": 0,
                    },
                    "signal_counts": {
                        "cross_section_consistency_total": 4,
                        "cross_section_consistency_numerical": 4,
                        "cross_section_consistency_factual": 0,
                        "section_pacing_total": 6,
                        "section_pacing_length_outside_envelope": 2,
                        "section_pacing_role_share_outside_envelope": 4,
                    },
                    "all_invariants_clean": True,
                    "docs": [],
                }

            summary = run_d192_modernbert_profile_suite(
                public_jsonl=pub_jsonl,
                pacing_envelope_roles_path=env_json,
                out_dir=out_dir,
                out_path=custom_out,
                gpu_claim="gpu.a2000:6GB",
                vram_budget_mb=5500.0,
                max_docs=2,
                max_sentences_per_doc=60,
                warmup=1,
                repeats=2,
                device="cpu",
                profile_runner_fn=fake_profile_runner,
            )

            self.assertEqual(summary["gpu_claim"], "gpu.a2000:6GB")
            self.assertEqual(summary["vram_budget_mb"], 5500.0)
            self.assertIs(summary["within_vram_budget"], True)
            self.assertEqual(summary["cuda_device_name"], "NVIDIA RTX A2000 12GB")
            self.assertEqual(summary["max_peak_allocated_vram_mb"], 4771.54)
            self.assertEqual(summary["max_peak_reserved_vram_mb"], 5120.0)
            self.assertTrue(custom_out.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(custom_out).st_mode), 0o600)
            self.assertFalse((out_dir / "d192_profile_summary.json").exists())

            over_budget = run_d192_modernbert_profile_suite(
                public_jsonl=pub_jsonl,
                pacing_envelope_roles_path=env_json,
                out_dir=out_dir,
                out_path=out_dir / "over_budget.json",
                gpu_claim="gpu.a2000:6GB",
                vram_budget_mb=4000.0,
                max_docs=2,
                max_sentences_per_doc=60,
                warmup=1,
                repeats=2,
                device="cpu",
                profile_runner_fn=fake_profile_runner,
            )
            self.assertEqual(over_budget["vram_budget_mb"], 4000.0)
            self.assertIs(over_budget["within_vram_budget"], False)

    def test_run_d192_modernbert_profile_suite_rejects_invalid_vram_budget_and_gpu_claim(
        self,
    ) -> None:
        from analysis.live_modernbert_nli_bench import run_d192_modernbert_profile_suite

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pub_jsonl = tmp_path / "public.jsonl"
            env_json = tmp_path / "pacing_envelope_roles.json"
            pub_jsonl.write_text("", encoding="utf-8")
            env_json.write_text('{"schema_version": 1, "min_support": 3, "sections": {}}\n', encoding="utf-8")

            for bad_budget in (0, 0.0, -512.0, float("nan"), float("inf"), True):
                with self.assertRaises(ValueError):
                    run_d192_modernbert_profile_suite(
                        public_jsonl=pub_jsonl,
                        pacing_envelope_roles_path=env_json,
                        out_dir=tmp_path / "out",
                        vram_budget_mb=bad_budget,  # type: ignore[arg-type]
                        device="cpu",
                    )

            with self.assertRaises(ValueError):
                run_d192_modernbert_profile_suite(
                    public_jsonl=pub_jsonl,
                    pacing_envelope_roles_path=env_json,
                    out_dir=tmp_path / "out",
                    gpu_claim="   ",
                    device="cpu",
                )

    def test_i9_runtime_sys_modules_isolation(self) -> None:
        import subprocess
        import sys

        code = (
            "import json, sys, analysis.live_modernbert_nli_bench; "
            "banned = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
            "print(json.dumps(banned))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(proc.stdout.strip()), [])


if __name__ == "__main__":
    unittest.main()
