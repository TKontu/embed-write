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


if __name__ == "__main__":
    unittest.main()
