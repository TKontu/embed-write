"""Unit tests for D-192 P1 offline length-only PacingEnvelope builder & verifier."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from analysis.fast_path import DirtyNode
from analysis.fluff_pacing import SectionProfile
from analysis.live_context_ablation import normalize_section_type
from analysis.live_pacing_envelope import (
    REPO_ROOT,
    build_length_only_pacing_envelope,
    iter_public_section_profiles,
    main,
    validate_public_input_path,
    validate_safe_out_dir,
    verify_live_pacing_detector,
    write_pacing_envelope_artifacts,
)
from analysis.signals import BANNED_WORDS, LAYERS, lint_non_directive_label
from service.live_analysis_server import (
    load_pacing_envelope,
    make_section_pacing_detector,
)


_PASSAGE_SENTINEL = "ZXQ_SYNTHETIC_PASSAGE_TOKEN_9481"


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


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


def _make_synthetic_public_jsonl(root: Path, *, n_docs: int = 8) -> Path:
    """Create a synthetic public-only JSONL under root/output/ with varying lengths."""
    public_path = root / "output" / "moves" / "synth" / "public.jsonl"
    rows: list[dict[str, object]] = []

    for d_idx in range(n_docs):
        doc_id = f"arxiv_cs__2612.{20000 + d_idx}"
        # Introduction: varies from 1 sentence (short outlier on d_idx==0) to 10 sentences
        intro_n = 1 if d_idx == 0 else (10 if d_idx == n_docs - 1 else 4 + (d_idx % 3))
        intro_sents = [
            f"{_PASSAGE_SENTINEL} intro doc {d_idx} sentence {s} with several neutral words."
            for s in range(intro_n)
        ]
        rows.append(
            {
                "doc": doc_id,
                "section": "sec-intro",
                "heading": "1. Introduction",
                "use": "main",
                "source": "arxiv",
                "paragraphs": [{"text": " ".join(intro_sents)}],
            }
        )

        # Methods: uses pre-framed sentences
        meth_n = 3 + (d_idx % 4)
        meth_frame = [
            f"{_PASSAGE_SENTINEL} method step {s} evaluates parameter {d_idx}."
            for s in range(meth_n)
        ]
        rows.append(
            {
                "doc": doc_id,
                "section": "sec-methods",
                "heading": "3. Methodology",
                "use": "main",
                "source": "arxiv",
                "paragraphs": [{"frame": meth_frame, "text": " ".join(meth_frame)}],
            }
        )

        # Fallback to section name when heading is empty (only for first 2 docs -> unsupported at min_support=5)
        if d_idx < 2:
            rows.append(
                {
                    "doc": doc_id,
                    "section": "Conclusion",
                    "heading": "",
                    "use": "main",
                    "source": "arxiv",
                    "paragraphs": [
                        {"text": f"{_PASSAGE_SENTINEL} closing summary sentence one. Closing sentence two."}
                    ],
                }
            )

    # Add two empty sections that should be skipped cleanly
    rows.append(
        {
            "doc": "arxiv_cs__2612.20000",
            "section": "sec-empty-1",
            "heading": "2. Background",
            "use": "main",
            "source": "arxiv",
            "paragraphs": [],
        }
    )
    rows.append(
        {
            "doc": "arxiv_cs__2612.20000",
            "section": "sec-empty-2",
            "heading": "2. Background",
            "use": "main",
            "source": "arxiv",
            "paragraphs": [{"text": "   "}],
        }
    )

    _write_jsonl(public_path, rows)
    return public_path


class TestGuards(unittest.TestCase):
    def test_no_torch_imported(self) -> None:
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_public_input_path_guard_rejects_private_and_outside_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Valid under output/
            valid = root / "output" / "public.jsonl"
            valid.parent.mkdir(parents=True, exist_ok=True)
            valid.write_text("{}\n", encoding="utf-8")
            self.assertEqual(validate_public_input_path(valid), valid.resolve())

            # Outside output/
            outside = root / "public.jsonl"
            outside.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_public_input_path(outside)

            # Forbidden private tokens even under output/
            for bad_name in ("corpus", "private", "test_half", "annotations", ".env"):
                bad_path = root / "output" / bad_name / "data.jsonl"
                bad_path.parent.mkdir(parents=True, exist_ok=True)
                bad_path.write_text("{}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_public_input_path(bad_path)

    def test_safe_out_dir_guard_rejects_tracked_repo_and_private(self) -> None:
        with self.assertRaises(ValueError):
            validate_safe_out_dir(REPO_ROOT / "docs")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(REPO_ROOT / "analysis")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(Path("/tmp/private/out"))
        with self.assertRaises(ValueError):
            validate_safe_out_dir(Path("/tmp/corpus/out"))

        # Allowed: under repo output/ or neutral temp dir
        ok_repo_out = validate_safe_out_dir(REPO_ROOT / "output" / "d192-test-out")
        self.assertEqual(ok_repo_out, (REPO_ROOT / "output" / "d192-test-out").resolve())
        with tempfile.TemporaryDirectory() as tmp:
            ok_tmp = validate_safe_out_dir(Path(tmp) / "out")
            self.assertEqual(ok_tmp, (Path(tmp) / "out").resolve())


class TestStreamingAndBuilding(unittest.TestCase):
    def test_iter_public_section_profiles_streams_normalizes_and_skips_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            public_path = _make_synthetic_public_jsonl(Path(tmp), n_docs=6)
            stats: dict[str, int] = {}
            profiles = list(iter_public_section_profiles(public_path, stats=stats))

            # 6 intro + 6 methods + 2 conclusion = 14 non-empty; 2 empty skipped
            self.assertEqual(len(profiles), 14)
            self.assertEqual(stats["n_skipped_sections"], 2)
            for prof in profiles:
                self.assertIsInstance(prof, SectionProfile)
                self.assertEqual(dict(prof.role_counts), {})
                self.assertGreater(prof.sentence_count, 0)
                self.assertGreater(prof.word_count, 0)

            sec_types = {p.section_type for p in profiles}
            self.assertEqual(sec_types, {"introduction", "methods", "conclusion"})

    def test_iter_public_section_profiles_malformed_jsonl_reports_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_jsonl = Path(tmp) / "output" / "bad.jsonl"
            bad_jsonl.parent.mkdir(parents=True, exist_ok=True)
            bad_jsonl.write_text(
                json.dumps(
                    {
                        "doc": "pub_1",
                        "section": "s1",
                        "heading": "Introduction",
                        "paragraphs": [{"text": "Valid sentence."}],
                    }
                )
                + "\n{not valid json\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                list(iter_public_section_profiles(bad_jsonl))
            self.assertIn("line 2", str(ctx.exception))

    def test_iter_public_section_profiles_rejects_private_row_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_jsonl = Path(tmp) / "output" / "priv_row.jsonl"
            _write_jsonl(
                bad_jsonl,
                [
                    {
                        "doc": "pub_1",
                        "section": "s1",
                        "heading": "Introduction",
                        "use": "test_half",
                        "paragraphs": [{"text": "Some sentence."}],
                    }
                ],
            )
            with self.assertRaises(ValueError) as ctx:
                list(iter_public_section_profiles(bad_jsonl))
            self.assertIn("line 1", str(ctx.exception))

    def test_build_length_only_pacing_envelope_empty_role_shares_and_min_support(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            public_path = _make_synthetic_public_jsonl(Path(tmp), n_docs=6)
            envelope, stats = build_length_only_pacing_envelope(
                public_path,
                min_support=5,
                normalizer=normalize_section_type,
            )

            self.assertEqual(envelope.min_support, 5)
            self.assertEqual(stats["n_docs"], 6)
            self.assertEqual(stats["n_sections"], 14)
            self.assertEqual(stats["n_skipped_sections"], 2)
            self.assertEqual(stats["min_support"], 5)
            self.assertEqual(stats["total_section_types"], 3)
            self.assertEqual(stats["supported_section_types"], ["introduction", "methods"])
            self.assertTrue(envelope.is_supported("introduction"))
            self.assertTrue(envelope.is_supported("methods"))
            self.assertFalse(envelope.is_supported("conclusion"))

            for sec_env in envelope.sections.values():
                self.assertEqual(len(sec_env.role_shares), 0)

            self.assertNotIn(_PASSAGE_SENTINEL, json.dumps(stats))


class TestRoundTripAndCLI(unittest.TestCase):
    def test_roundtrip_write_load_and_verify_live_pacing_detector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path = _make_synthetic_public_jsonl(root, n_docs=10)
            out_dir = root / "output" / "d192-synth"

            envelope, build_stats = build_length_only_pacing_envelope(
                public_path,
                min_support=5,
            )
            env_path, summary_path = write_pacing_envelope_artifacts(
                envelope,
                {"build": build_stats},
                out_dir,
            )
            self.assertTrue(env_path.is_file())
            self.assertTrue(summary_path.is_file())

            # Zero passage text & zero I8 banned keys in persisted artifacts
            env_raw = env_path.read_text(encoding="utf-8")
            sum_raw = summary_path.read_text(encoding="utf-8")
            self.assertNotIn(_PASSAGE_SENTINEL, env_raw)
            self.assertNotIn(_PASSAGE_SENTINEL, sum_raw)
            for payload in (json.loads(env_raw), json.loads(sum_raw)):
                for key in _iter_all_keys(payload):
                    for banned in BANNED_WORDS:
                        self.assertNotIn(banned, key.lower())

            # Direct round-trip through live_analysis_server
            loaded = load_pacing_envelope(env_path)
            for sec_env in loaded.sections.values():
                self.assertEqual(len(sec_env.role_shares), 0)

            detector = make_section_pacing_detector(loaded)
            # Single-word extreme outlier in supported 'introduction' must emit length-only hints
            outlier_nodes = (
                DirtyNode(
                    node_id="s0",
                    text="Short.",
                    section_id="1. Introduction",
                ),
            )
            signals = detector(outlier_nodes)
            self.assertGreater(len(signals), 0)
            for sig in signals:
                self.assertIn(sig["value"]["metric"], {"word_count", "sentence_count"})
                self.assertIn(sig["layer"], LAYERS)
                self.assertGreaterEqual(sig["confidence"], 0.0)
                self.assertLessEqual(sig["confidence"], 1.0)
                lint_non_directive_label(sig["kind"])
                lint_non_directive_label(sig["value"]["message"])

            # End-to-end verifier over public.jsonl
            verify_stats = verify_live_pacing_detector(
                env_path,
                public_path,
                max_sections=50,
            )
            self.assertEqual(verify_stats["sections_tested"], 22)
            self.assertGreater(verify_stats["signals_emitted"], 0)
            self.assertEqual(verify_stats["role_share_hints_emitted"], 0)
            self.assertTrue(verify_stats["i4_all_valid"])
            self.assertTrue(verify_stats["i8_d197_all_clean"])
            self.assertTrue(
                set(verify_stats["by_metric"].keys()).issubset(
                    {"word_count", "sentence_count"}
                )
            )
            self.assertGreaterEqual(verify_stats["latency_ms"]["median_ms"], 0.0)
            self.assertGreaterEqual(verify_stats["latency_ms"]["p95_ms"], 0.0)
            self.assertGreaterEqual(verify_stats["latency_ms"]["max_ms"], 0.0)

    def test_cli_smoke_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path = _make_synthetic_public_jsonl(root, n_docs=8)
            out_dir = root / "output" / "cli-smoke"

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc = main(
                    [
                        "--public-jsonl",
                        str(public_path),
                        "--out-dir",
                        str(out_dir),
                        "--min-support",
                        "5",
                        "--max-verify-sections",
                        "50",
                    ]
                )
            self.assertEqual(rc, 0)
            parsed = json.loads(stdout_buf.getvalue())
            self.assertEqual(parsed["schema"], "d192-live-pacing-envelope/1")
            self.assertTrue((out_dir / "pacing_envelope.json").is_file())
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertNotIn(_PASSAGE_SENTINEL, stdout_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
