"""Unit tests for D-192 P1 offline length-only PacingEnvelope builder & verifier."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from analysis.fast_path import DirtyNode
from analysis.fluff_pacing import SectionProfile, assess_section_pacing
from analysis.live_context_ablation import normalize_section_type
from analysis.live_pacing_envelope import (
    REPO_ROOT,
    build_length_only_pacing_envelope,
    build_role_aware_pacing_envelope,
    iter_public_section_profiles,
    main,
    make_modernbert_role_scorer,
    validate_public_input_path,
    validate_safe_out_dir,
    verify_live_pacing_detector,
    verify_role_aware_pacing_detector,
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
        code = (
            "import sys, analysis.live_pacing_envelope; "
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
            self.assertEqual(stat.S_IMODE((out_dir / "pacing_envelope.json").stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((out_dir / "summary.json").stat().st_mode), 0o600)
            self.assertNotIn(_PASSAGE_SENTINEL, stdout_buf.getvalue())


def _deterministic_role_scorer(heading: str, sentences: list[str] | tuple[str, ...]) -> list[str]:
    """Deterministic offline scorer that creates varied role shares across docs."""
    low = heading.lower()
    if "intro" in low:
        # Vary role mix based on sentence count so empirical quantiles have spread and outliers trigger role_share:* hints.
        n = len(sentences)
        if n <= 2:
            return ["claim"] * n
        if n >= 9:
            return ["background"] * (n - 1) + ["contribution"]
        return [
            "background" if i % 2 == 0 else ("gap" if i % 4 == 1 else "contribution")
            for i in range(n)
        ]
    if "method" in low:
        return ["method" if i % 3 != 0 else "evidence" for i in range(len(sentences))]
    return ["summary" for _ in sentences]


class TestRoleAwarePacingEnvelope(unittest.TestCase):
    def test_i9_import_isolation_with_modernbert_helper_imported(self) -> None:
        self.assertTrue(callable(make_modernbert_role_scorer))
        code = (
            "import sys; "
            "from analysis.live_pacing_envelope import make_modernbert_role_scorer; "
            "assert callable(make_modernbert_role_scorer); "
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

    def test_build_role_aware_envelope_populates_role_shares_and_suppresses_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            public_path = _make_synthetic_public_jsonl(Path(tmp), n_docs=10)
            envelope, stats = build_role_aware_pacing_envelope(
                public_path,
                role_scorer=_deterministic_role_scorer,
                min_support=5,
                role_mode="top1_role_label",
            )

            self.assertEqual(envelope.min_support, 5)
            self.assertTrue(envelope.is_supported("introduction"))
            self.assertTrue(envelope.is_supported("methods"))
            self.assertFalse(envelope.is_supported("conclusion"))
            self.assertFalse(stats["role_shares_empty_all"])
            self.assertEqual(stats["role_mode"], "top1_role_label")
            self.assertGreater(stats["n_sentences"], 0)
            self.assertGreater(len(stats["role_totals"]), 0)

            # Supported section types have populated role_shares
            self.assertGreater(len(envelope.sections["introduction"].role_shares), 0)
            self.assertGreater(len(envelope.sections["methods"].role_shares), 0)

            # Unsupported section type emits zero hints even with role_counts
            unsupported_prof = SectionProfile(
                doc_id="d_test",
                section_id="sec-c",
                section_type="conclusion",
                word_count=9999,
                sentence_count=200,
                role_counts={"summary": 200},
            )
            self.assertEqual(assess_section_pacing(unsupported_prof, envelope), ())
            self.assertNotIn(_PASSAGE_SENTINEL, json.dumps(stats))

    def test_role_scorer_length_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            public_path = _make_synthetic_public_jsonl(Path(tmp), n_docs=5)
            with self.assertRaises(ValueError):
                build_role_aware_pacing_envelope(
                    public_path,
                    role_scorer=lambda _h, _sents: ["only_one"],
                    min_support=5,
                )

    def test_write_role_aware_artifacts_0600_out_prefix_and_verify_detector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path = _make_synthetic_public_jsonl(root, n_docs=10)
            out_dir = root / "output" / "d192-roles-synth"

            envelope, build_stats = build_role_aware_pacing_envelope(
                public_path,
                role_scorer=_deterministic_role_scorer,
                min_support=5,
            )

            # Default write_pacing_envelope_artifacts still refuses non-empty role_shares (I6 backward-compat)
            with self.assertRaises(ValueError):
                write_pacing_envelope_artifacts(envelope, {"build": build_stats}, out_dir)

            # Unsafe out_prefix rejected fail-closed
            with self.assertRaises(ValueError):
                write_pacing_envelope_artifacts(
                    envelope,
                    {"build": build_stats},
                    out_dir,
                    allow_role_shares=True,
                    out_prefix="../escape",
                )

            env_path, summary_path = write_pacing_envelope_artifacts(
                envelope,
                {"build": build_stats},
                out_dir,
                allow_role_shares=True,
                out_prefix="_roles",
            )
            self.assertEqual(env_path.name, "pacing_envelope_roles.json")
            self.assertEqual(summary_path.name, "summary_roles.json")
            self.assertEqual(stat.S_IMODE(env_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(summary_path.stat().st_mode), 0o600)

            # Zero leaked prose and zero I8 banned keys
            env_raw = env_path.read_text(encoding="utf-8")
            sum_raw = summary_path.read_text(encoding="utf-8")
            self.assertNotIn(_PASSAGE_SENTINEL, env_raw)
            self.assertNotIn(_PASSAGE_SENTINEL, sum_raw)
            for payload in (json.loads(env_raw), json.loads(sum_raw)):
                for key in _iter_all_keys(payload):
                    for banned in BANNED_WORDS:
                        self.assertNotIn(banned, key.lower())

            verify_stats = verify_role_aware_pacing_detector(
                env_path,
                public_path,
                role_scorer=_deterministic_role_scorer,
                max_sections=50,
            )
            self.assertEqual(verify_stats["sections_tested"], 22)
            self.assertGreater(verify_stats["signals_emitted"], 0)
            self.assertGreater(verify_stats["role_share_hints_emitted"], 0)
            self.assertTrue(verify_stats["i4_all_valid"])
            self.assertTrue(verify_stats["i8_d197_all_clean"])
            self.assertTrue(
                any(m.startswith("role_share:") for m in verify_stats["by_metric"])
            )
            # Empty role_counts fallback check is also executed and clean
            empty_check = verify_stats["empty_role_counts_check"]
            self.assertEqual(empty_check["sections_tested"], 22)
            self.assertTrue(empty_check["i4_all_valid"])
            self.assertTrue(empty_check["i8_d197_all_clean"])
            self.assertNotIn(_PASSAGE_SENTINEL, json.dumps(verify_stats))

    def test_cli_include_role_shares_and_fail_closed_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path = _make_synthetic_public_jsonl(root, n_docs=10)
            out_dir = root / "output" / "cli-roles-smoke"
            fake_model_dir = root / "output" / "fake-hf-model"
            fake_model_dir.mkdir(parents=True, exist_ok=True)

            stdout_buf = io.StringIO()
            with mock.patch(
                "analysis.live_pacing_envelope.make_modernbert_role_scorer",
                return_value=_deterministic_role_scorer,
            ) as mocked_factory:
                with contextlib.redirect_stdout(stdout_buf):
                    rc = main(
                        [
                            "--public-jsonl",
                            str(public_path),
                            "--out-dir",
                            str(out_dir),
                            "--out-prefix",
                            "_roles",
                            "--min-support",
                            "5",
                            "--max-verify-sections",
                            "50",
                            "--include-role-shares",
                            "--hf-model-dir",
                            str(fake_model_dir),
                            "--device",
                            "cpu",
                        ]
                    )
            self.assertEqual(rc, 0)
            mocked_factory.assert_called_once()
            parsed = json.loads(stdout_buf.getvalue())
            self.assertEqual(parsed["mode"], "role_aware")
            self.assertTrue((out_dir / "pacing_envelope_roles.json").is_file())
            self.assertTrue((out_dir / "summary_roles.json").is_file())
            self.assertFalse((out_dir / "pacing_envelope.json").exists())
            self.assertNotIn(_PASSAGE_SENTINEL, stdout_buf.getvalue())

            # Fail-closed refusal of tracked repo output path
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc_bad = main(
                    [
                        "--public-jsonl",
                        str(public_path),
                        "--out-dir",
                        str(REPO_ROOT / "docs"),
                        "--include-role-shares",
                        "--out-prefix",
                        "_roles",
                    ]
                )
            self.assertEqual(rc_bad, 2)
            self.assertIn("error:", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
