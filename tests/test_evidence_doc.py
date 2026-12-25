"""Tests for service.evidence_doc (CE-04, invariants I5/I6/I8/I9)."""

from __future__ import annotations

import ast
import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest import mock

from analysis import signal_gates as sg
from analysis import signals
from analysis.signals import SignalKind
from experiments.continuous import FlagRegistry
from service import evidence_doc as ed

PASS_FULL_MD = """\
# G-01 — Epistemic dimensions

## Numbers
T1 separation: 0.759 (95% CI [0.738, 0.773]), n=3296; built by: expert.

## Known limits
Single-annotator corpus; abstracts not covered.

## Verdict
passed — confirmed by operator
"""

PASS_ALT_HEADINGS_MD = """\
# G-04 — Move and redundancy

## Findings
Move kappa: 0.74 (95% CI [0.68, 0.80]), n=400; built by: expert.

## Limits
Only tested on English research drafts.

## Verdict
PASSED — operator
"""

PASS_NO_NUMBERS_MD = """\
# G-05 — Sequence fit

## Limits
Small validation sample.

## Verdict
passed — operator
"""

PASS_NO_LIMITS_MD = """\
# G-06 — Register fit

## Results
Register F1: 0.81 (95% CI [0.75, 0.87]), n=250; built by: expert.

## Verdict
passed — operator
"""

PROVISIONAL_MD = """\
# G-01 — Epistemic dimensions

## Numbers
T1 separation: 0.759, n=3296; built by: LLM.

## Cautions
LLM-built, no expert judgment.

## Verdict
**provisionally passed**, LLM-built, no expert judgment.
"""

FAIL_MD = """\
# G-02 — Question

## Numbers
Win rate: 0.42, n=100; built by: expert.

## Limits
Underpowered sample.

## Verdict
failed — below threshold
"""


class RegistryRestore(unittest.TestCase):
    def setUp(self) -> None:
        saved = dict(signals._REGISTRY)
        self.addCleanup(
            lambda: (signals._REGISTRY.clear(), signals._REGISTRY.update(saved))
        )


class EvidenceBuildAndRenderTest(RegistryRestore):
    def test_zero_passed_gates_state(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PROVISIONAL_MD, encoding="utf-8")
            doc = ed.build_evidence_document(results_dir=p)

            self.assertEqual(doc.shipped_count, 0)
            self.assertEqual(doc.passed_gate_count, 0)
            self.assertEqual(doc.total_gates, 12)
            self.assertEqual(doc.violations, ())
            self.assertIn("[A→H]", doc.status_note)
            self.assertIn("I6", doc.status_note)

            by_gate = {g.gate: g for g in doc.gates}
            self.assertTrue(by_gate["G-01"].result_exists)
            self.assertFalse(by_gate["G-01"].passed)
            self.assertIn("0.759", by_gate["G-01"].numbers_summary)
            self.assertIn("LLM-built", by_gate["G-01"].known_limits)
            self.assertEqual(by_gate["G-02"].numbers_summary, "none recorded")
            self.assertEqual(by_gate["G-02"].known_limits, "none recorded")

            md = ed.render_evidence_markdown(doc)
            self.assertIn("## Shipped Features", md)
            self.assertIn("0 gated features are currently shipped", md)
            self.assertIn("0 gates read `passed`", md)
            self.assertIn("## Feature Gate Matrix", md)
            self.assertIn("## Gate Evidence Summary", md)
            self.assertIn("[A→H]", md)
            self.assertEqual(ed.check_evidence_coverage(doc, md), ())

    def test_passed_gate_and_enabled_feature_ships(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PASS_FULL_MD, encoding="utf-8")
            (p / "G-04.md").write_text(PASS_ALT_HEADINGS_MD, encoding="utf-8")

            flags = sg.default_flags()
            flags["redundancy"] = replace(flags["redundancy"], enabled=True)

            reg = FlagRegistry.from_dict(
                {"epistemic_panel": {"gate": "G-01", "enabled": True, "reason": ""}}
            )

            doc = ed.build_evidence_document(
                results_dir=p,
                signal_flags=flags,
                flag_registry=reg,
            )

            self.assertEqual(doc.passed_gate_count, 2)
            self.assertEqual(doc.shipped_count, 2)
            self.assertEqual(doc.violations, ())

            by_feat = {(f.feature, f.source): f for f in doc.features}
            red = by_feat[("redundancy", "signal_flags")]
            self.assertTrue(red.enabled)
            self.assertTrue(red.all_gates_passed)
            self.assertTrue(red.shipped)
            self.assertEqual(red.gates, ("G-04",))
            self.assertIn("0.74", red.basis_and_numbers)
            self.assertIn("English research drafts", red.known_limits)

            ep = by_feat[("epistemic_panel", "flag_registry")]
            self.assertTrue(ep.shipped)
            self.assertEqual(ep.gates, ("G-01",))
            self.assertIn("0.759", ep.basis_and_numbers)
            self.assertIn("Single-annotator", ep.known_limits)

            md = ed.render_evidence_markdown(doc)
            self.assertIn("redundancy", md)
            self.assertIn("epistemic_panel", md)
            self.assertIn("0.74", md)
            self.assertIn("0.759", md)
            self.assertIn("Single-annotator", md)
            self.assertIn("English research drafts", md)
            self.assertEqual(ed.check_evidence_coverage(doc, md), ())

    def test_enabled_feature_on_unpassed_gate_records_i6_violation(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PROVISIONAL_MD, encoding="utf-8")
            flags = sg.default_flags()
            flags["move"] = replace(flags["move"], enabled=True)

            doc = ed.build_evidence_document(results_dir=p, signal_flags=flags)
            self.assertEqual(doc.shipped_count, 0)
            self.assertTrue(
                any("move" in v and "have not passed" in v for v in doc.violations),
                msg=doc.violations,
            )
            md = ed.render_evidence_markdown(doc)
            cov = ed.check_evidence_coverage(doc, md)
            self.assertTrue(cov)

    def test_enabled_feature_missing_numbers_or_limits_fails_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-05.md").write_text(PASS_NO_NUMBERS_MD, encoding="utf-8")
            (p / "G-06.md").write_text(PASS_NO_LIMITS_MD, encoding="utf-8")

            flags = sg.default_flags()
            flags["sequence_fit"] = replace(flags["sequence_fit"], enabled=True)
            flags["register_fit"] = replace(flags["register_fit"], enabled=True)

            doc = ed.build_evidence_document(results_dir=p, signal_flags=flags)
            self.assertTrue(
                any("sequence_fit" in v and "numbers" in v.lower() for v in doc.violations),
                msg=doc.violations,
            )
            self.assertTrue(
                any("register_fit" in v and "limits" in v.lower() for v in doc.violations),
                msg=doc.violations,
            )
            md = ed.render_evidence_markdown(doc)
            cov = ed.check_evidence_coverage(doc, md)
            self.assertTrue(len(cov) >= 2, msg=cov)

    def test_coverage_detects_missing_feature_and_drift(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-04.md").write_text(PASS_ALT_HEADINGS_MD, encoding="utf-8")
            flags = sg.default_flags()
            flags["redundancy"] = replace(flags["redundancy"], enabled=True)

            doc = ed.build_evidence_document(results_dir=p, signal_flags=flags)
            md = ed.render_evidence_markdown(doc)
            self.assertEqual(ed.check_evidence_coverage(doc, md), ())

            # Drift only (all feature details still present, extra trailing note)
            drifted = md + "\n<!-- stale -->\n"
            drift_violations = ed.check_evidence_coverage(doc, drifted)
            self.assertTrue(
                any("drift" in v.lower() for v in drift_violations),
                msg=drift_violations,
            )

            # Enabled feature completely absent from markdown
            stripped = md.replace("redundancy", "other_feature")
            missing_violations = ed.check_evidence_coverage(doc, stripped)
            self.assertTrue(
                any("redundancy" in v for v in missing_violations),
                msg=missing_violations,
            )

    def test_summary_capped_at_300_chars_and_sanitizes_paths(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            long_num = "metric: 0.91 from /secret/private/corpus/doc.txt " + ("a" * 400)
            long_lim = "limit: /home/user/private/notes.md " + ("b" * 400)
            (p / "G-01.md").write_text(
                f"# G-01\n\n## Numbers\n{long_num}\n\n## Limits\n{long_lim}\n\n## Verdict\npassed\n",
                encoding="utf-8",
            )
            doc = ed.build_evidence_document(results_dir=p)
            g01 = next(g for g in doc.gates if g.gate == "G-01")
            self.assertLessEqual(len(g01.numbers_summary), 300)
            self.assertLessEqual(len(g01.known_limits), 300)
            self.assertNotIn("/secret/private", g01.numbers_summary)
            self.assertNotIn("/home/user/private", g01.known_limits)


class SafetyAndInvariantsTest(unittest.TestCase):
    def test_frozen_dataclasses(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            doc = ed.build_evidence_document(results_dir=Path(d))
            with self.assertRaises(FrozenInstanceError):
                doc.shipped_count = 99  # type: ignore[misc]
            with self.assertRaises(FrozenInstanceError):
                doc.gates[0].passed = True  # type: ignore[misc]
            with self.assertRaises(FrozenInstanceError):
                doc.features[0].shipped = True  # type: ignore[misc]

    def test_refuses_symlink_gate_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            secret = p / "secret.md"
            secret.write_text("PRIVATE CORPUS TEXT\n## Verdict\npassed\n", encoding="utf-8")
            (p / "G-01.md").symlink_to(secret)
            with self.assertRaises(ed.EvidenceCheckError) as ctx:
                ed.build_evidence_document(results_dir=p)
            msg = str(ctx.exception)
            self.assertIn("G-01.md", msg)
            self.assertNotIn("PRIVATE CORPUS TEXT", msg)
            self.assertNotIn(str(p), msg)

    def test_refuses_root_escape_path(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "results"
            root.mkdir()
            outside = Path(d) / "outside.md"
            outside.write_text("## Numbers\nPRIVATE\n", encoding="utf-8")
            with self.assertRaises(ed.EvidenceCheckError) as ctx:
                ed.read_gate_sections(outside, root=root)
            msg = str(ctx.exception)
            self.assertIn("escapes", msg.lower())
            self.assertNotIn("PRIVATE", msg)
            self.assertNotIn(str(d), msg)

    def test_refuses_non_utf8_gate_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_bytes(b"\xff\xfe\x00invalid")
            with self.assertRaises(ed.EvidenceCheckError) as ctx:
                ed.build_evidence_document(results_dir=p)
            msg = str(ctx.exception)
            self.assertIn("G-01.md", msg)
            self.assertNotIn(str(p), msg)

    def test_i5_strictly_read_only_does_not_mutate_disk_or_flags(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PROVISIONAL_MD, encoding="utf-8")
            before_files = sorted(os.listdir(p))
            flags = sg.default_flags()
            flags_snapshot = dict(flags)
            reg = FlagRegistry.from_dict(
                {"demo_flag": {"gate": "G-01", "enabled": False, "reason": ""}}
            )
            reg_snapshot = reg.to_dict()

            doc = ed.build_evidence_document(
                results_dir=p,
                signal_flags=flags,
                flag_registry=reg,
            )
            _ = ed.render_evidence_markdown(doc)

            self.assertEqual(sorted(os.listdir(p)), before_files)
            self.assertEqual(flags, flags_snapshot)
            self.assertEqual(reg.to_dict(), reg_snapshot)

    def test_i8_no_aggregate_scores_in_output(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PASS_FULL_MD, encoding="utf-8")
            doc = ed.build_evidence_document(results_dir=p)
            md = ed.render_evidence_markdown(doc).lower()
            for banned in (
                "aggregate_score",
                "overall_score",
                "combined_score",
                "composite_score",
                "quality_score",
            ):
                self.assertNotIn(banned, md)

    def test_i9_no_network_imports(self) -> None:
        src = Path(ed.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        network_mods = {"urllib", "http", "socket", "requests", "httpx", "aiohttp"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], network_mods)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], network_mods)


class CliAndRealSmokeTest(unittest.TestCase):
    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = ed.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_cli_stdout_and_out_and_check_exit_0(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PROVISIONAL_MD, encoding="utf-8")

            code, out, err = self.run_cli("--results", str(p))
            self.assertEqual(code, 0, msg=err)
            self.assertIn("## Shipped Features", out)

            out_file = p / "EVIDENCE.md"
            code_w, _, err_w = self.run_cli("--results", str(p), "--out", str(out_file))
            self.assertEqual(code_w, 0, msg=err_w)
            self.assertEqual(out_file.read_text(encoding="utf-8"), out)

            code_c, _, err_c = self.run_cli("--results", str(p), "--check", str(out_file))
            self.assertEqual(code_c, 0, msg=err_c)

    def test_cli_check_exit_1_on_drift_and_violations(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            out_file = p / "EVIDENCE.md"
            code_w, _, _ = self.run_cli("--results", str(p), "--out", str(out_file))
            self.assertEqual(code_w, 0)

            out_file.write_text("# stale\n", encoding="utf-8")
            code_c, _, err_c = self.run_cli("--results", str(p), "--check", str(out_file))
            self.assertEqual(code_c, 1)
            self.assertIn("drift", err_c.lower())

            bad = sg.default_flags()
            bad["move"] = replace(bad["move"], enabled=True)
            with mock.patch.object(ed.gdp, "default_flags", return_value=bad):
                code_v, _, _ = self.run_cli("--results", str(p))
            self.assertEqual(code_v, 1)

    def test_cli_exit_2_on_bad_args_missing_check_remote_url_and_bad_file(self) -> None:
        code, _, _ = self.run_cli("--bogus")
        self.assertEqual(code, 2)

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            # Both --out and --check
            code_both, _, err_both = self.run_cli(
                "--results", str(p), "--out", str(p / "a.md"), "--check", str(p / "a.md")
            )
            self.assertEqual(code_both, 2)
            self.assertIn("error:", err_both)

            # Remote URL refused for --out
            code_url, _, err_url = self.run_cli(
                "--results", str(p), "--out", "https://example.com/EVIDENCE.md"
            )
            self.assertEqual(code_url, 2)
            self.assertIn("error:", err_url)

            # Missing --check file
            code_miss, _, err_miss = self.run_cli(
                "--results", str(p), "--check", str(p / "missing.md")
            )
            self.assertEqual(code_miss, 2)
            self.assertIn("error:", err_miss)

            # Non-UTF-8 gate result
            (p / "G-01.md").write_bytes(b"\xff\xfeinvalid")
            code_bad, _, err_bad = self.run_cli("--results", str(p))
            self.assertEqual(code_bad, 2)
            self.assertIn("error:", err_bad)

    def test_real_experiments_results_smoke(self) -> None:
        doc = ed.build_evidence_document(results_dir=sg.DEFAULT_RESULTS_DIR)
        self.assertEqual(doc.shipped_count, 0)
        self.assertEqual(doc.passed_gate_count, 2)
        self.assertEqual(doc.total_gates, 12)
        self.assertEqual(doc.violations, ())
        by_gate = {g.gate: g for g in doc.gates}
        self.assertTrue(by_gate["G-03"].result_exists)
        self.assertTrue(by_gate["G-03"].passed)
        self.assertTrue(by_gate["G-04"].result_exists)
        self.assertTrue(by_gate["G-04"].passed)
        self.assertTrue(by_gate["G-01"].result_exists)
        self.assertFalse(by_gate["G-01"].passed)
        self.assertNotEqual(by_gate["G-01"].numbers_summary, "none recorded")

    def test_tracked_evidence_md_check_exits_0(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tracked = repo_root / "EVIDENCE.md"
        self.assertTrue(tracked.is_file(), msg="tracked EVIDENCE.md missing at repo root")
        code, _, err = self.run_cli(
            "--results", str(sg.DEFAULT_RESULTS_DIR), "--check", str(tracked)
        )
        self.assertEqual(code, 0, msg=err)


if __name__ == "__main__":
    unittest.main()
