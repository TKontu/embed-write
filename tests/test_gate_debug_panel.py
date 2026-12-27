"""Tests for service.gate_debug_panel (CE-03, invariants I5/I6/I8/I9)."""

from __future__ import annotations

import ast
import io
import json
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
from service import gate_debug_panel as gdp

PASS_MD = "# G-01 — question\n\n## Verdict\npassed — operator\n\n## Fallback taken\nnone\n"
PASS_UPPER_MD = "# G-04 — question\n\n## Verdict\n\n  PASSED: confirmed by operator  \n"
PROVISIONAL_MD = (
    "# G-01 — question\n\n## Verdict\n"
    "**provisionally passed**, LLM-built, no expert judgment.\n"
)
FAIL_MD = "# G-02 — question\n\n## Verdict\nfailed — below threshold\n"
NO_VERDICT_MD = "# G-03 — question\n\n## Numbers\nkappa: 0.50\n"
EMPTY_VERDICT_MD = "# G-05 — question\n\n## Verdict\n\n## Fallback taken\nnone\n"


class RegistryRestore(unittest.TestCase):
    def setUp(self) -> None:
        saved = dict(signals._REGISTRY)
        self.addCleanup(lambda: (signals._REGISTRY.clear(), signals._REGISTRY.update(saved)))


class DefaultGatesAndVerdictTest(unittest.TestCase):
    def test_all_gates_constant(self) -> None:
        expected = tuple(f"G-{i:02d}" for i in range(1, 13))
        self.assertEqual(gdp.ALL_GATES, expected)

    def test_missing_results_dir_graceful(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            missing = Path(d) / "does-not-exist"
            panel = gdp.build_gate_debug_panel(results_dir=missing)
            self.assertFalse(panel.results_dir_present)
            self.assertEqual(panel.total_gates, 12)
            self.assertEqual(panel.passed_count, 0)
            self.assertEqual(panel.violations, ())
            self.assertEqual([g.gate for g in panel.gates], list(gdp.ALL_GATES))
            for entry in panel.gates:
                self.assertFalse(entry.result_exists)
                self.assertFalse(entry.passed)
                self.assertIsNone(entry.verdict)

    def test_empty_results_dir(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            panel = gdp.build_gate_debug_panel(results_dir=Path(d))
            self.assertTrue(panel.results_dir_present)
            self.assertEqual(panel.total_gates, 12)
            self.assertEqual(panel.passed_count, 0)
            self.assertEqual(panel.violations, ())
            for entry in panel.gates:
                self.assertFalse(entry.result_exists)
                self.assertFalse(entry.passed)
                self.assertIsNone(entry.verdict)

    def test_verdict_parsing_and_agreement_with_signal_gates(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PROVISIONAL_MD, encoding="utf-8")
            (p / "G-02.md").write_text(FAIL_MD, encoding="utf-8")
            (p / "G-03.md").write_text(NO_VERDICT_MD, encoding="utf-8")
            (p / "G-04.md").write_text(PASS_UPPER_MD, encoding="utf-8")
            (p / "G-05.md").write_text(EMPTY_VERDICT_MD, encoding="utf-8")
            (p / "G-06.md").write_text(PASS_MD, encoding="utf-8")

            panel = gdp.build_gate_debug_panel(results_dir=p)
            by_gate = {g.gate: g for g in panel.gates}

            self.assertEqual(panel.passed_count, 2)
            self.assertEqual(panel.total_gates, 12)

            for gate_id, entry in by_gate.items():
                expected_passed = sg.gate_passed(p / f"{gate_id}.md")
                self.assertEqual(entry.passed, expected_passed, msg=gate_id)

            self.assertTrue(by_gate["G-01"].result_exists)
            self.assertFalse(by_gate["G-01"].passed)
            self.assertTrue(by_gate["G-01"].verdict.startswith("**provisionally passed**"))

            self.assertTrue(by_gate["G-02"].result_exists)
            self.assertFalse(by_gate["G-02"].passed)
            self.assertEqual(by_gate["G-02"].verdict, "failed — below threshold")

            self.assertTrue(by_gate["G-03"].result_exists)
            self.assertFalse(by_gate["G-03"].passed)
            self.assertIsNone(by_gate["G-03"].verdict)

            self.assertTrue(by_gate["G-04"].result_exists)
            self.assertTrue(by_gate["G-04"].passed)
            self.assertEqual(by_gate["G-04"].verdict, "PASSED: confirmed by operator")

            self.assertTrue(by_gate["G-05"].result_exists)
            self.assertFalse(by_gate["G-05"].passed)
            self.assertIsNone(by_gate["G-05"].verdict)

            self.assertTrue(by_gate["G-06"].result_exists)
            self.assertTrue(by_gate["G-06"].passed)
            self.assertEqual(by_gate["G-06"].verdict, "passed — operator")

            self.assertFalse(by_gate["G-12"].result_exists)
            self.assertFalse(by_gate["G-12"].passed)
            self.assertIsNone(by_gate["G-12"].verdict)

    def test_verdict_capped_at_200_chars(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "G-01.md"
            long_line = "passed " + ("x" * 300)
            p.write_text(f"# G-01\n\n## Verdict\n  {long_line}  \n", encoding="utf-8")
            verdict = gdp.read_gate_verdict(p)
            self.assertIsNotNone(verdict)
            self.assertEqual(len(verdict), 200)
            self.assertEqual(verdict, long_line[:200])

    def test_read_gate_verdict_refuses_symlink_and_non_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            target = p / "secret.txt"
            target.write_text("## Verdict\npassed\n", encoding="utf-8")
            link = p / "G-01.md"
            link.symlink_to(target)
            with self.assertRaises(gdp.GateDebugPanelError):
                gdp.read_gate_verdict(link)

            bad = p / "G-02.md"
            bad.write_bytes(b"\xff\xfe\x00SECRET_PAYLOAD")
            with self.assertRaises(gdp.GateDebugPanelError) as ctx:
                gdp.read_gate_verdict(bad)
            self.assertNotIn("SECRET_PAYLOAD", str(ctx.exception))

    def test_read_gate_verdict_refuses_root_escape(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            results_root = base / "results"
            results_root.mkdir()

            outside = base / "outside.md"
            outside.write_text("## Verdict\npassed — SECRET_OUTSIDE_TOKEN\n", encoding="utf-8")

            sibling_dir = base / "results_sibling"
            sibling_dir.mkdir()
            sibling_file = sibling_dir / "G-01.md"
            sibling_file.write_text("## Verdict\npassed — SECRET_SIBLING_TOKEN\n", encoding="utf-8")

            traversal = results_root / ".." / "outside.md"
            with self.assertRaises(gdp.GateDebugPanelError) as ctx_traversal:
                gdp.read_gate_verdict(traversal, root=results_root)
            msg_traversal = str(ctx_traversal.exception)
            self.assertNotIn(str(base), msg_traversal)
            self.assertNotIn("SECRET_OUTSIDE_TOKEN", msg_traversal)

            with self.assertRaises(gdp.GateDebugPanelError) as ctx_sibling:
                gdp.read_gate_verdict(sibling_file, root=results_root)
            msg_sibling = str(ctx_sibling.exception)
            self.assertNotIn(str(sibling_dir), msg_sibling)
            self.assertNotIn("SECRET_SIBLING_TOKEN", msg_sibling)

            missing_outside = results_root / ".." / "missing_outside.md"
            with self.assertRaises(gdp.GateDebugPanelError) as ctx_missing:
                gdp.read_gate_verdict(missing_outside, root=results_root)
            self.assertNotIn(str(base), str(ctx_missing.exception))


class FlagIntegrationAndInvariantsTest(RegistryRestore):
    def test_signal_flag_violations_match_signal_gates_check(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PASS_MD, encoding="utf-8")
            flags = sg.default_flags()
            flags["move"] = replace(flags["move"], enabled=True)  # G-04 not passed
            panel = gdp.build_gate_debug_panel(results_dir=p, signal_flags=flags)

            expected_v = sg.check(flags, {"G-01"})
            self.assertEqual(list(panel.violations), expected_v)

            by_name = {(f.source, f.name): f for f in panel.flags}
            self.assertFalse(by_name[("signal_flags", "move")].compliant)
            self.assertTrue(by_name[("signal_flags", "move")].enabled)
            self.assertTrue(by_name[("signal_flags", "support")].compliant)

    def test_flag_registry_integration_and_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PASS_MD, encoding="utf-8")
            (p / "G-02.md").write_text(FAIL_MD, encoding="utf-8")

            reg = FlagRegistry.from_dict(
                {
                    "feat_disabled_unpassed": {
                        "gate": "G-02",
                        "enabled": False,
                        "reason": "regressed",
                    },
                    "feat_enabled_passed": {
                        "gate": "G-01",
                        "enabled": True,
                        "reason": "",
                    },
                    "feat_enabled_unpassed": {
                        "gate": "G-02",
                        "enabled": True,
                        "reason": "left on",
                    },
                }
            )
            snapshot_before = reg.to_dict()
            files_before = sorted(f.name for f in p.iterdir())

            panel = gdp.build_gate_debug_panel(results_dir=p, flag_registry=reg)

            # I5: strictly read-only
            self.assertEqual(reg.to_dict(), snapshot_before)
            self.assertEqual(sorted(f.name for f in p.iterdir()), files_before)
            with self.assertRaises(FrozenInstanceError):
                panel.passed_count = 99  # type: ignore[misc]

            by_gate = {g.gate: g for g in panel.gates}
            self.assertEqual(by_gate["G-01"].bound_flags, ("feat_enabled_passed",))
            self.assertEqual(
                by_gate["G-02"].bound_flags,
                ("feat_disabled_unpassed", "feat_enabled_unpassed"),
            )

            reg_entries = {f.name: f for f in panel.flags if f.source == "flag_registry"}
            self.assertTrue(reg_entries["feat_disabled_unpassed"].compliant)
            self.assertEqual(reg_entries["feat_disabled_unpassed"].reason, "regressed")
            self.assertTrue(reg_entries["feat_enabled_passed"].compliant)
            self.assertFalse(reg_entries["feat_enabled_unpassed"].compliant)

            self.assertEqual(len(panel.violations), 1)
            self.assertIn("feat_enabled_unpassed", panel.violations[0])
            self.assertIn("G-02", panel.violations[0])

    def test_malformed_gate_ids_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for bad in ("G-1", "bad-gate", "../G-01", "G-XX", ""):
                with self.assertRaises(ValueError, msg=bad):
                    gdp.build_gate_debug_panel(results_dir=p, gates=[bad])

            bad_reg = FlagRegistry.from_dict(
                {"bad_flag": {"gate": "not-a-gate", "enabled": False, "reason": ""}}
            )
            with self.assertRaises(ValueError):
                gdp.build_gate_debug_panel(results_dir=p, flag_registry=bad_reg)

    def test_extra_valid_gate_sorted_numerically(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            extra_kind = SignalKind("probe", ("G-100",), "Probe", "def.", "limits.")
            signals.register_kind(extra_kind)
            panel = gdp.build_gate_debug_panel(results_dir=p)
            gate_ids = [g.gate for g in panel.gates]
            self.assertEqual(gate_ids[-1], "G-100")
            self.assertEqual(gate_ids[:12], list(gdp.ALL_GATES))


class SerializationAndFormattingTest(unittest.TestCase):
    def test_dict_and_json_roundtrip_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PASS_MD, encoding="utf-8")
            panel = gdp.build_gate_debug_panel(results_dir=p)

            as_dict = gdp.panel_to_dict(panel)
            self.assertEqual(as_dict, panel.to_dict())
            as_json = gdp.panel_to_json(panel)
            self.assertEqual(as_json, panel.to_json())
            self.assertEqual(json.loads(as_json), as_dict)

            # I8: no aggregate/combined quality score keys
            lowered_json = as_json.lower()
            for banned in ("aggregate_score", "overall_score", "combined_score", "quality_score"):
                self.assertNotIn(banned, lowered_json)

    def test_format_debug_panel_content(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PASS_MD, encoding="utf-8")
            (p / "G-02.md").write_text(FAIL_MD, encoding="utf-8")
            flags = sg.default_flags()
            flags["move"] = replace(flags["move"], enabled=True)
            panel = gdp.build_gate_debug_panel(results_dir=p, signal_flags=flags)
            text = gdp.format_debug_panel(panel)

            self.assertIn("G-01", text)
            self.assertIn("passed", text)
            self.assertIn("G-02", text)
            self.assertIn("not passed", text)
            self.assertIn("no result", text)
            self.assertIn("move", text)
            self.assertIn("G-04", text)
            self.assertIn("violation", text.lower())


class CliAndRealSmokeTest(unittest.TestCase):
    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = gdp.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_cli_exit_0_plain_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_text(PASS_MD, encoding="utf-8")
            code, out, err = self.run_cli("--results", str(p))
            self.assertEqual(code, 0, msg=err)
            self.assertIn("G-01", out)
            self.assertIn("passed", out)

            code_j, out_j, err_j = self.run_cli("--results", str(p), "--json")
            self.assertEqual(code_j, 0, msg=err_j)
            payload = json.loads(out_j)
            self.assertEqual(payload["passed_count"], 1)
            self.assertEqual(payload["total_gates"], 12)
            self.assertEqual(payload["violations"], [])

    def test_cli_exit_1_on_violations(self) -> None:
        bad = sg.default_flags()
        bad["move"] = replace(bad["move"], enabled=True)
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(gdp, "default_flags", return_value=bad):
                code, out, _ = self.run_cli("--results", d, "--json")
            self.assertEqual(code, 1)
            payload = json.loads(out)
            self.assertEqual(len(payload["violations"]), 1)

    def test_cli_exit_2_on_bad_args_and_malformed_input(self) -> None:
        code, _, _ = self.run_cli("--bogus")
        self.assertEqual(code, 2)

        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "G-01.md").write_bytes(b"\xff\xfeinvalid")
            code, _, err = self.run_cli("--results", str(p))
            self.assertEqual(code, 2)
            self.assertIn("error:", err)

    def test_real_experiments_results_smoke(self) -> None:
        panel = gdp.build_gate_debug_panel(results_dir=sg.DEFAULT_RESULTS_DIR)
        self.assertTrue(panel.results_dir_present)
        self.assertEqual(panel.violations, ())
        by_gate = {g.gate: g for g in panel.gates}
        self.assertIn("G-01", by_gate)
        self.assertTrue(by_gate["G-01"].result_exists)
        self.assertFalse(by_gate["G-01"].passed)
        self.assertIsNotNone(by_gate["G-01"].verdict)

    def test_i9_no_network_imports(self) -> None:
        src = Path(gdp.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        network_mods = {"urllib", "http", "socket", "requests", "httpx", "aiohttp"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], network_mods)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], network_mods)


if __name__ == "__main__":
    unittest.main()
