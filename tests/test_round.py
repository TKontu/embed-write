"""Behavior checks for the local, single-coordinator round ledger."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "round.py"


class RoundTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        (self.repo / ".gitignore").write_text(".agent-runs/\nHANDOFF.md\n")
        (self.repo / "README.md").write_text("Example\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD")
        self.spec = self.repo / ".agent-runs" / "input.md"
        self.spec.parent.mkdir()
        self.spec.write_text("Document the approved behavior. Check whitespace.\n")

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.repo), *args], text=True
        ).strip()

    def cli(self, *args, ok=True):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--repo", str(self.repo), *args],
            text=True,
            capture_output=True,
            check=False,
        )
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def start(self):
        self.cli("init", "R1", "--base", "main")
        self.cli(
            "assign",
            "R1",
            "A1",
            "--item",
            "TASK-1",
            "--branch",
            "docs/task",
            "--spec",
            str(self.spec),
        )

    def manifest(self):
        return json.loads((self.repo / ".agent-runs/R1/round.json").read_text())

    def submit(self, **changes):
        assignment = self.manifest()["assignments"]["A1"]
        data = {
            "assignment": "A1",
            "base_sha": self.base,
            "packet_sha256": assignment["packet_sha256"],
            "head_sha": self.base,
            "pr": "https://example.invalid/pull/1",
            "checks": [
                {
                    "command": ["git", "diff", "--check"],
                    "status": "passed",
                    "evidence": "PR check at the submitted head",
                }
            ],
        }
        data.update(changes)
        path = self.repo / ".agent-runs/result.json"
        path.write_text(json.dumps(data))
        return path

    def blocked_result(self, reason="Required fixture is missing"):
        path = self.submit(status="blocked", reason=reason)
        data = json.loads(path.read_text())
        for key in ("head_sha", "pr", "checks"):
            del data[key]
        path.write_text(json.dumps(data))
        return path

    def handoff(self, sha=None):
        return (
            "# Handoff\nGenerated-UTC: 2026-10-09T10:00:00Z\n"
            f"Main-SHA: {sha or self.base}\n\n"
            "## Round delta\nTASK-1 reconciled in the backlog.\n\n"
            "## Open work\nNone.\n\n"
            "## Next action\nRead the backlog and select executable work.\n"
        )

    def test_close_rejects_incomplete_handoff_without_closing_round(self):
        self.start()
        self.cli(
            "resolve", "R1", "A1", "--outcome", "cancelled", "--evidence", "Stopped"
        )
        valid = self.handoff()
        invalid = [
            (f"Main-SHA: {self.base}\n", "Generated-UTC"),
            (valid.replace("Generated-UTC: 2026-10-09T10:00:00Z\n", ""), "Generated-UTC"),
            (valid.replace("2026-10-09", "2026-02-30"), "Generated-UTC"),
            (valid.replace("10:00:00Z", "10:00:00+00:00"), "Generated-UTC"),
        ]
        for heading, body in (
            ("Round delta", "TASK-1 reconciled in the backlog."),
            ("Open work", "None."),
            ("Next action", "Read the backlog and select executable work."),
        ):
            invalid.extend([
                (valid.replace(f"## {heading}", f"## Other {heading}"), heading),
                (valid.replace(body, ""), heading),
                (valid.replace(body, "<!-- Fill this in -->"), heading),
                (valid.replace(body, "<Fill this in>"), heading),
            ])
        ledger = self.repo / ".agent-runs/R1/round.json"
        original = ledger.read_text()
        for handoff, diagnostic in invalid:
            ledger.write_text(original)
            with self.subTest(handoff=handoff):
                (self.repo / "HANDOFF.md").write_text(handoff)
                rejected = self.cli(
                    "close", "R1", "--main", "main", "--reconciliation", "README.md",
                    "--handoff", "HANDOFF.md", "--evidence", "Final checks passed", ok=False,
                )
                self.assertIn(diagnostic, rejected.stderr)
                self.assertEqual(self.manifest()["state"], "open")

    def test_check_handoff_validates_shape_without_a_round(self):
        path = self.repo / "HANDOFF.md"
        path.write_text(self.handoff())
        self.cli("check-handoff", str(path))
        self.assertFalse((self.repo / ".agent-runs/R1").exists())
        template = Path(__file__).resolve().parents[1] / "templates/handoff.md"
        self.assertIn("Generated-UTC", self.cli("check-handoff", str(template), ok=False).stderr)
        path.write_text(self.handoff(sha="abc"))
        self.assertIn("Main-SHA", self.cli("check-handoff", str(path), ok=False).stderr)

    def test_close_rejects_unfilled_handoff_template_sections(self):
        self.start()
        self.cli(
            "resolve", "R1", "A1", "--outcome", "cancelled", "--evidence", "Stopped"
        )
        template = (Path(__file__).resolve().parents[1] / "templates/handoff.md").read_text()
        (self.repo / "HANDOFF.md").write_text(
            template.replace("<timestamp>", "2026-10-09T10:00:00Z").replace(
                "<full final main SHA>", self.base
            )
        )
        rejected = self.cli(
            "close", "R1", "--main", "main", "--reconciliation", "README.md",
            "--handoff", "HANDOFF.md", "--evidence", "Final checks passed", ok=False,
        )
        self.assertIn("Round delta", rejected.stderr)
        self.assertEqual(self.manifest()["state"], "open")

    def test_close_accepts_autolink_as_section_content(self):
        self.start()
        self.cli(
            "resolve", "R1", "A1", "--outcome", "cancelled", "--evidence", "Stopped"
        )
        (self.repo / "HANDOFF.md").write_text(
            self.handoff().replace(
                "Read the backlog and select executable work.",
                "<https://example.invalid/project/issues/2>",
            )
        )
        self.cli(
            "close", "R1", "--main", "main", "--reconciliation", "README.md",
            "--handoff", "HANDOFF.md", "--evidence", "Final checks passed",
        )
        self.assertEqual(self.manifest()["state"], "closed")

    def test_close_preserves_handoff_size_limits(self):
        self.start()
        self.cli(
            "resolve", "R1", "A1", "--outcome", "cancelled", "--evidence", "Stopped"
        )
        for extra in ("\n" * 51, "word " * 501):
            with self.subTest(extra=extra):
                (self.repo / "HANDOFF.md").write_text(self.handoff() + extra)
                rejected = self.cli(
                    "close", "R1", "--main", "main", "--reconciliation", "README.md",
                    "--handoff", "HANDOFF.md", "--evidence", "Final checks passed", ok=False,
                )
                self.assertIn("too long", rejected.stderr)
                self.assertEqual(self.manifest()["state"], "open")

    def test_blocked_result_needs_no_pr_and_keeps_round_open(self):
        self.start()
        self.cli("record", "R1", "--result", str(self.blocked_result()))
        status = json.loads(self.cli("status", "R1").stdout)
        assignment = status["assignments"]["A1"]
        self.assertEqual(assignment["state"], "blocked")
        saved = json.loads(
            (self.repo / ".agent-runs/R1" / assignment["results"][-1]).read_text()
        )
        self.assertEqual(saved["reason"], "Required fixture is missing")
        self.assertNotIn("pr", saved)
        self.cli("init", "R2", "--base", "main", ok=False)
        self.cli(
            "close",
            "R1",
            "--main",
            "main",
            "--reconciliation",
            "README.md",
            "--handoff",
            "HANDOFF.md",
            "--evidence",
            "checks",
            ok=False,
        )

    def test_blocked_result_requires_reason(self):
        self.start()
        for reason in (None, "", " "):
            path = self.blocked_result(reason)
            if reason is None:
                data = json.loads(path.read_text())
                del data["reason"]
                path.write_text(json.dumps(data))
            rejected = self.cli("record", "R1", "--result", str(path), ok=False)
            self.assertIn("reason", rejected.stderr)
        self.assertEqual(self.manifest()["assignments"]["A1"]["results"], [])

    def test_blocked_result_invalidates_older_candidate_and_can_resume(self):
        self.start()
        self.cli("record", "R1", "--result", str(self.submit()))
        self.cli("record", "R1", "--result", str(self.blocked_result()))
        self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "merged",
            "--head",
            self.base,
            "--merge",
            self.base,
            "--evidence",
            "Old candidate review",
            ok=False,
        )
        self.cli("record", "R1", "--result", str(self.submit(status="result-ready")))
        assignment = self.manifest()["assignments"]["A1"]
        self.assertEqual(assignment["state"], "result-ready")
        self.assertEqual(len(assignment["results"]), 3)
        blocked = json.loads(
            (self.repo / ".agent-runs/R1" / assignment["results"][1]).read_text()
        )
        self.assertEqual(blocked["status"], "blocked")

    def test_blocked_assignment_can_cancel_but_not_reopen(self):
        self.start()
        path = self.blocked_result()
        self.cli("record", "R1", "--result", str(path))
        self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "cancelled",
            "--evidence",
            "Worker stopped",
        )
        self.cli("record", "R1", "--result", str(path), ok=False)
        self.assertEqual(self.manifest()["assignments"]["A1"]["state"], "cancelled")

    def test_unknown_result_status_is_rejected(self):
        self.start()
        self.cli(
            "record", "R1", "--result", str(self.submit(status="ready-ish")), ok=False
        )
        self.assertEqual(self.manifest()["assignments"]["A1"]["results"], [])

    def test_init_pins_base_and_status_is_read_only(self):
        self.cli("init", "R1", "--base", "main")
        self.assertEqual(self.manifest()["base_sha"], self.base)
        before = self.manifest()
        self.cli("status", "R1")
        self.assertEqual(self.manifest(), before)

    def _cleanup_stub(self, code):
        script = self.repo / "scripts" / "lane_cleanup.py"
        script.parent.mkdir(exist_ok=True)
        script.write_text(
            "import sys\n"
            "assert sys.argv[1:] == ['--preflight'], sys.argv\n"
            f"print('leftover R1: would remove /x (task/a) R1/A1') if {code} else None\n"
            f"sys.exit({code})\n"
        )
        self.git("add", ".")
        self.git("commit", "-qm", "cleanup stub")

    def test_init_refuses_while_an_earlier_round_has_leftovers(self):
        self._cleanup_stub(1)
        result = self.cli("init", "R2", "--base", "main", ok=False)
        self.assertIn("would remove /x", result.stderr)
        self.assertIn("--allow-leftovers", result.stderr)
        self.assertFalse((self.repo / ".agent-runs/R2").exists())

    def test_allow_leftovers_overrides_the_preflight_with_a_warning(self):
        self._cleanup_stub(1)
        result = self.cli("init", "R2", "--base", "main", "--allow-leftovers")
        self.assertIn("WARNING (--allow-leftovers)", result.stderr)
        self.assertTrue((self.repo / ".agent-runs/R2/round.json").exists())

    def test_init_passes_a_clean_preflight(self):
        self._cleanup_stub(0)
        self.cli("init", "R2", "--base", "main")

    def test_second_round_requires_reconciliation(self):
        self.cli("init", "R1", "--base", "main")
        self.cli("init", "R2", "--base", "main", ok=False)
        self.assertFalse((self.repo / ".agent-runs/R2").exists())

    def test_assignment_is_bound_and_cannot_be_overwritten(self):
        self.start()
        a = self.manifest()["assignments"]["A1"]
        packet = self.repo / ".agent-runs/R1" / a["packet"]
        self.assertEqual(
            a["packet_sha256"], hashlib.sha256(packet.read_bytes()).hexdigest()
        )
        self.cli(
            "assign",
            "R1",
            "A1",
            "--item",
            "TASK-2",
            "--branch",
            "docs/other",
            "--spec",
            str(self.spec),
            ok=False,
        )
        self.assertIn("Document the approved behavior.", packet.read_text())

    def test_duplicate_item_or_branch_is_rejected(self):
        self.start()
        for item, branch in [("TASK-1", "docs/new"), ("TASK-2", "docs/task")]:
            self.cli(
                "assign",
                "R1",
                "A2",
                "--item",
                item,
                "--branch",
                branch,
                "--spec",
                str(self.spec),
                ok=False,
            )

    def test_cancelled_item_can_be_reassigned_without_reusing_branch(self):
        self.start()
        self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "cancelled",
            "--evidence",
            "Scope revised; worker stopped",
        )
        self.cli(
            "assign",
            "R1",
            "A2",
            "--item",
            "TASK-1",
            "--branch",
            "docs/revised",
            "--spec",
            str(self.spec),
        )
        self.assertEqual(self.manifest()["assignments"]["A1"]["state"], "cancelled")
        self.assertEqual(self.manifest()["assignments"]["A2"]["state"], "assigned")

    def test_packet_tampering_is_rejected(self):
        self.start()
        result = self.submit()
        packet = (
            self.repo
            / ".agent-runs/R1"
            / self.manifest()["assignments"]["A1"]["packet"]
        )
        packet.write_text("changed scope")
        self.cli("record", "R1", "--result", str(result), ok=False)

    def test_equal_base_preserves_existing_result_and_ledger_shape(self):
        self.start()
        path = self.submit()
        submitted = json.loads(path.read_text())
        self.cli("record", "R1", "--result", str(path))
        before = self.manifest()
        status = json.loads(self.cli("status", "R1").stdout)
        self.assertEqual(status, before)
        self.assertEqual(self.manifest(), before)
        assignment = status["assignments"]["A1"]
        self.assertNotIn("lane_base_sha", assignment)
        saved = self.repo / ".agent-runs/R1" / assignment["results"][-1]
        self.assertEqual(json.loads(saved.read_text()), submitted)

    def test_descendant_base_is_recorded_visible_and_resolvable(self):
        self.start()
        self.git("commit", "--allow-empty", "-qm", "lane base")
        lane_base = self.git("rev-parse", "HEAD")
        path = self.submit(base_sha=lane_base, head_sha=lane_base)
        self.cli("record", "R1", "--result", str(path))
        status = json.loads(self.cli("status", "R1").stdout)
        self.assertEqual(status["base_sha"], self.base)
        assignment = status["assignments"]["A1"]
        self.assertEqual(assignment["lane_base_sha"], lane_base)
        saved = self.repo / ".agent-runs/R1" / assignment["results"][-1]
        self.assertEqual(json.loads(saved.read_text())["base_sha"], lane_base)
        self.cli(
            "resolve", "R1", "A1", "--outcome", "merged", "--head", lane_base,
            "--merge", lane_base, "--evidence", "Independent review",
        )

    def test_new_equal_base_result_clears_previous_lane_base(self):
        self.start()
        self.git("commit", "--allow-empty", "-qm", "lane base")
        lane_base = self.git("rev-parse", "HEAD")
        self.cli("record", "R1", "--result", str(self.submit(base_sha=lane_base)))
        self.cli("record", "R1", "--result", str(self.submit()))
        status = json.loads(self.cli("status", "R1").stdout)
        self.assertNotIn("lane_base_sha", status["assignments"]["A1"])

    def test_sibling_base_is_refused_without_changing_ledger(self):
        parent = self.base
        self.git("commit", "--allow-empty", "-qm", "packet base")
        self.base = self.git("rev-parse", "HEAD")
        self.start()
        self.git("checkout", "-qb", "sibling", parent)
        self.git("commit", "--allow-empty", "-qm", "sibling base")
        sibling = self.git("rev-parse", "HEAD")
        before = self.manifest()
        rejected = self.cli(
            "record", "R1", "--result", str(self.submit(base_sha=sibling)), ok=False
        )
        self.assertIn("Result base mismatch", rejected.stderr)
        self.assertEqual(self.manifest(), before)
        self.assertFalse((self.repo / ".agent-runs/R1/results").exists())

    def test_unresolvable_base_is_refused_without_traceback(self):
        self.start()
        before = self.manifest()
        rejected = self.cli(
            "record", "R1", "--result", str(self.submit(base_sha="f" * 40)), ok=False
        )
        self.assertIn("Result base mismatch", rejected.stderr)
        self.assertNotIn("Traceback", rejected.stderr)
        self.assertEqual(self.manifest(), before)
        self.assertFalse((self.repo / ".agent-runs/R1/results").exists())

    def test_wrong_result_identity_is_rejected(self):
        self.start()
        for changes in [
            {"assignment": "A2"},
            {"base_sha": "f" * 40},
            {"packet_sha256": "f" * 64},
            {"head_sha": "abc"},
            {"checks": []},
        ]:
            result = self.submit(**changes)
            self.cli("record", "R1", "--result", str(result), ok=False)
        self.assertEqual(self.manifest()["assignments"]["A1"]["state"], "assigned")

    def test_results_are_retained_and_new_head_needs_new_review(self):
        self.start()
        self.cli("record", "R1", "--result", str(self.submit()))
        changed = self.submit(head_sha="3" * 40)
        self.cli("record", "R1", "--result", str(changed))
        self.assertEqual(
            len(list((self.repo / ".agent-runs/R1/results").glob("*.json"))), 2
        )
        self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "merged",
            "--head",
            self.base,
            "--merge",
            self.base,
            "--evidence",
            "reviewed old head",
            ok=False,
        )

    def test_failed_or_skipped_checks_do_not_resolve_as_merged(self):
        self.start()
        for status in ["failed", "skipped", "unavailable"]:
            result = self.submit(
                checks=[{"command": ["test"], "status": status, "evidence": "log"}]
            )
            self.cli("record", "R1", "--result", str(result))
            self.cli(
                "resolve",
                "R1",
                "A1",
                "--outcome",
                "merged",
                "--head",
                self.base,
                "--merge",
                self.base,
                "--evidence",
                "review",
                ok=False,
            )

    def command_table(self):
        return (
            "## Project Commands\n\n<!-- claude:commands -->\n"
            "| Key | Command |\n| --- | --- |\n"
            "| lint | n/a |\n| format | n/a |\n"
            "| test | python3 -m unittest discover -s tests |\n"
            "| test-one | python3 -m unittest {arg} |\n"
            "<!-- /claude:commands -->\n"
        )

    def resolve_candidate(self, ok=True):
        return self.cli(
            "resolve", "R1", "A1", "--outcome", "merged", "--head", self.base,
            "--merge", self.base, "--evidence", "Independent review", ok=ok,
        )

    def na_check(self, **changes):
        check = {"command": ["optional tooling"], "status": "skipped",
                 "evidence": "configured n/a", "na_keys": ["lint", "format"]}
        check.update(changes)
        return check

    def test_only_na_checks_cannot_resolve_as_merged(self):
        self.start()
        (self.repo / "CLAUDE.md").write_text(self.command_table())
        checks = [self.na_check(command=["python3", "-m", "unittest"],
                                na_keys=["lint"])]
        self.cli("record", "R1", "--result", str(self.submit(checks=checks)))
        before = self.manifest()
        assignment = before["assignments"]["A1"]
        saved = self.repo / ".agent-runs/R1" / assignment["results"][-1]
        original = saved.read_bytes()
        rejected = self.resolve_candidate(ok=False)
        self.assertIn("at least one passed check is required", rejected.stderr)
        self.assertEqual(self.manifest(), before)
        self.assertEqual(saved.read_bytes(), original)
        self.cli("resolve", "R1", "A1", "--outcome", "cancelled",
                 "--evidence", "Worker stopped")
        self.assertEqual(self.manifest()["assignments"]["A1"]["state"], "cancelled")

    def test_all_passed_checks_resolve_without_command_table(self):
        self.start()
        self.cli("record", "R1", "--result", str(self.submit()))
        self.assertFalse((self.repo / "CLAUDE.md").exists())
        self.resolve_candidate()
        assignment = self.manifest()["assignments"]["A1"]
        self.assertEqual(assignment["state"], "merged")
        self.assertNotIn("not_applicable", assignment)

    def test_na_skips_resolve_and_preserve_result(self):
        self.start()
        (self.repo / "CLAUDE.md").write_text(self.command_table())
        checks = [self.na_check(), {"command": ["test"], "status": "passed",
                                   "evidence": "test log"}]
        path = self.submit(checks=checks)
        self.cli("record", "R1", "--result", str(path))
        assignment = self.manifest()["assignments"]["A1"]
        saved = self.repo / ".agent-runs/R1" / assignment["results"][-1]
        original = saved.read_bytes()
        self.resolve_candidate()
        self.assertEqual(self.manifest()["assignments"]["A1"]["not_applicable"], [
            {"check_index": 0, "command": ["optional tooling"],
             "na_keys": ["lint", "format"]}
        ])
        self.assertEqual(saved.read_bytes(), original)

    def test_na_skips_refuse_unproven_keys_and_bad_statuses(self):
        self.start()
        (self.repo / "CLAUDE.md").write_text(self.command_table())
        missing = self.na_check()
        del missing["na_keys"]
        cases = [(missing, "na_keys")]
        cases.extend((self.na_check(na_keys=keys), reason) for keys, reason in [
            (["test"], "test"), (["test-one"], "test-one"),
            (["unknown"], "unknown"), (["lint", "test"], "test"),
        ])
        cases.extend((self.na_check(status=status), status)
                     for status in ("failed", "unavailable"))
        for check, reason in cases:
            with self.subTest(check=check):
                self.cli("record", "R1", "--result", str(self.submit(checks=[check])))
                before = self.manifest()
                rejected = self.resolve_candidate(ok=False)
                self.assertIn("optional tooling", rejected.stderr)
                self.assertIn(reason, rejected.stderr)
                self.assertEqual(self.manifest(), before)

    def test_na_skips_require_readable_well_formed_table_at_resolve(self):
        self.start()
        table = self.repo / "CLAUDE.md"
        table.write_text(self.command_table())
        self.cli("record", "R1", "--result", str(self.submit(checks=[self.na_check()])))
        table.unlink()
        cases = [None, "no table", self.command_table().replace("| --- | --- |", "bad"),
                 self.command_table().replace("<!-- /claude:commands -->", ""),
                 self.command_table().replace("| lint | n/a |", "| lint | n/a | extra |"),
                 self.command_table().replace("| lint | n/a |", "| lint | n/a |\n| lint | n/a |"),
                 self.command_table() + self.command_table()]
        before = self.manifest()
        for content in cases:
            with self.subTest(content=content):
                if content is not None:
                    table.write_text(content)
                rejected = self.resolve_candidate(ok=False)
                self.assertIn("optional tooling", rejected.stderr)
                self.assertIn("Project Commands table", rejected.stderr)
                self.assertEqual(self.manifest(), before)
        table.unlink()
        table.mkdir()
        rejected = self.resolve_candidate(ok=False)
        self.assertIn("optional tooling", rejected.stderr)
        self.assertIn("Project Commands table", rejected.stderr)

    def test_na_keys_are_rechecked_after_record(self):
        self.start()
        table = self.repo / "CLAUDE.md"
        table.write_text(self.command_table())
        self.cli("record", "R1", "--result", str(self.submit(checks=[
            self.na_check(), {"command": ["test"], "status": "passed", "evidence": "test log"}
        ])))
        table.write_text(self.command_table().replace("| lint | n/a |", "| lint | lint-tool |"))
        rejected = self.resolve_candidate(ok=False)
        self.assertIn("optional tooling", rejected.stderr)
        self.assertIn("lint", rejected.stderr)
        self.assertIn("configured", rejected.stderr)
        table.write_text(self.command_table())
        self.resolve_candidate()

    def test_record_rejects_malformed_na_keys(self):
        self.start()
        for keys in (None, [], "lint", {}, [1], [""], [" "], ["lint", None]):
            with self.subTest(keys=keys):
                before = self.manifest()
                rejected = self.cli("record", "R1", "--result", str(self.submit(
                    checks=[self.na_check(na_keys=keys)])), ok=False)
                self.assertIn("na_keys", rejected.stderr)
                self.assertEqual(self.manifest(), before)

    def test_close_rejects_unresolved_work(self):
        self.start()
        self.cli(
            "close",
            "R1",
            "--main",
            "main",
            "--reconciliation",
            "README.md",
            "--handoff",
            "HANDOFF.md",
            "--evidence",
            "checks",
            ok=False,
        )

    def test_cancel_reconcile_then_next_round(self):
        self.start()
        self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "cancelled",
            "--evidence",
            "Worker stopped; task returned to ready in the registry.",
        )
        self.cli("init", "R2", "--base", "main", ok=False)
        (self.repo / "reconcile.md").write_text(
            "TASK-1 returned to ready. No behavior changed.\n"
        )
        self.git("add", "reconcile.md")
        self.git("commit", "-qm", "reconcile cancelled assignment")
        final_sha = self.git("rev-parse", "HEAD")
        (self.repo / "HANDOFF.md").write_text(
            self.handoff(final_sha)
        )
        self.cli(
            "close",
            "R1",
            "--main",
            "main",
            "--reconciliation",
            "reconcile.md",
            "--handoff",
            "HANDOFF.md",
            "--evidence",
            "final checks passed; no workers active",
        )
        self.assertEqual(self.manifest()["state"], "closed")
        self.cli("init", "R2", "--base", "main")

    def test_close_accepts_reconciliation_pr_without_separate_report(self):
        self.start()
        self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "cancelled",
            "--evidence",
            "Worker stopped; remaining work tracked in backlog",
        )
        (self.repo / "backlog.md").write_text(
            "TASK-1 ready; missing fixture recorded.\n"
        )
        self.git("add", "backlog.md")
        self.git("commit", "-qm", "reconcile task status in existing project state")
        final_sha = self.git("rev-parse", "HEAD")
        (self.repo / "HANDOFF.md").write_text(self.handoff(final_sha))
        reference = "https://example.invalid/project/pull/2"
        self.cli(
            "close",
            "R1",
            "--main",
            "main",
            "--reconciliation",
            reference,
            "--handoff",
            "HANDOFF.md",
            "--evidence",
            "Final checks passed",
        )
        self.assertEqual(self.manifest()["state"], "closed")
        self.assertEqual(self.manifest()["reconciliation"], reference)
        self.assertFalse((self.repo / "reconcile.md").exists())
        self.cli("init", "R2", "--base", "main")

    def test_close_rejects_malformed_reconciliation_url(self):
        self.start()
        self.cli(
            "resolve", "R1", "A1", "--outcome", "cancelled", "--evidence", "Stopped"
        )
        (self.repo / "HANDOFF.md").write_text(self.handoff())
        for reference in (
            "https:///missing-host",
            "https://",
            "ftp://example.invalid/evidence",
        ):
            self.cli(
                "close",
                "R1",
                "--main",
                "main",
                "--reconciliation",
                reference,
                "--handoff",
                "HANDOFF.md",
                "--evidence",
                "checks",
                ok=False,
            )
        self.assertEqual(self.manifest()["state"], "open")

    def test_local_evidence_requires_committed_file_and_current_handoff(self):
        self.start()
        self.cli(
            "resolve", "R1", "A1", "--outcome", "cancelled", "--evidence", "Stopped"
        )
        (self.repo / "reconcile.md").write_text("Uncommitted evidence\n")
        (self.repo / "HANDOFF.md").write_text(self.handoff())
        args = (
            "close",
            "R1",
            "--main",
            "main",
            "--reconciliation",
            "reconcile.md",
            "--handoff",
            "HANDOFF.md",
            "--evidence",
            "checks",
        )
        self.cli(*args, ok=False)
        self.git("add", "reconcile.md")
        self.git("commit", "-qm", "reconcile")
        self.cli(*args, ok=False)

    def test_merged_round_closes_and_terminal_result_cannot_change(self):
        self.start()
        result = self.submit()
        self.cli("record", "R1", "--result", str(result))
        self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "merged",
            "--head",
            self.base,
            "--merge",
            self.base,
            "--evidence",
            "Independent review and actual merge verified",
        )
        self.cli("record", "R1", "--result", str(result), ok=False)
        (self.repo / "HANDOFF.md").write_text(self.handoff())
        self.cli(
            "close",
            "R1",
            "--main",
            "main",
            "--reconciliation",
            "README.md",
            "--handoff",
            "HANDOFF.md",
            "--evidence",
            "final check passed",
        )
        self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "cancelled",
            "--evidence",
            "late edit",
            ok=False,
        )

    def test_runtime_records_must_be_ignored(self):
        (self.repo / ".gitignore").write_text("HANDOFF.md\n")
        self.spec.unlink()
        self.git("add", ".gitignore")
        self.git("commit", "-qm", "remove runtime ignore")
        rejected = self.cli("init", "R1", "--base", "main", ok=False)
        self.assertIn(".gitignore", rejected.stderr)
        self.assertFalse((self.repo / ".agent-runs/R1").exists())

    def test_git_failure_reports_git_reason(self):
        rejected = self.cli("init", "R1", "--base", "no-such-ref", ok=False)
        self.assertIn("fatal:", rejected.stderr)

    def test_unreadable_round_record_names_the_file(self):
        self.start()
        (self.repo / ".agent-runs/R1/round.json").write_text("")
        rejected = self.cli("init", "R2", "--base", "main", ok=False)
        self.assertIn("round.json", rejected.stderr)

    def test_merged_resolution_requires_the_reviewed_head(self):
        self.start()
        self.cli("record", "R1", "--result", str(self.submit()))
        rejected = self.cli(
            "resolve",
            "R1",
            "A1",
            "--outcome",
            "merged",
            "--merge",
            self.base,
            "--evidence",
            "reviewed",
            ok=False,
        )
        self.assertIn("--head", rejected.stderr)

    def test_unsafe_round_id_and_dirty_base_are_rejected(self):
        self.cli("init", "../outside", "--base", "main", ok=False)
        (self.repo / "README.md").write_text("dirty\n")
        self.cli("init", "R1", "--base", "main", ok=False)


if __name__ == "__main__":
    unittest.main()
