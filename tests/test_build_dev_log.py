"""Tests for scripts/build_dev_log.py (LP-18, D-111)."""

from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATE_DIR = pathlib.Path("/work/reviewserver/templates/report")


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_template_dir(tmp_dir: pathlib.Path) -> pathlib.Path:
    if (TEMPLATE_DIR / "report.css").is_file() and (TEMPLATE_DIR / "report.js").is_file():
        return TEMPLATE_DIR
    stub = tmp_dir / "template-stub"
    stub.mkdir(parents=True, exist_ok=True)
    (stub / "report.css").write_text("/* stub report.css */\n", encoding="utf-8")
    (stub / "report.js").write_text("/* stub report.js */\n", encoding="utf-8")
    return stub


class TestBuildDevLog(unittest.TestCase):
    """Unit and end-to-end tests for the static development log builder."""

    def test_imports_and_public_api(self) -> None:
        from scripts import build_dev_log

        self.assertTrue(callable(build_dev_log.build_dev_log))
        self.assertTrue(callable(build_dev_log.check_privacy))
        self.assertTrue(callable(build_dev_log.sanitize_text))
        self.assertTrue(callable(build_dev_log.validate_output_dir))

    def test_privacy_guard_refuses_private_paths_secrets_and_emails(self) -> None:
        from scripts import build_dev_log

        safe_html = (
            "<p>See <code>docs/todo.md</code>, <code>experiments/results/G-01.md</code>, "
            "and <code>service/review_server.py</code>. Artifact stored at [private artifact].</p>"
        )
        # Must not raise for clean public HTML.
        build_dev_log.check_privacy(safe_html)

        forbidden_samples = [
            "<p>Read output/moves/mv42-r313/results.json</p>",
            "<p>Page at output/review-server/moves-r313</p>",
            "<p>Loaded credentials from .env file</p>",
            "<p>Token sk-1234567890abcdef</p>",
            "<p>Token ghp_1234567890abcdef123456</p>",
            "<p>Header: Bearer eyJhbGciOiJIUzI1NiJ9.payload</p>",
            "<p>DEEPSEEK_API_KEY=secretvalue123</p>",
            "<p>Contact alice.smith@example.org for details</p>",
            "<p>Run log in .agent-runs/R313/incoming/A349-1.json</p>",
        ]
        for sample in forbidden_samples:
            with self.subTest(sample=sample):
                with self.assertRaises(SystemExit):
                    build_dev_log.check_privacy(sample)

    def test_sanitize_text_redacts_private_output_paths(self) -> None:
        from scripts import build_dev_log

        raw = (
            "Verified in `output/moves/mv42-r313/revisions.json` and "
            "`/work/embed-write/output/dev-log/index.html`, plus `.agent-runs/R313/round.json` "
            "and `/tmp/a338/logs/probe.jsonl`. Public doc `docs/todo.md` stays."
        )
        cleaned = build_dev_log.sanitize_text(raw)
        self.assertNotIn("output/moves/", cleaned)
        self.assertNotIn("/work/embed-write/output/", cleaned)
        self.assertNotIn(".agent-runs/", cleaned)
        self.assertNotIn("/tmp/a338/", cleaned)
        self.assertIn("[private artifact]", cleaned)
        self.assertIn("docs/todo.md", cleaned)
        build_dev_log.check_privacy(cleaned)

    def test_validate_output_dir_refuses_tracked_repo_paths(self) -> None:
        from scripts import build_dev_log

        # Tracked directory inside repo must be refused.
        with self.assertRaises(SystemExit):
            build_dev_log.validate_output_dir(REPO_ROOT / "docs", REPO_ROOT)
        with self.assertRaises(SystemExit):
            build_dev_log.validate_output_dir(REPO_ROOT / "scripts" / "dev-log-out", REPO_ROOT)
        with self.assertRaises(SystemExit):
            build_dev_log.validate_output_dir(REPO_ROOT, REPO_ROOT)

        # Gitignored output/ directory inside repo is allowed.
        build_dev_log.validate_output_dir(REPO_ROOT / "output" / "dev-log-test", REPO_ROOT)

        # Directory outside git is allowed.
        with tempfile.TemporaryDirectory() as tmp:
            build_dev_log.validate_output_dir(pathlib.Path(tmp) / "site", REPO_ROOT)

    def test_validate_repo_root_refuses_private_or_invalid_inputs(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            # Missing docs/todo.md and docs/decisions.md
            with self.assertRaises(SystemExit):
                build_dev_log.build_dev_log(
                    repo_root=tmp_path,
                    out_dir=tmp_path / "out",
                    template_dir=_resolve_template_dir(tmp_path),
                )
            # Path inside output/ must be refused
            fake_private = tmp_path / "output" / "moves"
            fake_private.mkdir(parents=True)
            with self.assertRaises(SystemExit):
                build_dev_log.build_dev_log(
                    repo_root=fake_private,
                    out_dir=tmp_path / "out2",
                    template_dir=_resolve_template_dir(tmp_path),
                )

    def test_end_to_end_build_deterministic_template_and_shell(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out1 = tmp_path / "run1"
            out2 = tmp_path / "run2"

            res1 = build_dev_log.build_dev_log(
                repo_root=REPO_ROOT,
                out_dir=out1,
                template_dir=tpl_dir,
            )
            res2 = build_dev_log.build_dev_log(
                repo_root=REPO_ROOT,
                out_dir=out2,
                template_dir=tpl_dir,
            )

            html1 = (out1 / "index.html").read_bytes()
            html2 = (out2 / "index.html").read_bytes()
            self.assertEqual(html1, html2, "Two runs must produce byte-identical index.html")
            self.assertEqual(res1["index_sha256"], res2["index_sha256"])

            # Template CSS and JS copied verbatim matching template sha256s.
            self.assertEqual(_sha256(out1 / "report.css"), _sha256(tpl_dir / "report.css"))
            self.assertEqual(_sha256(out1 / "report.js"), _sha256(tpl_dir / "report.js"))
            self.assertEqual(res1["report_css_sha256"], _sha256(tpl_dir / "report.css"))
            self.assertEqual(res1["report_js_sha256"], _sha256(tpl_dir / "report.js"))

            html_text = html1.decode("utf-8")
            # Privacy check passes on generated HTML.
            build_dev_log.check_privacy(html_text)

            # Valid report template shell.
            for required in (
                'href="report.css"',
                '<header id="bar">',
                'id="toc-btn"',
                'id="theme"',
                'id="progress"',
                '<main class="paper doc">',
                '<header class="titleblock">',
                '<section class="abstract" data-nonum>',
                '<div class="kpis">',
                '<div class="tw">',
                '<span class="chip',
                '<script src="report.js"></script>',
            ):
                self.assertIn(required, html_text, f"Missing required template shell piece: {required}")

            # No custom <style> block or external JS libraries.
            self.assertNotIn("<style", html_text.lower())
            self.assertNotRegex(html_text, r'<script\s+src="https?://')

            # Zero hand-typed section numbers in <h2> / <h3> headings.
            headings = re.findall(r"<h[23][^>]*>(.*?)</h[23]>", html_text, flags=re.DOTALL)
            self.assertGreaterEqual(len(headings), 5)
            for h in headings:
                plain = re.sub(r"<[^>]+>", "", h).strip()
                self.assertNotRegex(
                    plain,
                    r"^\d+(\.\d+)?[\.\s]",
                    f"Heading must not contain hand-typed section number: {plain!r}",
                )

            # Required content sections present.
            self.assertIn("Gate &amp; Phase Status", html_text)
            self.assertIn("Key Audited Readings &amp; Benchmarks", html_text)
            self.assertIn("Recent Decisions", html_text)
            self.assertIn("Development Log", html_text)

            # Key audited items and decisions appear with basis and reverse-chronological milestones.
            for item in ("G-01", "MV-32", "MV-35", "MV-36", "MV-40", "MV-41", "MV-42", "MV-55", "MV-56", "MV-57", "MV-58", "MV-59"):
                self.assertIn(item, html_text, f"Missing audited item/tool: {item}")
            for dec in ("D-100", "D-110", "D-111"):
                self.assertIn(dec, html_text, f"Missing decision: {dec}")
            self.assertIn("LLM-built", html_text)

            # Reverse chronological order in Development Log: part 288 appears before part 270.
            idx_288 = html_text.find("part 288")
            idx_270 = html_text.find("part 270")
            self.assertGreater(idx_288, -1, "Expected latest R313 part 288 in dev log")
            self.assertGreater(idx_270, -1, "Expected earlier R313 part 270 in dev log")
            self.assertLess(idx_288, idx_270, "Milestones must be in reverse chronological order")

    def test_cli_invocation_writes_site(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "cli-out"
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "build_dev_log.py"),
                "--out",
                str(out_dir),
                "--template-dir",
                str(tpl_dir),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI failed: {proc.stderr}\n{proc.stdout}")
            self.assertTrue((out_dir / "index.html").is_file())
            self.assertTrue((out_dir / "report.css").is_file())
            self.assertTrue((out_dir / "report.js").is_file())


if __name__ == "__main__":
    unittest.main()
