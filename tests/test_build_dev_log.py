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
            for item in (
                "G-01",
                "MV-32",
                "MV-35",
                "MV-36",
                "MV-40",
                "MV-41",
                "MV-42",
                "MV-55",
                "MV-56",
                "MV-57",
                "MV-58",
                "MV-59",
                "MV-60",
                "MV-61",
                "MV-62",
                "MV-63",
                "MV-64",
                "MV-65",
                "MV-66",
                "MV-67",
                "MV-68",
                "MV-69",
                "MV-70",
                "IR-03",
                "VF-01..10",
                "FT-01..04",
                "CE-03",
                "CE-04",
                "EVIDENCE.md",
            ):
                self.assertIn(item, html_text, f"Missing audited item/tool/benchmark: {item}")
            for dec in ("D-100", "D-110", "D-111", "D-112"):
                self.assertIn(dec, html_text, f"Missing decision: {dec}")
            self.assertIn("LLM-built", html_text)
            todo_data = build_dev_log.parse_todo_md(REPO_ROOT / "docs" / "todo.md")
            standing = todo_data.get("critical_path_standing", "")
            self.assertTrue(standing, "Expected non-empty critical_path_standing in docs/todo.md")
            self.assertIn(build_dev_log._md_inline_to_html(standing), html_text)
            self.assertRegex(html_text.lower(), r"\bround\s+\d+\b")

            # Reverse chronological order in Development Log table: part numbers strictly descending.
            log_table_match = re.search(
                r'<table id="tab-log">.*?<tbody>(.*?)</tbody>',
                html_text,
                flags=re.DOTALL,
            )
            self.assertIsNotNone(log_table_match, "Expected Development Log table (#tab-log) in HTML")
            assert log_table_match is not None
            part_nums = [
                int(m)
                for m in re.findall(r"<strong>R313 part (\d+)</strong>", log_table_match.group(1))
            ]
            self.assertGreaterEqual(
                len(part_nums),
                2,
                "Expected at least 2 R313 parts in Development Log table",
            )
            self.assertTrue(
                all(a > b for a, b in zip(part_nums, part_nums[1:])),
                f"Milestones must be in strictly descending order: {part_nums}",
            )

    def test_r313_a362_entries_mv60_mv61_mv63_ir03_d112_and_r56(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(REPO_ROOT)}
        for key in ("MV-60", "MV-61", "MV-63", "IR-03"):
            self.assertIn(key, readings, f"Missing parsed reading entry: {key}")

        # MV-60: multi-head inference bundle & 3090/A2000 K=1/K=3 timings
        mv60 = readings["MV-60"]
        self.assertEqual(mv60["source"], "docs/discovery/move-tagger-serve-tool-r313.md")
        self.assertIn("0.201", mv60["reading"])
        self.assertIn("0.233", mv60["reading"])
        self.assertIn("0.580", mv60["reading"])

        # MV-61: provisional closed-labelling rehearsal on 1,507 sentences
        mv61 = readings["MV-61"]
        self.assertEqual(mv61["source"], "docs/discovery/provisional-closed-rehearsal-r313.md")
        self.assertIn("1,507", mv61["population"] + " " + mv61["reading"])
        self.assertIn("16.39%", mv61["reading"])
        self.assertIn("5/9", mv61["reading"])
        self.assertIn("LLM-built", mv61["basis"])

        # MV-63 (D-112): expanded 10-role + 9-mark scheme results
        mv63 = readings["MV-63"]
        self.assertEqual(mv63["source"], "docs/discovery/d112-expanded-scheme-results-r313.md")
        self.assertIn("1.47", mv63["reading"])
        self.assertIn("7/10", mv63["reading"])
        self.assertIn("6/9", mv63["reading"])
        self.assertIn("0.7096", mv63["reading"])
        self.assertIn("801", mv63["population"])
        self.assertIn("LLM-built", mv63["basis"])

        # IR-03: late-chunking single-sentence invalidation benchmark
        ir03 = readings["IR-03"]
        self.assertEqual(ir03["source"], "experiments/results/IR-03-late-chunking-invalidation.md")
        self.assertIn("396.11", ir03["reading"])
        self.assertIn("5099.06", ir03["reading"])
        self.assertIn("idle", ir03["reading"].lower())
        self.assertIn("independent", ir03["reading"].lower())

        # D-112 parsed with informative summary (not an empty heading stub)
        decisions = {d["id"]: d for d in build_dev_log.parse_decisions_md(REPO_ROOT / "docs" / "decisions.md")}
        self.assertIn("D-112", decisions)
        self.assertGreater(len(decisions["D-112"]["summary"]), 60)
        self.assertFalse(decisions["D-112"]["summary"].rstrip().endswith(":"))

        # Critical path standing summary parsed from docs/todo.md (durable across round updates)
        todo_data = build_dev_log.parse_todo_md(REPO_ROOT / "docs" / "todo.md")
        standing = todo_data.get("critical_path_standing", "")
        self.assertTrue(standing, "Expected non-empty critical_path_standing in docs/todo.md")
        self.assertIn("standing since", standing.lower())
        self.assertRegex(standing.lower(), r"\bround\s+\d+\b")
        for token in ("D-110", "D-112", "MV-63"):
            self.assertIn(token, standing, f"Missing durable token {token} in critical_path_standing")

    def test_r313_a379_entries_mv62_mv64_mv65_and_pt05(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(REPO_ROOT)}
        for key in ("MV-62", "MV-64", "MV-65"):
            self.assertIn(key, readings, f"Missing parsed reading entry: {key}")

        # MV-62: D-110 provisional multi-head ModernBERT-base rehearsal v1
        mv62 = readings["MV-62"]
        self.assertEqual(mv62["source"], "docs/discovery/provisional-multihead-rehearsal-results-r313.md")
        self.assertIn("47/47", mv62["reading"])
        self.assertIn("0.9906", mv62["reading"])
        self.assertIn("19", mv62["reading"])
        self.assertIn("83/83", mv62["reading"])
        self.assertIn("1,507", mv62["population"])
        self.assertIn("LLM-built", mv62["basis"])
        self.assertIn("D-023", mv62["basis"])

        # MV-64 (D-112 v2): tightened 9-role + 9-mark scheme across 24 docs / 7 areas / 1,220 sents
        mv64 = readings["MV-64"]
        self.assertEqual(mv64["source"], "docs/discovery/d112-v2-expanded-scheme-results-r313.md")
        self.assertIn("3.24", mv64["reading"])
        self.assertIn("95.24", mv64["reading"])
        self.assertIn("0.5547", mv64["reading"])
        self.assertIn("4/9", mv64["reading"])
        self.assertIn("7/9", mv64["reading"])
        self.assertIn("99.47", mv64["reading"])
        self.assertIn("99.92", mv64["reading"])
        self.assertIn("1,220", mv64["population"])
        self.assertIn("24", mv64["population"])
        self.assertIn("7", mv64["population"])
        self.assertIn("LLM-built", mv64["basis"])
        self.assertIn("D-023", mv64["basis"])

        # MV-65: updated in R313/A388 to D-023-audited Step 2 execution results
        mv65 = readings["MV-65"]
        self.assertEqual(mv65["source"], "docs/discovery/provisional-multihead-rehearsal-v2-results-r313.md")
        self.assertIn("30/30", mv65["reading"])
        self.assertIn("complete=true", mv65["reading"])
        self.assertIn("1,507", mv65["population"])
        self.assertIn("LLM-built", mv65["basis"])

        # Standing summary and rendered HTML include current Track E/R highlights and new MV entries, passing privacy guard
        todo_data = build_dev_log.parse_todo_md(REPO_ROOT / "docs" / "todo.md")
        standing = todo_data.get("critical_path_standing", "")
        self.assertIn("CE-04", standing)
        self.assertIn("EVIDENCE.md", standing)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "out"
            build_dev_log.build_dev_log(
                repo_root=REPO_ROOT,
                out_dir=out_dir,
                template_dir=tpl_dir,
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            build_dev_log.check_privacy(html_text)
            for token in ("MV-62", "MV-64", "MV-65", "MV-66", "MV-67", "MV-68", "CE-04", "EVIDENCE.md", "VF-01..10"):
                self.assertIn(token, html_text, f"Missing {token} in rendered index.html")

    def test_r313_a388_mv65_step2_mv66_vf_mv67_and_pr1458_nits(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(REPO_ROOT)}
        self.assertIn("MV-65", readings)
        self.assertIn("MV-66", readings)

        # MV-65 Step 2 audited results
        mv65 = readings["MV-65"]
        self.assertEqual(mv65["source"], "docs/discovery/provisional-multihead-rehearsal-v2-results-r313.md")
        for tok in (
            "30/30",
            "0 stalled",
            "0 replacements",
            "complete=true",
            "4,402.8 s",
            "-56.6%",
            "569/569",
            "0.000e+00",
            "0.8235",
            "0.4554",
            "+0.0067",
        ):
            self.assertIn(tok, mv65["reading"], f"Missing MV-65 Step 2 token {tok!r} in reading")
        self.assertIn("1,507", mv65["population"])
        self.assertIn("9", mv65["population"])
        self.assertIn("LLM-built", mv65["basis"])
        self.assertIn("D-023", mv65["basis"])

        # MV-66: updated in R313/A397 to D-023-audited Step 2 execution results
        mv66 = readings["MV-66"]
        self.assertEqual(mv66["source"], "docs/discovery/d112-v2-multihead-rehearsal-results-r313.md")
        for tok in ("35", "complete=true", "0.4553", "0.5050", "-0.0498", "0.7711", "257/257", "0.000e+00"):
            self.assertIn(tok, mv66["reading"], f"Missing MV-66 Step 2 token {tok!r} in reading")
        for tok in ("1,220", "24", "7"):
            self.assertIn(tok, mv66["population"], f"Missing MV-66 population token {tok!r}")
        self.assertIn("MV-64", mv66["basis"])
        self.assertIn("LLM-built", mv66["basis"])
        self.assertIn("D-023", mv66["basis"])

        # PR #1458 nit (a): rehearsal Step 1 freeze pop_m handles commas inside parenthetical clauses
        mv65_step1 = build_dev_log._parse_single_reading(
            REPO_ROOT,
            {
                "item": "MV-65-step1",
                "path": "docs/discovery/provisional-multihead-rehearsal-v2-r313.md",
                "kind": "rehearsal",
                "scope": "MV-65 Step 1 freeze",
            },
        )
        self.assertIsNotNone(mv65_step1)
        assert mv65_step1 is not None
        self.assertIn("81 sections", mv65_step1["population"])
        self.assertIn("90 tokenized units", mv65_step1["population"])
        self.assertIn("1,507", mv65_step1["population"])

        # PR #1458 nit (b): expanded_scheme parses n_both and bootstrap dynamically when docs != 4
        synthetic_expanded = (
            "# MV-67 Step 2 (D-112 v3) · Tightened 8-Role + 9-Mark Results\n\n"
            "**Basis & authority:** (`50` sections, `60` stretches, `1,212` sentences across `14` documents and `6` corpus areas; `0` overlap).\n"
            "**Bootstrap protocol:** All 95 % CIs use `1,000` whole-document bootstrap resamples across all `14` documents; `2` resamples left out.\n\n"
            "| `outside` (`other`) share | `43.5 %` | `<= 25.0 %` | **`2.10 %`** (95 % CI `[1.00 %, 3.50 %]`) | PASS |\n"
            "| Both readers assign a named role | — | — | **`96.50 %`** | — |\n"
            "| Overall multi-class role Cohen's `kappa` | — | — | **`0.6200`** (`n_both = 1,200`) | — |\n"
            "| Roles passing `kappa >= 0.60` | — | — | **`6 / 8`** | — |\n"
            "| Marks passing `kappa >= 0.60` | — | — | **`8 / 9`** | — |\n"
            "| Relabel self-agreement | — | — | **A: `99.10 %`**, **B: `99.50 %`** | PASS |\n\n"
            "## 3. Per-role reliability (all 8 roles, `n_both = 1,200`)\n\n"
            "## 4. Per-mark reliability (all 9 marks, `n_both = 1,195`–`1,212`)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            rel = "docs/discovery/synthetic-expanded.md"
            doc_path = tmp_path / rel
            doc_path.parent.mkdir(parents=True, exist_ok=True)
            doc_path.write_text(synthetic_expanded, encoding="utf-8")
            parsed = build_dev_log._parse_single_reading(
                tmp_path,
                {
                    "item": "MV-67",
                    "path": rel,
                    "kind": "expanded_scheme",
                    "scope": "Synthetic 14-doc expanded scheme",
                },
            )
            self.assertIsNotNone(parsed)
            assert parsed is not None
            self.assertIn("n_both=1,200 roles, 1,195–1,212 marks", parsed["population"])
            self.assertIn("14-doc bootstrap, 2 resamples left out", parsed["population"])
            self.assertNotIn("1,219", parsed["population"])
            self.assertNotIn("1,215", parsed["population"])
            self.assertNotIn("24-doc", parsed["population"])

        # Rendered HTML includes MV-65 Step 2 figures, MV-66, VF-01/VF-05, MV-67 and passes privacy
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "out"
            build_dev_log.build_dev_log(
                repo_root=REPO_ROOT,
                out_dir=out_dir,
                template_dir=tpl_dir,
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            build_dev_log.check_privacy(html_text)
            for token in (
                "30/30",
                "569/569",
                "complete=true",
                "MV-66",
                "VF-01..10",
                "MV-67",
            ):
                self.assertIn(token, html_text, f"Missing {token!r} in rendered index.html")

    def test_r313_a397_mv66_step2_mv67_step2_mv68_step1_and_ft_stack(self) -> None:
        from scripts import build_dev_log

        readings = {r["item"]: r for r in build_dev_log.parse_audited_readings(REPO_ROOT)}
        for key in ("MV-66", "MV-67", "MV-68"):
            self.assertIn(key, readings, f"Missing parsed reading entry: {key}")

        # MV-66 Step 2 audited results (D-112 v2 multi-head rehearsal over MV-64)
        mv66 = readings["MV-66"]
        self.assertEqual(mv66["source"], "docs/discovery/d112-v2-multihead-rehearsal-results-r313.md")
        for tok in (
            "35",
            "18 shared",
            "17 only:role",
            "complete=true",
            "5,342.0 s",
            "0.4553",
            "0.5050",
            "-0.0498",
            "0.7711",
            "257/257",
            "0.000e+00",
        ):
            self.assertIn(tok, mv66["reading"], f"Missing MV-66 Step 2 token {tok!r} in reading")
        self.assertIn("1,220", mv66["population"])
        self.assertIn("24", mv66["population"])
        self.assertIn("7", mv66["population"])
        self.assertIn("MV-64", mv66["basis"])
        self.assertIn("D-023", mv66["basis"])
        self.assertIn("LLM-built", mv66["basis"])

        # MV-67 Step 2 audited results (D-112 v3 expanded 8-role + 9-mark scheme)
        mv67 = readings["MV-67"]
        self.assertEqual(mv67["source"], "docs/discovery/d112-v3-expanded-scheme-results-r313.md")
        for tok in ("3.81", "94.94", "0.6126", "6/8", "7/9", "99.34", "100.00"):
            self.assertIn(tok, mv67["reading"], f"Missing MV-67 Step 2 token {tok!r} in reading")
        for tok in ("1,212", "14", "5", "n_both=1,206 roles", "1,199–1,212 marks", "14-doc bootstrap"):
            self.assertIn(tok, mv67["population"], f"Missing MV-67 population token {tok!r}")
        self.assertIn("D-023", mv67["basis"])
        self.assertIn("LLM-built", mv67["basis"])

        # MV-68 Step 2 audited results (D-112 v2 balanced-loss rehearsal over MV-64)
        mv68 = readings["MV-68"]
        self.assertEqual(mv68["source"], "docs/discovery/d112-v2-balanced-loss-rehearsal-results-r313.md")
        for tok in (
            "role=1.0",
            "1/9",
            "31 fits",
            "16 shared",
            "15 only:role",
            "complete=true",
            "4,054.4 s",
            "0.5285",
            "+0.0732",
            "0.4970",
            "+0.0316",
            "quantified 0.7218",
            "257/257",
            "0.000e+00",
            "hedged",
            "signposting_or_metadiscourse",
        ):
            self.assertIn(tok, mv68["reading"], f"Missing MV-68 Step 2 token {tok!r} in reading")
        for tok in ("1,220", "24", "7", "31 RTX 3090 fits"):
            self.assertIn(tok, mv68["population"], f"Missing MV-68 population token {tok!r}")
        self.assertIn("MV-64", mv68["basis"])
        self.assertIn("D-023", mv68["basis"])
        self.assertIn("LLM-built", mv68["basis"])

        # PR #1474 nit: Step 1 rehearsal parser generalizes src_dataset beyond MV-61/MV-64
        synthetic_step1 = (
            "# MV-69 · D-112 v3 multi-head rehearsal: step 1 freeze\n\n"
            "> D-034 Step 1 freeze on MV-67's D-023-audited `table.jsonl`.\n\n"
            "- `14` non-MV-33 discovery documents spanning `5` corpus areas, `42` sections, "
            "`55` tokenized units, `1,212` `main` counting sentences.\n"
            "- Active heads (`10` total, `skip_marks = []`), `epochs = 24`, `epoch_share: 0.5`, `judge_ep = 12`.\n"
            "- **`30` base final fits** (15 shared + 15 only:role), at most **`50` fits**.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            rel = "docs/discovery/synthetic-step1.md"
            doc_path = tmp_path / rel
            doc_path.parent.mkdir(parents=True, exist_ok=True)
            doc_path.write_text(synthetic_step1, encoding="utf-8")
            parsed_s1 = build_dev_log._parse_single_reading(
                tmp_path,
                {
                    "item": "MV-69",
                    "path": rel,
                    "kind": "rehearsal",
                    "scope": "Synthetic Step 1 freeze",
                },
            )
            self.assertIsNotNone(parsed_s1)
            assert parsed_s1 is not None
            self.assertIn("MV-67", parsed_s1["basis"])
            self.assertNotIn("MV-61", parsed_s1["basis"])
            self.assertNotIn("MV-64", parsed_s1["basis"])

        # PR #1466 nit: generalized multi-head Step 2 parser does not leak MV-61/MV-65 fallbacks
        synthetic_step2 = (
            "# MV-99 · Synthetic multi-head rehearsal: step 2 execution results\n\n"
            "> Provisional rehearsal on MV-67's `table.jsonl` (over `999` non-MV-33 discovery sentences across `12` documents and `4` corpus areas).\n\n"
            "- **Headline outcome (`results.json['complete'] = true`):**\n"
            "  - fitting **`40` models** (`20` `shared`, `20` `only:role`; `30` base seeds + `10` replacement seeds; `0` non-finite models; `0` short cells; `train_floor.ok = true`).\n"
            "  - `role` held-out kappa: `shared` = **`0.5123`** (`[0.4500, 0.5700]`) vs. `only:role` = **`0.5200`** (`[0.4600, 0.5800]`), interference **`D = -0.0077`**.\n"
            "  - Mark heads (`shared`): `2/9` marks met the `0.60` bar and CI bar (`quantified` = **`0.8123`** `[0.7000, 0.9000]`).\n"
            "  - achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `210/210` fold-0 held-out eval sentences and `260/260` all fold-0 document sentences, `100%` label match across all `10` heads)**.\n"
            "- **Combined GPU training time (`seconds` summed across `40` model logs):** `4,900.5 s`.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            rel = "docs/discovery/synthetic-step2.md"
            doc_path = tmp_path / rel
            doc_path.parent.mkdir(parents=True, exist_ok=True)
            doc_path.write_text(synthetic_step2, encoding="utf-8")
            parsed = build_dev_log._parse_single_reading(
                tmp_path,
                {
                    "item": "MV-99",
                    "path": rel,
                    "kind": "rehearsal",
                    "scope": "Synthetic multi-head Step 2",
                },
            )
            self.assertIsNotNone(parsed)
            assert parsed is not None
            for tok in ("40", "20 shared", "20 only:role", "4,900.5 s", "0.5123", "0.5200", "-0.0077", "0.8123", "210/210"):
                self.assertIn(tok, parsed["reading"])
            self.assertIn("999", parsed["population"])
            self.assertIn("12", parsed["population"])
            self.assertIn("MV-67", parsed["basis"])
            self.assertNotIn("MV-61", parsed["population"])
            self.assertNotIn("MV-61", parsed["basis"])
            self.assertNotIn("0.8235", parsed["reading"])
            self.assertNotIn("569/569", parsed["reading"])

        # Rendered HTML includes MV-66/67/68 Step 2, MV-69/MV-70, CE-03/CE-04/EVIDENCE.md, FT-01..04, passes privacy & determinism
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "out"
            out_dir_2 = tmp_path / "out2"
            build_dev_log.build_dev_log(
                repo_root=REPO_ROOT,
                out_dir=out_dir,
                template_dir=tpl_dir,
            )
            build_dev_log.build_dev_log(
                repo_root=REPO_ROOT,
                out_dir=out_dir_2,
                template_dir=tpl_dir,
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            html_text_2 = (out_dir_2 / "index.html").read_text(encoding="utf-8")
            self.assertEqual(html_text, html_text_2, "Repeated build_dev_log output must be deterministic")
            self.assertEqual((out_dir / "report.css").read_bytes(), (tpl_dir / "report.css").read_bytes())
            self.assertEqual((out_dir / "report.js").read_bytes(), (tpl_dir / "report.js").read_bytes())
            build_dev_log.check_privacy(html_text)
            self.assertNotIn("frozen MV-68", html_text)
            for token in (
                "MV-66",
                "0.4553",
                "0.7711",
                "257/257",
                "MV-67",
                "0.6126",
                "3.81",
                "6/8",
                "7/9",
                "MV-68",
                "role=1.0",
                "0.5285",
                "+0.0316",
                "+0.0732",
                "0.7218",
                "MV-69",
                "MV-70",
                "CE-03",
                "CE-04",
                "EVIDENCE.md",
                "FT-01..04",
            ):
                self.assertIn(token, html_text, f"Missing {token!r} in rendered index.html")

    def test_parse_todo_md_extracts_standing_summary_from_fixture(self) -> None:
        from scripts import build_dev_log

        expected_standing = (
            "**Standing since 2026-12-15 (D-110, D-111 & D-112; part 999, updated round 99):** "
            "Synthetic standing summary tracking MV-63 and IR-03 without live docs/todo.md coupling."
        )
        synthetic_todo = (
            "# Todo\n\n"
            "## Critical path\n\n"
            "**DeepSeek spend on this line (D-094, cap 20 USD, no run starts that could bring it above 18): "
            "1.54 USD**\n\n"
            f"{expected_standing}\n\n"
            "**Standing since 2026-12-14 (older entry):** Superseded standing paragraph.\n\n"
            "## Recent progress\n\n"
            "- **R313, part 999 (2026-12-15):** Synthetic milestone (#9999, merge `abcdef1`).\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            todo_path = pathlib.Path(tmp) / "todo.md"
            todo_path.write_text(synthetic_todo, encoding="utf-8")
            parsed = build_dev_log.parse_todo_md(todo_path)
            self.assertEqual(parsed["critical_path_standing"], expected_standing)
            self.assertEqual(parsed["latest_part"], 999)

    def test_md_inline_to_html_renders_nested_code_in_bold_and_italic(self) -> None:
        from scripts import build_dev_log

        self.assertEqual(
            build_dev_log._md_inline_to_html("**`role` held-out kappa**"),
            "<strong><code>role</code> held-out kappa</strong>",
        )
        self.assertEqual(
            build_dev_log._md_inline_to_html("**Overall `kappa >= 0.60` (`6/8`)**"),
            "<strong>Overall <code>kappa &gt;= 0.60</code> (<code>6/8</code>)</strong>",
        )
        self.assertEqual(
            build_dev_log._md_inline_to_html("*see `MV-67` & `<tag>`*"),
            "<em>see <code>MV-67</code> &amp; <code>&lt;tag&gt;</code></em>",
        )
        self.assertEqual(
            build_dev_log._md_inline_to_html("**`a * b`**"),
            "<strong><code>a * b</code></strong>",
        )

    def test_d113_tldr_academic_structure_trajectory_examples_and_appendix(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "d113-out"
            build_dev_log.build_dev_log(
                repo_root=REPO_ROOT,
                out_dir=out_dir,
                template_dir=tpl_dir,
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            build_dev_log.check_privacy(html_text)

            # Split into main body vs. collapsible Appendix section.
            app_marker = '<section id="app-provenance" class="appendix">'
            self.assertIn(app_marker, html_text, "Expected collapsible Appendix section (#app-provenance)")
            main_start = html_text.index('<main class="paper doc">')
            app_idx = html_text.index(app_marker)
            main_end = html_text.index("</main>")
            main_body = html_text[main_start:app_idx]
            appendix_body = html_text[app_idx:main_end]

            # 1. TL;DR overview leads the main body before numbered sections.
            self.assertIn("TL;DR", main_body)
            self.assertIn("D-113", main_body)
            self.assertIn("D-114", main_body)
            self.assertIn("LLM-built", main_body)

            # 2. Compact trajectory tables in main body (LLM labelling + multi-head ModernBERT-base).
            self.assertIn('id="tab-llm-trajectory"', main_body)
            for tok in ("MV-42", "MV-63", "MV-64", "MV-67", "MV-71"):
                self.assertIn(tok, main_body, f"Missing LLM trajectory item {tok!r} in main body")
            self.assertIn('id="tab-encoder-trajectory"', main_body)
            for tok in ("MV-62", "MV-65", "MV-66", "MV-68", "MV-69", "MV-70"):
                self.assertIn(tok, main_body, f"Missing encoder trajectory item {tok!r} in main body")

            # 3. Singular concrete synthetic illustrative examples in main body.
            self.assertIn('id="sec-examples"', main_body)
            self.assertIn("synthetic", main_body.lower())
            for tok in (
                "report_finding_or_observation",
                "quantified",
                "hedged",
                "cites_source",
                "propose_or_recommend",
                "define_or_classify",
            ):
                self.assertIn(tok, main_body, f"Missing synthetic example token {tok!r} in main body")

            # 4. Main body is free of raw SHA-256 hashes, gq lease IDs, test counts, PR dumps, and R313 diary clutter.
            self.assertIsNone(
                re.search(r"\b[0-9a-f]{64}\b", main_body),
                "Main body must not contain raw SHA-256 hashes",
            )
            self.assertIsNone(
                re.search(r"\blease\s+[0-9a-f]{8,12}\b", main_body, re.IGNORECASE),
                "Main body must not contain gq lease IDs",
            )
            self.assertIsNone(
                re.search(r"\bRan\s+\d+\s+tests?\b", main_body),
                "Main body must not contain test-count strings",
            )
            self.assertIsNone(
                re.search(r"#14\d\d\b", main_body),
                "Main body must not contain PR dump references",
            )
            self.assertIsNone(
                re.search(r"R313\s+part\s+\d+", main_body),
                "Main body must not contain round-by-round R313 part diary clutter",
            )

            # 5. Collapsible <details> blocks in Appendix hold provenance tables.
            details_blocks = re.findall(r"<details\b[^>]*>.*?</details>", appendix_body, flags=re.DOTALL)
            self.assertGreaterEqual(len(details_blocks), 4, "Expected >= 4 collapsible <details> blocks in Appendix")
            for tab_id in ('id="tab-gates"', 'id="tab-phases"', 'id="tab-readings"', 'id="tab-decisions"', 'id="tab-log"'):
                self.assertIn(tab_id, appendix_body, f"Expected provenance table {tab_id} inside Appendix")
                self.assertNotIn(tab_id, main_body, f"Provenance table {tab_id} must not clutter main body")

            # 6. No literal backticks inside <strong> tags anywhere in rendered HTML (PR #1480 nit).
            self.assertIsNone(
                re.search(r"<strong[^>]*>[^<]*`", html_text),
                "Rendered HTML must not leave literal backticks inside <strong>",
            )

    def test_d113_regression_no_double_escaping_tldr_basis_and_tables(self) -> None:
        from scripts import build_dev_log

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            tpl_dir = _resolve_template_dir(tmp_path)
            out_dir = tmp_path / "d113-reg-out"
            build_dev_log.build_dev_log(
                repo_root=REPO_ROOT,
                out_dir=out_dir,
                template_dir=tpl_dir,
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")

            # 1. Zero double-escaped HTML entities anywhere in rendered HTML.
            self.assertIsNone(
                re.search(r"&amp;(?:amp|lt|gt|quot|#x27);", html_text),
                "Rendered HTML must not contain double-escaped HTML entities",
            )

            # 2. TL;DR Summary appears before #sec-trajectory and has accurate basis attribution.
            abstract_m = re.search(
                r'<section class="abstract"[^>]*>(.*?)</section>',
                html_text,
                flags=re.DOTALL,
            )
            self.assertIsNotNone(abstract_m, "Expected <section class=\"abstract\"> TL;DR Summary")
            assert abstract_m is not None
            abstract_html = abstract_m.group(1)

            self.assertIn("<h2>TL;DR Summary</h2>", abstract_html)
            self.assertLess(
                html_text.index('<section class="abstract"'),
                html_text.index('<section id="sec-trajectory">'),
                "TL;DR Summary must appear before #sec-trajectory",
            )
            self.assertNotIn(
                "dual-reader local LLM coverage from 43.5",
                abstract_html,
                "TL;DR must not mislabel MV-42 cloud baseline as local LLM coverage",
            )
            self.assertIn(
                "<code>MV-42</code>, cloud baseline",
                abstract_html,
                "TL;DR must explicitly distinguish MV-42 as the cloud baseline",
            )
            self.assertNotIn(
                "Distilling those labels",
                abstract_html,
                "TL;DR must not misattribute MV-68 distillation to MV-67 via 'those labels'",
            )
            self.assertIn(
                "v2 labels (<code>MV-64</code>)",
                abstract_html,
                "TL;DR must explicitly attribute MV-68 distillation to MV-64 (v2) labels",
            )

            # 3. Table 1 MV-42 row uses audited set-2 population (1,001 set-2 sents / 22 docs), not '907+ sents'.
            llm_tab_m = re.search(
                r'<table id="tab-llm-trajectory">.*?</table>',
                html_text,
                flags=re.DOTALL,
            )
            self.assertIsNotNone(llm_tab_m, "Expected Table 1 (#tab-llm-trajectory)")
            assert llm_tab_m is not None
            llm_tab_html = llm_tab_m.group(0)
            self.assertNotIn("907+ sents", llm_tab_html)
            self.assertIn("1,001 set-2 sents", llm_tab_html)
            self.assertIn("22 docs", llm_tab_html)

            # 4. Table 2 MV-66 D cell uses typographic minus U+2212 (−0.0498), not ASCII hyphen (-0.0498).
            enc_tab_m = re.search(
                r'<table id="tab-encoder-trajectory">.*?</table>',
                html_text,
                flags=re.DOTALL,
            )
            self.assertIsNotNone(enc_tab_m, "Expected Table 2 (#tab-encoder-trajectory)")
            assert enc_tab_m is not None
            enc_tab_html = enc_tab_m.group(0)
            self.assertIn("\u22120.0498", enc_tab_html)
            self.assertNotIn(">-0.0498<", enc_tab_html)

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
