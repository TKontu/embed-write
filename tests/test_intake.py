"""CO-12 intake: chain, determinism, flags, isolation and the privacy rule (synthetic demo data)."""
import contextlib
import io
import os
import json
import re
import shlex
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from experiments import annotation_sample, intake
from service.segment import segment_sentences

REPO = Path(__file__).resolve().parent.parent
DEMO = REPO / "examples" / "demo"
GENRE = str(DEMO / "genre.json")
SECRET = "Quarantined zebra paragraphs whisper confidential turbine numbers tonight"


class FakeModel:
    model_id = "fake"

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt, temperature=None):
        self.calls += 1
        return "context" if self.calls % 2 else "not a label"


class IntakeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.src = self.tmp / "src"
        self.src.mkdir()
        for p in sorted(DEMO.glob("*.md")):
            shutil.copy(p, self.src / p.name)
        self.out = self.tmp / "out"
        # CO-14 (c): never the real edit-log/; a temp, empty section-corrections dir by default.
        self.corrections = self.tmp / "section-corrections"
        patcher = mock.patch.dict(os.environ, {intake.SECTION_CORRECTIONS_ENV: str(self.corrections)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_intake(self, *extra, model=None):
        argv = ["run", str(self.src), str(self.out), "--genre", GENRE, "--force", *extra]
        so, se = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            code = intake.main(argv, model=model)
        text = (self.out / intake.REPORT_NAME).read_text(encoding="utf-8")
        return code, json.loads(text), text, so.getvalue() + se.getvalue()

    def assert_private(self, *texts):
        words = []
        for p in sorted(self.src.iterdir()):
            if p.suffix in (".md", ".txt"):
                for s in segment_sentences(p.read_text(encoding="utf-8")):
                    w = re.findall(r"\w+", s)
                    words.extend(" ".join(w[i:i + 4]) for i in range(len(w) - 3))
        words.append(" ".join(SECRET.split()[:4]))
        self.assertTrue(words)
        for blob in texts:
            flat = " ".join(re.findall(r"\w+", blob))
            for gram in words:
                self.assertNotIn(gram, flat)

    def test_full_run_on_demo(self):
        code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        st = {k: v["status"] for k, v in rep["steps"].items()}
        self.assertEqual(st, {"ingest": "ok", "conversion_quality": "ok", "corpus_stats": "ok",
                              "boilerplate": "ok",
                              "metadata": "skipped", "annotation_sample": "ok",
                              "prelabel": "skipped", "discovery": "skipped",
                              "sections": "ok"})
        self.assertEqual(rep["steps"]["metadata"]["reason"], intake.NO_METADATA)
        self.assertEqual(rep["steps"]["prelabel"]["reason"], intake.NO_MODEL)
        self.assertEqual(rep["steps"]["ingest"]["counts"]["documents"]["ok"], 3)
        self.assertGreater(rep["steps"]["corpus_stats"]["counts"]["sentences"], 0)
        self.assertGreater(rep["steps"]["annotation_sample"]["counts"]["n_drawn"], 0)
        self.assert_private(text, printed)

    def test_fake_model_prelabels(self):
        code, rep, text, printed = self.run_intake(model=FakeModel())
        self.assertEqual(code, 0)
        pre = rep["steps"]["prelabel"]
        self.assertEqual(pre["status"], "ok")
        n = rep["steps"]["annotation_sample"]["counts"]["n_drawn"]
        self.assertEqual(pre["counts"]["records"], n)
        self.assertEqual(sum(pre["counts"]["by_status"].values()), n)
        self.assertNotIn("--prelabels", rep["next_steps"][0])  # blind: g01_inputs excludes assisted
        self.assert_private(text, printed)

    def test_rerun_is_byte_identical(self):
        _, _, first, _ = self.run_intake(model=FakeModel())
        _, _, second, _ = self.run_intake(model=FakeModel())
        self.assertEqual(first, second)

    def test_no_headings_flag_still_exits_zero(self):
        body = " ".join(f"{SECRET} item{i}." for i in range(40))
        (self.src / "flat.txt").write_text(body + "\n", encoding="utf-8")
        code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        self.assertEqual(rep["steps"]["conversion_quality"]["counts"]["flags"]["no_headings"], 1)
        self.assert_private(text, printed)

    def assert_no_zip_leak(self, text, tmp_root=None):
        root = Path(self.tmp if tmp_root is None else tmp_root)
        scrubbed = text
        for prefix in sorted({str(root), str(root.resolve())}, key=len, reverse=True):
            scrubbed = scrubbed.replace(prefix, "<TMP>")
        self.assertNotIn("BadZipFile", scrubbed)
        self.assertNotIn("zip", scrubbed.lower())

    def test_corrupt_docx_counted_failed_privately(self):
        (self.src / "broken.docx").write_text(SECRET, encoding="utf-8")
        code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        docs = rep["steps"]["ingest"]["counts"]["documents"]
        self.assertEqual((docs["ok"], docs["failed"]), (3, 1))
        self.assertEqual(rep["steps"]["annotation_sample"]["status"], "ok")
        self.assertEqual(rep["steps"]["conversion_quality"]["counts"]["flags"]
                         ["conversion_failed"], 1)
        self.assert_no_zip_leak(text)
        self.assert_private(text, printed)

    def test_corrupt_docx_privacy_check_tolerates_zip_in_tempdir_path(self):
        zip_tmp = Path(tempfile.mkdtemp(prefix="tmpzip-"))
        self.addCleanup(shutil.rmtree, zip_tmp)
        zip_src = zip_tmp / "src"
        zip_src.mkdir()
        for p in sorted(DEMO.glob("*.md")):
            shutil.copy(p, zip_src / p.name)
        (zip_src / "broken.docx").write_text(SECRET, encoding="utf-8")
        zip_out = zip_tmp / "out"
        so, se = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            code = intake.main(["run", str(zip_src), str(zip_out), "--genre", GENRE, "--force"])
        self.assertEqual(code, 0)
        text = (zip_out / intake.REPORT_NAME).read_text(encoding="utf-8")
        printed = so.getvalue() + se.getvalue()
        self.assertIn(str(zip_tmp), text)
        self.assert_no_zip_leak(text, tmp_root=zip_tmp)
        self.assert_private(text, printed)
        with self.assertRaises(AssertionError):
            self.assert_no_zip_leak(text + "\nBadZipFile", tmp_root=zip_tmp)
        with self.assertRaises(AssertionError):
            self.assert_no_zip_leak(text + "\nFile is not a zip file", tmp_root=zip_tmp)

    def test_failed_step_blocks_dependents(self):
        for p in self.src.iterdir():
            p.unlink()
        (self.src / "broken.docx").write_text(SECRET, encoding="utf-8")
        code, rep, text, printed = self.run_intake(model=FakeModel())
        self.assertEqual(code, 1)
        steps = rep["steps"]
        self.assertEqual(steps["ingest"]["status"], "failed")
        for name in ("conversion_quality", "corpus_stats", "annotation_sample", "prelabel"):
            self.assertEqual(steps[name]["status"], "skipped")
        self.assertEqual(steps["prelabel"]["reason"], "blocked by annotation_sample")
        self.assertEqual(steps["corpus_stats"]["reason"], "blocked by ingest")
        self.assertEqual(rep["next_steps"], [])
        self.assert_private(text, printed)

    def test_invalid_metadata_fails_by_count_only(self):
        meta = self.tmp / "meta.jsonl"
        meta.write_text(json.dumps({"doc_id": SECRET}) + "\n", encoding="utf-8")
        code, rep, text, printed = self.run_intake("--metadata", str(meta))
        self.assertEqual(code, 1)
        self.assertEqual(rep["steps"]["metadata"]["status"], "failed")
        self.assertGreaterEqual(rep["steps"]["metadata"]["counts"]["errors"], 1)
        self.assertEqual(rep["steps"]["annotation_sample"]["status"], "ok")
        self.assert_private(text, printed)

    def parsed_by(self, module, cmd):
        """Parse ``cmd`` (a printed line) with ``module``'s own argparse parser; stop before work."""
        import argparse
        import importlib
        mod = importlib.import_module(module)
        real, seen = argparse.ArgumentParser.parse_args, {}

        class Parsed(Exception):
            pass

        def capture(parser, args=None, namespace=None):
            seen["ns"] = real(parser, args, namespace)
            raise Parsed

        tokens = shlex.split(cmd, comments=True)
        self.assertEqual(tokens[:3], ["python", "-m", module])
        with mock.patch.object(argparse.ArgumentParser, "parse_args", capture), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(Parsed):
                mod.main(tokens[3:])
        return seen["ns"]

    def test_prelabel_skipped_prints_prelabel_then_draft_line(self):
        """R276/A2: without a model the operator still gets the pre-label and draft commands."""
        _, rep, _, _ = self.run_intake()
        self.assertEqual(rep["steps"]["prelabel"]["status"], "skipped")
        cmds = rep["next_steps"]
        first = shlex.split(cmds[0])
        pre_line, draft_line = cmds[2], cmds[3]
        for ph in ("<MODEL_URL>", "<MODEL_NAME>"):
            self.assertIn(ph, pre_line)
        self.assertIn("<MODEL_NAME>", draft_line)
        self.assertIn("#", draft_line)  # marked: needs the pre-label file first
        self.assertIn("prelabels.jsonl", draft_line.split("#", 1)[1])
        pre = self.parsed_by("experiments.prelabel", pre_line)
        prelabels = str(self.out / "prelabels.jsonl")
        self.assertEqual(pre.manifest, first[first.index("--manifest") + 1])
        self.assertEqual(pre.documents, first[first.index("--corpus") + 1])
        self.assertEqual(pre.genre, first[first.index("--genre") + 1])
        self.assertEqual((pre.model_url, pre.model_name), ("<MODEL_URL>", "<MODEL_NAME>"))
        self.assertEqual(pre.out, prelabels)
        draft = self.parsed_by("experiments.g01_draft", draft_line)
        self.assertEqual(str(draft.prelabel), prelabels)
        self.assertEqual(draft.model_id, "<MODEL_NAME>")
        self.assertEqual(str(draft.store), first[first.index("--store") + 1])

    def test_prelabel_ok_next_steps_unchanged(self):
        _, rep, _, _ = self.run_intake(model=FakeModel())
        cmds = rep["next_steps"]
        self.assertFalse(any("experiments.prelabel " in c for c in cmds))
        self.assertFalse(any("#" in c or "<MODEL_" in c for c in cmds))
        self.assertEqual(sum("experiments.g01_draft" in c for c in cmds), 1)
        self.assertEqual(len(cmds), 7)  # annotate, repeat, draft, 3 demos, CO-07 review

    def test_next_steps_braces_in_paths_are_literal(self):
        """R276/A2 review: braces in OUT or the genre path are not str.format() fields."""
        out, genre = Path("/tmp/o{1}"), "g{x}.json"
        for status in ("ok", "skipped"):
            steps = {"annotation_sample": {"status": "ok"}, "prelabel": {"status": status},
                     "sections": {"status": "skipped"}, "boilerplate": {"status": "skipped"}}
            cmds = intake._next_steps(steps, out, Path("/tmp/conv{{2}}"), genre, [],
                                      model_id="m{y}")
            draft = next(c for c in cmds if "experiments.g01_draft" in c)
            for text in (shlex.quote(str(out / "manifest.json")), shlex.quote(genre),
                         shlex.quote(str(out / "prelabels.jsonl")),
                         "--out " + shlex.quote(str(out / "g01-draft"))):
                self.assertIn(text, draft, status)
            self.assertIn("--model-id " + (shlex.quote("m{y}") if status == "ok"
                                           else "<MODEL_NAME>"), draft)

    def test_next_steps_name_existing_files(self):
        _, rep, _, _ = self.run_intake()
        cmds = rep["next_steps"]
        self.assertEqual(len(cmds), 8)  # annotate, repeat, prelabel, draft, 3 demos, CO-07 review
        ann = cmds[0].split()
        for flag in ("--manifest", "--corpus", "--genre"):
            self.assertTrue(Path(ann[ann.index(flag) + 1]).exists(), flag)
        review = cmds[-1].split()
        self.assertEqual(review[:4], ["python", "-m", "experiments.boilerplate", "review"])
        self.assertTrue(Path(review[4]).is_file())
        for cmd in cmds[4:-1]:
            self.assertTrue(cmd.startswith("cd editor && npm run demo -- --report "))
            path = Path(cmd.split()[-1])
            self.assertTrue((path if path.is_absolute() else REPO / "editor" / path).is_file())

    def test_next_steps_name_repeat_pass_and_g01_draft(self):
        """R231/A3: after annotating, the expert needs the repeat pass, then the g01_draft line."""
        _, rep, _, _ = self.run_intake()
        cmds = rep["next_steps"]
        first, repeat = shlex.split(cmds[0]), shlex.split(cmds[1])
        self.assertEqual(repeat[:3], ["python", "-m", "experiments.annotate"])
        self.assertEqual(repeat[-2:], ["--pass", "repeat"])
        self.assertEqual(repeat[:-2], first)
        self.assertIn("needs", cmds[3])  # no pre-labels yet: the draft line waits for them

        _, rep, _, _ = self.run_intake(model=FakeModel())
        cmds = rep["next_steps"]
        first, repeat, draft = (shlex.split(c) for c in cmds[:3])
        self.assertNotIn("--prelabels", first)  # blind: pre-label labels are excluded by G-01
        self.assertNotIn("--prelabels", repeat)  # the repeat pass is shown no LLM suggestion
        self.assertEqual(repeat[-2:], ["--pass", "repeat"])
        self.assertEqual(draft[:3], ["python", "-m", "experiments.g01_draft"])
        opt = dict(zip(draft[3::2], draft[4::2]))
        self.assertEqual(opt["--manifest"], first[first.index("--manifest") + 1])
        self.assertEqual(opt["--genre"], first[first.index("--genre") + 1])
        self.assertEqual(opt["--store"], first[first.index("--store") + 1])
        self.assertEqual(opt["--prelabel"], str(self.out / "prelabels.jsonl"))
        self.assertEqual(opt["--annotator"], "EXPERT")
        self.assertEqual(opt["--model-id"], "fake")
        self.assertEqual(opt["--seed"], "0")
        self.assertEqual(opt["--out"], str(self.out / "g01-draft"))

    def test_privacy_check_detects_a_leak(self):
        with self.assertRaises(AssertionError):
            self.assert_private("x " + SECRET)
        demo = next(p for p in self.src.iterdir() if p.suffix == ".md")
        with self.assertRaises(AssertionError):
            self.assert_private(demo.read_text(encoding="utf-8"))

    def test_substep_exception_text_never_reported(self):
        sentinel = "SENTINEL-co12 " + SECRET
        for target, step in (("corpus_stats.build_report", "corpus_stats"),
                             ("annotation_sample.build_manifest", "annotation_sample"),
                             ("conversion_quality.build_report", "conversion_quality")):
            with self.subTest(step=step), \
                    mock.patch(f"experiments.{target}", side_effect=ValueError(sentinel)):
                _, rep, text, printed = self.run_intake()
                self.assertEqual(rep["steps"][step]["status"], "failed")
                self.assertEqual(rep["steps"][step]["reason"], "ValueError")
                for blob in (text, printed):
                    self.assertNotIn("SENTINEL-co12", blob)
                    self.assertNotIn(SECRET, blob)
                self.assert_private(text, printed)

    def test_genre_load_exception_text_never_printed(self):
        sentinel = "SENTINEL-co12 " + SECRET
        so, se = io.StringIO(), io.StringIO()
        with mock.patch("experiments.intake.load_genre", side_effect=ValueError(sentinel)), \
                contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            code = intake.main(["run", str(self.src), str(self.out), "--genre", GENRE])
        self.assertEqual(code, 2)
        printed = so.getvalue() + se.getvalue()
        self.assertIn("ValueError", se.getvalue())
        self.assertNotIn("SENTINEL-co12", printed)
        self.assertNotIn(SECRET, printed)
        self.assertFalse((self.out / intake.REPORT_NAME).exists())

    def test_discovery_skipped_by_default(self):
        _, rep, _, _ = self.run_intake()
        disc = rep["steps"]["discovery"]
        self.assertEqual((disc["status"], disc["reason"]), ("skipped", intake.NO_DISCOVER))
        self.assertFalse((self.out / intake.DISCOVERY_NAME).exists())

    def test_discover_writes_private_report_counts_only(self):
        with mock.patch.dict(os.environ, {intake.MODEL_DIR_ENV: ""}):
            code, rep, text, printed = self.run_intake("--discover")
        self.assertEqual(code, 0)
        disc = rep["steps"]["discovery"]
        self.assertEqual(disc["status"], "ok")
        path = Path(disc["output"])
        self.assertTrue(path.is_file())
        self.assertEqual(path, self.out / intake.DISCOVERY_NAME)
        counts = disc["counts"]
        self.assertGreater(counts["sentences_sampled"], 0)
        self.assertTrue(counts["clusters_per_section_type"])
        self.assertTrue(counts["development_only_embedder"])
        full = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(counts["clusters_per_section_type"],
                         {t: len(c) for t, c in full["clusters"].items()})
        self.assert_private(text, printed)

    def test_discover_rerun_is_byte_identical(self):
        with mock.patch.dict(os.environ, {intake.MODEL_DIR_ENV: ""}):
            _, _, first, _ = self.run_intake("--discover")
            disc_first = (self.out / intake.DISCOVERY_NAME).read_bytes()
            _, _, second, _ = self.run_intake("--discover")
        self.assertEqual(first, second)
        self.assertEqual(disc_first, (self.out / intake.DISCOVERY_NAME).read_bytes())

    def test_discover_bad_model_dir_fails_by_type_name(self):
        with mock.patch.dict(os.environ, {intake.MODEL_DIR_ENV: str(self.tmp / "nomodel")}):
            code, rep, text, printed = self.run_intake("--discover")
        self.assertEqual(code, 1)
        self.assertEqual(rep["steps"]["discovery"]["status"], "failed")
        self.assertEqual(rep["steps"]["discovery"]["reason"], "DiscoveryError")
        self.assert_private(text, printed)

    def test_force_rerun_removes_stale_owned_outputs_only(self):
        with mock.patch.dict(os.environ, {intake.MODEL_DIR_ENV: ""}):
            self.run_intake("--discover")
        self.assertTrue((self.out / intake.DISCOVERY_NAME).exists())
        (self.out / "prelabels.jsonl").write_text("stale\n", encoding="utf-8")
        (self.out / "annotations.jsonl").write_text("keep\n", encoding="utf-8")
        (self.out / "notes.txt").write_text("keep\n", encoding="utf-8")
        code, rep, _, _ = self.run_intake()
        self.assertEqual(code, 0)
        self.assertFalse((self.out / intake.DISCOVERY_NAME).exists())
        self.assertFalse((self.out / "prelabels.jsonl").exists())
        self.assertEqual((self.out / "annotations.jsonl").read_text(), "keep\n")
        self.assertEqual((self.out / "notes.txt").read_text(), "keep\n")

    def test_discover_flags_reach_move_discovery(self):
        with mock.patch.dict(os.environ, {intake.MODEL_DIR_ENV: ""}):
            _, rep, _, _ = self.run_intake("--discover", "--discover-k", "1",
                                           "--discover-sample", "3")
        counts = rep["steps"]["discovery"]["counts"]
        self.assertEqual((counts["k"], counts["max_per_type"]), (1, 3))
        self.assertTrue(all(n <= 1 for n in counts["clusters_per_section_type"].values()))
        full = json.loads((self.out / intake.DISCOVERY_NAME).read_text(encoding="utf-8"))
        for sec in full["sections"].values():
            self.assertLessEqual(sec["sampled"], 3)
        self.assertLessEqual(counts["sentences_sampled"],
                             3 * len(counts["clusters_per_section_type"]))

    def test_discover_defaults_unchanged(self):
        with mock.patch.dict(os.environ, {intake.MODEL_DIR_ENV: ""}):
            _, rep, first, _ = self.run_intake("--discover")
            disc = (self.out / intake.DISCOVERY_NAME).read_bytes()
            _, _, explicit, _ = self.run_intake(
                "--discover", "--discover-k", str(intake.move_discovery.DEFAULT_K),
                "--discover-sample", str(intake.move_discovery.DEFAULT_MAX_PER_TYPE))
        self.assertNotIn("k", rep["steps"]["discovery"]["counts"])
        self.assertEqual(disc, (self.out / intake.DISCOVERY_NAME).read_bytes())
        self.assertNotEqual(first, explicit)  # explicit flags are recorded

    def test_discover_flag_usage_errors(self):
        se = io.StringIO()
        with contextlib.redirect_stderr(se):
            for flag in ("--discover-k", "--discover-sample"):
                self.assertEqual(intake.main(["run", str(self.src), str(self.out), "--genre",
                                              GENRE, "--force", flag, "0"]), 2)

    def test_no_stale_row_id(self):
        for p in (REPO / "experiments" / "intake.py", Path(__file__)):
            self.assertNotIn("CO-" + "11", p.read_text(encoding="utf-8"), p)

    MIXED = ("---\ntitle: synthetic\n---\n# Overview\n\nThe valve opened early. Flow rose.\n\n"
             "Key findings\n\nThe pump failed. It was replaced.\n\nMethods\n-------\n\n"
             "We logged pressure. Then we waited.\n\n```\nraw = read(). more = 2.\n```\n\n"
             "    indented code. not prose.\n\nResults\n=======\n\nIt worked.\n")

    def test_stats_and_sample_sentence_counts_agree(self):
        from experiments import annotation_sample
        (self.src / "mixed.md").write_text(self.MIXED, encoding="utf-8")
        code, rep, _, _ = self.run_intake()
        self.assertEqual(code, 0)
        stats = json.loads((self.out / "corpus_stats.json").read_text(encoding="utf-8"))
        conv = self.out / intake.CONVERTED
        total = 0
        for rel, d in stats["per_document"].items():
            n = len(annotation_sample.document_sentences(
                rel, (conv / rel).read_text(encoding="utf-8"), {}))
            self.assertEqual(d["sentences"], n, rel)
            total += n
        self.assertEqual(rep["steps"]["corpus_stats"]["counts"]["sentences"], total)

    def test_force_owned_name_is_directory(self):
        self.out.mkdir()
        (self.out / "manifest.json").mkdir()
        se = io.StringIO()
        with contextlib.redirect_stderr(se), contextlib.redirect_stdout(io.StringIO()):
            code = intake.main(["run", str(self.src), str(self.out), "--genre", GENRE,
                                "--force"])
        self.assertEqual(code, 2)
        self.assertIn("manifest.json", se.getvalue())
        self.assertNotIn("Traceback", se.getvalue())

    def test_metadata_inside_out_owned_name_refused(self):
        self.out.mkdir()
        for name in ("corpus_stats.json", intake.CONVERTED + "/meta.jsonl"):
            meta = self.out / name
            meta.parent.mkdir(parents=True, exist_ok=True)
            meta.write_text("{}\n", encoding="utf-8")
            se = io.StringIO()
            with contextlib.redirect_stderr(se), contextlib.redirect_stdout(io.StringIO()):
                code = intake.main(["run", str(self.src), str(self.out), "--genre", GENRE,
                                    "--force", "--metadata", str(meta)])
            self.assertEqual(code, 2, name)
            self.assertIn("--metadata", se.getvalue())
            self.assertTrue(meta.exists(), name)

    def test_sections_demo_all_have_headings(self):
        code, rep, _, printed = self.run_intake()
        self.assertEqual(code, 0)
        step = rep["steps"]["sections"]
        self.assertEqual(step["counts"]["documents"], {"has_headings": 3})
        self.assertEqual(step["counts"]["sections"], {})
        self.assertIn("sections:", printed)
        data = json.loads((self.out / intake.SECTIONS_NAME).read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], 1)
        self.assertEqual({d["status"] for d in data["documents"].values()}, {"has_headings"})
        self.assertTrue(all(d["sections"] == [] for d in data["documents"].values()))

    def test_sections_inferred_privately(self):
        """LLM-built synthetic fixtures: a canary sits in a title and in a body."""
        canary = "Zorblax canary kumquat"
        (self.src / "flat.md").write_text(
            f"1. {canary} title\n\n{canary} body sentence here.\n\n"
            "**Second part**\n\nMore plain text.\n", encoding="utf-8")
        (self.src / "none.md").write_text("Just one plain sentence.\n", encoding="utf-8")
        (self.src / "empty.md").write_text("", encoding="utf-8")
        code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        counts = rep["steps"]["sections"]["counts"]
        self.assertEqual(counts["documents"],
                         {"has_headings": 3, "inferred": 1, "none_found": 2})
        self.assertEqual(counts["sections"], {"formatting": 1, "numbering": 1})
        for blob in (text, printed):
            self.assertNotIn("Zorblax", blob)
            self.assertNotIn("Second part", blob)
        data = json.loads((self.out / intake.SECTIONS_NAME).read_text(encoding="utf-8"))
        doc = data["documents"]["flat.md"]
        self.assertEqual(doc["status"], "inferred")
        self.assertEqual([s["method"] for s in doc["sections"]], ["numbering", "formatting"])
        self.assertTrue(all(s["inferred"] for s in doc["sections"]))
        first = (self.out / intake.SECTIONS_NAME).read_bytes()
        self.run_intake()
        self.assertEqual((self.out / intake.SECTIONS_NAME).read_bytes(), first)

    def test_expert_section_correction_replaces_inference(self):
        """CO-14 (c): a demo-saved correction file replaces the inference; counts only reported."""
        flat = "1. Invented title\n\nInvented body sentence here.\n\n**Second part**\n\nMore plain text.\n"
        (self.src / "flat.md").write_text(flat, encoding="utf-8")
        code, rep, _, _ = self.run_intake()
        self.assertEqual(rep["steps"]["sections"]["counts"]["corrected"], 0)
        without = (self.out / intake.SECTIONS_NAME).read_bytes()
        expert = [{"start_line": 2, "level": 1, "method": "expert", "inferred": False}]
        self.corrections.mkdir()
        (self.corrections / "flat.md.json").write_text(json.dumps(
            {"schema": 1, "document": "flat.md", "sections": expert}), encoding="utf-8")
        code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        counts = rep["steps"]["sections"]["counts"]
        self.assertEqual(counts["corrected"], 1)
        self.assertEqual(counts["sections"], {"expert": 1})
        data = json.loads((self.out / intake.SECTIONS_NAME).read_text(encoding="utf-8"))
        doc = data["documents"]["flat.md"]
        self.assertEqual(doc, {"status": "inferred", "corrected": True, "sections": expert})
        self.assertNotIn("Invented", text + printed)
        # the sampling step receives the expert sections
        self.assertEqual(annotation_sample.load_inferred(self.out / intake.SECTIONS_NAME)["flat.md"], expert)
        # an empty correction (every boundary removed) leaves the document without sections
        (self.corrections / "flat.md.json").write_text(json.dumps(
            {"schema": 1, "document": "flat.md", "sections": []}), encoding="utf-8")
        _, rep, _, _ = self.run_intake()
        data = json.loads((self.out / intake.SECTIONS_NAME).read_text(encoding="utf-8"))
        self.assertEqual(data["documents"]["flat.md"]["status"], "none_found")
        self.assertEqual(rep["steps"]["sections"]["counts"]["corrected"], 1)
        # without the file the inference is back, byte-identical
        (self.corrections / "flat.md.json").unlink()
        self.run_intake()
        self.assertEqual((self.out / intake.SECTIONS_NAME).read_bytes(), without)

    def test_invalid_section_correction_fails_step_by_type(self):
        (self.src / "flat.md").write_text("1. Invented title\n\nBody text.\n", encoding="utf-8")
        self.corrections.mkdir()
        (self.corrections / "flat.md.json").write_text(json.dumps(
            {"schema": 1, "document": "flat.md", "sections": [{"start_line": "x"}]}), encoding="utf-8")
        _, rep, _, _ = self.run_intake()
        self.assertEqual(rep["steps"]["sections"]["status"], "failed")
        self.assertEqual(rep["steps"]["sections"]["reason"], "ValueError")

    def test_malformed_section_corrections_fail_step_with_value_error(self):
        """R215: non-dict JSON, out-of-range or duplicate start_line -> ValueError, no text."""
        (self.src / "flat.md").write_text("1. Invented title\n\nBody text.\n", encoding="utf-8")
        self.corrections.mkdir()
        entry = {"level": 1, "method": "expert", "inferred": False}
        cases = {
            "list": [], "string": "x", "number": 3,
            "start_line_at_count": {"schema": 1, "document": "flat.md",
                                    "sections": [dict(entry, start_line=3)]},
            "duplicate": {"schema": 1, "document": "flat.md",
                          "sections": [dict(entry, start_line=1), dict(entry, start_line=1)]},
        }
        for label, data in cases.items():
            with self.subTest(label):
                (self.corrections / "flat.md.json").write_text(json.dumps(data), encoding="utf-8")
                _, rep, text, printed = self.run_intake()
                self.assertEqual(rep["steps"]["sections"]["status"], "failed")
                self.assertEqual(rep["steps"]["sections"]["reason"], "ValueError")
                self.assertNotIn("Invented", text + printed)
        # the last line (count - 1) is accepted
        (self.corrections / "flat.md.json").write_text(json.dumps(
            {"schema": 1, "document": "flat.md", "sections": [dict(entry, start_line=2)]}),
            encoding="utf-8")
        _, rep, _, _ = self.run_intake()
        self.assertEqual(rep["steps"]["sections"]["status"], "ok")

    def test_next_steps_add_sections_only_for_inferred_documents(self):
        """CO-14 demo half: --sections only on the demo line of a document with inferred sections."""
        (self.src / "flat.md").write_text(
            "1. Invented title\n\nInvented body sentence here.\n\n**Second part**\n\n"
            "More plain text.\n", encoding="utf-8")
        (self.src / "none.md").write_text("Just one plain sentence.\n", encoding="utf-8")
        _, rep, _, _ = self.run_intake()
        demos = [c for c in rep["next_steps"] if c.startswith("cd editor && npm run demo")]
        with_sections = [c for c in demos if "--sections" in c]
        self.assertEqual(len(demos), 5)
        self.assertEqual(len(with_sections), 1)
        args = with_sections[0].split()
        self.assertTrue(args[args.index("--report") + 1].endswith("flat.md"))
        path = Path(args[args.index("--sections") + 1])
        path = path if path.is_absolute() else REPO / "editor" / path
        self.assertEqual(path.resolve(), (self.out / intake.SECTIONS_NAME).resolve())
        # a run whose documents all have headings adds no --sections
        (self.src / "flat.md").unlink()
        _, rep, _, _ = self.run_intake()
        self.assertFalse(any("--sections" in c for c in rep["next_steps"]))

    def test_inferred_sections_become_strata(self):
        """LLM-built synthetic fixture: bold-line titles, no ATX headings; canary stays private."""
        for p in self.src.iterdir():
            p.unlink()
        canary = "Quillfeather canary persimmon"
        (self.src / "flat.md").write_text(
            f"Opening invented line.\n\n**{canary} title**\n\n{canary} body sentence one. "
            "Another invented sentence.\n\n**Second part**\n\nMore invented text here.\n",
            encoding="utf-8")
        code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        self.assertEqual(intake.STEPS.index("sections") < intake.STEPS.index("annotation_sample"),
                         True)
        manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["inferred_documents"], 1)
        self.assertIn("flat.md|inferred", manifest["candidates_per_stratum"])
        step = rep["steps"]["annotation_sample"]
        self.assertEqual(step["counts"]["inferred_sentences"], manifest["inferred_sentences"])
        self.assertGreater(manifest["inferred_sentences"], 0)
        for blob in (text, printed, json.dumps(manifest)):
            self.assertNotIn("Quillfeather", blob)
            self.assertNotIn("Second part", blob)
        self.assert_private(text, printed)

    def test_failed_sections_does_not_block_sampling(self):
        from unittest import mock
        with mock.patch.object(intake, "_sections", side_effect=RuntimeError("boom")):
            code, rep, _, _ = self.run_intake()
        self.assertEqual(code, 1)
        self.assertEqual(rep["steps"]["sections"]["status"], "failed")
        step = rep["steps"]["annotation_sample"]
        self.assertEqual(step["status"], "ok")
        self.assertEqual(step["reason"], "sampled without inferred sections")
        self.assertEqual(step["counts"]["inferred_sentences"], 0)
    def test_sections_topic_shift_counted_inferred(self):
        """LLM-built synthetic heading-less prose on two topics; canary in the body."""
        a = ["Zorblax canary kumquat pump impeller water casing shaft seals rotate outlet flow.",
             "The pump impeller moves water through the casing while the shaft seals hold.",
             "Worn pump seals leak water from the casing and the impeller shaft vibrates.",
             "Engineers replace the impeller and seals when the pump casing leaks water."]
        b = ["Bakers mix flour yeast salt and warm water into dough for bread loaves.",
             "The dough rises as yeast ferments the flour while the bakers wait.",
             "Bakers knead the dough, shape loaves and bake the bread in an oven.",
             "A hot oven gives bread loaves a crisp crust and a soft flour crumb."]
        (self.src / "prose.md").write_text("\n\n".join(a + b) + "\n", encoding="utf-8")
        code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        counts = rep["steps"]["sections"]["counts"]
        self.assertEqual(counts["documents"], {"has_headings": 3, "inferred": 1})
        self.assertEqual(set(counts["sections"]), {"topic_shift"})
        self.assert_private(text, printed)
        data = json.loads((self.out / intake.SECTIONS_NAME).read_text(encoding="utf-8"))
        self.assertEqual({s["method"] for s in data["documents"]["prose.md"]["sections"]},
                         {"topic_shift"})

    def test_sections_embedding_when_model_dir(self):
        """LLM-built synthetic prose; fake embedder injected via make_embedder; canary private."""
        from tests.test_section_inference import BREAD, PUMPS, FakeEmbedder
        canary = "Zorblax canary kumquat"
        (self.src / "prose.md").write_text(
            "\n\n".join([canary + " " + PUMPS[0]] + PUMPS[1:] + BREAD) + "\n", encoding="utf-8")
        calls = []

        def fake_make(name, model_dir=None, *a, **k):
            calls.append((name, model_dir))
            return FakeEmbedder()
        with mock.patch.dict(os.environ, {intake.MODEL_DIR_ENV: str(self.tmp / "model")}), \
                mock.patch.object(intake.move_discovery, "make_embedder", side_effect=fake_make):
            code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        self.assertEqual(calls, [("onnx", str(self.tmp / "model"))])
        counts = rep["steps"]["sections"]["counts"]
        self.assertEqual(counts["embedder"], "fake-semantic")
        self.assertEqual(counts["sections"], {"topic_shift_embedding": 2})
        self.assertNotIn("Zorblax", text)
        self.assertNotIn("Zorblax", printed)
        self.assert_private(text, printed)

    def test_sections_no_model_dir_no_embedder(self):
        env = {k: v for k, v in os.environ.items() if k != intake.MODEL_DIR_ENV}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(intake.move_discovery, "make_embedder") as make:
            code, rep, _, _ = self.run_intake()
        self.assertEqual(code, 0)
        make.assert_not_called()  # never the HashEmbedder for sections
        self.assertIsNone(rep["steps"]["sections"]["counts"]["embedder"])

    def test_sections_is_owned(self):
        self.assertIn(intake.SECTIONS_NAME, intake.OWNED)

    def test_boilerplate_step_counts_only(self):
        """CO-07 in intake; LLM-built synthetic sentinel repeated in >= 3 documents."""
        sentinel = "Quillfrond sentinel marmalade disclaimer applies to every report"
        for i in range(3):
            (self.src / f"bp{i}.md").write_text(
                f"# Part {i}\n\nUnique body number {i} about topic {i * 7}.\n\n{sentinel}.\n",
                encoding="utf-8")
        code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 0)
        step = rep["steps"]["boilerplate"]
        self.assertEqual(step["status"], "ok")
        self.assertEqual(step["output"], str(self.out / intake.BOILERPLATE_NAME))
        self.assertEqual(set(step["counts"]),
                         {"documents", "flags", "by_kind", "passage_table_capped"})
        self.assertGreaterEqual(step["counts"]["flags"], 1)
        self.assertGreaterEqual(step["counts"]["by_kind"]["repeated"], 1)
        self.assertIn("quillfrond sentinel marmalade",
                      (self.out / intake.BOILERPLATE_NAME).read_text(encoding="utf-8"))
        for blob in (text, printed):
            self.assertNotIn("quillfrond", blob.lower())
            self.assertNotIn("marmalade", blob.lower())
        self.assertEqual(list(intake.STEPS).index("boilerplate"),
                         list(intake.STEPS).index("corpus_stats") + 1)

    def test_next_steps_review_line_iff_flags(self):
        """CO-07: intake prints the review command only when the step found flags."""
        sentinel = "Quillfrond sentinel marmalade disclaimer applies to every report"
        for i in range(3):
            (self.src / f"bp{i}.md").write_text(
                f"# Part {i}\n\nUnique body number {i} about topic {i * 7}.\n\n{sentinel}.\n",
                encoding="utf-8")
        _, rep, text, printed = self.run_intake()
        review = ("python -m experiments.boilerplate review "
                  + shlex.quote(str(self.out / intake.BOILERPLATE_NAME)))
        self.assertGreater(rep["steps"]["boilerplate"]["counts"]["flags"], 0)
        self.assertIn(review, rep["next_steps"])
        for blob in (text, printed):
            self.assertNotIn("quillfrond", blob.lower())
        empty = {"params": {}, "flags": [], "totals": {
            "documents": 0, "distinct_passages": 0, "flags": 0,
            "by_kind": {"near_duplicate_docs": 0, "repeated": 0},
            "passage_table_capped": False}}
        with mock.patch("experiments.boilerplate.build_report", return_value=empty):
            _, rep, _, _ = self.run_intake()
        self.assertFalse(any("experiments.boilerplate review" in c for c in rep["next_steps"]))
        with mock.patch("experiments.boilerplate.build_report", side_effect=RuntimeError("x")):
            _, rep, _, _ = self.run_intake()
        self.assertFalse(any("experiments.boilerplate review" in c for c in rep["next_steps"]))

    def test_boilerplate_blocked_by_ingest(self):
        for p in self.src.iterdir():
            p.unlink()
        (self.src / "broken.docx").write_text(SECRET, encoding="utf-8")
        _, rep, _, _ = self.run_intake()
        self.assertEqual(rep["steps"]["boilerplate"]["status"], "skipped")
        self.assertEqual(rep["steps"]["boilerplate"]["reason"], "blocked by ingest")

    def test_boilerplate_exception_type_only(self):
        with mock.patch("experiments.boilerplate.build_report",
                        side_effect=RuntimeError("Quillfrond leak")):
            code, rep, text, printed = self.run_intake()
        self.assertEqual(code, 1)
        self.assertEqual(rep["steps"]["boilerplate"]["status"], "failed")
        self.assertEqual(rep["steps"]["boilerplate"]["reason"], "RuntimeError")
        for blob in (text, printed):
            self.assertNotIn("Quillfrond", blob)

    def test_boilerplate_force_rerun_removes_stale(self):
        self.assertIn(intake.BOILERPLATE_NAME, intake.OWNED)
        self.run_intake()
        (self.out / intake.BOILERPLATE_NAME).write_text("stale\n", encoding="utf-8")
        with mock.patch("experiments.boilerplate.build_report", side_effect=RuntimeError("x")):
            self.run_intake()
        self.assertFalse((self.out / intake.BOILERPLATE_NAME).exists())

    def test_usage_errors(self):
        self.out.mkdir()
        (self.out / "x").write_text("x")
        se = io.StringIO()
        with contextlib.redirect_stderr(se):
            self.assertEqual(intake.main(["run", str(self.src), str(self.out), "--genre",
                                          GENRE]), 2)
            self.assertEqual(intake.main(["run", str(self.tmp / "nope"), str(self.out),
                                          "--genre", GENRE, "--force"]), 2)

    def test_sample_cap_pass_through_and_counts(self):
        code, rep, text, printed = self.run_intake("--sample-max-per-document", "2",
                                                   "--sample-min-chars", "5")
        self.assertEqual(code, 0)
        step = rep["steps"]["annotation_sample"]
        c = step["counts"]
        self.assertEqual(c["max_per_document"], 2)
        self.assertLessEqual(c["drawn_per_document_max"], 2)
        for key in ("documents_drawn", "excluded_non_prose", "excluded_short"):
            self.assertIsInstance(c[key], int)
        self.assertNotIn("warning", step)
        m = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["max_per_document"], 2)
        self.assert_private(text, printed)

    def test_sample_dominance_warning_without_names(self):
        code, rep, text, printed = self.run_intake()
        step = rep["steps"]["annotation_sample"]
        c = step["counts"]
        self.assertIsNone(c["max_per_document"])
        self.assertGreater(c["drawn_per_document_max"] * 5, c["n_drawn"])  # demo: 3 docs
        w = step["warning"]
        self.assertIn(f'{c["drawn_per_document_max"]} of {c["n_drawn"]}', w)
        for p in self.src.iterdir():
            self.assertNotIn(p.stem, w)
            self.assertNotIn(p.name, w)

    def test_sample_invalid_values_exit_2(self):
        for flag, bad in (("--sample-max-per-document", "0"), ("--sample-max-per-document", "-1"),
                          ("--sample-max-per-document", "z"), ("--sample-min-chars", "-3")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                intake.main(["run", str(self.src), str(self.out), "--genre", GENRE, flag, bad])
            self.assertEqual(cm.exception.code, 2, (flag, bad))


if __name__ == "__main__":
    unittest.main()
