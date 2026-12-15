"""LB-05 tests: automatic inventory-version relabel trigger.

All fixtures are synthetic LLM-built data (no corpus documents, no expert annotations).
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.prelabel import PROMPT_VERSION
from service.annotation_store import AnnotationStore
from service.genre import load_genre, version_key

from analysis.relabel_trigger import (
    GateNotPassedError,
    InventoryVersionStatus,
    RelabelRunResult,
    RelabelTriggerError,
    main as cli_main,
    plan_relabel,
    result_to_dict,
    run_relabel,
    status_to_dict,
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "genre_synthetic.json"

BANNED_AGGREGATE_KEYS = frozenset(
    {
        "aggregate_score",
        "overall_score",
        "combined_score",
        "composite_score",
        "total_score",
        "quality_score",
        "weighted_score",
        "weighted_sum",
        "score_sum",
        "score_mean",
        "score_avg",
        "score_total",
    }
)


def make_genre() -> dict:
    return load_genre(FIXTURE)


def make_items(ids: tuple[str, ...] = ("s1", "s2", "s3")) -> list[dict]:
    return [
        {
            "sentence_id": sid,
            "doc_id": f"doc-{idx}",
            "section_type": "methods",
            "text": f"Synthetic sentence text for {sid}.",
            "context": {"heading": "Methods", "previous": "", "next": ""},
        }
        for idx, sid in enumerate(ids, start=1)
    ]


def make_record(
    sentence_id: str,
    label: str,
    genre: dict,
    *,
    model: str = "local-llm-v1",
    prompt_version: int | None = PROMPT_VERSION,
    override_version=None,
    override_hash=None,
) -> dict:
    vkey = version_key(genre)
    rec: dict = {
        "sentence_id": sentence_id,
        "doc_id": "doc-1",
        "label": label,
        "invalid_reply": False,
        "attempts": 1,
        "model": model,
        "genre_version": vkey["genre_version"] if override_version is None else override_version,
        "genre_hash": vkey["genre_hash"] if override_hash is None else override_hash,
    }
    if prompt_version is not None:
        rec["prompt_version"] = prompt_version
    return rec


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")


def write_passed_gate(results_dir: Path, gate_id: str = "G-01") -> Path:
    path = results_dir / f"{gate_id}.md"
    path.write_text("# G-01\n\n## Verdict\n\npassed — synthetic test gate.\n", encoding="utf-8")
    return path


def write_unpassed_gate(results_dir: Path, gate_id: str = "G-01") -> Path:
    path = results_dir / f"{gate_id}.md"
    path.write_text("# G-01\n\n## Verdict\n\nnot yet run.\n", encoding="utf-8")
    return path


class RecordingModel:
    def __init__(self, reply: str = "alpha", model_id: str = "local-llm-v1"):
        self.reply = reply
        self.model_id = model_id
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.reply


class PlanAndRunRelabelTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.genre = make_genre()
        self.items = make_items(("s1", "s2", "s3"))
        self.labels_path = self.tmp / "prelabels.jsonl"
        self.results_dir = self.tmp / "results"
        self.results_dir.mkdir()
        write_passed_gate(self.results_dir, "G-01")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_up_to_date_store_is_noop(self):
        write_jsonl(
            self.labels_path,
            [make_record(it["sentence_id"], "alpha", self.genre) for it in self.items],
        )
        status = plan_relabel(self.items, self.genre, self.labels_path, model_id="local-llm-v1")
        self.assertIsInstance(status, InventoryVersionStatus)
        self.assertFalse(status.needs_relabel)
        self.assertEqual(status.total_items, 3)
        self.assertEqual(status.current_count, 3)
        self.assertEqual(status.stale_count, 0)
        self.assertEqual(status.unlabelled_count, 0)
        self.assertEqual(status.expert_protected_count, 0)
        self.assertEqual(status.pending_ids, ())

        model = RecordingModel("beta")
        result = run_relabel(
            self.items,
            self.genre,
            self.labels_path,
            model=model,
            model_id="local-llm-v1",
            results_dir=self.results_dir,
        )
        self.assertIsInstance(result, RelabelRunResult)
        self.assertEqual(len(model.calls), 0)
        self.assertEqual(result.relabelled_count, 0)
        self.assertEqual(result.skipped_current_count, 3)
        self.assertFalse(result.dry_run)

    def test_version_bump_triggers_relabel_and_preserves_append_only_history(self):
        write_jsonl(
            self.labels_path,
            [make_record(it["sentence_id"], "alpha", self.genre) for it in self.items],
        )
        original_lines = self.labels_path.read_text(encoding="utf-8").splitlines()

        bumped = copy.deepcopy(self.genre)
        bumped["version"] = self.genre["version"] + 1

        status = plan_relabel(self.items, bumped, self.labels_path, model_id="local-llm-v1")
        self.assertTrue(status.needs_relabel)
        self.assertEqual(status.stale_count, 3)
        self.assertEqual(status.current_count, 0)
        self.assertEqual(status.unlabelled_count, 0)
        self.assertEqual(status.pending_ids, ("s1", "s2", "s3"))
        self.assertEqual(len(status.seen_versions), 1)

        model = RecordingModel("beta")
        result = run_relabel(
            self.items,
            bumped,
            self.labels_path,
            model=model,
            model_id="local-llm-v1",
            results_dir=self.results_dir,
        )
        self.assertEqual(len(model.calls), 3)
        self.assertEqual(result.relabelled_count, 3)
        self.assertEqual(result.invalid_reply_count, 0)
        self.assertEqual(result.genre_version, bumped["version"])
        self.assertEqual(result.genre_hash, version_key(bumped)["genre_hash"])

        all_lines = self.labels_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(all_lines), 6)
        self.assertEqual(all_lines[:3], original_lines)

        # Second plan/run is a clean no-op with 0 model calls.
        status2 = plan_relabel(self.items, bumped, self.labels_path, model_id="local-llm-v1")
        self.assertFalse(status2.needs_relabel)
        self.assertEqual(status2.current_count, 3)
        self.assertEqual(status2.stale_count, 0)
        self.assertEqual(status2.pending_ids, ())

        model2 = RecordingModel("alpha")
        result2 = run_relabel(
            self.items,
            bumped,
            self.labels_path,
            model=model2,
            model_id="local-llm-v1",
            results_dir=self.results_dir,
        )
        self.assertEqual(len(model2.calls), 0)
        self.assertEqual(result2.relabelled_count, 0)

    def test_content_only_hash_change_triggers_relabel(self):
        write_jsonl(
            self.labels_path,
            [make_record(it["sentence_id"], "alpha", self.genre) for it in self.items],
        )
        edited = copy.deepcopy(self.genre)
        edited["moves"][0]["definition"] = "Updated synthetic definition for alpha move."
        self.assertEqual(edited["version"], self.genre["version"])
        self.assertNotEqual(version_key(edited)["genre_hash"], version_key(self.genre)["genre_hash"])

        status = plan_relabel(self.items, edited, self.labels_path, model_id="local-llm-v1")
        self.assertTrue(status.needs_relabel)
        self.assertEqual(status.stale_count, 3)
        self.assertEqual(status.pending_ids, ("s1", "s2", "s3"))

        model = RecordingModel("alpha")
        result = run_relabel(
            self.items,
            edited,
            self.labels_path,
            model=model,
            model_id="local-llm-v1",
            results_dir=self.results_dir,
        )
        self.assertEqual(len(model.calls), 3)
        self.assertEqual(result.relabelled_count, 3)

        status_after = plan_relabel(self.items, edited, self.labels_path, model_id="local-llm-v1")
        self.assertFalse(status_after.needs_relabel)
        self.assertEqual(status_after.current_count, 3)

    def test_prompt_version_or_model_mismatch_triggers_relabel(self):
        write_jsonl(
            self.labels_path,
            [
                make_record(it["sentence_id"], "alpha", self.genre, prompt_version=1)
                for it in self.items
            ],
        )
        status_pv = plan_relabel(
            self.items,
            self.genre,
            self.labels_path,
            model_id="local-llm-v1",
            prompt_version=2,
        )
        self.assertTrue(status_pv.needs_relabel)
        self.assertEqual(status_pv.stale_count, 3)
        self.assertEqual(status_pv.pending_ids, ("s1", "s2", "s3"))

        # Now write current prompt_version=2 records under model-a, query with model-b.
        write_jsonl(
            self.labels_path,
            [
                make_record(it["sentence_id"], "alpha", self.genre, model="model-a", prompt_version=2)
                for it in self.items
            ],
        )
        status_model = plan_relabel(
            self.items,
            self.genre,
            self.labels_path,
            model_id="model-b",
            prompt_version=2,
        )
        self.assertTrue(status_model.needs_relabel)
        self.assertEqual(status_model.stale_count, 3)
        self.assertEqual(status_model.pending_ids, ("s1", "s2", "s3"))

    def test_partial_resumed_store_relabels_only_stale_and_unlabelled_in_order(self):
        items = make_items(("s1", "s2", "s3", "s4"))
        old_genre = copy.deepcopy(self.genre)
        new_genre = copy.deepcopy(self.genre)
        new_genre["version"] = old_genre["version"] + 1

        # s1: current, s2: stale, s3: unlabelled, s4: current
        write_jsonl(
            self.labels_path,
            [
                make_record("s1", "alpha", new_genre),
                make_record("s2", "alpha", old_genre),
                make_record("s4", "beta", new_genre),
            ],
        )
        status = plan_relabel(items, new_genre, self.labels_path, model_id="local-llm-v1")
        self.assertTrue(status.needs_relabel)
        self.assertEqual(status.current_count, 2)
        self.assertEqual(status.stale_count, 1)
        self.assertEqual(status.unlabelled_count, 1)
        self.assertEqual(status.pending_ids, ("s2", "s3"))

        model = RecordingModel("beta")
        result = run_relabel(
            items,
            new_genre,
            self.labels_path,
            model=model,
            model_id="local-llm-v1",
            results_dir=self.results_dir,
        )
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(result.relabelled_count, 2)
        self.assertEqual(result.skipped_current_count, 2)

        # Verify order of newly appended records matches input order (s2 then s3).
        appended = [
            json.loads(line)
            for line in self.labels_path.read_text(encoding="utf-8").splitlines()[3:]
        ]
        self.assertEqual([r["sentence_id"] for r in appended], ["s2", "s3"])

    def test_skip_expert_labelled_protects_active_current_only(self):
        items = make_items(("s1", "s2", "s3", "s4"))
        old_genre = copy.deepcopy(self.genre)
        new_genre = copy.deepcopy(self.genre)
        new_genre["version"] = old_genre["version"] + 1

        store = AnnotationStore(self.tmp / "annotations.jsonl")
        # s1: active current-version expert label -> protected
        store.append(
            new_genre,
            {
                "sentence_id": "s1",
                "label": "alpha",
                "annotator": "exp-1",
                "timestamp": "2026-01-01T00:00:00Z",
            },
        )
        # s2: retracted current-version expert label -> NOT protected
        store.append(
            new_genre,
            {
                "sentence_id": "s2",
                "label": "alpha",
                "annotator": "exp-1",
                "timestamp": "2026-01-01T00:00:00Z",
            },
        )
        store.append(
            new_genre,
            {
                "sentence_id": "s2",
                "retracted": True,
                "annotator": "exp-1",
                "timestamp": "2026-01-01T00:01:00Z",
            },
        )
        # s3: stale-version expert label -> NOT protected
        store.append(
            old_genre,
            {
                "sentence_id": "s3",
                "label": "beta",
                "annotator": "exp-1",
                "timestamp": "2026-01-01T00:00:00Z",
            },
        )
        # s4: no expert label -> NOT protected

        status = plan_relabel(
            items,
            new_genre,
            self.labels_path,
            model_id="local-llm-v1",
            annotation_store=store,
            skip_expert_labelled=True,
        )
        self.assertTrue(status.needs_relabel)
        self.assertEqual(status.expert_protected_count, 1)
        self.assertEqual(status.pending_ids, ("s2", "s3", "s4"))

        model = RecordingModel("alpha")
        result = run_relabel(
            items,
            new_genre,
            self.labels_path,
            model=model,
            model_id="local-llm-v1",
            annotation_store=store,
            skip_expert_labelled=True,
            results_dir=self.results_dir,
        )
        self.assertEqual(len(model.calls), 3)
        self.assertEqual(result.relabelled_count, 3)
        self.assertEqual(result.skipped_expert_count, 1)


class GateEnforcementTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.genre = make_genre()
        self.items = make_items(("s1", "s2"))
        self.labels_path = self.tmp / "prelabels.jsonl"

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_refuses_against_real_results_dir_when_gate_not_passed(self):
        model = RecordingModel("alpha")
        with self.assertRaises(GateNotPassedError):
            run_relabel(
                self.items,
                self.genre,
                self.labels_path,
                model=model,
                model_id="local-llm-v1",
                require_gate=True,
            )
        self.assertEqual(len(model.calls), 0)
        self.assertFalse(self.labels_path.exists())

    def test_refuses_against_temp_unpassed_gate_and_leaves_disk_untouched(self):
        results_dir = self.tmp / "unpassed_results"
        results_dir.mkdir()
        write_unpassed_gate(results_dir, "G-01")
        model = RecordingModel("alpha")
        with self.assertRaises(GateNotPassedError):
            run_relabel(
                self.items,
                self.genre,
                self.labels_path,
                model=model,
                model_id="local-llm-v1",
                results_dir=results_dir,
                require_gate=True,
            )
        self.assertEqual(len(model.calls), 0)
        self.assertFalse(self.labels_path.exists())

    def test_dry_run_plans_cleanly_even_when_gate_unpassed(self):
        results_dir = self.tmp / "unpassed_results"
        results_dir.mkdir()
        write_unpassed_gate(results_dir, "G-01")
        model = RecordingModel("alpha")
        result = run_relabel(
            self.items,
            self.genre,
            self.labels_path,
            model=model,
            model_id="local-llm-v1",
            results_dir=results_dir,
            require_gate=True,
            dry_run=True,
        )
        self.assertTrue(result.dry_run)
        self.assertEqual(result.relabelled_count, 0)
        self.assertTrue(result.status.needs_relabel)
        self.assertEqual(result.status.pending_ids, ("s1", "s2"))
        self.assertEqual(len(model.calls), 0)
        self.assertFalse(self.labels_path.exists())


class ValidationAndPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.genre = make_genre()
        self.items = make_items(("s1", "s2"))

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_symlink_labels_path_refused(self):
        real_file = self.tmp / "real.jsonl"
        real_file.write_text("", encoding="utf-8")
        link_path = self.tmp / "link.jsonl"
        link_path.symlink_to(real_file)
        with self.assertRaises(RelabelTriggerError):
            plan_relabel(self.items, self.genre, link_path, model_id="local-llm-v1")

    def test_directory_and_remote_url_labels_path_refused(self):
        with self.assertRaises(RelabelTriggerError):
            plan_relabel(self.items, self.genre, self.tmp, model_id="local-llm-v1")
        with self.assertRaises(RelabelTriggerError):
            plan_relabel(
                self.items,
                self.genre,
                "https://example.invalid/labels.jsonl",
                model_id="local-llm-v1",
            )

    def test_non_utf8_labels_path_refused(self):
        labels_path = self.tmp / "bad_utf8.jsonl"
        labels_path.write_bytes(b"\xff\xfe\x00\x01\n")
        with self.assertRaises(RelabelTriggerError):
            plan_relabel(self.items, self.genre, labels_path, model_id="local-llm-v1")

    def test_corrupt_non_final_line_raises_error(self):
        labels_path = self.tmp / "corrupt.jsonl"
        rec = make_record("s1", "alpha", self.genre)
        labels_path.write_text(
            "{corrupt json\n" + json.dumps(rec) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(RelabelTriggerError):
            plan_relabel(self.items, self.genre, labels_path, model_id="local-llm-v1")

    def test_torn_final_line_without_newline_is_tolerated(self):
        labels_path = self.tmp / "torn.jsonl"
        rec = make_record("s1", "alpha", self.genre)
        labels_path.write_text(
            json.dumps(rec) + '\n{"sentence_id": "s2", "label": "alp',
            encoding="utf-8",
        )
        status = plan_relabel(self.items, self.genre, labels_path, model_id="local-llm-v1")
        self.assertEqual(status.current_count, 1)
        self.assertEqual(status.unlabelled_count, 1)
        self.assertEqual(status.pending_ids, ("s2",))

    def test_duplicate_sentence_id_raises_error(self):
        dup_items = make_items(("s1", "s1"))
        with self.assertRaises(RelabelTriggerError):
            plan_relabel(dup_items, self.genre, self.tmp / "missing.jsonl", model_id="local-llm-v1")

    def test_bool_prompt_version_and_empty_model_id_rejected(self):
        with self.assertRaises(RelabelTriggerError):
            plan_relabel(
                self.items,
                self.genre,
                self.tmp / "missing.jsonl",
                model_id="local-llm-v1",
                prompt_version=True,  # type: ignore[arg-type]
            )
        with self.assertRaises(RelabelTriggerError):
            plan_relabel(self.items, self.genre, self.tmp / "missing.jsonl", model_id="   ")

    def test_status_and_result_dicts_are_json_safe_privacy_safe_and_no_aggregate_scores(self):
        labels_path = self.tmp / "missing.jsonl"
        results_dir = self.tmp / "results"
        results_dir.mkdir()
        write_passed_gate(results_dir, "G-01")

        status = plan_relabel(self.items, self.genre, labels_path, model_id="local-llm-v1")
        s_dict = status_to_dict(status)
        s_blob = json.dumps(s_dict, sort_keys=True)
        self.assertNotIn("Synthetic sentence text", s_blob)
        self.assertEqual(set(s_dict.keys()) & BANNED_AGGREGATE_KEYS, set())

        model = RecordingModel("alpha")
        result = run_relabel(
            self.items,
            self.genre,
            labels_path,
            model=model,
            model_id="local-llm-v1",
            results_dir=results_dir,
        )
        r_dict = result_to_dict(result)
        r_blob = json.dumps(r_dict, sort_keys=True)
        self.assertNotIn("Synthetic sentence text", r_blob)
        self.assertEqual(set(r_dict.keys()) & BANNED_AGGREGATE_KEYS, set())
        self.assertEqual(set(r_dict["status"].keys()) & BANNED_AGGREGATE_KEYS, set())


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.genre = make_genre()
        self.genre_path = self.tmp / "genre.json"
        self.genre_path.write_text(json.dumps(self.genre), encoding="utf-8")
        self.items = make_items(("s1", "s2"))
        self.items_path = self.tmp / "items.jsonl"
        write_jsonl(self.items_path, self.items)
        self.labels_path = self.tmp / "labels.jsonl"

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_cli_json_and_check_exit_codes(self):
        # Missing labels -> stale/unlabelled -> --check exits 3
        proc_stale = subprocess.run(
            [
                sys.executable,
                "-m",
                "analysis.relabel_trigger",
                "--genre",
                str(self.genre_path),
                "--items",
                str(self.items_path),
                "--labels",
                str(self.labels_path),
                "--model-id",
                "local-llm-v1",
                "--check",
                "--json",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_stale.returncode, 3, proc_stale.stderr)
        payload = json.loads(proc_stale.stdout)
        self.assertTrue(payload["needs_relabel"])
        self.assertEqual(payload["pending_ids"], ["s1", "s2"])
        self.assertNotIn("Synthetic sentence text", proc_stale.stdout)

        # Up-to-date labels -> --check exits 0
        write_jsonl(
            self.labels_path,
            [make_record(it["sentence_id"], "alpha", self.genre) for it in self.items],
        )
        proc_ok = subprocess.run(
            [
                sys.executable,
                "-m",
                "analysis.relabel_trigger",
                "--genre",
                str(self.genre_path),
                "--items",
                str(self.items_path),
                "--labels",
                str(self.labels_path),
                "--model-id",
                "local-llm-v1",
                "--check",
                "--json",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
        payload_ok = json.loads(proc_ok.stdout)
        self.assertFalse(payload_ok["needs_relabel"])
        self.assertEqual(payload_ok["current_count"], 2)

    def test_cli_exits_2_on_invalid_genre_or_path_without_leaking_text(self):
        bad_genre = self.tmp / "bad_genre.json"
        bad_genre.write_text('{"genre": ""}', encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "analysis.relabel_trigger",
                "--genre",
                str(bad_genre),
                "--items",
                str(self.items_path),
                "--labels",
                str(self.labels_path),
                "--model-id",
                "local-llm-v1",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Synthetic sentence text", proc.stderr)

        # Missing items file -> exit 2 (no raw text on stderr)
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = cli_main(
                [
                    "--genre",
                    str(self.genre_path),
                    "--items",
                    str(self.tmp / "does-not-exist.jsonl"),
                    "--labels",
                    str(self.labels_path),
                    "--model-id",
                    "local-llm-v1",
                ]
            )
        self.assertEqual(rc, 2)
        self.assertNotIn("Synthetic sentence text", err_buf.getvalue())

    def test_cli_with_annotations_and_skip_expert(self):
        store = AnnotationStore(self.tmp / "annotations.jsonl")
        store.append(
            self.genre,
            {
                "sentence_id": "s1",
                "label": "alpha",
                "annotator": "exp-1",
                "timestamp": "2026-01-01T00:00:00Z",
            },
        )
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            rc = cli_main(
                [
                    "--genre",
                    str(self.genre_path),
                    "--items",
                    str(self.items_path),
                    "--labels",
                    str(self.labels_path),
                    "--model-id",
                    "local-llm-v1",
                    "--annotations",
                    str(self.tmp / "annotations.jsonl"),
                    "--skip-expert",
                    "--check",
                    "--json",
                ]
            )
        self.assertEqual(rc, 3)
        payload = json.loads(out_buf.getvalue())
        self.assertEqual(payload["expert_protected_count"], 1)
        self.assertEqual(payload["pending_ids"], ["s2"])


if __name__ == "__main__":
    unittest.main()
