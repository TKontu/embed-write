"""LB-04 tests: expert-overturned label precedence and LLM-form exclusion.

All fixtures are synthetic LLM-built data (no corpus documents, no expert annotations).
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from service.annotation_store import AnnotationStore
from service.genre import load_genre, version_key

from analysis.training_labels import (
    GateNotPassedError,
    OverturnedLeakViolation,
    ResolvedTrainingLabels,
    TrainingLabelError,
    build_classifier_training_set,
    find_overturned_llm_leaks,
    iter_llm_prelabel_records,
    resolve_training_labels,
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "genre_synthetic.json"


def make_genre():
    return load_genre(FIXTURE)


def make_llm(
    sentence_id: str,
    label: str,
    genre: dict,
    *,
    model: str = "local-llm-v1",
    invalid_reply: bool = False,
    timestamp=None,
    override_version=None,
    override_hash=None,
) -> dict:
    vkey = version_key(genre)
    rec = {
        "sentence_id": sentence_id,
        "label": label,
        "model": model,
        "genre_version": vkey["genre_version"] if override_version is None else override_version,
        "genre_hash": vkey["genre_hash"] if override_hash is None else override_hash,
        "invalid_reply": invalid_reply,
    }
    if timestamp is not None:
        rec["timestamp"] = timestamp
    return rec


def make_expert(
    sentence_id: str,
    label: str,
    *,
    annotator: str = "ann-1",
    timestamp: str = "2026-01-01T00:00:00Z",
) -> dict:
    return {
        "sentence_id": sentence_id,
        "label": label,
        "annotator": annotator,
        "timestamp": timestamp,
    }


def write_passed_gate(results_dir: Path, gate_id: str = "G-01") -> Path:
    path = results_dir / f"{gate_id}.md"
    path.write_text("# G-01\n\n## Verdict\n\npassed — synthetic test gate.\n", encoding="utf-8")
    return path


class ResolveTrainingLabelsTests(unittest.TestCase):
    def setUp(self):
        self.genre = make_genre()
        self.vkey = version_key(self.genre)

    def test_expert_overturned_takes_precedence_and_excludes_llm_form(self):
        llm = [
            make_llm("s1", "alpha", self.genre, timestamp=100),
            make_llm("s2", "beta", self.genre, timestamp=100),
        ]
        expert = [make_expert("s1", "beta", timestamp="2026-01-01T00:00:00Z")]

        resolved = resolve_training_labels(self.genre, expert, llm)
        self.assertIsInstance(resolved, ResolvedTrainingLabels)
        self.assertEqual(resolved.overturned_ids, ("s1",))
        self.assertEqual(resolved.confirmed_ids, ())
        self.assertEqual(resolved.excluded_llm_count, 1)
        self.assertEqual(resolved.excluded_stale_llm_count, 0)
        self.assertEqual(resolved.excluded_invalid_llm_count, 0)
        self.assertEqual(resolved.expert_only_count, 0)
        self.assertEqual(resolved.llm_only_count, 1)
        self.assertEqual(resolved.genre_version, self.vkey["genre_version"])
        self.assertEqual(resolved.genre_hash, self.vkey["genre_hash"])

        self.assertEqual([c["node_id"] for c in resolved.candidates], ["s1", "s2"])
        s1_cands = [c for c in resolved.candidates if c["node_id"] == "s1"]
        self.assertEqual(len(s1_cands), 1)
        self.assertEqual(s1_cands[0]["source"], "expert")
        self.assertEqual(s1_cands[0]["label"], "beta")

        s2_cands = [c for c in resolved.candidates if c["node_id"] == "s2"]
        self.assertEqual(len(s2_cands), 1)
        self.assertEqual(s2_cands[0]["source"], "slow_layer")
        self.assertEqual(s2_cands[0]["label"], "beta")

    def test_multiple_llm_runs_for_overturned_sentence_all_excluded(self):
        llm = [
            make_llm("s1", "alpha", self.genre, model="model-a", timestamp=1),
            make_llm("s1", "other", self.genre, model="model-b", timestamp=2),
            make_llm("s1", "beta", self.genre, model="model-c", timestamp=3),
        ]
        expert = [make_expert("s1", "beta")]

        resolved = resolve_training_labels(self.genre, expert, llm)
        self.assertEqual(resolved.overturned_ids, ("s1",))
        self.assertEqual(resolved.confirmed_ids, ())
        self.assertEqual(resolved.excluded_llm_count, 3)
        self.assertEqual(len(resolved.candidates), 1)
        self.assertEqual(resolved.candidates[0]["source"], "expert")
        self.assertEqual(resolved.candidates[0]["label"], "beta")

    def test_expert_confirmed_label_wins_and_excludes_llm_duplicate(self):
        llm = [
            make_llm("s1", "alpha", self.genre, model="model-a"),
            make_llm("s1", "alpha", self.genre, model="model-b"),
        ]
        expert = [make_expert("s1", "alpha")]

        resolved = resolve_training_labels(self.genre, expert, llm)
        self.assertEqual(resolved.overturned_ids, ())
        self.assertEqual(resolved.confirmed_ids, ("s1",))
        self.assertEqual(resolved.excluded_llm_count, 2)
        self.assertEqual(resolved.expert_only_count, 0)
        self.assertEqual(resolved.llm_only_count, 0)
        self.assertEqual(len(resolved.candidates), 1)
        self.assertEqual(resolved.candidates[0]["source"], "expert")
        self.assertEqual(resolved.candidates[0]["label"], "alpha")

    def test_expert_retraction_via_annotation_store_allows_llm_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = AnnotationStore(os.path.join(tmp, "annotations.jsonl"))
            store.append(self.genre, make_expert("s1", "beta"))
            store.append(
                self.genre,
                {
                    "sentence_id": "s1",
                    "annotator": "ann-1",
                    "timestamp": "2026-01-02T00:00:00Z",
                    "retracted": True,
                },
            )
            store.append(self.genre, make_expert("s2", "other"))

            llm = [
                make_llm("s1", "alpha", self.genre),
                make_llm("s2", "alpha", self.genre),
            ]
            resolved = resolve_training_labels(self.genre, store, llm)

            self.assertEqual(resolved.overturned_ids, ("s2",))
            self.assertEqual(resolved.confirmed_ids, ())
            self.assertEqual(resolved.excluded_llm_count, 1)
            self.assertEqual(resolved.llm_only_count, 1)
            by_id = {c["node_id"]: c for c in resolved.candidates}
            self.assertEqual(by_id["s1"]["source"], "slow_layer")
            self.assertEqual(by_id["s1"]["label"], "alpha")
            self.assertEqual(by_id["s2"]["source"], "expert")
            self.assertEqual(by_id["s2"]["label"], "other")

    def test_raw_expert_retraction_also_respected(self):
        expert = [
            make_expert("s1", "beta"),
            {"sentence_id": "s1", "retracted": True},
        ]
        llm = [make_llm("s1", "alpha", self.genre)]
        resolved = resolve_training_labels(self.genre, expert, llm)
        self.assertEqual(resolved.overturned_ids, ())
        self.assertEqual(resolved.llm_only_count, 1)
        self.assertEqual(resolved.candidates[0]["source"], "slow_layer")

    def test_stale_inventory_llm_and_expert_records_excluded(self):
        stale_genre = copy.deepcopy(self.genre)
        stale_genre["version"] = self.genre["version"] + 1
        stale_vkey = version_key(stale_genre)

        llm = [
            make_llm("s1", "alpha", self.genre, override_version=99),
            make_llm("s2", "beta", self.genre, override_hash="deadbeef"),
            make_llm("s3", "alpha", self.genre),
        ]
        expert = [
            {**make_expert("s3", "beta"), **stale_vkey},
            {**make_expert("s4", "alpha"), **self.vkey},
        ]
        resolved = resolve_training_labels(self.genre, expert, llm)
        self.assertEqual(resolved.excluded_stale_llm_count, 2)
        self.assertEqual(resolved.overturned_ids, ())
        self.assertEqual(resolved.expert_only_count, 1)
        self.assertEqual(resolved.llm_only_count, 1)
        by_id = {c["node_id"]: c for c in resolved.candidates}
        self.assertEqual(set(by_id), {"s3", "s4"})
        self.assertEqual(by_id["s3"]["source"], "slow_layer")
        self.assertEqual(by_id["s4"]["source"], "expert")

    def test_invalid_reply_excluded_and_out_of_inventory_raises(self):
        llm = [
            make_llm("s1", "other", self.genre, invalid_reply=True),
            make_llm("s2", "alpha", self.genre, invalid_reply=False),
        ]
        resolved = resolve_training_labels(self.genre, [], llm)
        self.assertEqual(resolved.excluded_invalid_llm_count, 1)
        self.assertEqual([c["node_id"] for c in resolved.candidates], ["s2"])

        with self.assertRaises(TrainingLabelError):
            resolve_training_labels(self.genre, [], [make_llm("s1", "not_a_move", self.genre)])

        with self.assertRaises(TrainingLabelError):
            resolve_training_labels(self.genre, [make_expert("s1", "not_a_move")], [])

        with self.assertRaises(TrainingLabelError):
            resolve_training_labels(self.genre, [], [make_llm("", "alpha", self.genre)])

        with self.assertRaises(TrainingLabelError):
            resolve_training_labels(self.genre, [], [make_llm("s1", "alpha", self.genre, model="")])

    def test_does_not_mutate_inputs_and_streams_llm_once(self):
        expert = [make_expert("s1", "beta")]
        llm_list = [make_llm("s1", "alpha", self.genre), make_llm("s2", "alpha", self.genre)]
        expert_before = copy.deepcopy(expert)
        llm_before = copy.deepcopy(llm_list)

        resolved = resolve_training_labels(self.genre, expert, (r for r in llm_list))
        self.assertEqual(expert, expert_before)
        self.assertEqual(llm_list, llm_before)
        self.assertEqual(len(resolved.candidates), 2)


class LeakAuditTests(unittest.TestCase):
    def setUp(self):
        self.genre = make_genre()

    def test_find_overturned_llm_leaks_catches_injected_row_and_passes_clean(self):
        expert_labels = {"s1": "beta", "s2": "alpha"}
        llm_records = [
            make_llm("s1", "alpha", self.genre),  # overturned
            make_llm("s2", "alpha", self.genre),  # confirmed
            make_llm("s3", "beta", self.genre),   # llm only
        ]

        clean_rows = [
            ("s1", "doc1", "beta", "expert"),
            ("s2", "doc1", "alpha", "expert"),
            ("s3", "doc2", "beta", "slow_layer"),
        ]
        self.assertEqual(find_overturned_llm_leaks(clean_rows, expert_labels, llm_records), ())

        leaked_rows = [
            ("s1", "doc1", "alpha", "slow_layer"),
            ("s3", "doc2", "beta", "slow_layer"),
        ]
        leaks = find_overturned_llm_leaks(leaked_rows, expert_labels, llm_records)
        self.assertEqual(
            leaks,
            (
                OverturnedLeakViolation(
                    sentence_id="s1",
                    source="slow_layer",
                    llm_label="alpha",
                    expert_label="beta",
                ),
            ),
        )

        leaked_dicts = [{"node_id": "s1", "label": "alpha", "source": "slow_layer"}]
        self.assertEqual(len(find_overturned_llm_leaks(leaked_dicts, expert_labels, llm_records)), 1)


class BuildClassifierTrainingSetTests(unittest.TestCase):
    def setUp(self):
        self.genre = make_genre()

    def test_gate_enforced_before_processing(self):
        called = False

        def exploding_llm():
            nonlocal called
            called = True
            yield make_llm("s1", "alpha", self.genre)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(GateNotPassedError):
                build_classifier_training_set(
                    self.genre,
                    [],
                    exploding_llm(),
                    {"s1": "d1"},
                    require_gate=True,
                    results_dir=Path(tmp),
                )
        self.assertFalse(called)

    def test_succeeds_with_passed_gate_and_preserves_document_split_and_exclusion(self):
        llm = []
        expert = []
        document_of = {}
        for d in range(25):
            for s in range(3):
                sid = f"d{d}-s{s}"
                document_of[sid] = f"doc-{d}"
                llm.append(make_llm(sid, "alpha" if s % 2 == 0 else "beta", self.genre))
                if s == 0:
                    expert.append(make_expert(sid, "other"))  # overturns alpha -> other
                elif s == 1:
                    expert.append(make_expert(sid, "beta"))   # confirms beta

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            write_passed_gate(results_dir)
            out = build_classifier_training_set(
                self.genre,
                expert,
                (r for r in llm),
                document_of,
                held_out_fraction=0.2,
                seed=7,
                require_gate=True,
                results_dir=results_dir,
            )

        train_docs = {r[1] for r in out["train"]}
        held_docs = {r[1] for r in out["held_out"]}
        self.assertTrue(train_docs and held_docs)
        self.assertFalse(train_docs & held_docs)

        all_rows = out["train"] + out["held_out"]
        self.assertEqual(len(all_rows), 75)
        for sid, _doc, label, source in all_rows:
            if sid.endswith("-s0"):
                self.assertEqual(source, "expert")
                self.assertEqual(label, "other")
            elif sid.endswith("-s1"):
                self.assertEqual(source, "expert")
                self.assertEqual(label, "beta")
            else:
                self.assertEqual(source, "slow_layer")
                self.assertEqual(label, "alpha")

        summary = out["summary"]
        self.assertEqual(summary["overturned_count"], 25)
        self.assertEqual(summary["confirmed_count"], 25)
        self.assertEqual(summary["excluded_llm_count"], 50)
        self.assertEqual(summary["llm_only_count"], 25)
        self.assertEqual(summary["expert_only_count"], 0)
        self.assertEqual(
            find_overturned_llm_leaks(
                all_rows,
                {r["sentence_id"]: r["label"] for r in expert},
                llm,
            ),
            (),
        )


class IterLlmPrelabelRecordsTests(unittest.TestCase):
    def test_streams_valid_and_rejects_malformed_or_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "llm.jsonl"
            good.write_text('\n{"sentence_id":"s1","label":"alpha"}\n\n{"sentence_id":"s2"}\n', encoding="utf-8")
            self.assertEqual(len(list(iter_llm_prelabel_records(good))), 2)

            bad = root / "bad.jsonl"
            bad.write_text('{"sentence_id":"s1"}\nnot-json\n', encoding="utf-8")
            with self.assertRaisesRegex(TrainingLabelError, "line 2"):
                list(iter_llm_prelabel_records(bad))

            non_dict = root / "nondict.jsonl"
            non_dict.write_text('[1, 2, 3]\n', encoding="utf-8")
            with self.assertRaisesRegex(TrainingLabelError, "line 1"):
                list(iter_llm_prelabel_records(non_dict))

            link = root / "link.jsonl"
            os.symlink(good, link)
            with self.assertRaises(TrainingLabelError):
                list(iter_llm_prelabel_records(link))

            with self.assertRaises(TrainingLabelError):
                list(iter_llm_prelabel_records("../escape.jsonl", root=root))

            with self.assertRaises(TrainingLabelError):
                list(iter_llm_prelabel_records(root / "missing.jsonl"))


class CliTests(unittest.TestCase):
    def test_cli_ungated_fails_and_allow_ungated_succeeds(self):
        genre = make_genre()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ann_path = tmp_path / "annotations.jsonl"
            store = AnnotationStore(str(ann_path))
            store.append(genre, make_expert("s1", "beta"))

            llm_path = tmp_path / "llm.jsonl"
            llm_rows = [
                make_llm("s1", "alpha", genre),
                make_llm("s2", "alpha", genre),
            ]
            llm_path.write_text(
                "\n".join(json.dumps(r) for r in llm_rows) + "\n",
                encoding="utf-8",
            )

            docs_path = tmp_path / "docs.jsonl"
            docs_path.write_text(
                json.dumps({"node_id": "s1", "document_id": "doc1"}) + "\n"
                + json.dumps({"node_id": "s2", "document_id": "doc2"}) + "\n",
                encoding="utf-8",
            )

            empty_results = tmp_path / "results"
            empty_results.mkdir()

            base_cmd = [
                sys.executable,
                "-m",
                "analysis.training_labels",
                "--genre",
                str(FIXTURE),
                "--annotations",
                str(ann_path),
                "--llm",
                str(llm_path),
                "--documents",
                str(docs_path),
                "--results-dir",
                str(empty_results),
            ]

            ungated = subprocess.run(base_cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(ungated.returncode, 2)
            self.assertIn("G-01", ungated.stderr)

            allowed = subprocess.run(
                base_cmd + ["--allow-ungated"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(allowed.returncode, 0, msg=allowed.stderr)
            payload = json.loads(allowed.stdout)
            self.assertEqual(payload["summary"]["overturned_count"], 1)
            self.assertEqual(payload["summary"]["excluded_llm_count"], 1)
            self.assertEqual(payload["summary"]["llm_only_count"], 1)
            self.assertEqual(
                payload["counts"]["train"]["examples"] + payload["counts"]["held_out"]["examples"],
                2,
            )


if __name__ == "__main__":
    unittest.main()
