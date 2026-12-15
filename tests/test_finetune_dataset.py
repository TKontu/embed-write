"""Unit tests for service.finetune_dataset (FT-01)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from editlog.schema import EditLogEntry
from editlog.store import EditLogStore
from service.finetune_dataset import (
    G10_GATE,
    SOURCE_CORPUS,
    SOURCE_EDIT_LOG,
    SPLIT_EVAL,
    SPLIT_TRAIN,
    VALID_SPLITS,
    CorpusExample,
    DatasetRecord,
    GateNotPassedError,
    SplitSummary,
    assign_document_splits,
    build_finetune_dataset,
)


def _write_g10_verdict(results_dir: Path, verdict: str) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{G10_GATE}.md"
    path.write_text(f"# Gate G-10\n\n## Verdict\n\n{verdict}\n", encoding="utf-8")
    return path


def _make_corpus_example(idx: int, document_id: str) -> CorpusExample:
    return CorpusExample(
        document_id=document_id,
        genre="inspection",
        section_type="findings",
        move="claim",
        prompt=f"synthetic-corpus-prompt-{idx}",
        completion=f"synthetic-corpus-completion-{idx}",
        source_id=f"src-{idx}",
    )


def _make_edit_entry(idx: int, action: str) -> EditLogEntry:
    return EditLogEntry(
        genre="inspection",
        section_type="findings",
        move="support",
        original_text=f"synthetic-edit-original-{idx}",
        candidate=f"synthetic-edit-candidate-{idx}",
        final_text=f"synthetic-edit-final-{idx}",
        action=action,
        panel_values={"axis_a": idx},
        generation_run_id=f"gen-run-{idx}",
        timestamp="2026-12-15T12:00:00+00:00",
    )


def _read_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


class AssignDocumentSplitsTests(unittest.TestCase):
    def test_deterministic_and_disjoint(self) -> None:
        doc_ids = [f"doc-{i:02d}" for i in range(10)]
        first = assign_document_splits(doc_ids, eval_fraction=0.2, seed=42)
        second = assign_document_splits(reversed(doc_ids), eval_fraction=0.2, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(set(first.keys()), set(doc_ids))
        self.assertTrue(set(first.values()).issubset(set(VALID_SPLITS)))
        train_docs = {d for d, s in first.items() if s == SPLIT_TRAIN}
        eval_docs = {d for d, s in first.items() if s == SPLIT_EVAL}
        self.assertEqual(train_docs & eval_docs, set())
        self.assertEqual(len(eval_docs), 2)
        self.assertEqual(len(train_docs), 8)

    def test_existing_splits_preserved_verbatim(self) -> None:
        existing = {"doc-00": SPLIT_EVAL, "doc-01": SPLIT_TRAIN, "doc-99": SPLIT_EVAL}
        doc_ids = [f"doc-{i:02d}" for i in range(6)]
        splits = assign_document_splits(
            doc_ids, eval_fraction=0.25, seed=7, existing_splits=existing
        )
        for doc_id, expected_split in existing.items():
            self.assertEqual(splits[doc_id], expected_split)

    def test_eval_fraction_zero_assigns_all_train(self) -> None:
        doc_ids = ["doc-a", "doc-b", "doc-c"]
        splits = assign_document_splits(doc_ids, eval_fraction=0.0, seed=0)
        self.assertEqual(splits, {"doc-a": SPLIT_TRAIN, "doc-b": SPLIT_TRAIN, "doc-c": SPLIT_TRAIN})

    def test_rejects_invalid_inputs(self) -> None:
        for bad_fraction in (-0.1, 1.0, 1.5, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                assign_document_splits(["doc-1"], eval_fraction=bad_fraction)
        for bad_fraction_type in (True, False, "0.2", None):
            with self.assertRaises(TypeError):
                assign_document_splits(["doc-1"], eval_fraction=bad_fraction_type)  # type: ignore[arg-type]
        for bad_seed in (True, False, 1.5, "0", None):
            with self.assertRaises(TypeError):
                assign_document_splits(["doc-1"], seed=bad_seed)  # type: ignore[arg-type]
        for bad_doc_id in ("", "   "):
            with self.assertRaises(ValueError):
                assign_document_splits([bad_doc_id])
        with self.assertRaises(TypeError):
            assign_document_splits([123])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            assign_document_splits(["doc-1"], existing_splits={"doc-1": "test"})
        with self.assertRaises(ValueError):
            assign_document_splits(["doc-1"], existing_splits={"": SPLIT_TRAIN})


class BuildFinetuneDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_default_refuses_when_g10_not_passed_and_writes_zero_files(self) -> None:
        results_dir = self.root / "results_missing"
        out_dir = self.root / "out_refused"
        examples = [_make_corpus_example(0, "doc-1")]
        with self.assertRaises(GateNotPassedError):
            build_finetune_dataset(
                corpus_examples=examples,
                out_dir=out_dir,
                results_dir=results_dir,
            )
        self.assertFalse(out_dir.exists())

        _write_g10_verdict(results_dir, "failed")
        with self.assertRaises(GateNotPassedError):
            build_finetune_dataset(
                corpus_examples=examples,
                out_dir=out_dir,
                results_dir=results_dir,
            )
        self.assertFalse(out_dir.exists())

    def test_require_gate_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            build_finetune_dataset(
                corpus_examples=[],
                out_dir=self.root / "out",
                require_gate=1,  # type: ignore[arg-type]
            )

    def test_allowed_when_g10_passed_or_require_gate_false(self) -> None:
        results_dir = self.root / "results_passed"
        _write_g10_verdict(results_dir, "passed")
        out_a = self.root / "out_passed"
        summary_a = build_finetune_dataset(
            corpus_examples=[_make_corpus_example(0, "doc-1"), _make_corpus_example(1, "doc-2")],
            out_dir=out_a,
            results_dir=results_dir,
        )
        self.assertIsInstance(summary_a, SplitSummary)
        self.assertTrue((out_a / "train.jsonl").is_file())
        self.assertTrue((out_a / "eval.jsonl").is_file())
        self.assertTrue((out_a / "manifest.json").is_file())

        out_b = self.root / "out_no_gate"
        summary_b = build_finetune_dataset(
            corpus_examples=[_make_corpus_example(0, "doc-1"), _make_corpus_example(1, "doc-2")],
            out_dir=out_b,
            results_dir=self.root / "nonexistent_results",
            require_gate=False,
        )
        self.assertEqual(summary_a, summary_b)

    def test_zero_document_overlap_and_shared_doc_same_split_and_rejects_excluded(self) -> None:
        db_path = self.root / "editlog.sqlite"
        out_dir = self.root / "dataset"
        corpus = [
            _make_corpus_example(0, "doc-00"),
            _make_corpus_example(1, "doc-01"),
            _make_corpus_example(2, "doc-02"),
            _make_corpus_example(3, "doc-03"),
            _make_corpus_example(4, "doc-04"),
        ]
        with EditLogStore(db_path) as store:
            id_accept = store.append(_make_edit_entry(10, "accept"))
            id_reject_1 = store.append(_make_edit_entry(11, "reject"))
            id_edit = store.append(_make_edit_entry(12, "edit"))
            id_reject_2 = store.append(_make_edit_entry(13, "reject"))
            id_edit_new_doc = store.append(_make_edit_entry(14, "edit"))

            entry_docs = {
                id_accept: "doc-00",
                id_reject_1: "doc-01",
                id_edit: "doc-02",
                id_reject_2: "doc-03",
                id_edit_new_doc: "doc-05",
            }

            summary = build_finetune_dataset(
                corpus_examples=corpus,
                out_dir=out_dir,
                edit_log_store=store,
                entry_document_ids=entry_docs,
                eval_fraction=0.33,
                seed=11,
                require_gate=False,
            )

        train_rows = _read_jsonl(out_dir / "train.jsonl")
        eval_rows = _read_jsonl(out_dir / "eval.jsonl")

        train_docs = {r["document_id"] for r in train_rows}
        eval_docs = {r["document_id"] for r in eval_rows}
        self.assertEqual(train_docs & eval_docs, set())
        self.assertEqual(tuple(sorted(train_docs)), summary.train_documents)
        self.assertEqual(tuple(sorted(eval_docs)), summary.eval_documents)

        # Shared document IDs between corpus and edit_log must land in the same split
        all_rows = train_rows + eval_rows
        by_doc_splits: dict[str, set[str]] = {}
        for row in all_rows:
            by_doc_splits.setdefault(row["document_id"], set()).add(row["split"])
        for doc_id, split_set in by_doc_splits.items():
            self.assertEqual(len(split_set), 1, f"document {doc_id} leaked across splits")

        # Counts match
        self.assertEqual(summary.excluded_rejects, 2)
        self.assertEqual(
            summary.train_corpus_count + summary.eval_corpus_count,
            len(corpus),
        )
        self.assertEqual(
            summary.train_edit_log_count + summary.eval_edit_log_count,
            3,
        )
        self.assertEqual(
            len(train_rows),
            summary.train_corpus_count + summary.train_edit_log_count,
        )
        self.assertEqual(
            len(eval_rows),
            summary.eval_corpus_count + summary.eval_edit_log_count,
        )

        # Rejected candidates strictly absent from both JSONL files
        combined_text = (out_dir / "train.jsonl").read_text(encoding="utf-8") + (
            out_dir / "eval.jsonl"
        ).read_text(encoding="utf-8")
        self.assertNotIn("synthetic-edit-candidate-11", combined_text)
        self.assertNotIn("synthetic-edit-candidate-13", combined_text)
        self.assertNotIn("synthetic-edit-final-11", combined_text)
        self.assertNotIn("synthetic-edit-final-13", combined_text)

        # Sources are tagged accurately
        sources = {r["source"] for r in all_rows}
        self.assertEqual(sources, {SOURCE_CORPUS, SOURCE_EDIT_LOG})

    def test_entry_document_ids_callable_and_missing_raises(self) -> None:
        db_path = self.root / "editlog_callable.sqlite"
        with EditLogStore(db_path) as store:
            store.append(_make_edit_entry(1, "accept"))
            store.append(_make_edit_entry(2, "edit"))

            # Missing entry_document_ids raises ValueError and writes nothing
            out_missing = self.root / "out_missing_doc_id"
            with self.assertRaises(ValueError):
                build_finetune_dataset(
                    corpus_examples=[],
                    out_dir=out_missing,
                    edit_log_store=store,
                    entry_document_ids=None,
                    require_gate=False,
                )
            self.assertFalse(out_missing.exists())

            # Empty document_id from callable raises ValueError
            with self.assertRaises(ValueError):
                build_finetune_dataset(
                    corpus_examples=[],
                    out_dir=out_missing,
                    edit_log_store=store,
                    entry_document_ids=lambda pair: "" if pair.entry_id == 2 else "doc-1",
                    require_gate=False,
                )
            self.assertFalse(out_missing.exists())

            # Valid callable works
            out_ok = self.root / "out_callable_ok"
            summary = build_finetune_dataset(
                corpus_examples=[],
                out_dir=out_ok,
                edit_log_store=store,
                entry_document_ids=lambda pair: f"doc-{pair.entry_id}",
                eval_fraction=0.5,
                seed=3,
                require_gate=False,
            )
            self.assertEqual(summary.train_edit_log_count + summary.eval_edit_log_count, 2)

    def test_deterministic_content_and_sha256_and_0600_and_no_text_in_manifest(self) -> None:
        db_path = self.root / "det.sqlite"
        with EditLogStore(db_path) as store:
            eid = store.append(_make_edit_entry(99, "edit"))
            store.append(_make_edit_entry(100, "reject"))

            corpus = [
                _make_corpus_example(0, "doc-a"),
                _make_corpus_example(1, "doc-b"),
                _make_corpus_example(2, "doc-c"),
                _make_corpus_example(3, "doc-d"),
                _make_corpus_example(4, "doc-e"),
            ]

            out1 = self.root / "run1"
            out2 = self.root / "run2"
            old_umask = os.umask(0)
            try:
                s1 = build_finetune_dataset(
                    corpus_examples=corpus,
                    out_dir=out1,
                    edit_log_store=store,
                    entry_document_ids={eid: "doc-a"},
                    eval_fraction=0.2,
                    seed=123,
                    require_gate=False,
                )
                # Second run passes a single-use generator to prove streaming support
                s2 = build_finetune_dataset(
                    corpus_examples=(ex for ex in corpus),
                    out_dir=out2,
                    edit_log_store=store,
                    entry_document_ids={eid: "doc-a"},
                    eval_fraction=0.2,
                    seed=123,
                    require_gate=False,
                )
            finally:
                os.umask(old_umask)

        self.assertEqual(s1, s2)
        for name in ("train.jsonl", "eval.jsonl", "manifest.json"):
            p1 = out1 / name
            p2 = out2 / name
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            self.assertEqual(stat.S_IMODE(os.stat(p1).st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(os.stat(p2).st_mode), 0o600)

        self.assertEqual(
            s1.train_sha256,
            hashlib.sha256((out1 / "train.jsonl").read_bytes()).hexdigest(),
        )
        self.assertEqual(
            s1.eval_sha256,
            hashlib.sha256((out1 / "eval.jsonl").read_bytes()).hexdigest(),
        )

        manifest_raw = (out1 / "manifest.json").read_text(encoding="utf-8")
        manifest = json.loads(manifest_raw)
        self.assertEqual(manifest, s1.to_dict())
        for needle in (
            "synthetic-corpus-prompt",
            "synthetic-corpus-completion",
            "synthetic-edit-original",
            "synthetic-edit-candidate",
            "synthetic-edit-final",
        ):
            self.assertNotIn(needle, manifest_raw)

    def test_dataset_record_to_dict(self) -> None:
        rec = DatasetRecord(
            split=SPLIT_TRAIN,
            source=SOURCE_CORPUS,
            document_id="doc-1",
            genre="g",
            section_type="s",
            move="m",
            prompt="p",
            completion="c",
            metadata={"source_id": "s1"},
        )
        self.assertEqual(
            rec.to_dict(),
            {
                "split": SPLIT_TRAIN,
                "source": SOURCE_CORPUS,
                "document_id": "doc-1",
                "genre": "g",
                "section_type": "s",
                "move": "m",
                "prompt": "p",
                "completion": "c",
                "metadata": {"source_id": "s1"},
            },
        )


if __name__ == "__main__":
    unittest.main()
