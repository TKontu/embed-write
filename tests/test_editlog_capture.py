"""Tests for EL-02 edit-log capture and invariant-I7 provenance enforcement."""

import os
import sqlite3
import tempfile
import unittest

from editlog import (
    CaptureResult,
    EditLogCapture,
    EditLogEntry,
    EditLogStore,
    PROVENANCES,
    PROVENANCE_EDITED,
    PROVENANCE_HUMAN,
    PROVENANCE_MACHINE,
    TrackedBlock,
    UnloggedProvenanceChangeError,
    gap_report,
    iter_negatives,
    iter_training_pairs,
    panel_to_values,
)
from service.verify_panel import build_panel


class _CountingStore(EditLogStore):
    """Subclass to verify assert_provenance_logged streams iter_entries()."""

    def __init__(self, path):
        super().__init__(path)
        self.iter_calls = 0

    def iter_entries(self):
        self.iter_calls += 1
        return super().iter_entries()


class PanelToValuesTest(unittest.TestCase):
    def test_converts_real_verification_panel(self):
        panel = build_panel(
            "Sample mass was 12.5 mg (Smith, 2024).",
            "The sample mass measured 12.5 mg (Smith, 2024).",
        )
        values = panel_to_values(panel)
        self.assertIsInstance(values, dict)
        self.assertIn("axes", values)
        self.assertIn("methods", values)
        self.assertEqual(len(values["axes"]), 6)
        self.assertEqual(values["axes"][2]["axis"], "Support preserved")
        self.assertTrue(values["axes"][2]["value"]["preserved"])
        self.assertEqual(values["axes"][5]["axis"], "Length delta")
        self.assertEqual(values["methods"], ["docs/methods/llm-not-final-judge.md"])

    def test_accepts_plain_mapping_and_defensively_copies(self):
        src = {"support": {"preserved": True, "missing": {}}, "counts": [1, 2]}
        values = panel_to_values(src)
        self.assertEqual(values, src)
        src["counts"].append(3)
        self.assertEqual(values["counts"], [1, 2])

    def test_rejects_invalid_types_and_non_json_values(self):
        for bad_type in (None, "panel", 42, ["a", "b"]):
            with self.assertRaises(TypeError):
                panel_to_values(bad_type)

        for bad_mapping in (
            {1: "non-string-key"},
            {"nested": {2: "non-string-key"}},
            {"ratio": float("nan")},
            {"ratio": float("inf")},
            {"obj": object()},
        ):
            with self.assertRaises(ValueError):
                panel_to_values(bad_mapping)


class EditLogCaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "edit_log.sqlite")
        self.store = _CountingStore(self.db_path)
        self._tick = 0
        self.capture = EditLogCapture(self.store, clock=self._next_ts)
        self.panel = build_panel(
            "Original text with 5.0 ml.",
            "Candidate text with 5.0 ml.",
        )

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _next_ts(self):
        self._tick += 1
        return f"2026-12-15T10:00:{self._tick:02d}Z"

    def test_provenance_constants(self):
        self.assertEqual(PROVENANCE_HUMAN, "human")
        self.assertEqual(PROVENANCE_MACHINE, "machine")
        self.assertEqual(PROVENANCE_EDITED, "edited")
        self.assertEqual(PROVENANCES, frozenset({"human", "machine", "edited"}))

    def test_capture_accept_exact(self):
        res = self.capture.capture_accept(
            "blk-1",
            genre="assessment",
            section_type="methods",
            move="describe-sample",
            original_text="Original text with 5.0 ml.",
            candidate="Candidate text with 5.0 ml.",
            generation_run_id="run-001",
            panel_values=self.panel,
        )
        self.assertIsInstance(res, CaptureResult)
        self.assertEqual(res.entry.action, "accept")
        self.assertEqual(res.entry.final_text, "Candidate text with 5.0 ml.")
        self.assertEqual(res.entry.timestamp, "2026-12-15T10:00:01Z")
        self.assertIsNotNone(res.block)
        self.assertEqual(res.block.block_id, "blk-1")
        self.assertEqual(res.block.provenance, PROVENANCE_MACHINE)
        self.assertEqual(res.block.text, "Candidate text with 5.0 ml.")
        self.assertEqual(self.capture.get_block("blk-1"), res.block)
        self.assertEqual(self.store.get(res.entry_id), res.entry)

        pairs = list(iter_training_pairs(self.store))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].action, "accept")
        self.assertEqual(pairs[0].before, "Candidate text with 5.0 ml.")
        self.assertEqual(pairs[0].after, "Candidate text with 5.0 ml.")

    def test_capture_accept_with_same_final_text_is_accept(self):
        res = self.capture.capture_accept(
            "blk-same",
            genre="assessment",
            section_type="methods",
            move="describe-sample",
            original_text="Original text.",
            candidate="Candidate text.",
            final_text="Candidate text.",
            generation_run_id="run-002",
            panel_values={"axis": "ok"},
        )
        self.assertEqual(res.entry.action, "accept")
        self.assertEqual(res.block.provenance, PROVENANCE_MACHINE)

    def test_capture_accept_with_modified_final_text_is_edit(self):
        res = self.capture.capture_accept(
            "blk-2",
            genre="assessment",
            section_type="results",
            move="report-finding",
            original_text="Original text with 5.0 ml.",
            candidate="Candidate text with 5.0 ml.",
            final_text="Expert-edited text with 5.0 ml.",
            generation_run_id="run-003",
            panel_values=self.panel,
        )
        self.assertEqual(res.entry.action, "edit")
        self.assertEqual(res.entry.final_text, "Expert-edited text with 5.0 ml.")
        self.assertEqual(res.block.provenance, PROVENANCE_EDITED)
        self.assertEqual(res.block.text, "Expert-edited text with 5.0 ml.")

        pairs = list(iter_training_pairs(self.store))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].action, "edit")
        self.assertEqual(pairs[0].before, "Candidate text with 5.0 ml.")
        self.assertEqual(pairs[0].after, "Expert-edited text with 5.0 ml.")

    def test_capture_reject_logs_negative_and_returns_no_block(self):
        res = self.capture.capture_reject(
            genre="assessment",
            section_type="discussion",
            move="state-limitation",
            original_text="Original limitation sentence.",
            candidate="Unwanted candidate sentence.",
            generation_run_id="run-004",
            panel_values=self.panel,
        )
        self.assertEqual(res.entry.action, "reject")
        self.assertEqual(res.entry.final_text, "Original limitation sentence.")
        self.assertIsNone(res.block)
        self.assertEqual(self.store.get(res.entry_id), res.entry)

        self.assertEqual(list(iter_training_pairs(self.store)), [])
        negatives = list(iter_negatives(self.store))
        self.assertEqual(len(negatives), 1)
        self.assertEqual(negatives[0].rejected, "Unwanted candidate sentence.")
        self.assertEqual(negatives[0].original_text, "Original limitation sentence.")

    def test_capture_manual_edit_transitions_machine_to_edited_and_logs_subsequent_edits(self):
        accepted = self.capture.capture_accept(
            "blk-3",
            genre="assessment",
            section_type="methods",
            move="describe-sample",
            original_text="Orig.",
            candidate="Machine text.",
            generation_run_id="run-005",
            panel_values={"support": True},
        )
        self.assertEqual(accepted.block.provenance, PROVENANCE_MACHINE)

        # No-op edit writes nothing and preserves machine provenance.
        noop = self.capture.capture_manual_edit("blk-3", "Machine text.")
        self.assertIsNone(noop)
        self.assertEqual(self.store.count(), 1)
        self.assertEqual(self.capture.get_block("blk-3").provenance, PROVENANCE_MACHINE)

        # First manual edit transitions machine -> edited and appends edit entry.
        edit1 = self.capture.capture_manual_edit("blk-3", "Expert text v1.")
        self.assertIsNotNone(edit1)
        self.assertEqual(edit1.entry.action, "edit")
        self.assertEqual(edit1.entry.candidate, "Machine text.")
        self.assertEqual(edit1.entry.final_text, "Expert text v1.")
        self.assertEqual(edit1.block.provenance, PROVENANCE_EDITED)
        self.assertEqual(edit1.block.text, "Expert text v1.")
        self.assertEqual(self.store.count(), 2)

        # Subsequent manual edit on already-edited block also logs an edit entry.
        edit2 = self.capture.capture_manual_edit("blk-3", "Expert text v2.")
        self.assertIsNotNone(edit2)
        self.assertEqual(edit2.entry.action, "edit")
        self.assertEqual(edit2.entry.candidate, "Machine text.")
        self.assertEqual(edit2.entry.final_text, "Expert text v2.")
        self.assertEqual(edit2.block.provenance, PROVENANCE_EDITED)
        self.assertEqual(self.store.count(), 3)

        # Gap report consumes entries written by capture.
        report = gap_report(self.store)
        self.assertEqual(len(report.moves), 1)
        self.assertEqual(report.moves[0].accept, 1)
        self.assertEqual(report.moves[0].edit, 2)

    def test_manual_edit_on_untracked_or_human_block_writes_nothing(self):
        self.assertIsNone(self.capture.capture_manual_edit("unknown-block", "New text."))
        self.assertEqual(self.store.count(), 0)

        human_block = TrackedBlock(
            block_id="blk-human",
            text="Written by expert.",
            provenance=PROVENANCE_HUMAN,
            genre="assessment",
            section_type="intro",
            move="frame-topic",
            original_text="Written by expert.",
            candidate="",
            generation_run_id="",
            panel_values={},
        )
        self.capture.register_block(human_block)
        self.assertIsNone(self.capture.capture_manual_edit("blk-human", "Edited by expert."))
        self.assertEqual(self.store.count(), 0)

    def test_register_preexisting_machine_block_then_manual_edit(self):
        draft_block = TrackedBlock(
            block_id="draft-blk-1",
            text="Assembled machine paragraph.",
            provenance=PROVENANCE_MACHINE,
            genre="assessment",
            section_type="results",
            move="present-data",
            original_text="",
            candidate="Assembled machine paragraph.",
            generation_run_id="draft-run-9",
            panel_values={"grounding": "ok"},
        )
        self.capture.register_block(draft_block)
        self.assertEqual(self.capture.get_block("draft-blk-1"), draft_block)

        res = self.capture.capture_manual_edit("draft-blk-1", "Revised draft paragraph.")
        self.assertIsNotNone(res)
        self.assertEqual(res.entry.action, "edit")
        self.assertEqual(res.entry.generation_run_id, "draft-run-9")
        self.assertEqual(res.entry.candidate, "Assembled machine paragraph.")
        self.assertEqual(res.entry.final_text, "Revised draft paragraph.")
        self.assertEqual(res.block.provenance, PROVENANCE_EDITED)

    def test_invariant_i7_unlogged_provenance_or_text_change_or_delete_fails(self):
        accepted = self.capture.capture_accept(
            "blk-i7-a",
            genre="assessment",
            section_type="methods",
            move="describe-sample",
            original_text="Orig A.",
            candidate="Machine A.",
            generation_run_id="run-i7-a",
            panel_values={"axis": 1},
        )
        accepted_b = self.capture.capture_accept(
            "blk-i7-b",
            genre="assessment",
            section_type="methods",
            move="describe-sample",
            original_text="Orig B.",
            candidate="Machine B.",
            generation_run_id="run-i7-b",
            panel_values={"axis": 2},
        )
        before = [accepted.block, accepted_b.block]

        # 1. Unchanged machine blocks pass without even needing an edit entry.
        self.capture.assert_provenance_logged(before, before)

        # 2. Provenance flipped machine -> edited without logging fails naming block_id.
        flipped = TrackedBlock(
            block_id="blk-i7-a",
            text="Machine A.",
            provenance=PROVENANCE_EDITED,
            genre="assessment",
            section_type="methods",
            move="describe-sample",
            original_text="Orig A.",
            candidate="Machine A.",
            generation_run_id="run-i7-a",
            panel_values={"axis": 1},
        )
        with self.assertRaises(UnloggedProvenanceChangeError) as ctx:
            self.capture.assert_provenance_logged(before, [flipped, accepted_b.block])
        self.assertIn("blk-i7-a", str(ctx.exception))

        # 3. Text mutated without logging fails naming block_id.
        mutated = TrackedBlock(
            block_id="blk-i7-a",
            text="Silently altered A.",
            provenance=PROVENANCE_MACHINE,
            genre="assessment",
            section_type="methods",
            move="describe-sample",
            original_text="Orig A.",
            candidate="Machine A.",
            generation_run_id="run-i7-a",
            panel_values={"axis": 1},
        )
        with self.assertRaises(UnloggedProvenanceChangeError) as ctx:
            self.capture.assert_provenance_logged(before, [mutated, accepted_b.block])
        self.assertIn("blk-i7-a", str(ctx.exception))

        # 4. Deleted machine block without logging fails naming block_id.
        with self.assertRaises(UnloggedProvenanceChangeError) as ctx:
            self.capture.assert_provenance_logged(before, [accepted_b.block])
        self.assertIn("blk-i7-a", str(ctx.exception))

        # 5. Multiple unlogged violations are all named in one error.
        with self.assertRaises(UnloggedProvenanceChangeError) as ctx:
            self.capture.assert_provenance_logged(before, [])
        self.assertIn("blk-i7-a", str(ctx.exception))
        self.assertIn("blk-i7-b", str(ctx.exception))

        # 6. Performing the same edit through capture_manual_edit passes assert_provenance_logged.
        edit_a = self.capture.capture_manual_edit("blk-i7-a", "Logged edit A.")
        edit_b = self.capture.capture_manual_edit("blk-i7-b", "")
        calls_before = self.store.iter_calls
        self.capture.assert_provenance_logged(before, [edit_a.block])
        self.assertEqual(self.store.iter_calls, calls_before + 1)
        self.assertEqual(edit_b.entry.final_text, "")

    def test_atomicity_failed_append_does_not_mutate_tracked_block(self):
        # Failed capture_accept (bad timestamp) does not register block.
        with self.assertRaises(ValueError):
            self.capture.capture_accept(
                "blk-fail-accept",
                genre="assessment",
                section_type="methods",
                move="describe-sample",
                original_text="Orig.",
                candidate="Cand.",
                generation_run_id="run-fail",
                panel_values={},
                timestamp="not-a-timestamp",
            )
        self.assertIsNone(self.capture.get_block("blk-fail-accept"))
        self.assertEqual(self.store.count(), 0)

        # Valid accept followed by failed manual edit (invalid timestamp) preserves old block.
        accepted = self.capture.capture_accept(
            "blk-atomic",
            genre="assessment",
            section_type="methods",
            move="describe-sample",
            original_text="Orig.",
            candidate="Machine text.",
            generation_run_id="run-atomic",
            panel_values={},
        )
        with self.assertRaises(ValueError):
            self.capture.capture_manual_edit(
                "blk-atomic",
                "Unsaved text.",
                timestamp="2026-12-15T10:00:00",  # naive timestamp rejected by validate_entry
            )
        self.assertEqual(self.capture.get_block("blk-atomic"), accepted.block)
        self.assertEqual(self.store.count(), 1)

        # Closed store also leaves tracked block unchanged.
        self.store.close()
        with self.assertRaises(sqlite3.ProgrammingError):
            self.capture.capture_manual_edit("blk-atomic", "After close.")
        self.assertEqual(self.capture.get_block("blk-atomic"), accepted.block)

    def test_input_validation_refusals(self):
        with self.assertRaises(TypeError):
            EditLogCapture("not-a-store")

        with self.assertRaises(TypeError):
            EditLogCapture(self.store, clock="not-callable")

        with self.assertRaises(ValueError):
            TrackedBlock(
                block_id="",
                text="t",
                provenance=PROVENANCE_MACHINE,
                genre="g",
                section_type="s",
                move="m",
                original_text="o",
                candidate="c",
                generation_run_id="r",
                panel_values={},
            )

        with self.assertRaises(ValueError):
            TrackedBlock(
                block_id="blk-bad-prov",
                text="t",
                provenance="unknown",
                genre="g",
                section_type="s",
                move="m",
                original_text="o",
                candidate="c",
                generation_run_id="r",
                panel_values={},
            )

        with self.assertRaises(TypeError):
            self.capture.register_block({"block_id": "not-a-tracked-block"})

        with self.assertRaises(ValueError):
            self.capture.capture_accept(
                "   ",
                genre="g",
                section_type="s",
                move="m",
                original_text="o",
                candidate="c",
                generation_run_id="r",
                panel_values={},
            )

        with self.assertRaises(TypeError):
            self.capture.capture_manual_edit("blk-1", 12345)

        with self.assertRaises(TypeError):
            self.capture.capture_manual_edit(12345, "text")

    def test_default_clock_produces_valid_utc_timestamp(self):
        cap = EditLogCapture(self.store)
        res = cap.capture_reject(
            genre="assessment",
            section_type="intro",
            move="frame",
            original_text="Orig.",
            candidate="Cand.",
            generation_run_id="run-default-clock",
            panel_values={},
        )
        self.assertIsInstance(res.entry, EditLogEntry)
        self.assertTrue(res.entry.timestamp.endswith("Z"))


if __name__ == "__main__":
    unittest.main()
