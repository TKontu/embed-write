"""Offline unit tests for VF-05 grammar check (R313/A386).

All tests run offline with zero network calls and zero skips, using
deterministic fake ``corrector_fn`` callables, real ``VerificationPanel`` /
``AxisEntry`` (VF-07), and ``scripts/lint_no_aggregate.py`` (VF-10).
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from scripts import lint_no_aggregate
from service.grammar_check import (
    G02_GATE,
    GRAMMAR_AXIS,
    IMPLEMENTATION,
    METHOD_LINK,
    GrammarCheckResult,
    GrammarEdit,
    check_grammar,
    derive_edits,
    grammar_axis_entry,
)
from service.verify_panel import (
    ARCHITECTURE_ANCHOR,
    AxisEntry,
    VerificationPanel,
    build_panel,
)


def _apply_edits(text: str, edits: tuple[GrammarEdit, ...]) -> str:
    """Apply ordered non-overlapping GrammarEdit spans to ``text``."""
    parts: list[str] = []
    cursor = 0
    for edit in edits:
        parts.append(text[cursor : edit.start])
        parts.append(edit.replacement)
        cursor = edit.end
    parts.append(text[cursor:])
    return "".join(parts)


def _write_g02(directory: Path, verdict_line: str) -> Path:
    path = directory / f"{G02_GATE}.md"
    path.write_text(
        f"# Gate {G02_GATE}\n\n## Verdict\n\n{verdict_line}\n",
        encoding="utf-8",
    )
    return path


def _panel_with_grammar(entry: AxisEntry) -> VerificationPanel:
    base = build_panel("The rig weighs 5 kg.", "The rig weighs 5 kg.")
    axes = tuple(entry if ax.axis == GRAMMAR_AXIS else ax for ax in base.axes)
    return VerificationPanel(axes=axes, methods=base.methods)


class TestConstantsAndTypes(unittest.TestCase):
    def test_constants_match_contract(self) -> None:
        self.assertEqual(G02_GATE, "G-02")
        self.assertEqual(GRAMMAR_AXIS, "Grammar")
        self.assertEqual(IMPLEMENTATION, "service/grammar_check.py")
        self.assertEqual(METHOD_LINK, ARCHITECTURE_ANCHOR)

    def test_grammar_edit_frozen_and_to_dict(self) -> None:
        edit = GrammarEdit(
            start=4,
            end=7,
            original="are",
            replacement="is",
            rule="subject-verb-agreement",
        )
        self.assertTrue(dataclasses.is_dataclass(edit))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            edit.replacement = "was"  # type: ignore[misc]

        payload = edit.to_dict()
        self.assertEqual(
            payload,
            {
                "start": 4,
                "end": 7,
                "original": "are",
                "replacement": "is",
                "rule": "subject-verb-agreement",
            },
        )
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_grammar_edit_validation_refusals(self) -> None:
        # bool is a subclass of int and must be rejected
        for bad_start in (True, False, "0", 1.5, None):
            with self.assertRaises(TypeError):
                GrammarEdit(start=bad_start, end=2, original="ab", replacement="cd")  # type: ignore[arg-type]
        for bad_end in (True, False, "2", 2.5, None):
            with self.assertRaises(TypeError):
                GrammarEdit(start=0, end=bad_end, original="ab", replacement="cd")  # type: ignore[arg-type]

        # negative start or start > end
        with self.assertRaises(ValueError):
            GrammarEdit(start=-1, end=1, original="ab", replacement="cd")
        with self.assertRaises(ValueError):
            GrammarEdit(start=5, end=3, original="", replacement="x")

        # non-str fields
        with self.assertRaises(TypeError):
            GrammarEdit(start=0, end=1, original=123, replacement="a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GrammarEdit(start=0, end=1, original="a", replacement=123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            GrammarEdit(start=0, end=1, original="a", replacement="b", rule=123)  # type: ignore[arg-type]

        # no-op edits refused
        with self.assertRaises(ValueError):
            GrammarEdit(start=0, end=3, original="the", replacement="the")
        with self.assertRaises(ValueError):
            GrammarEdit(start=2, end=2, original="", replacement="")

        # span length mismatch with original
        with self.assertRaises(ValueError):
            GrammarEdit(start=0, end=4, original="ab", replacement="cd")


class TestDeriveEdits(unittest.TestCase):
    def test_identical_strings_produce_empty_edits(self) -> None:
        self.assertEqual(derive_edits("The sensor reads 5 V.", "The sensor reads 5 V."), ())

    def test_replace_insert_delete_reconstruct_corrected(self) -> None:
        cases = [
            ("She go to the lab.", "She goes to the lab."),
            ("The  result are clear.", "The result is clear."),
            ("Missing period", "Missing period."),
            ("Extra extra word here.", "Extra word here."),
            ("a b c", "x y z"),
        ]
        for candidate, corrected in cases:
            edits = derive_edits(candidate, corrected)
            self.assertGreaterEqual(len(edits), 1)
            prev_end = 0
            for edit in edits:
                self.assertIsInstance(edit, GrammarEdit)
                self.assertGreaterEqual(edit.start, prev_end)
                self.assertEqual(candidate[edit.start : edit.end], edit.original)
                self.assertNotEqual(edit.original, edit.replacement)
                prev_end = edit.end
            self.assertEqual(_apply_edits(candidate, edits), corrected)

    def test_derive_edits_non_str_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            derive_edits(123, "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            derive_edits("abc", None)  # type: ignore[arg-type]


class TestCheckGrammar(unittest.TestCase):
    def test_clean_candidate_string_corrector(self) -> None:
        candidate = "The model converges in 10 epochs."
        result = check_grammar(candidate, corrector_fn=lambda text: text, model_id="fake-gec-v1")

        self.assertIsInstance(result, GrammarCheckResult)
        self.assertTrue(dataclasses.is_dataclass(result))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.clean = False  # type: ignore[misc]

        self.assertEqual(result.candidate, candidate)
        self.assertEqual(result.corrected, candidate)
        self.assertTrue(result.clean)
        self.assertEqual(result.edits, ())
        self.assertEqual(result.edit_count, 0)
        self.assertEqual(result.model_id, "fake-gec-v1")

    def test_string_returning_corrector_derives_edits(self) -> None:
        candidate = "The results shows a clear trend."
        corrected = "The results show a clear trend."
        result = check_grammar(
            candidate,
            corrector_fn=lambda text: corrected,
            model_id="fake-gec-v1",
        )

        self.assertFalse(result.clean)
        self.assertEqual(result.corrected, corrected)
        self.assertGreaterEqual(result.edit_count, 1)
        self.assertEqual(result.edit_count, len(result.edits))
        self.assertEqual(_apply_edits(candidate, result.edits), corrected)

    def test_explicit_tuple_corrector_validates_and_orders_edits(self) -> None:
        candidate = "He go and she run."
        corrected = "He goes and she runs."
        # Deliberately pass edits out of order to verify deterministic sorting.
        edit_second = GrammarEdit(start=14, end=17, original="run", replacement="runs", rule="SVA")
        edit_first = GrammarEdit(start=3, end=5, original="go", replacement="goes", rule="SVA")

        result = check_grammar(
            candidate,
            corrector_fn=lambda text: (corrected, [edit_second, edit_first]),
            model_id="explicit-gec",
        )
        self.assertFalse(result.clean)
        self.assertEqual(result.edit_count, 2)
        self.assertEqual(result.edits, (edit_first, edit_second))
        self.assertEqual(_apply_edits(candidate, result.edits), corrected)

    def test_explicit_tuple_rejects_bad_spans(self) -> None:
        candidate = "The cat sat."

        # Mismatched original substring
        bad_orig = GrammarEdit(start=0, end=3, original="Dog", replacement="A")
        with self.assertRaises(ValueError):
            check_grammar(candidate, corrector_fn=lambda _: ("A cat sat.", [bad_orig]))

        # Out-of-bounds end
        oob = GrammarEdit(start=10, end=15, original="t.xxx", replacement="t.")
        with self.assertRaises(ValueError):
            check_grammar(candidate, corrector_fn=lambda _: ("The cat sat.", [oob]))

        # Overlapping spans
        overlap_a = GrammarEdit(start=0, end=5, original="The c", replacement="A c")
        overlap_b = GrammarEdit(start=4, end=7, original="cat", replacement="dog")
        with self.assertRaises(ValueError):
            check_grammar(candidate, corrector_fn=lambda _: ("A dog sat.", [overlap_a, overlap_b]))

        # Duplicate zero-width insertion at same offset
        ins_a = GrammarEdit(start=3, end=3, original="", replacement=" big")
        ins_b = GrammarEdit(start=3, end=3, original="", replacement=" red")
        with self.assertRaises(ValueError):
            check_grammar(candidate, corrector_fn=lambda _: ("The big red cat sat.", [ins_a, ins_b]))

        # Non-GrammarEdit element in edits sequence
        with self.assertRaises(TypeError):
            check_grammar(candidate, corrector_fn=lambda _: ("The cat sat.", [{"start": 0}]))  # type: ignore[list-item]

        # str passed instead of sequence of GrammarEdit
        with self.assertRaises(TypeError):
            check_grammar(candidate, corrector_fn=lambda _: ("The cat sat.", "not-a-seq"))  # type: ignore[arg-type]

        # Non-str corrected_text in tuple
        with self.assertRaises(TypeError):
            check_grammar(candidate, corrector_fn=lambda _: (123, []))  # type: ignore[arg-type]

    def test_to_dict_json_roundtrip_and_exact_keys(self) -> None:
        candidate = "This are wrong."
        corrected = "This is wrong."
        edit = GrammarEdit(start=5, end=8, original="are", replacement="is", rule="SVA")
        result = check_grammar(
            candidate,
            corrector_fn=lambda _: (corrected, [edit]),
            model_id="gec-local",
        )

        payload = result.to_dict()
        self.assertEqual(
            set(payload.keys()),
            {"clean", "edit_count", "corrected", "edits", "model_id"},
        )
        self.assertEqual(payload["clean"], False)
        self.assertEqual(payload["edit_count"], 1)
        self.assertEqual(payload["corrected"], corrected)
        self.assertEqual(payload["model_id"], "gec-local")
        self.assertEqual(payload["edits"], [edit.to_dict()])
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_input_and_return_validation_refusals(self) -> None:
        # Non-str candidate
        for bad_candidate in (None, 42, ["text"]):
            with self.assertRaises(TypeError):
                check_grammar(bad_candidate, corrector_fn=lambda s: s)  # type: ignore[arg-type]

        # Empty / whitespace candidate
        for empty_candidate in ("", "   ", "\n\t"):
            with self.assertRaises(ValueError):
                check_grammar(empty_candidate, corrector_fn=lambda s: s)

        # Non-callable corrector_fn
        with self.assertRaises(TypeError):
            check_grammar("Valid text.", corrector_fn="not-callable")  # type: ignore[arg-type]

        # Non-str model_id
        with self.assertRaises(TypeError):
            check_grammar("Valid text.", corrector_fn=lambda s: s, model_id=123)  # type: ignore[arg-type]

        # Invalid return types from corrector_fn
        for bad_return in (None, 123, ("a", [], "extra"), ["a"]):
            with self.assertRaises(TypeError):
                check_grammar("Valid text.", corrector_fn=lambda _, r=bad_return: r)  # type: ignore[arg-type]


class TestGrammarAxisEntry(unittest.TestCase):
    def test_default_gate_blocks_emission_and_never_calls_corrector_i6(self) -> None:
        called = False

        def boom(text: str) -> str:
            nonlocal called
            called = True
            return text

        entry = grammar_axis_entry("The rig weighs 5 kg.", corrector_fn=boom)
        self.assertFalse(called)
        self.assertIsInstance(entry, AxisEntry)
        self.assertEqual(entry.axis, GRAMMAR_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertEqual(entry.note, "gate G-02 not passed (I6)")

    def test_missing_or_failed_gate_in_temp_dir_blocks_emission(self) -> None:
        called = False

        def boom(text: str) -> str:
            nonlocal called
            called = True
            return text

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            entry_missing = grammar_axis_entry(
                "The rig weighs 5 kg.",
                corrector_fn=boom,
                results_dir=tmp_path,
            )
            self.assertFalse(called)
            self.assertEqual(entry_missing.status, "not_available")
            self.assertEqual(entry_missing.note, "gate G-02 not passed (I6)")

            _write_g02(tmp_path, "failed — precision below threshold")
            entry_failed = grammar_axis_entry(
                "The rig weighs 5 kg.",
                corrector_fn=boom,
                results_dir=tmp_path,
            )
            self.assertFalse(called)
            self.assertEqual(entry_failed.status, "not_available")
            self.assertEqual(entry_failed.note, "gate G-02 not passed (I6)")

    def test_gate_passed_in_temp_dir_emits_ok_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_g02(tmp_path, "passed — grammar checker validated")
            entry = grammar_axis_entry(
                "The rigs weighs 5 kg.",
                corrector_fn=lambda _: "The rigs weigh 5 kg.",
                model_id="local-gec",
                results_dir=tmp_path,
            )

        self.assertEqual(entry.axis, GRAMMAR_AXIS)
        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.confidence, "model-correction")
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertIsInstance(entry.value, dict)
        assert entry.value is not None
        self.assertFalse(entry.value["clean"])
        self.assertEqual(entry.value["edit_count"], 1)
        self.assertEqual(entry.value["corrected"], "The rigs weigh 5 kg.")
        self.assertEqual(entry.value["model_id"], "local-gec")

    def test_require_gate_false_emits_ok_without_passed_gate(self) -> None:
        entry = grammar_axis_entry(
            "The rig weighs 5 kg.",
            corrector_fn=lambda text: text,
            require_gate=False,
        )
        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.confidence, "model-correction")
        assert entry.value is not None
        self.assertTrue(entry.value["clean"])
        self.assertEqual(entry.value["edit_count"], 0)

    def test_none_corrector_returns_not_available(self) -> None:
        entry = grammar_axis_entry(
            "The rig weighs 5 kg.",
            corrector_fn=None,
            require_gate=False,
        )
        self.assertEqual(entry.axis, GRAMMAR_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertIn("grammar", entry.note.lower())

    def test_require_gate_non_bool_raises_type_error(self) -> None:
        for bad_flag in (1, 0, "true", None):
            with self.assertRaises(TypeError):
                grammar_axis_entry(
                    "The rig weighs 5 kg.",
                    corrector_fn=lambda text: text,
                    require_gate=bad_flag,  # type: ignore[arg-type]
                )


class TestInteropAndInvariants(unittest.TestCase):
    def test_interop_with_verification_panel_vf07(self) -> None:
        entry = grammar_axis_entry(
            "He go home.",
            corrector_fn=lambda _: "He goes home.",
            model_id="local-gec",
            require_gate=False,
        )
        panel = _panel_with_grammar(entry)
        retrieved = panel.entry(GRAMMAR_AXIS)
        self.assertEqual(retrieved, entry)
        self.assertEqual(retrieved.status, "ok")
        panel_dict = panel.to_dict()
        self.assertEqual(json.loads(json.dumps(panel_dict)), panel_dict)

    def test_lint_no_aggregate_clean_i8_vf10(self) -> None:
        target = Path(__file__).resolve().parent.parent / "service" / "grammar_check.py"
        source = target.read_text(encoding="utf-8")
        self.assertEqual(lint_no_aggregate.findings(source, str(target)), [])


if __name__ == "__main__":
    unittest.main()
