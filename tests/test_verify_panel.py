import dataclasses
import json
import re
import tempfile
import unittest
from pathlib import Path

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    EntailmentResult,
)
from analysis.register_profile import StyleSample, build_genre_profile
import service.verify_panel as panel_module
from service.move_check import LAYER_PROVISIONAL, MovePrediction
from service.proposal_filter import filter_candidates
from service.proposal_rerank import rerank_filtered
from service.verify_panel import AXIS_ORDER, AxisEntry, VerificationPanel, build_panel

ORIGINAL = "The rig weighs 5 kg and costs 1,200 [docs](https://ex.org/a) [@smith2020]."


class PanelShapeTest(unittest.TestCase):
    def test_six_entries_in_architecture_order(self):
        panel = build_panel(ORIGINAL, ORIGINAL)
        self.assertEqual(tuple(entry.axis for entry in panel.axes), AXIS_ORDER)
        self.assertEqual(
            AXIS_ORDER,
            ("Move preserved", "Meaning preserved", "Support preserved",
             "Register fit", "Grammar", "Length delta"),
        )

    def test_entries_are_frozen_dataclasses_with_to_dict(self):
        panel = build_panel(ORIGINAL, ORIGINAL)
        for entry in panel.axes:
            self.assertTrue(dataclasses.is_dataclass(entry))
            self.assertIsInstance(entry, AxisEntry)
            self.assertIsInstance(entry.to_dict(), dict)
            with self.assertRaises(dataclasses.FrozenInstanceError):
                entry.status = "changed"

    def test_panel_to_dict_is_json_serialisable(self):
        panel = build_panel(ORIGINAL, "The rig weighs 6 kg and costs 1,200.")
        text = json.dumps(panel.to_dict(), sort_keys=True)
        reloaded = json.loads(text)
        self.assertEqual([a["axis"] for a in reloaded["axes"]], list(AXIS_ORDER))
        self.assertEqual(reloaded["methods"], [panel_module.METHODS_DOC])

    def test_no_ranking_or_combining_attributes(self):
        forbidden = re.compile(r"score|total|overall|rank|mean|aggregate", re.I)
        panel = build_panel(ORIGINAL, ORIGINAL)
        for obj in (panel, *panel.axes):
            for name in dir(obj):
                if name.startswith("__"):
                    continue
                self.assertIsNone(forbidden.search(name), f"{type(obj).__name__}.{name}")
            for key in obj.to_dict():
                self.assertIsNone(forbidden.search(key), key)


class SupportAxisTest(unittest.TestCase):
    def test_altered_number_reports_missing_and_added_tokens(self):
        panel = build_panel("It weighs 5 kg.", "It weighs 6 kg.")
        entry = panel.entry("Support preserved")
        self.assertEqual(entry.status, "ok")
        self.assertIs(entry.value["preserved"], False)
        self.assertEqual(entry.value["missing"], {"num:5 kg": 1})
        self.assertEqual(entry.value["added"], {"num:6 kg": 1})
        self.assertEqual(entry.confidence, "deterministic-literal")

    def test_identical_text_preserves_support_and_zero_length_delta(self):
        panel = build_panel(ORIGINAL, ORIGINAL)
        support = panel.entry("Support preserved")
        self.assertIs(support.value["preserved"], True)
        self.assertEqual((support.value["missing"], support.value["added"]), ({}, {}))
        length = panel.entry("Length delta")
        self.assertEqual(length.status, "ok")
        self.assertEqual(
            (length.value["word_delta"], length.value["char_delta"]), (0, 0))
        self.assertEqual((length.value["word_ratio"], length.value["char_ratio"]),
                         (1.0, 1.0))
        self.assertEqual(length.confidence, "deterministic")

    def test_support_entry_records_the_still_entailed_residual(self):
        entry = build_panel("5 kg", "5 kg").entry("Support preserved")
        self.assertIn("still entailed", entry.note)


class UnavailableAxisTest(unittest.TestCase):
    def test_unimplemented_axes_are_present_but_unavailable(self):
        panel = build_panel(ORIGINAL, ORIGINAL)
        unavailable = [e.axis for e in panel.axes if e.status == "not_available"]
        self.assertEqual(unavailable,
                         ["Move preserved", "Meaning preserved", "Register fit", "Grammar"])
        for entry in panel.axes:
            if entry.axis in unavailable:
                self.assertIsNone(entry.value)
                self.assertIsNone(entry.confidence)

    def test_unknown_axis_lookup_fails_loudly(self):
        panel = build_panel(ORIGINAL, ORIGINAL)
        with self.assertRaises(KeyError):
            panel.entry("Aggregate quality")


class MethodLinkTest(unittest.TestCase):
    def test_every_entry_has_a_method_link(self):
        panel = build_panel(ORIGINAL, ORIGINAL)
        for entry in panel.axes:
            self.assertEqual(entry.method_link,
                             "docs/architecture.md#59-proposals-and-verification")

    def test_panel_lists_the_llm_not_final_judge_method_doc(self):
        panel = build_panel(ORIGINAL, ORIGINAL)
        self.assertIn("docs/methods/llm-not-final-judge.md", panel.methods)

    def test_panel_is_reusable_and_inputs_do_not_leak_into_values(self):
        panel = build_panel("one two", "one two three")
        self.assertIsInstance(panel, VerificationPanel)
        self.assertEqual(tuple(entry.axis for entry in panel.axes), AXIS_ORDER)
        self.assertNotIn("one two", json.dumps(panel.to_dict()))


def _write_passed_gates(results_dir: Path, *gates: str) -> None:
    for gate in gates:
        (results_dir / f"{gate}.md").write_text(
            f"# {gate}\n\n## Verdict\n\npassed (synthetic test fixture)\n",
            encoding="utf-8",
        )


def _synthetic_register_profile():
    samples = [
        StyleSample("doc-1", "report", "claim", "sentence", (1.0, 0.0, 0.0)),
        StyleSample("doc-2", "report", "claim", "sentence", (0.95, 0.31, 0.0)),
        StyleSample("doc-3", "report", "claim", "sentence", (0.90, -0.43, 0.0)),
    ]
    return build_genre_profile(samples, genre="report", level="sentence", min_support=3)


class BuildPanelAxisEntriesTest(unittest.TestCase):
    def _sample_entry(self, axis: str) -> AxisEntry:
        return AxisEntry(
            axis=axis,
            status="ok",
            value={"synthetic": True},
            confidence="0.9000",
            method_link=panel_module.ARCHITECTURE_ANCHOR,
            implementation="service/test_stub.py",
            note="synthetic test entry",
        )

    def test_axis_entries_places_optional_axes_in_table_order(self):
        meaning = self._sample_entry("Meaning preserved")
        grammar = self._sample_entry("Grammar")
        panel = build_panel(
            ORIGINAL,
            ORIGINAL,
            axis_entries={"Grammar": grammar, "Meaning preserved": meaning},
        )
        self.assertEqual(tuple(e.axis for e in panel.axes), AXIS_ORDER)
        self.assertEqual(panel.methods, (panel_module.METHODS_DOC,))
        self.assertEqual(panel.entry("Meaning preserved"), meaning)
        self.assertEqual(panel.entry("Grammar"), grammar)
        self.assertEqual(panel.entry("Support preserved").status, "ok")
        self.assertEqual(panel.entry("Length delta").status, "ok")
        self.assertEqual(panel.entry("Move preserved").status, "not_available")
        self.assertIsNone(panel.entry("Move preserved").value)
        self.assertEqual(panel.entry("Register fit").status, "not_available")
        self.assertIsNone(panel.entry("Register fit").value)

    def test_axis_entries_rejects_non_mapping(self):
        for bad in ([], [("Grammar", self._sample_entry("Grammar"))], "Grammar", 42):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    build_panel(ORIGINAL, ORIGINAL, axis_entries=bad)

    def test_axis_entries_rejects_unknown_axis_and_deterministic_overrides(self):
        for bad_axis in ("Aggregate quality", "Support preserved", "Length delta"):
            with self.subTest(bad_axis=bad_axis):
                entry = self._sample_entry(bad_axis)
                with self.assertRaises(ValueError):
                    build_panel(ORIGINAL, ORIGINAL, axis_entries={bad_axis: entry})

    def test_axis_entries_rejects_non_axis_entry_value(self):
        with self.assertRaises(TypeError):
            build_panel(ORIGINAL, ORIGINAL, axis_entries={"Grammar": {"status": "ok"}})

    def test_axis_entries_rejects_mismatched_entry_axis(self):
        wrong = self._sample_entry("Grammar")
        with self.assertRaises(ValueError):
            build_panel(ORIGINAL, ORIGINAL, axis_entries={"Move preserved": wrong})


class BuildFullPanelTest(unittest.TestCase):
    def _make_all_axis_kwargs(self, calls: dict[str, int]):
        def fake_move(candidate: str) -> MovePrediction:
            calls["move"] += 1
            return MovePrediction(
                move="claim",
                confidence=0.91,
                layer=LAYER_PROVISIONAL,
                source="fake-fast",
            )

        def fake_entailment(premise: str, hypothesis: str) -> EntailmentResult:
            calls["meaning"] += 1
            return EntailmentResult(
                label=LABEL_ENTAILS,
                entailment_prob=0.92,
                neutral_prob=0.06,
                contradiction_prob=0.02,
                rationale="synthetic entailment",
            )

        def fake_grammar(candidate: str) -> str:
            calls["grammar"] += 1
            return candidate

        profile = _synthetic_register_profile()
        return {
            "move_kwargs": {
                "intended_move": "claim",
                "classifier_fn": fake_move,
            },
            "meaning_kwargs": {
                "entailment_fn": fake_entailment,
            },
            "register_kwargs": {
                "profile": profile,
                "level": "sentence",
                "move": "claim",
                "original_vector": (0.7, 0.7, 0.0),
                "candidate_vector": (0.98, 0.15, 0.0),
            },
            "grammar_kwargs": {
                "corrector_fn": fake_grammar,
                "model_id": "fake-gec",
            },
        }

    def test_default_require_gate_keeps_four_axes_unavailable_without_calling_hooks(self):
        calls = {"move": 0, "meaning": 0, "grammar": 0}
        kwargs = self._make_all_axis_kwargs(calls)
        panel = panel_module.build_full_panel(ORIGINAL, ORIGINAL, **kwargs)

        self.assertEqual(tuple(e.axis for e in panel.axes), AXIS_ORDER)
        self.assertEqual(panel.entry("Support preserved").status, "ok")
        self.assertEqual(panel.entry("Length delta").status, "ok")
        for axis in ("Move preserved", "Meaning preserved", "Register fit", "Grammar"):
            entry = panel.entry(axis)
            self.assertEqual(entry.status, "not_available", axis)
            self.assertIsNone(entry.value, axis)
            self.assertIsNone(entry.confidence, axis)
        self.assertEqual(calls, {"move": 0, "meaning": 0, "grammar": 0})

    def test_passed_gates_results_dir_enables_all_six_axes(self):
        calls = {"move": 0, "meaning": 0, "grammar": 0}
        kwargs = self._make_all_axis_kwargs(calls)
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            _write_passed_gates(results_dir, "G-02", "G-05", "G-06", "G-08")
            panel = panel_module.build_full_panel(
                ORIGINAL,
                ORIGINAL,
                results_dir=results_dir,
                **kwargs,
            )

        self.assertEqual(tuple(e.axis for e in panel.axes), AXIS_ORDER)
        for entry in panel.axes:
            self.assertEqual(entry.status, "ok", entry.axis)
            self.assertIsInstance(entry.value, dict, entry.axis)
            self.assertIsNotNone(entry.confidence, entry.axis)
        self.assertEqual(calls, {"move": 1, "meaning": 2, "grammar": 1})

        serialized = json.loads(json.dumps(panel.to_dict(), sort_keys=True))
        self.assertEqual([a["axis"] for a in serialized["axes"]], list(AXIS_ORDER))
        self.assertEqual(serialized["methods"], [panel_module.METHODS_DOC])

        forbidden = re.compile(r"score|total|overall|rank|mean|aggregate", re.I)
        for obj in (panel, *panel.axes):
            for name in dir(obj):
                if name.startswith("__"):
                    continue
                self.assertIsNone(forbidden.search(name), f"{type(obj).__name__}.{name}")
            for key in obj.to_dict():
                self.assertIsNone(forbidden.search(key), key)

    def test_require_gate_false_enables_all_six_axes_without_gate_files(self):
        calls = {"move": 0, "meaning": 0, "grammar": 0}
        kwargs = self._make_all_axis_kwargs(calls)
        panel = panel_module.build_full_panel(
            ORIGINAL,
            ORIGINAL,
            require_gate=False,
            **kwargs,
        )
        self.assertEqual(tuple(e.axis for e in panel.axes), AXIS_ORDER)
        for entry in panel.axes:
            self.assertEqual(entry.status, "ok", entry.axis)
        self.assertEqual(calls, {"move": 1, "meaning": 2, "grammar": 1})

    def test_partial_subset_leaves_omitted_optional_axes_unavailable(self):
        calls = {"move": 0, "meaning": 0, "grammar": 0}
        kwargs = self._make_all_axis_kwargs(calls)
        panel = panel_module.build_full_panel(
            ORIGINAL,
            ORIGINAL,
            meaning_kwargs=kwargs["meaning_kwargs"],
            grammar_kwargs=kwargs["grammar_kwargs"],
            require_gate=False,
        )
        self.assertEqual(panel.entry("Meaning preserved").status, "ok")
        self.assertEqual(panel.entry("Grammar").status, "ok")
        self.assertEqual(panel.entry("Support preserved").status, "ok")
        self.assertEqual(panel.entry("Length delta").status, "ok")
        self.assertEqual(panel.entry("Move preserved").status, "not_available")
        self.assertIsNone(panel.entry("Move preserved").value)
        self.assertEqual(panel.entry("Register fit").status, "not_available")
        self.assertIsNone(panel.entry("Register fit").value)
        self.assertEqual(calls, {"move": 0, "meaning": 2, "grammar": 1})

    def test_full_panels_consumed_by_proposal_filter_and_rerank(self):
        profile = _synthetic_register_profile()
        cand_a = "Candidate A keeps 5 kg and costs 1,200."
        cand_b = "Candidate B contradicts the claim."
        cand_c = "Candidate C keeps 5 kg and costs 1,200 with better register."

        def move_for(move: str, conf: float):
            return lambda _text: MovePrediction(
                move=move, confidence=conf, layer=LAYER_PROVISIONAL, source="fake"
            )

        def entail_for(label: str, prob: float):
            if label == LABEL_ENTAILS:
                neutral, contra = round(1.0 - prob, 6), 0.0
            else:
                neutral, contra = 0.0, round(1.0 - prob, 6)
            return lambda _p, _h: EntailmentResult(
                label=label,
                entailment_prob=prob,
                neutral_prob=neutral,
                contradiction_prob=contra,
                rationale="synthetic",
            )

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            _write_passed_gates(results_dir, "G-02", "G-05", "G-06", "G-08")

            panel_a = panel_module.build_full_panel(
                ORIGINAL,
                cand_a,
                move_kwargs={"intended_move": "claim", "classifier_fn": move_for("claim", 0.75)},
                meaning_kwargs={"entailment_fn": entail_for(LABEL_ENTAILS, 0.90)},
                register_kwargs={
                    "profile": profile,
                    "level": "sentence",
                    "move": "claim",
                    "original_vector": (0.7, 0.7, 0.0),
                    "candidate_vector": (0.8, 0.6, 0.0),
                },
                grammar_kwargs={"corrector_fn": lambda text: text},
                results_dir=results_dir,
            )
            panel_b = panel_module.build_full_panel(
                ORIGINAL,
                cand_b,
                move_kwargs={"intended_move": "claim", "classifier_fn": move_for("claim", 0.99)},
                meaning_kwargs={"entailment_fn": entail_for(LABEL_CONTRADICTS, 0.10)},
                register_kwargs={
                    "profile": profile,
                    "level": "sentence",
                    "move": "claim",
                    "original_vector": (0.7, 0.7, 0.0),
                    "candidate_vector": (1.0, 0.0, 0.0),
                },
                grammar_kwargs={"corrector_fn": lambda text: text},
                results_dir=results_dir,
            )
            panel_c = panel_module.build_full_panel(
                ORIGINAL,
                cand_c,
                move_kwargs={"intended_move": "claim", "classifier_fn": move_for("claim", 0.95)},
                meaning_kwargs={"entailment_fn": entail_for(LABEL_ENTAILS, 0.95)},
                register_kwargs={
                    "profile": profile,
                    "level": "sentence",
                    "move": "claim",
                    "original_vector": (0.7, 0.7, 0.0),
                    "candidate_vector": (0.99, 0.1, 0.0),
                },
                grammar_kwargs={"corrector_fn": lambda text: text},
                results_dir=results_dir,
            )

            filtered = filter_candidates(
                [cand_a, cand_b, cand_c],
                [panel_a, panel_b, panel_c],
                threshold=0.80,
                results_dir=results_dir,
            )
            self.assertTrue(filtered.gate_active)
            self.assertEqual(filtered.hidden_count, 1)
            self.assertEqual([c.index for c in filtered.hidden], [1])
            self.assertEqual([c.index for c in filtered.visible], [0, 2])

            reranked = rerank_filtered(filtered)
            self.assertEqual([r.candidate.index for r in reranked.visible], [2, 0])
            self.assertEqual([r.rank for r in reranked.visible], [1, 2])
            self.assertEqual(reranked.hidden_count, 1)
            self.assertEqual([c.index for c in reranked.all_candidates(include_hidden=True)], [2, 0, 1])

    def test_validation_refusals(self):
        for bad_gate in (1, 0, "true", None):
            with self.subTest(bad_gate=bad_gate):
                with self.assertRaises(TypeError):
                    panel_module.build_full_panel(ORIGINAL, ORIGINAL, require_gate=bad_gate)

        for kwarg_name in ("move_kwargs", "meaning_kwargs", "register_kwargs", "grammar_kwargs"):
            with self.subTest(kwarg_name=kwarg_name):
                with self.assertRaises(TypeError):
                    panel_module.build_full_panel(ORIGINAL, ORIGINAL, **{kwarg_name: ["not", "mapping"]})

    def test_zero_optional_kwargs_matches_build_panel_and_per_axis_override_works(self):
        self.assertEqual(
            panel_module.build_full_panel(ORIGINAL, ORIGINAL),
            build_panel(ORIGINAL, ORIGINAL),
        )
        calls = {"move": 0, "meaning": 0, "grammar": 0}
        kwargs = self._make_all_axis_kwargs(calls)
        grammar_override = dict(kwargs["grammar_kwargs"], require_gate=False)
        panel = panel_module.build_full_panel(
            ORIGINAL,
            ORIGINAL,
            move_kwargs=kwargs["move_kwargs"],
            grammar_kwargs=grammar_override,
            require_gate=True,
        )
        self.assertEqual(panel.entry("Move preserved").status, "not_available")
        self.assertEqual(panel.entry("Grammar").status, "ok")
        self.assertEqual(calls, {"move": 0, "meaning": 0, "grammar": 1})


if __name__ == "__main__":
    unittest.main()
