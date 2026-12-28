"""Offline unit tests for VF-02 bidirectional entailment meaning-preservation check.

All tests run offline with zero network calls and zero skips, using deterministic
fake entailment_fn callables, a fake-transport loopback LLMClient wrapped with
analysis.entailment.llm_entailment_checker, temporary G-08 verdict directories,
and real VerificationPanel / proposal_filter interop.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import io
import json
from pathlib import Path
import tempfile
import unittest

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    EntailmentResult,
    llm_entailment_checker,
)
from generation.llm_client import LLMClient
from scripts import lint_no_aggregate
from service.meaning_check import (
    G08_GATE,
    IMPLEMENTATION,
    MEANING_AXIS,
    METHOD_LINK,
    BidirectionalEntailment,
    check_meaning_preservation,
    meaning_axis_entry,
)
from service.proposal_filter import (
    HIDDEN_REASON_MEANING,
    filter_candidates,
    meaning_axis_fails,
)
from service.verify_panel import (
    ARCHITECTURE_ANCHOR,
    AxisEntry,
    VerificationPanel,
    build_panel,
)


def _write_g08(directory: Path, verdict_line: str) -> Path:
    path = directory / f"{G08_GATE}.md"
    path.write_text(
        f"# Gate {G08_GATE}\n\n## Verdict\n\n{verdict_line}\n",
        encoding="utf-8",
    )
    return path


def _panel_with_meaning_axis(
    original: str,
    candidate: str,
    meaning_entry: AxisEntry,
) -> VerificationPanel:
    base = build_panel(original, candidate)
    axes = tuple(
        meaning_entry if entry.axis == MEANING_AXIS else entry for entry in base.axes
    )
    return VerificationPanel(axes=axes, methods=base.methods)


def _sequence_transport(responses: list[str], captured: list[dict]):
    it = iter(responses)

    def transport(request):
        captured.append(json.loads(request.data.decode("utf-8")))
        content = next(it)
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        return io.BytesIO(body)

    return transport


class MeaningCheckConstantsTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(G08_GATE, "G-08")
        self.assertEqual(MEANING_AXIS, "Meaning preserved")
        self.assertEqual(IMPLEMENTATION, "service/meaning_check.py")
        self.assertEqual(METHOD_LINK, ARCHITECTURE_ANCHOR)


class CheckMeaningPreservationTests(unittest.TestCase):
    def test_both_entails_preserved_and_weakest_link(self):
        calls: list[tuple[str, str]] = []
        forward = EntailmentResult(LABEL_ENTAILS, 0.92, 0.05, 0.03, "original entails candidate")
        backward = EntailmentResult(LABEL_ENTAILS, 0.84, 0.11, 0.05, "candidate entails original")

        def fake_fn(premise: str, hypothesis: str) -> EntailmentResult:
            calls.append((premise, hypothesis))
            return forward if len(calls) == 1 else backward

        res = check_meaning_preservation(
            "The bridge spans 120 meters.",
            "The span of the bridge is 120 m.",
            entailment_fn=fake_fn,
        )

        self.assertIsInstance(res, BidirectionalEntailment)
        self.assertEqual(
            calls,
            [
                ("The bridge spans 120 meters.", "The span of the bridge is 120 m."),
                ("The span of the bridge is 120 m.", "The bridge spans 120 meters."),
            ],
        )
        self.assertEqual(res.forward, forward)
        self.assertEqual(res.backward, backward)
        self.assertAlmostEqual(res.entailment, 0.84)
        self.assertTrue(res.preserved)
        self.assertFalse(res.contradicted)

        with self.assertRaises(FrozenInstanceError):
            res.preserved = False  # type: ignore[misc]

    def test_asymmetric_dropped_meaning_forward_entails_backward_neutral(self):
        forward = EntailmentResult(LABEL_ENTAILS, 0.90, 0.08, 0.02, "generalization entailed")
        backward = EntailmentResult(LABEL_NEUTRAL, 0.35, 0.60, 0.05, "dropped detail")
        results = iter([forward, backward])

        res = check_meaning_preservation(
            "The sample cooled to 4 C in 10 minutes.",
            "The sample cooled.",
            entailment_fn=lambda _p, _h: next(results),
        )

        self.assertFalse(res.preserved)
        self.assertFalse(res.contradicted)
        self.assertAlmostEqual(res.entailment, 0.35)

    def test_asymmetric_unsupported_addition_forward_neutral_backward_entails(self):
        forward = EntailmentResult(LABEL_NEUTRAL, 0.25, 0.70, 0.05, "unsupported claim added")
        backward = EntailmentResult(LABEL_ENTAILS, 0.91, 0.07, 0.02, "original still implied")
        results = iter([forward, backward])

        res = check_meaning_preservation(
            "The sample cooled.",
            "The sample cooled rapidly in liquid nitrogen.",
            entailment_fn=lambda _p, _h: next(results),
        )

        self.assertFalse(res.preserved)
        self.assertFalse(res.contradicted)
        self.assertAlmostEqual(res.entailment, 0.25)

    def test_contradiction_in_either_or_both_directions(self):
        cases = [
            (
                "forward_contradicts",
                EntailmentResult(LABEL_CONTRADICTS, 0.04, 0.06, 0.90, "contradicts"),
                EntailmentResult(LABEL_ENTAILS, 0.88, 0.08, 0.04, "entails"),
                0.04,
            ),
            (
                "backward_contradicts",
                EntailmentResult(LABEL_ENTAILS, 0.85, 0.10, 0.05, "entails"),
                EntailmentResult(LABEL_CONTRADICTS, 0.02, 0.08, 0.90, "contradicts"),
                0.02,
            ),
            (
                "both_contradict",
                EntailmentResult(LABEL_CONTRADICTS, 0.05, 0.05, 0.90, "contradicts"),
                EntailmentResult(LABEL_CONTRADICTS, 0.03, 0.07, 0.90, "contradicts"),
                0.03,
            ),
        ]
        for label, fwd, bwd, expected_min in cases:
            with self.subTest(case=label):
                results = iter([fwd, bwd])
                res = check_meaning_preservation(
                    "The valve remained closed.",
                    "The valve was opened.",
                    entailment_fn=lambda _p, _h: next(results),
                )
                self.assertFalse(res.preserved)
                self.assertTrue(res.contradicted)
                self.assertAlmostEqual(res.entailment, expected_min)

    def test_to_dict_exact_keys_and_json_roundtrip(self):
        forward = EntailmentResult(LABEL_ENTAILS, 0.95, 0.03, 0.02, "fwd ok")
        backward = EntailmentResult(LABEL_ENTAILS, 0.80, 0.15, 0.05, "bwd ok")
        results = iter([forward, backward])
        res = check_meaning_preservation(
            "Original sentence.",
            "Candidate sentence.",
            entailment_fn=lambda _p, _h: next(results),
        )

        payload = res.to_dict()
        self.assertEqual(
            set(payload.keys()),
            {
                "preserved",
                "entailment",
                "contradicted",
                "max_contradiction_prob",
                "contra_veto_triggered",
                "forward",
                "backward",
            },
        )
        expected_dir_keys = {
            "label",
            "entailment_prob",
            "neutral_prob",
            "contradiction_prob",
            "rationale",
        }
        self.assertEqual(set(payload["forward"].keys()), expected_dir_keys)  # type: ignore[union-attr]
        self.assertEqual(set(payload["backward"].keys()), expected_dir_keys)  # type: ignore[union-attr]

        roundtripped = json.loads(json.dumps(payload))
        self.assertEqual(roundtripped, payload)
        self.assertEqual(roundtripped["preserved"], True)
        self.assertAlmostEqual(roundtripped["entailment"], 0.80)
        self.assertEqual(roundtripped["contradicted"], False)
        self.assertAlmostEqual(roundtripped["max_contradiction_prob"], 0.05)
        self.assertEqual(roundtripped["contra_veto_triggered"], False)
        self.assertEqual(roundtripped["forward"]["label"], LABEL_ENTAILS)
        self.assertEqual(roundtripped["backward"]["rationale"], "bwd ok")

    def test_llm_entailment_checker_loopback_integration(self):
        captured: list[dict] = []
        responses = [
            json.dumps(
                {
                    "label": "entails",
                    "entailment_prob": 0.91,
                    "neutral_prob": 0.06,
                    "contradiction_prob": 0.03,
                    "rationale": "forward supported",
                }
            ),
            json.dumps(
                {
                    "label": "entails",
                    "entailment_prob": 0.87,
                    "neutral_prob": 0.09,
                    "contradiction_prob": 0.04,
                    "rationale": "backward supported",
                }
            ),
        ]
        client = LLMClient(
            "http://127.0.0.1:8000/v1",
            "local-nli-model",
            transport=_sequence_transport(responses, captured),
        )
        checker = llm_entailment_checker(client)

        res = check_meaning_preservation(
            "The tank holds 500 liters.",
            "Tank capacity is 500 L.",
            entailment_fn=checker,
        )

        self.assertTrue(res.preserved)
        self.assertFalse(res.contradicted)
        self.assertAlmostEqual(res.entailment, 0.87)
        self.assertEqual(len(captured), 2)
        first_prompt = captured[0]["messages"][0]["content"]
        second_prompt = captured[1]["messages"][0]["content"]
        self.assertIn("Evidence:\nThe tank holds 500 liters.", first_prompt)
        self.assertIn("Claim:\nTank capacity is 500 L.", first_prompt)
        self.assertIn("Evidence:\nTank capacity is 500 L.", second_prompt)
        self.assertIn("Claim:\nThe tank holds 500 liters.", second_prompt)


class MeaningAxisEntryAndGateTests(unittest.TestCase):
    def test_default_gate_blocks_without_calling_entailment_fn(self):
        called = False

        def should_not_run(_p: str, _h: str) -> EntailmentResult:
            nonlocal called
            called = True
            return EntailmentResult(LABEL_ENTAILS, 0.9, 0.05, 0.05)

        entry = meaning_axis_entry(
            "Original text.",
            "Candidate text.",
            entailment_fn=should_not_run,
        )

        self.assertFalse(called)
        self.assertEqual(entry.axis, MEANING_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertEqual(entry.note, "gate G-08 has not passed (I6)")

    def test_temp_dir_g08_passed_enables_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            _write_g08(results_dir, "passed — synthetic test fixture")
            results = iter(
                [
                    EntailmentResult(LABEL_ENTAILS, 0.93, 0.05, 0.02, "fwd"),
                    EntailmentResult(LABEL_ENTAILS, 0.86, 0.10, 0.04, "bwd"),
                ]
            )
            entry = meaning_axis_entry(
                "Original text.",
                "Candidate text.",
                entailment_fn=lambda _p, _h: next(results),
                results_dir=results_dir,
            )

        self.assertEqual(entry.axis, MEANING_AXIS)
        self.assertEqual(entry.status, "ok")
        self.assertIsInstance(entry.value, dict)
        self.assertTrue(entry.value["preserved"])  # type: ignore[index]
        self.assertAlmostEqual(entry.value["entailment"], 0.86)  # type: ignore[index]
        self.assertEqual(entry.confidence, "0.8600")
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertEqual(
            entry.note,
            "bidirectional entailment (original <-> candidate); G-08 gated",
        )

    def test_require_gate_false_runs_without_passed_g08(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            results = iter(
                [
                    EntailmentResult(LABEL_ENTAILS, 0.88, 0.07, 0.05),
                    EntailmentResult(LABEL_ENTAILS, 0.75, 0.20, 0.05),
                ]
            )
            entry = meaning_axis_entry(
                "Original text.",
                "Candidate text.",
                entailment_fn=lambda _p, _h: next(results),
                results_dir=results_dir,
                require_gate=False,
            )

        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.confidence, "0.7500")

    def test_entailment_fn_none_returns_not_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            _write_g08(results_dir, "passed")
            entry = meaning_axis_entry(
                "Original text.",
                "Candidate text.",
                entailment_fn=None,
                results_dir=results_dir,
            )

        self.assertEqual(entry.axis, MEANING_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertIn("entailment", entry.note.lower())


class ProposalFilterInteropTests(unittest.TestCase):
    def test_interop_with_verification_panel_and_proposal_filter(self):
        original = "The pump delivers 12 L/min."
        cand_good = "Output from the pump is 12 L/min."
        cand_border = "The pump delivers twelve liters each minute."
        cand_bad = "The pump is offline."

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            _write_g08(results_dir, "passed")

            def make_fn(fwd_p: float, bwd_p: float, lbl: str = LABEL_ENTAILS):
                it = iter(
                    [
                        EntailmentResult(lbl, fwd_p, round(1.0 - fwd_p, 4), 0.0),
                        EntailmentResult(lbl, bwd_p, round(1.0 - bwd_p, 4), 0.0),
                    ]
                )
                return lambda _p, _h: next(it)

            entry_good = meaning_axis_entry(
                original,
                cand_good,
                entailment_fn=make_fn(0.95, 0.90),
                results_dir=results_dir,
            )
            entry_border = meaning_axis_entry(
                original,
                cand_border,
                entailment_fn=make_fn(0.85, 0.80),
                results_dir=results_dir,
            )
            entry_bad = meaning_axis_entry(
                original,
                cand_bad,
                entailment_fn=make_fn(0.10, 0.15, LABEL_CONTRADICTS),
                results_dir=results_dir,
            )

            panel_good = _panel_with_meaning_axis(original, cand_good, entry_good)
            panel_border = _panel_with_meaning_axis(original, cand_border, entry_border)
            panel_bad = _panel_with_meaning_axis(original, cand_bad, entry_bad)

            self.assertFalse(meaning_axis_fails(panel_good, 0.80))
            self.assertFalse(meaning_axis_fails(panel_border, 0.80))
            self.assertTrue(meaning_axis_fails(panel_bad, 0.80))

            filtered = filter_candidates(
                [cand_good, cand_border, cand_bad],
                [panel_good, panel_border, panel_bad],
                threshold=0.80,
                results_dir=results_dir,
            )

            self.assertTrue(filtered.gate_active)
            self.assertEqual(filtered.hidden_count, 1)
            self.assertEqual([c.text for c in filtered.visible], [cand_good, cand_border])
            self.assertEqual([c.text for c in filtered.hidden], [cand_bad])
            self.assertEqual(filtered.hidden[0].reason, HIDDEN_REASON_MEANING)
            self.assertEqual(
                [c.text for c in filtered.all_candidates(include_hidden=True)],
                [cand_good, cand_border, cand_bad],
            )


class ValidationRefusalTests(unittest.TestCase):
    def test_invalid_text_arguments(self):
        ok_fn = lambda _p, _h: EntailmentResult(LABEL_ENTAILS, 0.9, 0.05, 0.05)

        for bad in (None, 123, ["text"], b"bytes"):
            with self.subTest(bad_original=bad), self.assertRaises(TypeError):
                check_meaning_preservation(bad, "valid", entailment_fn=ok_fn)  # type: ignore[arg-type]
            with self.subTest(bad_candidate=bad), self.assertRaises(TypeError):
                check_meaning_preservation("valid", bad, entailment_fn=ok_fn)  # type: ignore[arg-type]

        for empty in ("", "   ", "\n\t "):
            with self.subTest(empty_original=empty), self.assertRaises(ValueError):
                check_meaning_preservation(empty, "valid", entailment_fn=ok_fn)
            with self.subTest(empty_candidate=empty), self.assertRaises(ValueError):
                check_meaning_preservation("valid", empty, entailment_fn=ok_fn)

    def test_non_callable_entailment_fn(self):
        for bad_fn in (None, "fn", 42, {}):
            with self.subTest(entailment_fn=bad_fn), self.assertRaises(TypeError):
                check_meaning_preservation("orig", "cand", entailment_fn=bad_fn)  # type: ignore[arg-type]

    def test_non_entailment_result_return_value(self):
        with self.assertRaises(TypeError):
            check_meaning_preservation("orig", "cand", entailment_fn=lambda _p, _h: {"label": "entails"})  # type: ignore[return-value]

        second_bad = iter([EntailmentResult(LABEL_ENTAILS, 0.9, 0.05, 0.05), "not-a-result"])
        with self.assertRaises(TypeError):
            check_meaning_preservation("orig", "cand", entailment_fn=lambda _p, _h: next(second_bad))  # type: ignore[return-value]

    def test_non_bool_require_gate_refused(self):
        ok_fn = lambda _p, _h: EntailmentResult(LABEL_ENTAILS, 0.9, 0.05, 0.05)
        for bad_flag in (1, 0, "true", None):
            with self.subTest(require_gate=bad_flag), self.assertRaises(TypeError):
                meaning_axis_entry(
                    "orig",
                    "cand",
                    entailment_fn=ok_fn,
                    require_gate=bad_flag,  # type: ignore[arg-type]
                )


class ContraVetoTests(unittest.TestCase):
    def test_contra_veto_none_preserves_existing_behavior(self):
        forward = EntailmentResult(LABEL_ENTAILS, 0.85, 0.05, 0.10, "fwd")
        backward = EntailmentResult(LABEL_ENTAILS, 0.82, 0.03, 0.15, "bwd")
        results = iter([forward, backward])
        res = check_meaning_preservation(
            "Original sentence.",
            "Candidate sentence.",
            entailment_fn=lambda _p, _h: next(results),
            contra_veto=None,
        )
        self.assertTrue(res.preserved)
        self.assertFalse(res.contradicted)
        self.assertAlmostEqual(res.entailment, 0.82)
        self.assertAlmostEqual(res.max_contradiction_prob, 0.15)
        self.assertFalse(res.contra_veto_triggered)

    def test_contra_veto_triggers_when_both_entail_but_contradiction_prob_reaches_threshold(self):
        forward = EntailmentResult(LABEL_ENTAILS, 0.86, 0.04, 0.10, "fwd")
        backward = EntailmentResult(LABEL_ENTAILS, 0.84, 0.01, 0.15, "bwd")
        results = iter([forward, backward])
        res = check_meaning_preservation(
            "The dosage is 5 mg.",
            "The dosage is roughly 5 mg.",
            entailment_fn=lambda _p, _h: next(results),
            contra_veto=0.15,
        )
        self.assertTrue(res.contra_veto_triggered)
        self.assertFalse(res.preserved)
        self.assertTrue(res.contradicted)
        self.assertAlmostEqual(res.max_contradiction_prob, 0.15)
        self.assertAlmostEqual(res.entailment, 0.0)
        payload = res.to_dict()
        self.assertTrue(payload["contra_veto_triggered"])
        self.assertFalse(payload["preserved"])
        self.assertTrue(payload["contradicted"])
        self.assertAlmostEqual(payload["max_contradiction_prob"], 0.15)  # type: ignore[arg-type]

    def test_contra_veto_does_not_trigger_below_threshold(self):
        forward = EntailmentResult(LABEL_ENTAILS, 0.88, 0.08, 0.04, "fwd")
        backward = EntailmentResult(LABEL_ENTAILS, 0.85, 0.06, 0.09, "bwd")
        results = iter([forward, backward])
        res = check_meaning_preservation(
            "The dosage is 5 mg.",
            "Dosage is 5 mg.",
            entailment_fn=lambda _p, _h: next(results),
            contra_veto=0.10,
        )
        self.assertFalse(res.contra_veto_triggered)
        self.assertTrue(res.preserved)
        self.assertFalse(res.contradicted)
        self.assertAlmostEqual(res.max_contradiction_prob, 0.09)
        self.assertAlmostEqual(res.entailment, 0.85)

    def test_contra_veto_validation_rejects_invalid_values(self):
        ok_fn = lambda _p, _h: EntailmentResult(LABEL_ENTAILS, 0.9, 0.05, 0.05)
        for bad_type in (True, False, "0.2", [0.2], {}):
            with self.subTest(bad_type=bad_type), self.assertRaises(TypeError):
                check_meaning_preservation(
                    "orig", "cand", entailment_fn=ok_fn, contra_veto=bad_type  # type: ignore[arg-type]
                )
            with self.subTest(axis_bad_type=bad_type), self.assertRaises(TypeError):
                meaning_axis_entry(
                    "orig", "cand", entailment_fn=ok_fn, contra_veto=bad_type  # type: ignore[arg-type]
                )

        for bad_val in (0.0, -0.1, 1.01, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val), self.assertRaises(ValueError):
                check_meaning_preservation(
                    "orig", "cand", entailment_fn=ok_fn, contra_veto=bad_val
                )
            with self.subTest(axis_bad_val=bad_val), self.assertRaises(ValueError):
                meaning_axis_entry(
                    "orig", "cand", entailment_fn=ok_fn, contra_veto=bad_val
                )

    def test_contra_veto_axis_entry_respects_i6_gate_and_triggers_proposal_filter(self):
        called = False

        def guarded_fn(_p: str, _h: str) -> EntailmentResult:
            nonlocal called
            called = True
            return EntailmentResult(LABEL_ENTAILS, 0.80, 0.00, 0.20)

        blocked = meaning_axis_entry(
            "Original text.",
            "Candidate text.",
            entailment_fn=guarded_fn,
            contra_veto=0.20,
        )
        self.assertFalse(called)
        self.assertEqual(blocked.status, "not_available")

        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            _write_g08(results_dir, "passed")
            entry_vetoed = meaning_axis_entry(
                "The valve remained closed.",
                "The valve remained mostly closed.",
                entailment_fn=guarded_fn,
                results_dir=results_dir,
                contra_veto=0.20,
            )
            self.assertTrue(called)
            self.assertEqual(entry_vetoed.status, "ok")
            self.assertIsInstance(entry_vetoed.value, dict)
            self.assertTrue(entry_vetoed.value["contra_veto_triggered"])  # type: ignore[index]
            self.assertFalse(entry_vetoed.value["preserved"])  # type: ignore[index]
            self.assertTrue(entry_vetoed.value["contradicted"])  # type: ignore[index]

            panel = _panel_with_meaning_axis(
                "The valve remained closed.",
                "The valve remained mostly closed.",
                entry_vetoed,
            )
            self.assertTrue(meaning_axis_fails(panel, 0.80))
            filtered = filter_candidates(
                ["The valve remained mostly closed."],
                [panel],
                threshold=0.80,
                results_dir=results_dir,
            )
            self.assertEqual(filtered.hidden_count, 1)
            self.assertEqual(filtered.hidden[0].reason, HIDDEN_REASON_MEANING)


class LintNoAggregateTests(unittest.TestCase):
    def test_no_aggregate_findings_empty_on_meaning_check(self):
        path = Path("service/meaning_check.py")
        source = path.read_text(encoding="utf-8")
        self.assertEqual(lint_no_aggregate.findings(source, str(path)), [])


if __name__ == "__main__":
    unittest.main()
