"""Offline unit tests for VF-01 move-preservation check (R313/A384).

All tests run offline with zero network calls and zero skips, using deterministic
fake fast classifier and slow-layer confirmation callables, real
``VerificationPanel``/``AxisEntry`` (VF-07), real
``service.proposal_rerank.extract_move_fit``/``rerank_filtered`` (VF-09),
and ``scripts/lint_no_aggregate.py`` (VF-10).
"""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts import lint_no_aggregate
from service.move_check import (
    G02_GATE,
    G05_GATE,
    IMPLEMENTATION,
    LAYER_CONFIRMED,
    LAYER_PROVISIONAL,
    LAYERS,
    METHOD_LINK,
    MOVE_AXIS,
    REQUIRED_GATES,
    MovePrediction,
    MovePreservationResult,
    check_move_preservation,
    move_axis_entry,
)
from service.proposal_filter import FilteredCandidate, FilteredProposal
from service.proposal_rerank import (
    MOVE_AXIS as RERANK_MOVE_AXIS,
    extract_move_fit,
    rerank_filtered,
)
from service.verify_panel import (
    ARCHITECTURE_ANCHOR,
    AxisEntry,
    VerificationPanel,
    build_panel,
)


def _write_gate(directory: Path, gate: str, verdict_line: str) -> Path:
    path = directory / f"{gate}.md"
    path.write_text(
        f"# Gate {gate}\n\n## Verdict\n\n{verdict_line}\n",
        encoding="utf-8",
    )
    return path


def _panel_with_move(entry: AxisEntry) -> VerificationPanel:
    base = build_panel("The rig weighs 5 kg.", "The rig weighs 5 kg.")
    axes = tuple(entry if ax.axis == MOVE_AXIS else ax for ax in base.axes)
    return VerificationPanel(axes=axes, methods=base.methods)


class TestConstantsAndDataclasses(unittest.TestCase):
    def test_constants_match_contract(self) -> None:
        self.assertEqual(G02_GATE, "G-02")
        self.assertEqual(G05_GATE, "G-05")
        self.assertEqual(REQUIRED_GATES, ("G-02", "G-05"))
        self.assertEqual(MOVE_AXIS, "Move preserved")
        self.assertEqual(MOVE_AXIS, RERANK_MOVE_AXIS)
        self.assertEqual(IMPLEMENTATION, "service/move_check.py")
        self.assertEqual(METHOD_LINK, ARCHITECTURE_ANCHOR)
        self.assertEqual(LAYER_PROVISIONAL, "provisional")
        self.assertEqual(LAYER_CONFIRMED, "confirmed")
        self.assertEqual(LAYERS, ("provisional", "confirmed"))

    def test_move_prediction_frozen_and_to_dict(self) -> None:
        pred = MovePrediction(
            move="claim",
            confidence=0.85,
            layer=LAYER_PROVISIONAL,
            source="fast-clf",
            rationale="top logit",
        )
        self.assertTrue(dataclasses.is_dataclass(pred))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pred.move = "other"  # type: ignore[misc]
        payload = pred.to_dict()
        self.assertEqual(
            payload,
            {
                "move": "claim",
                "confidence": 0.85,
                "layer": "provisional",
                "source": "fast-clf",
                "rationale": "top logit",
            },
        )
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_move_prediction_int_confidence_normalized_to_float(self) -> None:
        pred_zero = MovePrediction(move="claim", confidence=0, layer=LAYER_PROVISIONAL)
        pred_one = MovePrediction(move="claim", confidence=1, layer=LAYER_CONFIRMED)
        self.assertIsInstance(pred_zero.confidence, float)
        self.assertIsInstance(pred_one.confidence, float)
        self.assertEqual(pred_zero.confidence, 0.0)
        self.assertEqual(pred_one.confidence, 1.0)


class TestCheckMovePreservation(unittest.TestCase):
    def test_fast_only_preserved_true_and_false(self) -> None:
        def fast_claim(_text: str) -> MovePrediction:
            return MovePrediction(
                move="claim",
                confidence=0.82,
                layer=LAYER_PROVISIONAL,
                source="clf-v1",
            )

        res_true = check_move_preservation(
            "Candidate sentence.",
            intended_move="claim",
            classifier_fn=fast_claim,
        )
        self.assertIsInstance(res_true, MovePreservationResult)
        self.assertTrue(dataclasses.is_dataclass(res_true))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            res_true.preserved = False  # type: ignore[misc]
        self.assertTrue(res_true.preserved)
        self.assertEqual(res_true.intended_move, "claim")
        self.assertEqual(res_true.predicted_move, "claim")
        self.assertEqual(res_true.confidence, 0.82)
        self.assertEqual(res_true.layer, LAYER_PROVISIONAL)
        self.assertIsNone(res_true.slow)
        self.assertIsNone(res_true.layers_agree)

        res_false = check_move_preservation(
            "Candidate sentence.",
            intended_move="evidence",
            classifier_fn=fast_claim,
            slow_confirm_fn=lambda _c, _m: None,
        )
        self.assertFalse(res_false.preserved)
        self.assertEqual(res_false.intended_move, "evidence")
        self.assertEqual(res_false.predicted_move, "claim")
        self.assertEqual(res_false.confidence, 0.82)
        self.assertEqual(res_false.layer, LAYER_PROVISIONAL)
        self.assertIsNone(res_false.slow)
        self.assertIsNone(res_false.layers_agree)

    def test_slow_confirmation_agrees_with_fast_no_blending(self) -> None:
        fast_pred = MovePrediction(
            move="claim",
            confidence=0.60,
            layer=LAYER_PROVISIONAL,
            source="fast-clf",
        )
        slow_pred = MovePrediction(
            move="claim",
            confidence=0.93,
            layer=LAYER_CONFIRMED,
            source="slow-llm",
            rationale="explicit assertion",
        )
        res = check_move_preservation(
            "Candidate sentence.",
            intended_move="claim",
            classifier_fn=lambda _c: fast_pred,
            slow_confirm_fn=lambda _c, _m: slow_pred,
        )
        self.assertTrue(res.preserved)
        self.assertEqual(res.predicted_move, "claim")
        self.assertEqual(res.layer, LAYER_CONFIRMED)
        self.assertTrue(res.layers_agree)
        # Never averaged or blended with fast.confidence (I8)
        self.assertEqual(res.confidence, 0.93)
        self.assertEqual(res.fast, fast_pred)
        self.assertEqual(res.slow, slow_pred)

    def test_slow_overrides_fast_positive_to_negative(self) -> None:
        fast_pred = MovePrediction(move="claim", confidence=0.91, layer=LAYER_PROVISIONAL)
        slow_pred = MovePrediction(move="background", confidence=0.77, layer=LAYER_CONFIRMED)
        res = check_move_preservation(
            "Candidate sentence.",
            intended_move="claim",
            classifier_fn=lambda _c: fast_pred,
            slow_confirm_fn=lambda _c, _m: slow_pred,
        )
        self.assertFalse(res.preserved)
        self.assertEqual(res.predicted_move, "background")
        self.assertEqual(res.confidence, 0.77)
        self.assertEqual(res.layer, LAYER_CONFIRMED)
        self.assertFalse(res.layers_agree)

        payload = res.to_dict()
        self.assertEqual(payload["fast"], fast_pred.to_dict())
        self.assertEqual(payload["slow"], slow_pred.to_dict())
        self.assertIs(payload["preserved"], False)
        self.assertIs(payload["layers_agree"], False)

    def test_slow_overrides_fast_negative_to_positive(self) -> None:
        fast_pred = MovePrediction(move="background", confidence=0.55, layer=LAYER_PROVISIONAL)
        slow_pred = MovePrediction(move="claim", confidence=0.88, layer=LAYER_CONFIRMED)
        res = check_move_preservation(
            "Candidate sentence.",
            intended_move="claim",
            classifier_fn=lambda _c: fast_pred,
            slow_confirm_fn=lambda _c, _m: slow_pred,
        )
        self.assertTrue(res.preserved)
        self.assertEqual(res.predicted_move, "claim")
        self.assertEqual(res.confidence, 0.88)
        self.assertEqual(res.layer, LAYER_CONFIRMED)
        self.assertFalse(res.layers_agree)

    def test_to_dict_json_round_trip_and_exact_keys(self) -> None:
        expected_keys = {
            "preserved",
            "confidence",
            "intended_move",
            "predicted_move",
            "layer",
            "layers_agree",
            "fast",
            "slow",
        }
        res_fast = check_move_preservation(
            "Candidate.",
            intended_move="claim",
            classifier_fn=lambda _c: MovePrediction("claim", 0.7, LAYER_PROVISIONAL),
        )
        payload_fast = res_fast.to_dict()
        self.assertEqual(set(payload_fast.keys()), expected_keys)
        self.assertIsNone(payload_fast["slow"])
        self.assertEqual(json.loads(json.dumps(payload_fast)), payload_fast)

        res_slow = check_move_preservation(
            "Candidate.",
            intended_move="claim",
            classifier_fn=lambda _c: MovePrediction("claim", 0.7, LAYER_PROVISIONAL),
            slow_confirm_fn=lambda _c, _m: MovePrediction("claim", 0.9, LAYER_CONFIRMED),
        )
        payload_slow = res_slow.to_dict()
        self.assertEqual(set(payload_slow.keys()), expected_keys)
        self.assertIsInstance(payload_slow["slow"], dict)
        self.assertEqual(json.loads(json.dumps(payload_slow)), payload_slow)


class TestMoveAxisEntry(unittest.TestCase):
    def test_default_gate_blocks_without_invoking_hooks_i6(self) -> None:
        called = {"fast": 0, "slow": 0}

        def fast_fn(_c: str) -> MovePrediction:
            called["fast"] += 1
            return MovePrediction("claim", 0.9, LAYER_PROVISIONAL)

        def slow_fn(_c: str, _m: str) -> MovePrediction:
            called["slow"] += 1
            return MovePrediction("claim", 0.95, LAYER_CONFIRMED)

        entry = move_axis_entry(
            "Candidate sentence.",
            intended_move="claim",
            classifier_fn=fast_fn,
            slow_confirm_fn=slow_fn,
        )
        self.assertIsInstance(entry, AxisEntry)
        self.assertEqual(entry.axis, MOVE_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertEqual(entry.note, "gates not passed (I6): G-02, G-05")
        self.assertEqual(called, {"fast": 0, "slow": 0})

    def test_partial_gate_pass_still_blocks_i6(self) -> None:
        called = False

        def fast_fn(_c: str) -> MovePrediction:
            nonlocal called
            called = True
            return MovePrediction("claim", 0.9, LAYER_PROVISIONAL)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_gate(tmp_path, G02_GATE, "passed — classifier above threshold")
            entry = move_axis_entry(
                "Candidate sentence.",
                intended_move="claim",
                classifier_fn=fast_fn,
                results_dir=tmp_path,
            )
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.note, "gates not passed (I6): G-05")
        self.assertFalse(called)

    def test_both_gates_passed_emits_ok_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_gate(tmp_path, G02_GATE, "passed — classifier gate ok")
            _write_gate(tmp_path, G05_GATE, "passed — slow-layer gate ok")
            entry = move_axis_entry(
                "Candidate sentence.",
                intended_move="claim",
                classifier_fn=lambda _c: MovePrediction("claim", 0.72, LAYER_PROVISIONAL),
                slow_confirm_fn=lambda _c, _m: MovePrediction("claim", 0.9125, LAYER_CONFIRMED),
                results_dir=tmp_path,
            )
        self.assertEqual(entry.axis, MOVE_AXIS)
        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.confidence, "0.9125")
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertIsInstance(entry.value, dict)
        assert entry.value is not None
        self.assertIs(entry.value["preserved"], True)
        self.assertEqual(entry.value["confidence"], 0.9125)
        self.assertEqual(entry.value["layer"], LAYER_CONFIRMED)
        self.assertIs(entry.value["layers_agree"], True)

    def test_require_gate_false_emits_ok(self) -> None:
        entry = move_axis_entry(
            "Candidate sentence.",
            intended_move="claim",
            classifier_fn=lambda _c: MovePrediction("claim", 0.8, LAYER_PROVISIONAL),
            require_gate=False,
        )
        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.confidence, "0.8000")
        assert entry.value is not None
        self.assertIs(entry.value["preserved"], True)
        self.assertEqual(entry.value["confidence"], 0.8)

    def test_missing_classifier_returns_not_available(self) -> None:
        entry = move_axis_entry(
            "Candidate sentence.",
            intended_move="claim",
            classifier_fn=None,
            require_gate=False,
        )
        self.assertEqual(entry.axis, MOVE_AXIS)
        self.assertEqual(entry.status, "not_available")
        self.assertIsNone(entry.value)
        self.assertIsNone(entry.confidence)
        self.assertEqual(entry.method_link, METHOD_LINK)
        self.assertEqual(entry.implementation, IMPLEMENTATION)
        self.assertIn("classifier", entry.note.lower())


class TestInteropWithVerifyPanelAndRerank(unittest.TestCase):
    def test_extract_move_fit_and_rerank_filtered(self) -> None:
        # Candidate 0: unpreserved (high confidence)
        entry_unpreserved = move_axis_entry(
            "cand-0",
            intended_move="claim",
            classifier_fn=lambda _c: MovePrediction("background", 0.95, LAYER_PROVISIONAL),
            require_gate=False,
        )
        # Candidate 1: preserved (lower confidence)
        entry_preserved_low = move_axis_entry(
            "cand-1",
            intended_move="claim",
            classifier_fn=lambda _c: MovePrediction("claim", 0.65, LAYER_PROVISIONAL),
            require_gate=False,
        )
        # Candidate 2: preserved (higher confidence via slow confirmation)
        entry_preserved_high = move_axis_entry(
            "cand-2",
            intended_move="claim",
            classifier_fn=lambda _c: MovePrediction("claim", 0.50, LAYER_PROVISIONAL),
            slow_confirm_fn=lambda _c, _m: MovePrediction("claim", 0.92, LAYER_CONFIRMED),
            require_gate=False,
        )

        panels = [
            _panel_with_move(entry_unpreserved),
            _panel_with_move(entry_preserved_low),
            _panel_with_move(entry_preserved_high),
        ]

        self.assertEqual(extract_move_fit(panels[0]), (False, 0.95))
        self.assertEqual(extract_move_fit(panels[1]), (True, 0.65))
        self.assertEqual(extract_move_fit(panels[2]), (True, 0.92))

        filtered = FilteredProposal(
            visible=tuple(
                FilteredCandidate(index=i, text=f"cand-{i}", panel=p, hidden=False, reason=None)
                for i, p in enumerate(panels)
            ),
            hidden=(),
            hidden_count=0,
            gate_active=False,
            threshold=0.5,
        )
        reranked = rerank_filtered(filtered)
        ordered_indices = [rc.candidate.index for rc in reranked.visible]
        self.assertEqual(ordered_indices, [2, 1, 0])
        self.assertEqual(reranked.visible[0].move_preserved, True)
        self.assertEqual(reranked.visible[0].move_confidence, 0.92)
        self.assertEqual(reranked.visible[1].move_preserved, True)
        self.assertEqual(reranked.visible[1].move_confidence, 0.65)
        self.assertEqual(reranked.visible[2].move_preserved, False)
        self.assertEqual(reranked.visible[2].move_confidence, 0.95)

    def test_gated_not_available_panel_extracts_none(self) -> None:
        entry = move_axis_entry(
            "Candidate.",
            intended_move="claim",
            classifier_fn=lambda _c: MovePrediction("claim", 0.9, LAYER_PROVISIONAL),
        )
        panel = _panel_with_move(entry)
        self.assertEqual(extract_move_fit(panel), (None, None))


class TestValidationAndInvariants(unittest.TestCase):
    def test_move_prediction_validation_refusals(self) -> None:
        for bad_move in (123, None, ["claim"]):
            with self.assertRaises(TypeError):
                MovePrediction(move=bad_move, confidence=0.5, layer=LAYER_PROVISIONAL)  # type: ignore[arg-type]
        for empty_move in ("", "   ", "\t\n"):
            with self.assertRaises(ValueError):
                MovePrediction(move=empty_move, confidence=0.5, layer=LAYER_PROVISIONAL)

        for bad_conf_type in (True, False, "0.5", None):
            with self.assertRaises(TypeError):
                MovePrediction(move="claim", confidence=bad_conf_type, layer=LAYER_PROVISIONAL)  # type: ignore[arg-type]
        for bad_conf_val in (-0.01, 1.01, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                MovePrediction(move="claim", confidence=bad_conf_val, layer=LAYER_PROVISIONAL)

        with self.assertRaises(TypeError):
            MovePrediction(move="claim", confidence=0.5, layer=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MovePrediction(move="claim", confidence=0.5, layer="unknown")

        with self.assertRaises(TypeError):
            MovePrediction(move="claim", confidence=0.5, layer=LAYER_PROVISIONAL, source=123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MovePrediction(move="claim", confidence=0.5, layer=LAYER_PROVISIONAL, rationale=None)  # type: ignore[arg-type]

    def test_check_move_preservation_input_and_hook_validation(self) -> None:
        ok_fast = lambda _c: MovePrediction("claim", 0.8, LAYER_PROVISIONAL)

        for bad_str in (123, None):
            with self.assertRaises(TypeError):
                check_move_preservation(bad_str, intended_move="claim", classifier_fn=ok_fast)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                check_move_preservation("cand", intended_move=bad_str, classifier_fn=ok_fast)  # type: ignore[arg-type]

        for empty_str in ("", "   "):
            with self.assertRaises(ValueError):
                check_move_preservation(empty_str, intended_move="claim", classifier_fn=ok_fast)
            with self.assertRaises(ValueError):
                check_move_preservation("cand", intended_move=empty_str, classifier_fn=ok_fast)

        with self.assertRaises(TypeError):
            check_move_preservation("cand", intended_move="claim", classifier_fn="not-callable")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_move_preservation(
                "cand",
                intended_move="claim",
                classifier_fn=ok_fast,
                slow_confirm_fn="not-callable",  # type: ignore[arg-type]
            )

        # Wrong return type from hooks
        with self.assertRaises(TypeError):
            check_move_preservation(
                "cand",
                intended_move="claim",
                classifier_fn=lambda _c: {"move": "claim"},  # type: ignore[return-value,arg-type]
            )
        with self.assertRaises(TypeError):
            check_move_preservation(
                "cand",
                intended_move="claim",
                classifier_fn=ok_fast,
                slow_confirm_fn=lambda _c, _m: "claim",  # type: ignore[return-value,arg-type]
            )

        # Wrong layer from hooks
        with self.assertRaises(ValueError):
            check_move_preservation(
                "cand",
                intended_move="claim",
                classifier_fn=lambda _c: MovePrediction("claim", 0.8, LAYER_CONFIRMED),
            )
        with self.assertRaises(ValueError):
            check_move_preservation(
                "cand",
                intended_move="claim",
                classifier_fn=ok_fast,
                slow_confirm_fn=lambda _c, _m: MovePrediction("claim", 0.8, LAYER_PROVISIONAL),
            )

    def test_move_axis_entry_validation_refusals(self) -> None:
        ok_fast = lambda _c: MovePrediction("claim", 0.8, LAYER_PROVISIONAL)

        for bad_flag in (1, 0, "true", None):
            with self.assertRaises(TypeError):
                move_axis_entry(
                    "cand",
                    intended_move="claim",
                    classifier_fn=ok_fast,
                    require_gate=bad_flag,  # type: ignore[arg-type]
                )

        for bad_gates_type in ("G-02", b"G-02", 123, None, ("G-02", 5)):
            with self.assertRaises(TypeError):
                move_axis_entry(
                    "cand",
                    intended_move="claim",
                    classifier_fn=ok_fast,
                    required_gates=bad_gates_type,  # type: ignore[arg-type]
                )

        for bad_gates_val in ((), [], ("",), ("G-02", "   ")):
            with self.assertRaises(ValueError):
                move_axis_entry(
                    "cand",
                    intended_move="claim",
                    classifier_fn=ok_fast,
                    required_gates=bad_gates_val,
                )

    def test_lint_no_aggregate_clean_i8_vf10(self) -> None:
        target = Path(__file__).resolve().parent.parent / "service" / "move_check.py"
        source = target.read_text(encoding="utf-8")
        self.assertEqual(lint_no_aggregate.findings(source, str(target)), [])


if __name__ == "__main__":
    unittest.main()
