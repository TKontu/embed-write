"""Tests for D-211 M3a cross-section & scope-shift slow cascade backend."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from analysis.consistency_cascade import (
    ALLOWED_LABELS,
    CLAIM_ROLES,
    CONFLICT_LABELS,
    LABEL_DEFINITIONS,
    CascadeCandidate,
    CascadeUnit,
    ScopeShiftVerdict,
    build_scope_shift_prompt,
    parse_scope_shift_response,
    run_consistency_cascade,
    select_cascade_candidates,
)
from analysis.signal_contract import SIGNAL_SCHEMA_V2, lint_non_directive_label, validate_signal_v2


def _make_unit(
    node_id: str,
    section_id: str,
    text: str,
    *,
    section_heading: str = "",
    section_type: str = "results",
    role: str = "report_finding_or_observation",
    marks: tuple[str, ...] = (),
    states_own_conclusion: bool = False,
    context_text: str | None = None,
    highlight_span: tuple[int, int] | None = None,
) -> CascadeUnit:
    return CascadeUnit(
        node_id=node_id,
        section_id=section_id,
        text=text,
        section_heading=section_heading or section_id.title(),
        section_type=section_type,
        role=role,
        marks=marks,
        states_own_conclusion=states_own_conclusion,
        context_text=context_text,
        highlight_span=highlight_span,
    )


def _make_candidate(
    idx: int = 0,
    *,
    sec_a: str = "sec-results",
    sec_b: str = "sec-discussion",
    text_a: str = "The intervention reduced symptoms in some patients.",
    text_b: str = "The intervention reduced symptoms in all patients.",
    role_a: str = "report_finding_or_observation",
    role_b: str = "states_own_conclusion",
    marks_a: tuple[str, ...] = (),
    marks_b: tuple[str, ...] = (),
    own_conclusion_a: bool = False,
    own_conclusion_b: bool = False,
    similarity: float = 0.85,
    nli_contradiction: float = 0.35,
    nli_entailment: float = 0.15,
    nli_neutral: float = 0.50,
    context_a: str | None = None,
    span_a: tuple[int, int] | None = None,
    context_b: str | None = None,
    span_b: tuple[int, int] | None = None,
) -> CascadeCandidate:
    unit_a = _make_unit(
        f"{sec_a}::s{idx}",
        sec_a,
        text_a,
        section_heading="Results",
        section_type="results",
        role=role_a,
        marks=marks_a,
        states_own_conclusion=own_conclusion_a,
        context_text=context_a,
        highlight_span=span_a,
    )
    unit_b = _make_unit(
        f"{sec_b}::s{idx}",
        sec_b,
        text_b,
        section_heading="Discussion",
        section_type="discussion",
        role=role_b,
        marks=marks_b,
        states_own_conclusion=own_conclusion_b,
        context_text=context_b,
        highlight_span=span_b,
    )
    return CascadeCandidate(
        unit_a=unit_a,
        unit_b=unit_b,
        similarity=similarity,
        nli_contradiction=nli_contradiction,
        nli_entailment=nli_entailment,
        nli_neutral=nli_neutral,
    )


class TestSelectCascadeCandidates(unittest.TestCase):
    def test_filters_distinct_sections_and_claim_roles_or_marks(self) -> None:
        self.assertIn("states_own_conclusion", CLAIM_ROLES)
        self.assertIn("report_finding_or_observation", CLAIM_ROLES)

        valid_by_role = _make_candidate(1)
        valid_by_bool_mark = _make_candidate(
            2,
            role_a="other",
            role_b="other",
            own_conclusion_a=True,
            own_conclusion_b=True,
        )
        valid_by_tuple_mark = _make_candidate(
            3,
            role_a="provide_background_or_context",
            role_b="report_finding_or_observation",
            marks_a=("states_own_conclusion",),
        )
        same_section = _make_candidate(4, sec_a="sec-results", sec_b="sec-results")
        non_claim_role = _make_candidate(
            5,
            role_a="provide_background_or_context",
            role_b="report_finding_or_observation",
        )
        low_similarity = _make_candidate(6, similarity=0.69)

        selected = select_cascade_candidates(
            [
                valid_by_role,
                valid_by_bool_mark,
                valid_by_tuple_mark,
                same_section,
                non_claim_role,
                low_similarity,
            ]
        )
        selected_ids = [c.pair_id for c in selected]
        self.assertEqual(len(selected), 3)
        self.assertIn(valid_by_role.pair_id, selected_ids)
        self.assertIn(valid_by_bool_mark.pair_id, selected_ids)
        self.assertIn(valid_by_tuple_mark.pair_id, selected_ids)

    def test_nli_borderline_band_skips_high_entailment_and_high_contradiction(self) -> None:
        neutral_pair = _make_candidate(
            1,
            nli_contradiction=0.10,
            nli_entailment=0.20,
            nli_neutral=0.70,
        )
        borderline_contra_pair = _make_candidate(
            2,
            nli_contradiction=0.60,
            nli_entailment=0.25,
            nli_neutral=0.15,
        )
        high_entailment = _make_candidate(
            3,
            nli_contradiction=0.02,
            nli_entailment=0.80,
            nli_neutral=0.18,
        )
        high_contradiction = _make_candidate(
            4,
            nli_contradiction=0.75,
            nli_entailment=0.05,
            nli_neutral=0.20,
        )
        below_both_floors = _make_candidate(
            5,
            nli_contradiction=0.05,
            nli_entailment=0.79,
            nli_neutral=0.16,
        )

        selected = select_cascade_candidates(
            [
                neutral_pair,
                borderline_contra_pair,
                high_entailment,
                high_contradiction,
                below_both_floors,
            ]
        )
        selected_ids = [c.pair_id for c in selected]
        self.assertEqual(
            set(selected_ids),
            {neutral_pair.pair_id, borderline_contra_pair.pair_id},
        )

    def test_deterministic_cap_by_similarity_then_pair_id(self) -> None:
        candidates = [
            _make_candidate(idx, similarity=0.80 if idx < 5 else 0.90)
            for idx in range(20)
        ]
        selected = select_cascade_candidates(candidates, max_pairs_per_doc=12)
        self.assertEqual(len(selected), 12)
        # All 12 must come from the 0.90 group (indices 5..19), sorted by pair_id ascending.
        self.assertTrue(all(c.similarity == 0.90 for c in selected))
        pair_ids = [c.pair_id for c in selected]
        self.assertEqual(pair_ids, sorted(pair_ids))

    def test_streaming_100k_pairs_bounded_and_fast(self) -> None:
        def _stream():
            for i in range(100_000):
                sim = 0.70 + ((i % 299) / 1000.0)
                yield _make_candidate(
                    i,
                    similarity=sim,
                    nli_contradiction=0.30,
                    nli_entailment=0.10,
                    nli_neutral=0.60,
                )

        t0 = time.monotonic()
        selected = select_cascade_candidates(_stream(), max_pairs_per_doc=12)
        elapsed = time.monotonic() - t0

        self.assertEqual(len(selected), 12)
        self.assertLess(elapsed, 5.0, f"100k streaming selection took {elapsed:.2f}s")
        # Verify strictly non-increasing similarity and deterministic tie-breaking.
        for prev, curr in zip(selected, selected[1:]):
            self.assertGreaterEqual(prev.similarity, curr.similarity)
            if prev.similarity == curr.similarity:
                self.assertLessEqual(prev.pair_id, curr.pair_id)


class TestPromptAndParser(unittest.TestCase):
    def test_build_scope_shift_prompt_includes_both_units_and_labels(self) -> None:
        cand = _make_candidate(
            1,
            text_a="Treatment reduced fever in some patients.",
            text_b="Treatment reduced fever in all patients.",
        )
        prompt = build_scope_shift_prompt(cand)
        self.assertIn("Treatment reduced fever in some patients.", prompt)
        self.assertIn("Treatment reduced fever in all patients.", prompt)
        self.assertIn("Results", prompt)
        self.assertIn("Discussion", prompt)
        for label in ALLOWED_LABELS:
            self.assertIn(label, prompt)

    def test_prompt_includes_crisp_non_directive_label_definitions(self) -> None:
        self.assertEqual(set(LABEL_DEFINITIONS.keys()), ALLOWED_LABELS)
        cand = _make_candidate(
            1,
            text_a="Higher intake correlates with lower blood pressure.",
            text_b="Higher intake directly causes lower blood pressure.",
        )
        prompt = build_scope_shift_prompt(cand)
        # Static prompt and every definition must satisfy I8 / D-197 non-directive lint.
        lint_non_directive_label(prompt)
        for label, definition in LABEL_DEFINITIONS.items():
            self.assertIsInstance(definition, str)
            self.assertGreater(len(definition.strip()), 20)
            lint_non_directive_label(definition)
            self.assertIn(f"- {label}: {definition}", prompt)

        # Verify key semantic distinctions are explicitly present in definitions.
        self.assertIn("correlation", LABEL_DEFINITIONS["causal_shift"].lower())
        self.assertIn("causation", LABEL_DEFINITIONS["causal_shift"].lower())
        self.assertIn("subset", LABEL_DEFINITIONS["scope_shift"].lower())
        self.assertIn("universal", LABEL_DEFINITIONS["scope_shift"].lower())
        self.assertIn("certainty", LABEL_DEFINITIONS["qualifier_conflict"].lower())
        self.assertIn("opposite", LABEL_DEFINITIONS["direct_contradiction"].lower())

    def test_parse_valid_json_and_fenced_json(self) -> None:
        raw = json.dumps(
            {
                "label": "scope_shift",
                "confidence": 0.91,
                "observation": "Results limit the effect to some patients whereas Discussion generalizes to all patients.",
            }
        )
        verdict = parse_scope_shift_response(raw)
        self.assertIsInstance(verdict, ScopeShiftVerdict)
        assert verdict is not None
        self.assertEqual(verdict.label, "scope_shift")
        self.assertAlmostEqual(verdict.confidence, 0.91)
        self.assertTrue(verdict.is_conflict)

        fenced = f"```json\n{raw}\n```"
        verdict_fenced = parse_scope_shift_response(fenced)
        self.assertEqual(verdict_fenced, verdict)

    def test_parse_rejects_invalid_label_nan_malformed_and_directive_wording(self) -> None:
        invalid_label = json.dumps(
            {
                "label": "minor_disagreement",
                "confidence": 0.85,
                "observation": "Statements differ slightly.",
            }
        )
        self.assertIsNone(parse_scope_shift_response(invalid_label))
        with self.assertRaises(ValueError):
            parse_scope_shift_response(invalid_label, fail_closed=False)

        nan_confidence = '{"label": "scope_shift", "confidence": NaN, "observation": "Scope differs."}'
        self.assertIsNone(parse_scope_shift_response(nan_confidence))
        with self.assertRaises(ValueError):
            parse_scope_shift_response(nan_confidence, fail_closed=False)

        inf_confidence = '{"label": "scope_shift", "confidence": Infinity, "observation": "Scope differs."}'
        self.assertIsNone(parse_scope_shift_response(inf_confidence))

        out_of_range = json.dumps(
            {
                "label": "scope_shift",
                "confidence": 1.25,
                "observation": "Scope differs.",
            }
        )
        self.assertIsNone(parse_scope_shift_response(out_of_range))

        malformed = "not valid json at all {"
        self.assertIsNone(parse_scope_shift_response(malformed))
        with self.assertRaises(ValueError):
            parse_scope_shift_response(malformed, fail_closed=False)

        directive_observation = json.dumps(
            {
                "label": "scope_shift",
                "confidence": 0.92,
                "observation": "You should rewrite this sentence to fix the quality issue.",
            }
        )
        self.assertIsNone(parse_scope_shift_response(directive_observation))
        with self.assertRaises(ValueError):
            parse_scope_shift_response(directive_observation, fail_closed=False)


class TestRunConsistencyCascade(unittest.TestCase):
    def test_detects_scope_causal_and_qualifier_conflicts_with_symmetry_and_v2_contract(self) -> None:
        c_scope = _make_candidate(
            1,
            text_a="The therapy reduced symptoms in some patients.",
            text_b="The therapy reduced symptoms in all patients.",
            context_a="In the cohort, the therapy reduced symptoms in some patients. Follow-up lasted 6 months.",
            span_a=(15, 60),
            context_b="Overall, the therapy reduced symptoms in all patients across the trial.",
            span_b=(9, 54),
        )
        c_causal = _make_candidate(
            2,
            text_a="Higher intake correlates with lower blood pressure.",
            text_b="Higher intake causes lower blood pressure.",
        )
        c_qualifier = _make_candidate(
            3,
            text_a="The effect occurred only under fasting conditions.",
            text_b="The effect occurred regardless of dietary state.",
        )
        c_aligned = _make_candidate(
            4,
            text_a="Mortality declined by 12 percent in the treated group.",
            text_b="The treated cohort experienced a 12 percent reduction in mortality.",
        )

        def _fake_verifier(prompt: str) -> str:
            if "some patients" in prompt and "all patients" in prompt:
                return json.dumps(
                    {
                        "label": "scope_shift",
                        "confidence": 0.88,
                        "observation": "Results restrict the finding to some patients while Discussion states all patients.",
                    }
                )
            if "correlates with" in prompt and "causes" in prompt:
                return json.dumps(
                    {
                        "label": "causal_shift",
                        "confidence": 0.84,
                        "observation": "Results report correlation whereas Discussion states causation.",
                    }
                )
            if "fasting conditions" in prompt:
                return json.dumps(
                    {
                        "label": "qualifier_conflict",
                        "confidence": 0.79,
                        "observation": "Results restrict the effect to fasting conditions while Discussion omits the condition.",
                    }
                )
            return json.dumps(
                {
                    "label": "aligned",
                    "confidence": 0.95,
                    "observation": "Both statements report the same 12 percent mortality decline.",
                }
            )

        signals = run_consistency_cascade(
            [c_scope, c_causal, c_qualifier, c_aligned],
            verifier_fn=_fake_verifier,
            verifier_model="gemma-26b",
            min_confidence=0.70,
            max_workers=2,
        )

        # 3 conflict pairs * 2 symmetric signals each = 6 signals; aligned pair stays silent.
        self.assertEqual(len(signals), 6)

        subtypes_seen: set[str] = set()
        by_pair: dict[str, list[dict]] = {}
        for sig in signals:
            validated = validate_signal_v2(sig)
            self.assertEqual(validated["schema"], SIGNAL_SCHEMA_V2)
            self.assertEqual(validated["kind"], "cross_section_consistency")
            self.assertEqual(validated["subkind"], "factual_contradiction")
            self.assertEqual(validated["layer"], "confirmed")
            self.assertEqual(validated["method_ref"], "slow_cascade:gemma-26b")
            self.assertIn("provenance", validated)
            ev = validated["value"]["evidence"]
            self.assertEqual(ev["verifier_model"], "gemma-26b")
            self.assertIn(ev["conflict_subtype"], CONFLICT_LABELS)
            subtypes_seen.add(ev["conflict_subtype"])
            pair = validated["value"]["pair"]
            by_pair.setdefault(pair["pair_id"], []).append(validated)

        self.assertEqual(subtypes_seen, {"scope_shift", "causal_shift", "qualifier_conflict"})
        self.assertEqual(len(by_pair), 3)

        # Verify D-198 symmetry and D-199 paired context on each pair.
        for pair_id, pair_sigs in by_pair.items():
            self.assertEqual(len(pair_sigs), 2, f"Expected symmetric pair for {pair_id}")
            sig_a, sig_b = pair_sigs
            self.assertNotEqual(sig_a["node_id"], sig_b["node_id"])
            pair_a = sig_a["value"]["pair"]
            pair_b = sig_b["value"]["pair"]
            self.assertEqual(pair_a["anchor_a"]["node_id"], sig_a["node_id"])
            self.assertEqual(pair_a["anchor_b"]["node_id"], sig_b["node_id"])
            self.assertEqual(pair_b["anchor_a"]["node_id"], sig_b["node_id"])
            self.assertEqual(pair_b["anchor_b"]["node_id"], sig_a["node_id"])
            self.assertTrue(pair_a["anchor_a"]["section_heading"])
            self.assertTrue(pair_a["anchor_b"]["section_heading"])
            self.assertTrue(pair_a["anchor_a"]["context_text"])
            self.assertTrue(pair_a["anchor_b"]["context_text"])

    def test_stays_silent_below_min_confidence_and_on_unrelated(self) -> None:
        c1 = _make_candidate(1)
        c2 = _make_candidate(2)

        def _verifier(prompt: str) -> str:
            if "s1" in prompt or "some patients" in prompt:
                return json.dumps(
                    {
                        "label": "scope_shift",
                        "confidence": 0.65,
                        "observation": "Possible scope difference.",
                    }
                )
            return json.dumps(
                {
                    "label": "unrelated",
                    "confidence": 0.90,
                    "observation": "Statements address different topics.",
                }
            )

        signals = run_consistency_cascade(
            [c1, c2],
            verifier_fn=_verifier,
            min_confidence=0.70,
        )
        self.assertEqual(signals, [])

    def test_cancel_event_exits_early(self) -> None:
        cancel = threading.Event()
        cancel.set()
        called = 0

        def _verifier(prompt: str) -> str:
            nonlocal called
            called += 1
            return json.dumps(
                {
                    "label": "scope_shift",
                    "confidence": 0.95,
                    "observation": "Scope differs.",
                }
            )

        signals = run_consistency_cascade(
            [_make_candidate(1), _make_candidate(2)],
            verifier_fn=_verifier,
            cancel_event=cancel,
        )
        self.assertEqual(signals, [])
        self.assertEqual(called, 0)

        # Mid-flight cancellation with max_workers=1 stops remaining pairs.
        cancel_mid = threading.Event()
        mid_calls = 0

        def _cancelling_verifier(prompt: str) -> str:
            nonlocal mid_calls
            mid_calls += 1
            cancel_mid.set()
            return json.dumps(
                {
                    "label": "scope_shift",
                    "confidence": 0.95,
                    "observation": "Scope differs.",
                }
            )

        run_consistency_cascade(
            [_make_candidate(i) for i in range(5)],
            verifier_fn=_cancelling_verifier,
            max_workers=1,
            cancel_event=cancel_mid,
        )
        self.assertEqual(mid_calls, 1)

    def test_verifier_exception_fails_closed(self) -> None:
        def _boom(prompt: str) -> str:
            raise RuntimeError("gateway offline")

        signals = run_consistency_cascade(
            [_make_candidate(1)],
            verifier_fn=_boom,
            max_workers=1,
        )
        self.assertEqual(signals, [])


class TestI9ImportHygiene(unittest.TestCase):
    def test_clean_subprocess_no_heavy_ml_imports(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys, analysis.consistency_cascade; "
            "heavy = {'torch', 'transformers', 'numpy', 'onnxruntime'} & set(sys.modules); "
            "assert not heavy, f'heavy modules imported: {sorted(heavy)}'; "
            "print('I9_CLEAN')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("I9_CLEAN", proc.stdout)

    def test_label_definitions_is_immutable_mapping_proxy(self) -> None:
        from types import MappingProxyType

        self.assertIsInstance(LABEL_DEFINITIONS, MappingProxyType)
        with self.assertRaises(TypeError):
            LABEL_DEFINITIONS["extra"] = "should fail"  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
