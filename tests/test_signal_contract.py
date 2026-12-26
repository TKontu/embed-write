"""Tests for canonical stw.signal/v2 contract and Stage-2 LLM non-directive serializer."""

from __future__ import annotations

import json
import unittest

from analysis.signal_contract import (
    EPISTEMIC_NOTICE_V2,
    SIGNAL_SCHEMA_V2,
    PairedAnchor,
    SignalPair,
    SignalProvenance,
    build_signal_v2,
    format_signals_for_llm_context,
    validate_signal_v2,
)


def _sample_anchor(
    node_id: str = "n1",
    section_id: str = "sec-1",
    section_heading: str = "1. Introduction",
    section_type: str = "introduction",
    sentence_text: str = "Throughput reached 120 req/s.",
    context_text: str = "Context before. Throughput reached 120 req/s. Context after.",
    highlight_span: tuple[int, int] = (16, 45),
    mention_span: tuple[int, int] | None = (35, 44),
) -> PairedAnchor:
    return PairedAnchor(
        node_id=node_id,
        section_id=section_id,
        section_heading=section_heading,
        section_type=section_type,
        sentence_text=sentence_text,
        context_text=context_text,
        highlight_span=highlight_span,
        mention_span=mention_span,
    )


def _sample_pair() -> SignalPair:
    return SignalPair(
        pair_id="pair-n1-n2",
        anchor_a=_sample_anchor(node_id="n1", section_id="sec-sum", section_type="summary"),
        anchor_b=_sample_anchor(
            node_id="n2",
            section_id="sec-res",
            section_heading="3. Results",
            section_type="results",
            sentence_text="Throughput reached 180 req/s.",
            context_text="In tests, Throughput reached 180 req/s. Later we discuss.",
            highlight_span=(10, 39),
            mention_span=(29, 38),
        ),
    )


def _sample_provenance() -> SignalProvenance:
    return SignalProvenance(
        basis="LLM-built / public-OOD provisional",
        expert_count=0,
        calibration={"tau": 0.8871},
    )


class SignalV2ContractTest(unittest.TestCase):
    def test_build_and_validate_all_five_signal_kinds(self) -> None:
        pair = _sample_pair()
        prov = _sample_provenance()

        cases = [
            dict(
                node_id="n1",
                level="sentence",
                kind="redundancy",
                subkind="repeated_passage",
                label="Repeated passage",
                confidence=0.91,
                method_ref="rd01-bge-m3-cosine@v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="High cosine similarity between passages across sections.",
                section_id="sec-sum",
                section_heading="Summary",
                section_type="summary",
                span=(0, 29),
                writer_note="Similar wording appears in Summary and Results.",
                evidence={"cosine": 0.91, "reasons": ["cross_section_similarity"]},
                pair=pair,
            ),
            dict(
                node_id="n3",
                level="sentence",
                kind="contextual_density",
                subkind="framing_metadiscourse",
                label="Contextual density",
                confidence=0.82,
                method_ref="d192-contextual-density-v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Sentence performs section framing with low concrete density.",
                section_id="sec-intro",
                section_heading="1. Introduction",
                section_type="introduction",
                span=(0, 42),
                writer_note="Structural framing sentence with no numeric quantities.",
                evidence={"concrete_density": 0.0, "reasons": ["metadiscourse_role", "framing_phrase"]},
            ),
            dict(
                node_id="sec-res",
                level="section",
                kind="section_pacing",
                subkind="section_pacing_envelope",
                label="Section pacing",
                confidence=1.0,
                method_ref="d192-move-budget-pacing-v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Word count lies above reference p90.",
                section_id="sec-res",
                section_heading="3. Results",
                section_type="results",
                span=None,
                writer_note="Longer than typical Results sections in reference set (n_docs=10).",
                evidence={"metric": "word_count", "direction": "above_envelope", "n_docs": 10},
            ),
            dict(
                node_id="n1",
                level="sentence",
                kind="cross_section_consistency",
                subkind="quantity_conflict",
                label="Quantity discrepancy",
                confidence=0.95,
                method_ref="d192-cross-section-numerical",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Different values reported for throughput across sections.",
                section_id="sec-sum",
                section_heading="Summary",
                section_type="summary",
                span=(16, 45),
                writer_note="Summary reports 120 req/s while Results reports 180 req/s.",
                evidence={"shared_anchors": ["throughput"]},
                pair=pair,
            ),
            dict(
                node_id="doc-1",
                level="document",
                kind="source_coverage",
                subkind="unaddressed_source_item",
                label="Unaddressed source item",
                confidence=0.88,
                method_ref="d192-source-coverage-v1",
                layer="confirmed",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Source item has no matching sentence in the draft.",
                section_id="doc-1",
                section_heading="",
                section_type="document",
                span=None,
                writer_note="No draft passage addresses this source fact yet.",
                evidence={"fact_text": "Cooling capacity was 45 kW."},
            ),
        ]

        for kwargs in cases:
            with self.subTest(kind=kwargs["kind"], subkind=kwargs["subkind"]):
                sig = build_signal_v2(**kwargs)
                self.assertEqual(sig["schema"], SIGNAL_SCHEMA_V2)
                validated = validate_signal_v2(json.loads(json.dumps(sig)))
                self.assertEqual(validated["kind"], kwargs["kind"])
                self.assertEqual(validated["subkind"], kwargs["subkind"])

    def test_required_pair_and_level_and_label_rules(self) -> None:
        prov = _sample_provenance()
        pair = _sample_pair()

        # redundancy requires pair, subkind="repeated_passage", label="Repeated passage"
        with self.assertRaises(ValueError):
            build_signal_v2(
                node_id="n1",
                level="sentence",
                kind="redundancy",
                subkind="repeated_passage",
                label="Repeated passage",
                confidence=0.9,
                method_ref="rd01@v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Repeated wording.",
                section_id="sec-1",
                section_heading="Summary",
                section_type="summary",
                pair=None,
            )
        with self.assertRaises(ValueError):
            build_signal_v2(
                node_id="n1",
                level="sentence",
                kind="redundancy",
                subkind="repeated_passage",
                label="Redundancy",
                confidence=0.9,
                method_ref="rd01@v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Repeated wording.",
                section_id="sec-1",
                section_heading="Summary",
                section_type="summary",
                pair=pair,
            )

        # cross_section_consistency requires pair
        with self.assertRaises(ValueError):
            build_signal_v2(
                node_id="n1",
                level="sentence",
                kind="cross_section_consistency",
                subkind="date_conflict",
                label="Date discrepancy",
                confidence=0.9,
                method_ref="d192-cross-section-numerical",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Different dates.",
                section_id="sec-1",
                section_heading="Summary",
                section_type="summary",
                pair=None,
            )

        # section_pacing requires level="section"
        with self.assertRaises(ValueError):
            build_signal_v2(
                node_id="n1",
                level="sentence",
                kind="section_pacing",
                subkind="length_outside_envelope",
                label="Section pacing",
                confidence=1.0,
                method_ref="d192-move-budget-pacing-v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Length outside envelope.",
                section_id="sec-1",
                section_heading="Results",
                section_type="results",
            )

    def test_non_directive_validation_blocks_banned_terms_and_allows_bookkeeping(self) -> None:
        prov = _sample_provenance()
        base = dict(
            node_id="n1",
            level="sentence",
            kind="contextual_density",
            subkind="low_concrete_density",
            label="Contextual density",
            confidence=0.75,
            method_ref="d192-contextual-density-v1",
            layer="provisional",
            computed_at="2026-12-26T16:00:00Z",
            provenance=prov,
            observation="Low concrete density in bookkeeping note.",
            section_id="sec-1",
            section_heading="Methods",
            section_type="methods",
            writer_note="Bookkeeping transition sentence with zero quantities.",
            evidence={"reasons": ["low_concrete_density"]},
        )
        # "bookkeeping" must NOT be falsely flagged for "keeping"
        clean = build_signal_v2(**base)
        self.assertEqual(clean["schema"], SIGNAL_SCHEMA_V2)

        banned_phrases = (
            "bloated paragraph",
            "bloat detected",
            "verbose wording",
            "high verbosity",
            "wordy sentence",
            "shorten this line",
            "shortening candidate",
            "condense passage",
            "eliminate repetition",
            "must_fix issue",
            "must fix now",
            "should_cut here",
            "should trim this",
            "should-delete",
            "should remove phrase",
            "should rewrite soon",
            "should shorten it",
        )
        for phrase in banned_phrases:
            with self.subTest(field="writer_note", phrase=phrase):
                with self.assertRaises(ValueError):
                    build_signal_v2(**{**base, "writer_note": phrase})
            with self.subTest(field="label", phrase=phrase):
                with self.assertRaises(ValueError):
                    build_signal_v2(**{**base, "label": phrase})
            with self.subTest(field="method_ref", phrase=phrase):
                with self.assertRaises(ValueError):
                    build_signal_v2(**{**base, "method_ref": phrase})
            with self.subTest(field="reasons", phrase=phrase):
                with self.assertRaises(ValueError):
                    build_signal_v2(**{**base, "evidence": {"reasons": [phrase]}})


class FormatSignalsForLlmContextTest(unittest.TestCase):
    def test_splits_groups_attaches_epistemic_notice_and_strips_internal_identifiers(self) -> None:
        prov = _sample_provenance()
        pair = _sample_pair()
        sigs = [
            build_signal_v2(
                node_id="n1",
                level="sentence",
                kind="redundancy",
                subkind="repeated_passage",
                label="Repeated passage",
                confidence=0.91,
                method_ref="rd01-bge-m3@v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Similar passage appears in two sections.",
                section_id="sec-sum",
                section_heading="Summary",
                section_type="summary",
                writer_note="Repeated passage across Summary and Results.",
                evidence={"source_cls": "FluffCandidate", "helper": "detect_fluff"},
                pair=pair,
            ),
            build_signal_v2(
                node_id="n2",
                level="sentence",
                kind="contextual_density",
                subkind="low_concrete_density",
                label="Contextual density",
                confidence=0.78,
                method_ref="d192-contextual-density-v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Low concrete density.",
                section_id="sec-intro",
                section_heading="Introduction",
                section_type="introduction",
                writer_note="Low concrete density observation.",
                evidence={"concrete_density": 0.0},
            ),
            build_signal_v2(
                node_id="sec-res",
                level="section",
                kind="section_pacing",
                subkind="section_pacing_envelope",
                label="Section pacing",
                confidence=1.0,
                method_ref="d192-move-budget-pacing-v1",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Above p90 length.",
                section_id="sec-res",
                section_heading="Results",
                section_type="results",
                writer_note="Length above reference p90.",
            ),
            build_signal_v2(
                node_id="n1",
                level="sentence",
                kind="cross_section_consistency",
                subkind="quantity_conflict",
                label="Quantity discrepancy",
                confidence=0.95,
                method_ref="d192-cross-section-numerical",
                layer="provisional",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Quantity discrepancy across sections.",
                section_id="sec-sum",
                section_heading="Summary",
                section_type="summary",
                writer_note="120 req/s vs 180 req/s.",
                pair=pair,
            ),
            build_signal_v2(
                node_id="doc-1",
                level="document",
                kind="source_coverage",
                subkind="unaddressed_source_item",
                label="Unaddressed source item",
                confidence=0.88,
                method_ref="d192-source-coverage-v1",
                layer="confirmed",
                computed_at="2026-12-26T16:00:00Z",
                provenance=prov,
                observation="Source fact unaddressed.",
                section_id="doc-1",
                section_heading="",
                section_type="document",
                writer_note="Unaddressed source item.",
                evidence={"fact_text": "Cooling capacity was 45 kW."},
            ),
        ]

        ctx = format_signals_for_llm_context(sigs)
        self.assertEqual(ctx["schema"], SIGNAL_SCHEMA_V2)
        self.assertEqual(ctx["epistemic_notice"], EPISTEMIC_NOTICE_V2)
        self.assertTrue(ctx["epistemic_notice"].strip())

        grounding_kinds = [s["kind"] for s in ctx["grounding_and_consistency"]]
        structural_kinds = [s["kind"] for s in ctx["structural_awareness_only"]]
        self.assertEqual(grounding_kinds, ["cross_section_consistency", "source_coverage"])
        self.assertEqual(
            structural_kinds,
            ["repeated_passage", "contextual_density", "section_pacing"],
        )

        serialized = json.dumps(ctx)
        for forbidden in ("FluffCandidate", "detect_fluff", "redundancy"):
            self.assertNotIn(forbidden, serialized)


if __name__ == "__main__":
    unittest.main()
