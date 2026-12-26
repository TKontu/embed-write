"""Unit tests for D-192 Priority 2: cross-section numerical & factual consistency."""

from __future__ import annotations

import json
import unittest

from analysis.cross_section_consistency import (
    CrossSectionReport,
    DEFAULT_TARGET_ROLES,
    DateMention,
    FactualContradiction,
    METHOD_REF_FACTUAL,
    METHOD_REF_NUMERICAL,
    METHOD_REF_REPORT,
    NumericalConflict,
    QuantityMention,
    SectionSentence,
    check_cross_section_consistency,
    extract_date_mentions,
    extract_quantity_mentions,
    find_factual_contradictions,
    find_numerical_conflicts,
    strip_non_prose_tokens,
)
from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.signals import BANNED_WORDS, lint_non_directive_label


def _collect_strings(obj: object) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(_collect_strings(k))
            out.extend(_collect_strings(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_collect_strings(item))
    return out


class TestValidationAndSanitization(unittest.TestCase):
    def test_section_sentence_validation_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            SectionSentence("", "sec1", "summary", "Latency was 500 ms.")
        with self.assertRaises(ValueError):
            SectionSentence("n1", "   ", "summary", "Latency was 500 ms.")
        with self.assertRaises(ValueError):
            SectionSentence("n1", "sec1", "", "Latency was 500 ms.")
        with self.assertRaises(ValueError):
            SectionSentence("n1", "sec1", "summary", "   ")
        with self.assertRaises(ValueError):
            SectionSentence("n1", "sec1", "summary", "Text.", embedding=[True, 0.5])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            SectionSentence("n1", "sec1", "summary", "Text.", embedding=[float("nan"), 1.0])
        with self.assertRaises(ValueError):
            SectionSentence("n1", "sec1", "summary", "Text.", embedding=[float("inf"), 1.0])
        with self.assertRaises(ValueError):
            SectionSentence("n1", "sec1", "summary", "Text.", embedding=[])

    def test_tolerance_and_parameter_validation_fails_closed(self) -> None:
        sents = [
            SectionSentence("n1", "s1", "summary", "Error rate was 12.4%."),
            SectionSentence("n2", "s2", "results", "Error rate was 18.2%."),
        ]
        for kwargs in (
            {"rel_tol": True},
            {"rel_tol": -0.01},
            {"rel_tol": float("nan")},
            {"abs_tol": float("inf")},
            {"abs_tol": -1.0},
            {"min_context_overlap": 1.5},
            {"min_context_overlap": -0.1},
            {"min_context_overlap": True},
            {"min_shared_anchors": 0},
            {"min_shared_anchors": True},
            {"max_pairs": -1},
            {"max_pairs": False},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((ValueError, TypeError)):
                    find_numerical_conflicts(sents, **kwargs)  # type: ignore[arg-type]

        for kwargs in (
            {"contradiction_threshold": True},
            {"contradiction_threshold": 1.2},
            {"contradiction_threshold": float("nan")},
            {"min_similarity": -0.2},
            {"min_similarity": float("inf")},
            {"max_pairs": -5},
            {"max_pairs": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((ValueError, TypeError)):
                    find_factual_contradictions(sents, **kwargs)  # type: ignore[arg-type]

    def test_strip_urls_markdown_links_and_citations(self) -> None:
        raw = (
            "See [benchmark v2](https://example.org/2024/v2) and "
            "https://example.org/2025/report.pdf [@smith2020; @jones2021] "
            "doi:10.1234/2024.99 for latency 500 ms."
        )
        cleaned = strip_non_prose_tokens(raw)
        self.assertEqual(len(cleaned), len(raw))
        quantities = extract_quantity_mentions(raw)
        dates = extract_date_mentions(raw)
        self.assertEqual(len(dates), 0)
        self.assertEqual(len(quantities), 1)
        self.assertAlmostEqual(quantities[0].value, 0.5)
        self.assertEqual(quantities[0].dimension, "time")


class TestNumericalConflicts(unittest.TestCase):
    def test_percentage_conflict_across_summary_and_results(self) -> None:
        sents = [
            SectionSentence("n1", "sec-sum", "summary", "The model error rate was 12.4%."),
            SectionSentence("n2", "sec-res", "results", "Measured model error rate reached 18.2%."),
        ]
        conflicts = find_numerical_conflicts(sents)
        self.assertEqual(len(conflicts), 1)
        c = conflicts[0]
        self.assertIsInstance(c, NumericalConflict)
        self.assertEqual(c.node_id_a, "n1")
        self.assertEqual(c.section_id_a, "sec-sum")
        self.assertEqual(c.node_id_b, "n2")
        self.assertEqual(c.section_id_b, "sec-res")
        self.assertEqual(c.kind, "quantity_conflict")
        self.assertIsInstance(c.mention_a, QuantityMention)
        self.assertIsInstance(c.mention_b, QuantityMention)
        self.assertAlmostEqual(c.mention_a.value, 12.4)
        self.assertAlmostEqual(c.mention_b.value, 18.2)
        self.assertIn("error", c.shared_anchors)

    def test_unit_conversion_conflict_and_agreement(self) -> None:
        conflict_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Median inference latency was 500 ms."),
            SectionSentence("n2", "sec-res", "results", "Median inference latency was 2.0 s."),
        ]
        conflicts = find_numerical_conflicts(conflict_sents)
        self.assertEqual(len(conflicts), 1)
        self.assertAlmostEqual(conflicts[0].mention_a.value, 0.5)
        self.assertAlmostEqual(conflicts[0].mention_b.value, 2.0)

        agree_sents = [
            SectionSentence("n1", "sec-sum", "summary", "The corridor length is 1.5 km."),
            SectionSentence("n2", "sec-res", "results", "Surveyed corridor length was 1500 m."),
        ]
        self.assertEqual(find_numerical_conflicts(agree_sents), [])

        agree_time = [
            SectionSentence("n1", "sec-sum", "summary", "Median inference latency was 500 ms."),
            SectionSentence("n2", "sec-res", "results", "Median inference latency was 0.5 s."),
        ]
        self.assertEqual(find_numerical_conflicts(agree_time), [])

    def test_currency_scale_conflict(self) -> None:
        sents = [
            SectionSentence("n1", "sec-sum", "summary", "Total project budget was EUR 1.2M."),
            SectionSentence("n2", "sec-con", "conclusion", "Final project budget reached EUR 2.5M."),
        ]
        conflicts = find_numerical_conflicts(sents)
        self.assertEqual(len(conflicts), 1)
        self.assertAlmostEqual(conflicts[0].mention_a.value, 1.2e6)
        self.assertAlmostEqual(conflicts[0].mention_b.value, 2.5e6)

    def test_unrelated_metrics_not_flagged(self) -> None:
        sents = [
            SectionSentence("n1", "sec-sum", "summary", "Training dropout rate was 10%."),
            SectionSentence("n2", "sec-res", "results", "Battery efficiency improved by 45%."),
        ]
        self.assertEqual(find_numerical_conflicts(sents), [])

    def test_same_section_numbers_not_flagged(self) -> None:
        sents = [
            SectionSentence("n1", "sec-res", "results", "Baseline error rate was 12.4%."),
            SectionSentence("n2", "sec-res", "results", "Baseline error rate was 18.2%."),
        ]
        self.assertEqual(find_numerical_conflicts(sents), [])

    def test_url_and_citation_digits_ignored(self) -> None:
        sents = [
            SectionSentence(
                "n1",
                "sec-sum",
                "summary",
                "Release schedule follows [@smith2020] and https://example.org/2024/v2.",
            ),
            SectionSentence(
                "n2",
                "sec-res",
                "results",
                "Release schedule follows [@jones2021] and [spec](https://example.org/2025/v3).",
            ),
        ]
        self.assertEqual(find_numerical_conflicts(sents), [])

    def test_unitless_quantities_require_two_shared_anchors(self) -> None:
        weak_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Cohort included 42 participants."),
            SectionSentence("n2", "sec-res", "results", "Benchmark used 96 participants."),
        ]
        self.assertEqual(find_numerical_conflicts(weak_sents), [])

        strong_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Clinical trial cohort included 42 participants."),
            SectionSentence("n2", "sec-res", "results", "Clinical trial cohort included 96 participants."),
        ]
        conflicts = find_numerical_conflicts(strong_sents)
        self.assertEqual(len(conflicts), 1)
        self.assertGreaterEqual(len(conflicts[0].shared_anchors), 2)

    def test_section_pairs_filter(self) -> None:
        sents = [
            SectionSentence("n1", "sec-intro", "introduction", "Error rate was 12.4%."),
            SectionSentence("n2", "sec-meth", "methods", "Error rate was 18.2%."),
            SectionSentence("n3", "sec-res", "results", "Error rate was 22.0%."),
        ]
        conflicts = find_numerical_conflicts(
            sents,
            section_pairs=[("introduction", "results")],
        )
        self.assertEqual(len(conflicts), 1)
        self.assertEqual({conflicts[0].section_type_a, conflicts[0].section_type_b}, {"introduction", "results"})


class TestDateConflicts(unittest.TestCase):
    def test_conflicting_dates_and_years_flagged(self) -> None:
        sents = [
            SectionSentence("n1", "sec-sum", "summary", "Platform launch deadline is December 2026."),
            SectionSentence("n2", "sec-con", "conclusion", "Platform launch deadline is March 2027."),
        ]
        conflicts = find_numerical_conflicts(sents)
        self.assertEqual(len(conflicts), 1)
        c = conflicts[0]
        self.assertEqual(c.kind, "date_conflict")
        self.assertIsInstance(c.mention_a, DateMention)
        self.assertIsInstance(c.mention_b, DateMention)
        self.assertEqual(c.mention_a.canonical, "2026-12")
        self.assertEqual(c.mention_b.canonical, "2027-03")

        iso_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Clinical audit completed on 2025-04-10."),
            SectionSentence("n2", "sec-res", "results", "Clinical audit completed on 2025-05-12."),
        ]
        iso_conflicts = find_numerical_conflicts(iso_sents)
        self.assertEqual(len(iso_conflicts), 1)
        self.assertEqual(iso_conflicts[0].mention_a.canonical, "2025-04-10")
        self.assertEqual(iso_conflicts[0].mention_b.canonical, "2025-05-12")

        year_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Field survey began in 2023."),
            SectionSentence("n2", "sec-res", "results", "Field survey began in 2025."),
        ]
        year_conflicts = find_numerical_conflicts(year_sents)
        self.assertEqual(len(year_conflicts), 1)
        self.assertEqual(year_conflicts[0].mention_a.canonical, "2023")
        self.assertEqual(year_conflicts[0].mention_b.canonical, "2025")

    def test_matching_or_compatible_dates_not_flagged(self) -> None:
        same_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Platform launch deadline is Dec 2026."),
            SectionSentence("n2", "sec-con", "conclusion", "Platform launch deadline is December 2026."),
        ]
        self.assertEqual(find_numerical_conflicts(same_sents), [])

        compatible_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Platform launch deadline is 2026."),
            SectionSentence("n2", "sec-con", "conclusion", "Platform launch deadline is 2026-12-15."),
        ]
        self.assertEqual(find_numerical_conflicts(compatible_sents), [])

    def test_unit_attached_or_decimal_numbers_not_treated_as_years(self) -> None:
        self.assertEqual(extract_date_mentions("The tunnel spans 2000 m and cost EUR 2020."), [])
        self.assertEqual(extract_date_mentions("Observed value was 2024.5 units."), [])
        dates = extract_date_mentions("In 2023, the field survey began.")
        self.assertEqual(len(dates), 1)
        self.assertEqual(dates[0].canonical, "2023")


class TestFactualContradictions(unittest.TestCase):
    def test_none_nli_fn_returns_empty_cleanly(self) -> None:
        sents = [
            SectionSentence(
                "n1",
                "sec-sum",
                "summary",
                "The cache reduced memory usage significantly.",
                role="report_finding",
            ),
            SectionSentence(
                "n2",
                "sec-res",
                "results",
                "The cache increased memory usage significantly.",
                marks=("states_own_conclusion",),
            ),
        ]
        self.assertEqual(find_factual_contradictions(sents, nli_fn=None), [])

    def test_injected_nli_fn_filters_checks_both_directions_and_respects_threshold(self) -> None:
        calls: list[tuple[str, str]] = []

        def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
            calls.append((premise, hypothesis))
            # Asymmetric contradiction: only (b, a) exceeds threshold 0.70.
            if "increased" in premise and "reduced" in hypothesis:
                return EntailmentResult(
                    label=LABEL_CONTRADICTS,
                    entailment_prob=0.05,
                    neutral_prob=0.10,
                    contradiction_prob=0.85,
                    rationale="opposite direction reported",
                )
            return EntailmentResult(
                label=LABEL_NEUTRAL,
                entailment_prob=0.10,
                neutral_prob=0.60,
                contradiction_prob=0.30,
                rationale="uncertain direction",
            )

        sents = [
            SectionSentence(
                "n1",
                "sec-sum",
                "summary",
                "The adaptive cache reduced memory usage across benchmarks.",
                role="report_finding",
                embedding=(1.0, 0.0, 0.0),
            ),
            SectionSentence(
                "n2",
                "sec-res",
                "results",
                "The adaptive cache increased memory usage across benchmarks.",
                marks=("states_own_conclusion",),
                embedding=(0.9, 0.43588989, 0.0),
            ),
            # Ignored: non-target section type
            SectionSentence(
                "n3",
                "sec-meth",
                "methods",
                "The adaptive cache increased memory usage across benchmarks.",
                role="report_finding",
                embedding=(1.0, 0.0, 0.0),
            ),
            # Ignored: neither target role nor target mark
            SectionSentence(
                "n4",
                "sec-con",
                "conclusion",
                "The adaptive cache increased memory usage across benchmarks.",
                role="background",
                embedding=(1.0, 0.0, 0.0),
            ),
            # Ignored: below min_similarity with all candidates
            SectionSentence(
                "n5",
                "sec-con",
                "conclusion",
                "Unrelated orthogonal finding.",
                role="report_finding",
                embedding=(0.0, 0.0, 1.0),
            ),
        ]

        contradictions = find_factual_contradictions(
            sents,
            nli_fn=fake_nli,
            contradiction_threshold=0.70,
            min_similarity=0.25,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(contradictions), 1)
        fc = contradictions[0]
        self.assertIsInstance(fc, FactualContradiction)
        self.assertEqual(fc.node_id_a, "n1")
        self.assertEqual(fc.node_id_b, "n2")
        self.assertAlmostEqual(fc.contradiction_prob, 0.85)
        self.assertGreaterEqual(fc.similarity, 0.89)

        # Raising threshold above 0.85 suppresses the flag.
        self.assertEqual(
            find_factual_contradictions(
                sents,
                nli_fn=fake_nli,
                contradiction_threshold=0.90,
                min_similarity=0.25,
            ),
            [],
        )

    def test_lexical_prefilter_when_embeddings_absent(self) -> None:
        def always_entails(premise: str, hypothesis: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_ENTAILS,
                entailment_prob=0.90,
                neutral_prob=0.05,
                contradiction_prob=0.05,
            )

        sents = [
            SectionSentence(
                "n1",
                "sec-abs",
                "abstract",
                "Quantized weights reduced inference latency across models.",
                role="report_finding",
            ),
            SectionSentence(
                "n2",
                "sec-con",
                "conclusion",
                "Quantized weights lowered inference latency across models.",
                marks=("states_own_conclusion",),
            ),
        ]
        report = check_cross_section_consistency(sents, nli_fn=always_entails)
        self.assertEqual(report.pairs_checked_factual, 1)
        self.assertEqual(report.factual_contradictions, ())

    def test_d161_default_target_roles_and_d199_paired_context_fields(self) -> None:
        self.assertEqual(
            DEFAULT_TARGET_ROLES,
            ("report_finding_or_observation", "report_finding"),
        )

        def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_CONTRADICTS,
                entailment_prob=0.05,
                neutral_prob=0.10,
                contradiction_prob=0.85,
                rationale="conflicting finding",
            )

        ctx_a = "Overview paragraph. Error rate was 12.4% in pilot runs. End."
        ctx_b = "Results paragraph. Error rate was 18.2% in pilot runs. End."
        sents = [
            SectionSentence(
                "n1",
                "sec-sum",
                "summary",
                "Error rate was 12.4% in pilot runs.",
                role="report_finding_or_observation",
                context_text=ctx_a,
                highlight_span=(20, 55),
            ),
            SectionSentence(
                "n2",
                "sec-res",
                "results",
                "Error rate was 18.2% in pilot runs.",
                role="report_finding_or_observation",
                context_text=ctx_b,
                highlight_span=(19, 54),
            ),
        ]
        report = check_cross_section_consistency(sents, nli_fn=fake_nli)
        self.assertEqual(len(report.numerical_conflicts), 1)
        nc = report.numerical_conflicts[0]
        self.assertEqual(nc.context_text_a, ctx_a)
        self.assertEqual(nc.highlight_span_a, (20, 55))
        self.assertEqual(nc.context_text_b, ctx_b)
        self.assertEqual(nc.highlight_span_b, (19, 54))
        nc_payload = nc.to_payload()
        self.assertEqual(nc_payload["context_text_a"], ctx_a)
        self.assertEqual(nc_payload["highlight_span_a"], [20, 55])

        self.assertEqual(len(report.factual_contradictions), 1)
        fc = report.factual_contradictions[0]
        self.assertEqual(fc.context_text_a, ctx_a)
        self.assertEqual(fc.highlight_span_a, (20, 55))
        self.assertEqual(fc.context_text_b, ctx_b)
        self.assertEqual(fc.highlight_span_b, (19, 54))
        fc_payload = fc.to_payload()
        self.assertEqual(fc_payload["context_text_b"], ctx_b)
        self.assertEqual(fc_payload["highlight_span_b"], [19, 54])


class TestScaleBoundsAndInvariantI8(unittest.TestCase):
    def test_max_pairs_bounds_work_and_sets_truncated(self) -> None:
        sents = [
            SectionSentence(
                f"n{i}",
                f"sec-{i}",
                "results" if i % 2 == 0 else "summary",
                f"Model error rate was {10 + i}%.",
                role="report_finding",
            )
            for i in range(12)
        ]
        report = check_cross_section_consistency(sents, max_pairs_numerical=5)
        self.assertIsInstance(report, CrossSectionReport)
        self.assertTrue(report.truncated)
        self.assertEqual(report.pairs_checked_numerical, 5)
        self.assertLessEqual(len(report.numerical_conflicts), 5)

    def test_to_payload_json_serializable_and_i8_clean(self) -> None:
        def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_CONTRADICTS,
                entailment_prob=0.05,
                neutral_prob=0.10,
                contradiction_prob=0.85,
                rationale="conflicting directional claim",
            )

        sents = [
            SectionSentence(
                "n1",
                "sec-sum",
                "summary",
                "Error rate was 12.4% on 2026-01-10 and latency fell.",
                role="report_finding",
            ),
            SectionSentence(
                "n2",
                "sec-res",
                "results",
                "Error rate was 18.2% on 2026-02-15 and latency rose.",
                marks=("states_own_conclusion",),
            ),
        ]
        report = check_cross_section_consistency(sents, nli_fn=fake_nli)
        payload = report.to_payload()
        # Must round-trip through JSON cleanly.
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        self.assertEqual(decoded, payload)
        self.assertGreaterEqual(len(payload["numerical_conflicts"]), 1)
        self.assertEqual(len(payload["factual_contradictions"]), 1)

        # Invariant I8 & D-197: none of the banned words appear in any key or emitted string.
        all_strings = _collect_strings(payload)
        for text in all_strings:
            lowered = text.lower()
            for banned in BANNED_WORDS:
                self.assertNotIn(
                    banned,
                    lowered,
                    msg=f"Invariant I8 violation: banned word {banned!r} in {text!r}",
                )
            if text.strip():
                lint_non_directive_label(text)

    def test_d197_non_directive_enforcement_on_constants_and_dataclasses(self) -> None:
        for const in (METHOD_REF_NUMERICAL, METHOD_REF_FACTUAL, METHOD_REF_REPORT):
            self.assertEqual(lint_non_directive_label(const), const)

        qm_a = QuantityMention(12.4, "%", "ratio", (0, 5), "12.4%", ("error",))
        qm_b = QuantityMention(18.2, "%", "ratio", (0, 5), "18.2%", ("error",))

        for bad_kind in ("filler_conflict", "cuttable_number", "quality_mismatch", "score_drift"):
            with self.subTest(bad_kind=bad_kind), self.assertRaises(ValueError):
                NumericalConflict(
                    node_id_a="n1",
                    section_id_a="s1",
                    section_type_a="summary",
                    mention_a=qm_a,
                    node_id_b="n2",
                    section_id_b="s2",
                    section_type_b="results",
                    mention_b=qm_b,
                    shared_anchors=("error",),
                    context_overlap=1.0,
                    kind=bad_kind,
                )

        for bad_ref in ("d192-trim-numerical", "d192-fluff-check", "d192-quality-ref"):
            with self.subTest(bad_ref=bad_ref), self.assertRaises(ValueError):
                NumericalConflict(
                    node_id_a="n1",
                    section_id_a="s1",
                    section_type_a="summary",
                    mention_a=qm_a,
                    node_id_b="n2",
                    section_id_b="s2",
                    section_type_b="results",
                    mention_b=qm_b,
                    shared_anchors=("error",),
                    context_overlap=1.0,
                    kind="quantity_conflict",
                    method_ref=bad_ref,
                )

        for bad_rationale in (
            "Trim this conflicting claim",
            "Delete the earlier sentence",
            "Rewrite for coherence",
            "Keep only the second figure",
            "Quality score drops here",
        ):
            with self.subTest(bad_rationale=bad_rationale), self.assertRaises(ValueError):
                FactualContradiction(
                    node_id_a="n1",
                    section_id_a="s1",
                    section_type_a="summary",
                    text_a="Latency fell.",
                    node_id_b="n2",
                    section_id_b="s2",
                    section_type_b="results",
                    text_b="Latency rose.",
                    contradiction_prob=0.85,
                    entailment_prob=0.05,
                    neutral_prob=0.10,
                    similarity=0.8,
                    rationale=bad_rationale,
                )

        with self.assertRaises(ValueError):
            FactualContradiction(
                node_id_a="n1",
                section_id_a="s1",
                section_type_a="summary",
                text_a="Latency fell.",
                node_id_b="n2",
                section_id_b="s2",
                section_type_b="results",
                text_b="Latency rose.",
                contradiction_prob=0.85,
                entailment_prob=0.05,
                neutral_prob=0.10,
                similarity=0.8,
                rationale="",
                method_ref="d192-remove-nli",
            )

        # Empty rationale and document prose with banned words are allowed.
        ok_fc = FactualContradiction(
            node_id_a="n1",
            section_id_a="s1",
            section_type_a="summary",
            text_a="The quality score will keep rising.",
            node_id_b="n2",
            section_id_b="s2",
            section_type_b="results",
            text_b="The quality score will not keep rising.",
            contradiction_prob=0.85,
            entailment_prob=0.05,
            neutral_prob=0.10,
            similarity=0.9,
            rationale="",
        )
        self.assertEqual(ok_fc.rationale, "")

        with self.assertRaises(ValueError):
            CrossSectionReport(
                numerical_conflicts=(),
                factual_contradictions=(),
                pairs_checked_numerical=0,
                pairs_checked_factual=0,
                truncated=False,
                method_ref="d192-fluff-report",
            )

    def test_priority_sections_checked_first_under_truncation(self) -> None:
        sents = [
            SectionSentence("n1", "sec-app1", "appendix", "Model error rate was 11.0%."),
            SectionSentence("n2", "sec-app2", "background", "Model error rate was 21.0%."),
            SectionSentence("n3", "sec-sum", "summary", "Model error rate was 12.4%."),
            SectionSentence("n4", "sec-res", "results", "Model error rate was 18.2%."),
        ]
        report = check_cross_section_consistency(sents, max_pairs_numerical=1)
        self.assertTrue(report.truncated)
        self.assertEqual(report.pairs_checked_numerical, 1)
        self.assertEqual(len(report.numerical_conflicts), 1)
        c = report.numerical_conflicts[0]
        self.assertEqual({c.section_type_a, c.section_type_b}, {"summary", "results"})

    def test_embedding_dim_mismatch_and_bad_nli_return_fail_closed(self) -> None:
        sents = [
            SectionSentence("n1", "s1", "summary", "Latency fell.", role="report_finding", embedding=(1.0, 0.0)),
            SectionSentence("n2", "s2", "results", "Latency rose.", role="report_finding", embedding=(1.0, 0.0, 0.0)),
        ]
        with self.assertRaises(ValueError):
            find_factual_contradictions(
                sents,
                nli_fn=lambda a, b: EntailmentResult(LABEL_NEUTRAL, 0.1, 0.8, 0.1),
            )

        sents_ok = [
            SectionSentence("n1", "s1", "summary", "Latency fell.", role="report_finding"),
            SectionSentence("n2", "s2", "results", "Latency rose.", role="report_finding"),
        ]
        with self.assertRaises(TypeError):
            find_factual_contradictions(sents_ok, nli_fn=lambda a, b: "not-a-result")  # type: ignore[arg-type,return-value]

    def test_score_batch_called_once_and_matches_per_pair_exactly(self) -> None:
        sents = [
            SectionSentence(
                "n1",
                "s1",
                "summary",
                "System throughput increased under thermal load.",
                role="report_finding",
            ),
            SectionSentence(
                "n2",
                "s2",
                "results",
                "System throughput decreased under thermal load.",
                role="report_finding",
            ),
            SectionSentence(
                "n3",
                "s3",
                "conclusion",
                "System throughput remained unchanged under thermal load.",
                role="report_finding",
            ),
        ]

        def score_pair(a: str, b: str) -> EntailmentResult:
            if ("increased" in a and "decreased" in b) or ("decreased" in a and "increased" in b):
                return EntailmentResult(LABEL_CONTRADICTS, 0.04, 0.08, 0.88)
            if ("increased" in a and "unchanged" in b) or ("unchanged" in a and "increased" in b):
                return EntailmentResult(LABEL_CONTRADICTS, 0.05, 0.15, 0.80)
            return EntailmentResult(LABEL_NEUTRAL, 0.10, 0.80, 0.10)

        # Plain lambda (no score_batch) baseline
        per_pair_calls: list[tuple[str, str]] = []
        plain_fn = lambda a, b: (per_pair_calls.append((a, b)), score_pair(a, b))[1]
        expected = check_cross_section_consistency(sents, nli_fn=plain_fn)
        self.assertGreater(len(per_pair_calls), 0)
        self.assertGreaterEqual(len(expected.factual_contradictions), 2)

        # Batched scorer: single-pair __call__ must NOT be invoked when score_batch exists
        batch_calls: list[list[tuple[str, str]]] = []

        class BatchedNLI:
            def __call__(self, a: str, b: str) -> EntailmentResult:
                raise AssertionError("per-pair __call__ must not be used when score_batch exists")

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[EntailmentResult]:
                batch_calls.append(list(pairs))
                return [score_pair(a, b) for a, b in pairs]

        batched = check_cross_section_consistency(sents, nli_fn=BatchedNLI())
        self.assertEqual(len(batch_calls), 1)
        self.assertEqual(batch_calls[0], per_pair_calls)
        self.assertEqual(batched, expected)

        # Fail-closed on mismatched length or non-EntailmentResult from score_batch
        class BadLenNLI:
            def __call__(self, a: str, b: str) -> EntailmentResult:
                return score_pair(a, b)

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[EntailmentResult]:
                return []

        with self.assertRaises(ValueError):
            find_factual_contradictions(sents, nli_fn=BadLenNLI())

        class BadTypeNLI:
            def __call__(self, a: str, b: str) -> EntailmentResult:
                return score_pair(a, b)

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[object]:
                return ["not-a-result"] * len(pairs)

        with self.assertRaises(TypeError):
            find_factual_contradictions(sents, nli_fn=BadTypeNLI())  # type: ignore[arg-type]


class TestMultiMentionSetReconciliation(unittest.TestCase):
    """D-192 P2 Residual #1: 1-to-1 set reconciliation across cross-section sentence pairs."""

    def test_identical_multi_quantity_sentence_across_sections_yields_zero_conflicts(self) -> None:
        text = "Latency dropped from 120 ms to 40 ms."
        sents = [
            SectionSentence("n1", "sec-sum", "summary", text),
            SectionSentence("n2", "sec-res", "results", text),
        ]
        self.assertEqual(find_numerical_conflicts(sents), [])

        # Unit-equivalent identical multi-quantity pair also reconciles to zero conflicts.
        sents_equiv = [
            SectionSentence("n1", "sec-sum", "summary", "Latency dropped from 500 ms to 200 ms."),
            SectionSentence("n2", "sec-res", "results", "Latency dropped from 0.5 s to 0.2 s."),
        ]
        self.assertEqual(find_numerical_conflicts(sents_equiv), [])

    def test_identical_multi_date_sentence_across_sections_yields_zero_conflicts(self) -> None:
        text = "Collected between 2018 and 2024."
        sents = [
            SectionSentence("n1", "sec-sum", "summary", text),
            SectionSentence("n2", "sec-res", "results", text),
        ]
        self.assertEqual(find_numerical_conflicts(sents), [])

        # Compatible precision dates (year-only vs ISO) in multi-date sentence also reconcile.
        sents_compat = [
            SectionSentence("n1", "sec-sum", "summary", "Collected between 2018 and 2024."),
            SectionSentence("n2", "sec-res", "results", "Collected between 2018-03-01 and 2024-11-15."),
        ]
        self.assertEqual(find_numerical_conflicts(sents_compat), [])

    def test_partial_change_multi_quantity_flags_only_residual_mismatch(self) -> None:
        sents = [
            SectionSentence("n1", "sec-sum", "summary", "Latency dropped from 120 ms to 40 ms."),
            SectionSentence("n2", "sec-res", "results", "Latency dropped from 120 ms to 60 ms."),
        ]
        conflicts = find_numerical_conflicts(sents)
        self.assertEqual(len(conflicts), 1)
        c = conflicts[0]
        self.assertEqual(c.kind, "quantity_conflict")
        self.assertIsInstance(c.mention_a, QuantityMention)
        self.assertIsInstance(c.mention_b, QuantityMention)
        self.assertAlmostEqual(c.mention_a.value, 0.04)
        self.assertAlmostEqual(c.mention_b.value, 0.06)
        # D-198 symmetric pair structure & D-197 non-directive labels.
        self.assertNotEqual(c.section_id_a, c.section_id_b)
        self.assertTrue(c.node_id_a and c.node_id_b)
        lint_non_directive_label(c.kind)
        lint_non_directive_label(c.method_ref)
        lint_non_directive_label(c.layer)

    def test_partial_change_multi_date_flags_only_residual_mismatch(self) -> None:
        sents = [
            SectionSentence("n1", "sec-sum", "summary", "Collected between 2018 and 2024."),
            SectionSentence("n2", "sec-res", "results", "Collected between 2018 and 2026."),
        ]
        conflicts = find_numerical_conflicts(sents)
        self.assertEqual(len(conflicts), 1)
        c = conflicts[0]
        self.assertEqual(c.kind, "date_conflict")
        self.assertIsInstance(c.mention_a, DateMention)
        self.assertIsInstance(c.mention_b, DateMention)
        self.assertEqual(c.mention_a.canonical, "2024")
        self.assertEqual(c.mention_b.canonical, "2026")
        self.assertNotEqual(c.section_id_a, c.section_id_b)
        self.assertTrue(c.node_id_a and c.node_id_b)
        lint_non_directive_label(c.kind)
        lint_non_directive_label(c.method_ref)
        lint_non_directive_label(c.layer)

    def test_duplicate_mention_multiset_reconciliation_cancels_one_to_one(self) -> None:
        sents = [
            SectionSentence("n1", "sec-sum", "summary", "Trial started in 2020 and repeated in 2020."),
            SectionSentence("n2", "sec-res", "results", "Trial started in 2020 and repeated in 2022."),
        ]
        conflicts = find_numerical_conflicts(sents)
        self.assertEqual(len(conflicts), 1)
        c = conflicts[0]
        self.assertEqual(c.kind, "date_conflict")
        self.assertEqual(c.mention_a.canonical, "2020")
        self.assertEqual(c.mention_b.canonical, "2022")

    def test_single_mention_quantity_and_date_recall_unchanged(self) -> None:
        qty_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Model error rate was 12.4%."),
            SectionSentence("n2", "sec-res", "results", "Model error rate was 18.2%."),
        ]
        qty_conflicts = find_numerical_conflicts(qty_sents)
        self.assertEqual(len(qty_conflicts), 1)
        self.assertEqual(qty_conflicts[0].kind, "quantity_conflict")

        date_sents = [
            SectionSentence("n1", "sec-sum", "summary", "Field survey began in 2021."),
            SectionSentence("n2", "sec-res", "results", "Field survey began in 2026."),
        ]
        date_conflicts = find_numerical_conflicts(date_sents)
        self.assertEqual(len(date_conflicts), 1)
        self.assertEqual(date_conflicts[0].kind, "date_conflict")


if __name__ == "__main__":
    unittest.main()
