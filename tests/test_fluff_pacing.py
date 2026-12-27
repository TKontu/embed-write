"""Unit tests for D-192 Priority 1: Fluff/Conciseness + Move-Budget & Length Pacing."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from analysis import fluff_pacing, signals
from analysis.fluff_pacing import (
    CONTEXTUAL_DENSITY_DISPLAY_NAME,
    CONTEXTUAL_DENSITY_ROLES,
    DEFAULT_FLUFF_FLAG,
    DEFAULT_PACING_FLAG,
    FILLER_ROLES,
    FLUFF_DISPLAY_NAME,
    FLUFF_METHOD_REF,
    METADISCOURSE_ROLES,
    NON_DIRECTIVE_BANNED_TERMS,
    PACING_DISPLAY_NAME,
    PACING_METHOD_REF,
    ContextualDensityObservation,
    DiagnosticSignal,
    FluffCandidate,
    PacingEnvelope,
    PacingHint,
    SectionProfile,
    SentenceInfo,
    assess_section_pacing,
    contextual_density_to_signals,
    detect_contextual_density,
    detect_fluff,
    fit_pacing_envelope,
    fluff_candidates_to_signals,
    lint_non_directive_label,
    pacing_hints_to_signals,
)
from analysis.signal_gates import SignalFlag
from analysis.signals import BANNED_WORDS, lint_display_name, registered_kinds


def _assert_no_banned_i8_words(testcase: unittest.TestCase, obj: object) -> None:
    """Recursively assert that no I8 or D-197 banned word appears in any key, field, or string."""
    if isinstance(obj, str):
        lowered = obj.lower()
        for word in BANNED_WORDS:
            testcase.assertNotIn(
                word,
                lowered,
                f"I8 banned word {word!r} found in {obj!r}",
            )
        if obj.strip():
            lint_non_directive_label(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_banned_i8_words(testcase, k)
            _assert_no_banned_i8_words(testcase, v)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _assert_no_banned_i8_words(testcase, item)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _assert_no_banned_i8_words(testcase, f.name)
            _assert_no_banned_i8_words(testcase, getattr(obj, f.name))


class ModuleInvariantsTest(unittest.TestCase):
    def test_no_torch_imported(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys, analysis.fluff_pacing; "
            "bad = [m for m in ('torch', 'transformers', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'I9 violation: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")

    def test_flags_default_off_and_registry_unchanged(self) -> None:
        self.assertFalse(DEFAULT_FLUFF_FLAG.enabled)
        self.assertFalse(DEFAULT_PACING_FLAG.enabled)
        self.assertEqual(len(registered_kinds()), 6)

    def test_non_directive_lint_reexported_from_signals(self) -> None:
        self.assertIs(fluff_pacing.lint_non_directive_label, signals.lint_non_directive_label)
        self.assertIs(fluff_pacing.NON_DIRECTIVE_BANNED_TERMS, signals.NON_DIRECTIVE_BANNED_TERMS)

    def test_display_names_pass_i8_and_d197_lint(self) -> None:
        self.assertEqual(lint_display_name(FLUFF_DISPLAY_NAME), FLUFF_DISPLAY_NAME)
        self.assertEqual(lint_display_name(PACING_DISPLAY_NAME), PACING_DISPLAY_NAME)
        self.assertEqual(lint_non_directive_label(FLUFF_DISPLAY_NAME), FLUFF_DISPLAY_NAME)
        self.assertEqual(lint_non_directive_label(PACING_DISPLAY_NAME), PACING_DISPLAY_NAME)
        self.assertEqual(lint_non_directive_label(DEFAULT_FLUFF_FLAG.kind), DEFAULT_FLUFF_FLAG.kind)
        self.assertEqual(lint_non_directive_label(DEFAULT_PACING_FLAG.kind), DEFAULT_PACING_FLAG.kind)
        self.assertEqual(lint_non_directive_label(FLUFF_METHOD_REF), FLUFF_METHOD_REF)
        self.assertEqual(lint_non_directive_label(PACING_METHOD_REF), PACING_METHOD_REF)
        self.assertIn("signposting_or_metadiscourse", METADISCOURSE_ROLES)
        self.assertIs(FluffCandidate, ContextualDensityObservation)
        self.assertIs(detect_fluff, detect_contextual_density)
        self.assertIs(fluff_candidates_to_signals, contextual_density_to_signals)
        self.assertEqual(FLUFF_DISPLAY_NAME, CONTEXTUAL_DENSITY_DISPLAY_NAME)
        self.assertIs(FILLER_ROLES, CONTEXTUAL_DENSITY_ROLES)

    def test_lint_non_directive_label_rejects_i8_and_d197_banned_terms(self) -> None:
        for required in (
            "quality", "score", "correct", "coherence",
            "filler", "fluff", "cuttable", "trim", "keep",
            "delete", "remove", "rewrite",
        ):
            self.assertIn(required, NON_DIRECTIVE_BANNED_TERMS)

        for bad in (
            "Quality metric",
            "Conciseness score",
            "Incorrect phrasing",
            "Coherence check",
            "Cuttable filler",
            "structural_filler",
            "conciseness_filler",
            "fluff_candidate",
            "Trim or tighten",
            "Keep (substantive)",
            "Delete this line",
            "Can be removed",
            "Rewrite for clarity",
            "throat_clearing_pattern",
            "empty_metadiscourse",
        ):
            with self.assertRaises(ValueError, msg=f"expected lint failure for {bad!r}"):
                lint_non_directive_label(bad)

        for clean in (
            "Contextual density",
            "Section pacing",
            "metadiscourse_role",
            "framing_phrase",
            "contextual_restatement",
            "low_contextual_density",
            "Execution summary for section",
        ):
            self.assertEqual(lint_non_directive_label(clean), clean)


class FluffDetectionTest(unittest.TestCase):
    def test_throat_clearing_signposting_zero_marks_flagged(self) -> None:
        s = SentenceInfo(
            node_id="s1",
            section_id="sec-intro",
            section_type="introduction",
            text="In this section, we will discuss the main points in more detail.",
            role="signposting_or_metadiscourse",
            marks=(),
            word_count=12,
        )
        candidates = detect_fluff([s])
        self.assertEqual(len(candidates), 1)
        c = candidates[0]
        self.assertIsInstance(c, FluffCandidate)
        self.assertEqual(c.node_id, "s1")
        self.assertEqual(c.section_id, "sec-intro")
        self.assertIn("metadiscourse_role", c.reasons)
        self.assertIn("low_contextual_density", c.reasons)
        self.assertIn("framing_phrase", c.reasons)
        self.assertGreaterEqual(c.confidence, 0.7)
        self.assertLessEqual(c.confidence, 1.0)
        self.assertIsNone(c.entailment_prob)
        self.assertTrue(c.matched_patterns)
        _assert_no_banned_i8_words(self, c)
        payload = c.to_payload()
        _assert_no_banned_i8_words(self, payload)
        self.assertIn("observation", payload)
        self.assertIn("concrete_density", payload)
        self.assertIsInstance(payload["concrete_density"], float)

    def test_other_role_throat_clearing_zero_marks_flagged(self) -> None:
        s = SentenceInfo(
            node_id="s2",
            section_id="sec-1",
            section_type="discussion",
            text="It is important to note that this matter deserves careful attention.",
            role="other",
            marks=(),
            word_count=11,
        )
        candidates = detect_fluff([s])
        self.assertEqual(len(candidates), 1)
        self.assertIn("framing_phrase", candidates[0].reasons)

    def test_substantive_sentence_with_numbers_citations_marks_not_flagged(self) -> None:
        sentences = [
            SentenceInfo(
                node_id="s-num",
                section_id="sec-res",
                section_type="results",
                text="In this section, emissions fell by 14.5% across 12 facilities in Finland.",
                role="signposting_or_metadiscourse",
                marks=(),
                word_count=12,
            ),
            SentenceInfo(
                node_id="s-mark",
                section_id="sec-res",
                section_type="results",
                text="As mentioned above, this effect aligns with prior evidence.",
                role="signposting_or_metadiscourse",
                marks=("cites_source",),
                word_count=9,
            ),
            SentenceInfo(
                node_id="s-role",
                section_id="sec-res",
                section_type="results",
                text="It is important to note that the baseline diverged.",
                role="report_finding",
                marks=(),
                word_count=9,
            ),
        ]
        self.assertEqual(detect_fluff(sentences), ())

    def test_pluggable_entailment_fn_flags_high_entailment_and_respects_threshold(self) -> None:
        s1 = SentenceInfo(
            node_id="s1",
            section_id="sec-1",
            section_type="results",
            text="Output rose by 20% in 2025.",
            role="report_finding",
            marks=("quantified",),
            word_count=6,
        )
        s2 = SentenceInfo(
            node_id="s2",
            section_id="sec-1",
            section_type="results",
            text="Production increased substantially during the period.",
            role="report_finding",
            marks=(),
            word_count=6,
        )
        s3 = SentenceInfo(
            node_id="s3",
            section_id="sec-1",
            section_type="results",
            text="Maintenance costs remained unchanged across all sites.",
            role="report_finding",
            marks=(),
            word_count=7,
        )

        calls: list[tuple[str, str]] = []

        def fake_nli(context: str, sentence: str) -> float:
            calls.append((context, sentence))
            if "Production increased" in sentence:
                return 0.92
            return 0.40

        flagged = detect_fluff([s1, s2, s3], entailment_fn=fake_nli, entailment_threshold=0.85)
        self.assertEqual(len(calls), 2)
        self.assertIn("Output rose by 20%", calls[0][0])
        self.assertEqual([c.node_id for c in flagged], ["s2"])
        self.assertIn("contextual_restatement", flagged[0].reasons)
        self.assertAlmostEqual(flagged[0].entailment_prob or 0.0, 0.92)
        _assert_no_banned_i8_words(self, flagged[0])
        _assert_no_banned_i8_words(self, flagged[0].to_payload())

        # Higher threshold suppresses the 0.92 entailment hit.
        not_flagged = detect_fluff([s1, s2, s3], entailment_fn=fake_nli, entailment_threshold=0.95)
        self.assertEqual(not_flagged, ())

    def test_entailment_context_resets_across_sections(self) -> None:
        s1 = SentenceInfo("s1", "sec-1", "intro", "First section statement.", "report_finding", (), 3)
        s2 = SentenceInfo("s2", "sec-2", "results", "Second section opening.", "report_finding", (), 3)
        seen_calls: list[tuple[str, str]] = []

        def fake_nli(ctx: str, sent: str) -> float:
            seen_calls.append((ctx, sent))
            return 0.99

        self.assertEqual(detect_fluff([s1, s2], entailment_fn=fake_nli), ())
        self.assertEqual(seen_calls, [])

    def test_signposting_without_throat_clearing_still_flagged(self) -> None:
        s = SentenceInfo(
            node_id="s-sign",
            section_id="sec-1",
            section_type="introduction",
            text="The next paragraph covers the background context.",
            role="signposting_or_metadiscourse",
            marks=(),
            word_count=7,
        )
        cands = detect_fluff([s])
        self.assertEqual(len(cands), 1)
        self.assertEqual(
            cands[0].reasons,
            ("metadiscourse_role", "low_contextual_density"),
        )
        self.assertEqual(cands[0].matched_patterns, ())

    def test_signals_gated_off_by_default_and_emit_when_enabled(self) -> None:
        s = SentenceInfo(
            node_id="s1",
            section_id="sec-1",
            section_type="introduction",
            text="Needless to say, this topic is very broad.",
            role="signposting_or_metadiscourse",
            marks=(),
            word_count=8,
        )
        candidates = detect_fluff([s])
        self.assertEqual(fluff_candidates_to_signals(candidates), ())

        enabled_flag = SignalFlag(DEFAULT_FLUFF_FLAG.kind, ("G-04",), enabled=True)
        sigs = fluff_candidates_to_signals(
            candidates, flag=enabled_flag, computed_at="2026-12-25T09:00:00Z"
        )
        self.assertEqual(len(sigs), 1)
        self.assertIsInstance(sigs[0], DiagnosticSignal)
        self.assertEqual(sigs[0].display_name, FLUFF_DISPLAY_NAME)
        _assert_no_banned_i8_words(self, sigs[0])
        _assert_no_banned_i8_words(self, sigs[0].to_payload())

    def test_fail_closed_validation(self) -> None:
        with self.assertRaises(ValueError):
            SentenceInfo("", "sec", "intro", "text", "other", (), 1)
        with self.assertRaises(ValueError):
            SentenceInfo("n1", " ", "intro", "text", "other", (), 1)
        with self.assertRaises(ValueError):
            SentenceInfo("n1", "sec", "", "text", "other", (), 1)
        with self.assertRaises(ValueError):
            SentenceInfo("n1", "sec", "intro", "text", "", (), 1)
        with self.assertRaises(ValueError):
            SentenceInfo("n1", "sec", "intro", "text", "other", (), -1)
        with self.assertRaises(ValueError):
            SentenceInfo("n1", "sec", "intro", "text", "other", (), True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SentenceInfo("n1", "sec", "intro", "text", "other", (), float("nan"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            SentenceInfo("n1", "sec", "intro", "text", "other", "hedged", 1)  # type: ignore[arg-type]

        valid_s = SentenceInfo("n1", "sec", "intro", "A sentence.", "other", (), 2)
        with self.assertRaises(ValueError):
            detect_fluff([valid_s], entailment_threshold=math.nan)
        with self.assertRaises(ValueError):
            detect_fluff([valid_s], entailment_threshold=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            detect_fluff([valid_s], entailment_threshold=1.5)
        with self.assertRaises(ValueError):
            detect_fluff([valid_s], max_concrete_density=-0.1)
        with self.assertRaises(ValueError):
            detect_fluff([valid_s], context_window=0)

        # Invalid return from entailment_fn fails closed.
        s2 = SentenceInfo("n2", "sec", "intro", "Another sentence.", "other", (), 2)
        with self.assertRaises(ValueError):
            detect_fluff([valid_s, s2], entailment_fn=lambda _c, _s: float("nan"))
        with self.assertRaises(ValueError):
            detect_fluff([valid_s, s2], entailment_fn=lambda _c, _s: True)  # type: ignore[return-value]


class PacingEnvelopeTest(unittest.TestCase):
    def _corpus_profiles(self, n_docs: int = 10) -> list[SectionProfile]:
        profiles: list[SectionProfile] = []
        for i in range(n_docs):
            wc = 100 + i * 20  # 100..280
            sc = 5 + i         # 5..14
            finding_count = max(1, sc // 2)
            other_count = sc - finding_count
            profiles.append(
                SectionProfile(
                    doc_id=f"doc-{i}",
                    section_id=f"doc-{i}-res",
                    section_type="results",
                    word_count=wc,
                    sentence_count=sc,
                    role_counts={"report_finding": finding_count, "other": other_count},
                )
            )
        return profiles

    def test_fit_envelope_and_assess_outliers_and_in_band(self) -> None:
        env = fit_pacing_envelope(self._corpus_profiles(10), min_support=5)
        self.assertTrue(env.is_supported("results"))
        self.assertEqual(env.sections["results"].n_docs, 10)
        self.assertEqual(env.sections["results"].n_sections, 10)

        # In-band section stays completely quiet.
        in_band = SectionProfile(
            doc_id="draft",
            section_id="draft-res",
            section_type="results",
            word_count=190,
            sentence_count=9,
            role_counts={"report_finding": 4, "other": 5},
        )
        self.assertEqual(assess_section_pacing(in_band, env), ())

        # High-length and skewed-role outlier emits concrete hints with corpus support.
        high_outlier = SectionProfile(
            doc_id="draft",
            section_id="draft-res-big",
            section_type="results",
            word_count=600,
            sentence_count=30,
            role_counts={"report_finding": 3, "other": 27},
        )
        hints = assess_section_pacing(high_outlier, env, low_quantile=0.10, high_quantile=0.90)
        by_metric = {h.metric: h for h in hints}
        self.assertIn("word_count", by_metric)
        self.assertEqual(by_metric["word_count"].direction, "above_envelope")
        self.assertEqual(by_metric["word_count"].n_docs, 10)
        self.assertIn("sentence_count", by_metric)
        self.assertEqual(by_metric["sentence_count"].direction, "above_envelope")
        self.assertIn("role_share:report_finding", by_metric)
        self.assertEqual(by_metric["role_share:report_finding"].direction, "below_envelope")
        self.assertIn("role_share:other", by_metric)
        self.assertEqual(by_metric["role_share:other"].direction, "above_envelope")

        for h in hints:
            self.assertIsInstance(h, PacingHint)
            self.assertIn("10", h.message)
            _assert_no_banned_i8_words(self, h)
            _assert_no_banned_i8_words(self, h.to_payload())

        # Low-length outlier emits below_envelope hints.
        low_outlier = SectionProfile(
            doc_id="draft",
            section_id="draft-res-tiny",
            section_type="results",
            word_count=20,
            sentence_count=2,
            role_counts={"report_finding": 1, "other": 1},
        )
        low_hints = assess_section_pacing(low_outlier, env)
        low_metrics = {h.metric: h.direction for h in low_hints}
        self.assertEqual(low_metrics.get("word_count"), "below_envelope")
        self.assertEqual(low_metrics.get("sentence_count"), "below_envelope")

    def test_below_min_support_emits_zero_hints(self) -> None:
        # 4 distinct docs (even with 8 sections total) is below default min_support=5.
        profiles = [
            SectionProfile(
                doc_id=f"doc-{i % 4}",
                section_id=f"sec-{i}",
                section_type="methods",
                word_count=100 + i * 10,
                sentence_count=6,
                role_counts={"state_method": 6},
            )
            for i in range(8)
        ]
        env = fit_pacing_envelope(profiles, min_support=5)
        self.assertFalse(env.is_supported("methods"))
        self.assertEqual(env.sections["methods"].n_docs, 4)

        extreme = SectionProfile(
            doc_id="draft",
            section_id="draft-m",
            section_type="methods",
            word_count=9999,
            sentence_count=200,
            role_counts={"other": 200},
        )
        self.assertEqual(assess_section_pacing(extreme, env), ())

    def test_json_round_trip_is_lossless(self) -> None:
        env = fit_pacing_envelope(self._corpus_profiles(10), min_support=5)
        raw = json.dumps(env.to_dict(), sort_keys=True)
        restored = PacingEnvelope.from_dict(json.loads(raw))
        self.assertEqual(restored, env)
        self.assertEqual(restored.to_dict(), env.to_dict())
        _assert_no_banned_i8_words(self, env.to_dict())

    def test_pacing_signals_gated_off_by_default(self) -> None:
        env = fit_pacing_envelope(self._corpus_profiles(10), min_support=5)
        outlier = SectionProfile(
            doc_id="draft",
            section_id="draft-res-big",
            section_type="results",
            word_count=600,
            sentence_count=30,
            role_counts={"report_finding": 3, "other": 27},
        )
        hints = assess_section_pacing(outlier, env)
        self.assertTrue(hints)
        self.assertEqual(pacing_hints_to_signals(hints), ())

        enabled_flag = SignalFlag("section_pacing", ("G-04",), enabled=True)
        sigs = pacing_hints_to_signals(
            hints, flag=enabled_flag, computed_at="2026-12-25T09:00:00Z"
        )
        self.assertEqual(len(sigs), len(hints))
        for sig in sigs:
            self.assertEqual(sig.display_name, PACING_DISPLAY_NAME)
            _assert_no_banned_i8_words(self, sig)
            _assert_no_banned_i8_words(self, sig.to_payload())

    def test_pacing_fail_closed_validation(self) -> None:
        with self.assertRaises(ValueError):
            SectionProfile("", "s1", "results", 10, 1, {"other": 1})
        with self.assertRaises(ValueError):
            SectionProfile("d1", "s1", "results", -5, 1, {"other": 1})
        with self.assertRaises(ValueError):
            SectionProfile("d1", "s1", "results", True, 1, {"other": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SectionProfile("d1", "s1", "results", 10, 2, {"other": 5})
        with self.assertRaises(ValueError):
            fit_pacing_envelope([], min_support=0)
        with self.assertRaises(ValueError):
            fit_pacing_envelope([], min_support=True)  # type: ignore[arg-type]

        env = fit_pacing_envelope(self._corpus_profiles(6), min_support=5)
        sec = self._corpus_profiles(1)[0]
        with self.assertRaises(ValueError):
            assess_section_pacing(sec, env, low_quantile=0.90, high_quantile=0.10)
        with self.assertRaises(ValueError):
            assess_section_pacing(sec, env, low_quantile=float("nan"), high_quantile=0.90)
        with self.assertRaises(ValueError):
            PacingEnvelope.from_dict({"min_support": 5, "sections": "bad"})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PacingEnvelope.from_dict({"min_support": True, "sections": {}})

    def test_interpolated_quantiles_and_cli(self) -> None:
        import io
        import tempfile
        from contextlib import redirect_stderr, redirect_stdout
        from pathlib import Path
        from analysis.fluff_pacing import main

        env = fit_pacing_envelope(self._corpus_profiles(10), min_support=5)
        sec = SectionProfile("d", "s", "results", 270, 14, {"report_finding": 7, "other": 7})
        hints = assess_section_pacing(sec, env, low_quantile=0.15, high_quantile=0.85)
        self.assertTrue(any(h.metric == "word_count" and h.direction == "above_envelope" for h in hints))

        with tempfile.TemporaryDirectory() as td:
            p_fluff = Path(td) / "s.json"
            p_fluff.write_text(json.dumps([{
                "node_id": "s1",
                "section_id": "sec-1",
                "section_type": "intro",
                "text": "Needless to say, this is a broad topic.",
                "role": "signposting_or_metadiscourse",
                "marks": [],
                "word_count": 8,
            }]), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = main(["--fluff", str(p_fluff)])
            self.assertEqual(rc, 0)
            payload = json.loads(out.getvalue())
            self.assertEqual(len(payload), 1)
            _assert_no_banned_i8_words(self, payload)

            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                rc2 = main(["--fluff", str(Path(td) / "missing.json")])
            self.assertEqual(rc2, 2)

    def test_detect_fluff_score_batch_called_once_and_matches_per_pair(self) -> None:
        sentences = [
            SentenceInfo("s1", "sec-1", "intro", "Thermal drift stayed below 2 mV.", "report_finding"),
            SentenceInfo("s2", "sec-1", "intro", "In this section, we will discuss the general approach.", "other"),
            SentenceInfo("s3", "sec-1", "intro", "The drift remained low across cycles.", "other"),
            SentenceInfo("s4", "sec-2", "results", "Pressure drop reached 18.5 kPa.", "report_finding"),
            SentenceInfo("s5", "sec-2", "results", "The measured drop was 18.5 kPa.", "other"),
        ]

        def score_pair(ctx: str, hyp: str) -> float:
            if "Thermal drift" in ctx and "remained low" in hyp:
                return 0.91
            if "18.5 kPa" in ctx and "18.5 kPa" in hyp:
                return 0.94
            return 0.12

        # Plain lambda (no score_batch) baseline
        per_pair_calls: list[tuple[str, str]] = []
        plain_fn = lambda ctx, hyp: (per_pair_calls.append((ctx, hyp)), score_pair(ctx, hyp))[1]
        expected = detect_fluff(sentences, entailment_fn=plain_fn)
        # s1 and s4 are section-initial (no preceding context); s2, s3, s5 have preceding context
        self.assertEqual(len(per_pair_calls), 3)
        self.assertEqual([c.node_id for c in expected], ["s2", "s3", "s5"])

        # Batched scorer: single-pair __call__ must NOT be invoked when score_batch exists
        batch_calls: list[list[tuple[str, str]]] = []

        class BatchedEntailment:
            def __call__(self, ctx: str, hyp: str) -> float:
                raise AssertionError("per-pair __call__ must not be used when score_batch exists")

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                batch_calls.append(list(pairs))
                return [score_pair(ctx, hyp) for ctx, hyp in pairs]

        batched = detect_fluff(sentences, entailment_fn=BatchedEntailment())
        self.assertEqual(len(batch_calls), 1)
        self.assertEqual(batch_calls[0], per_pair_calls)
        self.assertEqual(batched, expected)

        # Fail-closed when score_batch returns mismatched length
        class BadLenEntailment:
            def __call__(self, ctx: str, hyp: str) -> float:
                return score_pair(ctx, hyp)

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                return []

        with self.assertRaises(ValueError):
            detect_fluff(sentences, entailment_fn=BadLenEntailment())


if __name__ == "__main__":
    unittest.main()
