"""Offline tests for RD-02 slow-layer redundancy vs intentional recap classifier."""

from __future__ import annotations

import inspect
import io
import json
import math
import os
import tempfile
import unittest

from analysis import redundancy_recap as recap
from analysis.redundancy import RedundantPair, Unit, redundant_pairs
from analysis.redundancy_recap import (
    DEFAULT_RECAP_SECTION_TYPES,
    FAST_METHOD_REF,
    LEVELS,
    METHOD_REF,
    SOURCES,
    VERDICT_INTENTIONAL_RECAP,
    VERDICT_REPETITION,
    VERDICTS,
    FastRecapScore,
    RecapVerdict,
    UnitContext,
    classify_pair,
    classify_pair_two_layer,
    classify_redundant_pairs,
    classify_redundant_pairs_two_layer,
    emit_redundancy_signals,
    is_recap_section_pair,
    parse_recap_response,
    render_recap_prompt,
)
from analysis.redundancy_suppression import SuppressionStore
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import BANNED_WORDS
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams
from service.vectors import Level, LevelVector


def _make_transport(responses: list[str], calls: list[dict]):
    iterator = iter(responses)

    def transport(request):
        calls.append(json.loads(request.data.decode("utf-8")))
        content = next(iterator)
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        return io.BytesIO(body)

    return transport


def _pair(first="n1", second="n2", s1="s1", s2="s2", score=0.94):
    return RedundantPair(
        first=first,
        second=second,
        first_section=s1,
        second_section=s2,
        score=score,
    )


def _ctx(node_id, section_id, section_type, text="Sample sentence.", level="sentence"):
    return UnitContext(
        node_id=node_id,
        section_id=section_id,
        section_type=section_type,
        text=text,
        level=level,
    )


class RecapSectionRuleTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(VERDICT_REPETITION, "repetition")
        self.assertEqual(VERDICT_INTENTIONAL_RECAP, "intentional_recap")
        self.assertEqual(VERDICTS, frozenset({"repetition", "intentional_recap"}))
        self.assertEqual(SOURCES, frozenset({"section_rule", "fast_scorer", "llm"}))
        self.assertEqual(LEVELS, frozenset({"sentence", "block", "section"}))
        self.assertEqual(METHOD_REF, "rd-02-slow-recap-check")
        self.assertEqual(FAST_METHOD_REF, "rd-02-fast-recap-check")
        self.assertTrue(
            {"summary", "executive_summary", "abstract", "conclusion", "conclusions", "recommendations"}
            <= set(DEFAULT_RECAP_SECTION_TYPES)
        )

    def test_is_recap_section_pair_normalizes_and_matches(self):
        for s1, s2 in (
            ("body", "summary"),
            ("Executive Summary", "methods"),
            ("  executive   summary ", "discussion"),
            ("analysis", "Conclusion"),
            ("findings", "recommendations"),
            ("abstract", "results"),
        ):
            with self.subTest(s1=s1, s2=s2):
                self.assertTrue(is_recap_section_pair(s1, s2))

        self.assertFalse(is_recap_section_pair("introduction", "discussion"))
        self.assertTrue(is_recap_section_pair("body", "Key Takeaways", recap_section_types=("key_takeaways",)))

    def test_is_recap_section_pair_rejects_empty_or_non_str(self):
        for s1, s2 in (("", "summary"), ("body", ""), ("   ", "summary"), (None, "body"), ("body", 123)):
            with self.subTest(s1=s1, s2=s2), self.assertRaises(ValueError):
                is_recap_section_pair(s1, s2)

    def test_recap_section_short_circuits_without_llm_calls(self):
        calls: list[dict] = []
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport([], calls))
        for recap_type in ("summary", "Executive Summary", "conclusion", "recommendations"):
            with self.subTest(recap_type=recap_type):
                pair = _pair()
                first = _ctx("n1", "s1", "analysis", "Revenue rose 12% in Q3.")
                second = _ctx("n2", "s2", recap_type, "In Q3, revenue increased by 12%.")
                verdict = classify_pair(pair, first, second, client=client)
                self.assertEqual(verdict.verdict, VERDICT_INTENTIONAL_RECAP)
                self.assertEqual(verdict.source, "section_rule")
                self.assertEqual(verdict.confidence, 1.0)
                self.assertEqual(verdict.rationale, "restate-by-design section type")
                self.assertEqual(calls, [])

    def test_recap_section_works_with_client_none(self):
        pair = _pair()
        verdict = classify_pair(
            pair,
            _ctx("n1", "s1", "methods", "We sampled 40 cases."),
            _ctx("n2", "s2", "conclusion", "Forty cases were sampled."),
            client=None,
        )
        self.assertEqual(verdict.verdict, VERDICT_INTENTIONAL_RECAP)
        self.assertEqual(verdict.source, "section_rule")

    def test_consult_llm_on_recap_section_delegates_to_client(self):
        calls: list[dict] = []
        reply = json.dumps({
            "verdict": "repetition",
            "confidence": 0.77,
            "rationale": "Copies phrasing verbatim without synthesis.",
        })
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport([reply], calls))
        verdict = classify_pair(
            _pair(),
            _ctx("n1", "s1", "analysis", "Exact same sentence."),
            _ctx("n2", "s2", "conclusion", "Exact same sentence."),
            client=client,
            consult_llm_on_recap_section=True,
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(verdict.verdict, VERDICT_REPETITION)
        self.assertEqual(verdict.source, "llm")
        self.assertAlmostEqual(verdict.confidence, 0.77)


class PromptAndParsingTests(unittest.TestCase):
    def test_render_recap_prompt_deterministic_and_no_banned_words(self):
        pair = _pair(score=0.9312)
        first = _ctx("n1", "s1", "methods", "We audited forty sites.")
        second = _ctx("n2", "s2", "discussion", "Forty sites were audited.")
        prompt_a = render_recap_prompt(pair, first, second)
        prompt_b = render_recap_prompt(pair, first, second)
        self.assertEqual(prompt_a, prompt_b)
        self.assertIn("methods", prompt_a)
        self.assertIn("discussion", prompt_a)
        self.assertIn("We audited forty sites.", prompt_a)
        self.assertIn("Forty sites were audited.", prompt_a)
        self.assertIn("0.9312", prompt_a)
        lowered = prompt_a.lower()
        for word in BANNED_WORDS:
            self.assertNotIn(word, lowered, f"banned I8 word {word!r} found in prompt")

    def test_parse_recap_response_plain_and_fenced(self):
        raw_plain = json.dumps({
            "verdict": "repetition",
            "confidence": 0.85,
            "rationale": "  Restates the same claim in two body sections.  ",
        })
        self.assertEqual(
            parse_recap_response(raw_plain),
            ("repetition", 0.85, "Restates the same claim in two body sections."),
        )

        raw_fenced = (
            "```json\n"
            '{"verdict": "intentional_recap", "confidence": 1, "rationale": "Callbacks earlier finding."}\n'
            "```"
        )
        verdict, confidence, rationale = parse_recap_response(raw_fenced)
        self.assertEqual(verdict, "intentional_recap")
        self.assertIsInstance(confidence, float)
        self.assertEqual(confidence, 1.0)
        self.assertEqual(rationale, "Callbacks earlier finding.")

        raw_plain_fence = (
            "```\n"
            '{"verdict": "repetition", "confidence": 0.0, "rationale": "Duplicate point."}\n'
            "```"
        )
        self.assertEqual(parse_recap_response(raw_plain_fence), ("repetition", 0.0, "Duplicate point."))

    def test_parse_recap_response_rejects_malformed_without_echoing(self):
        sentinel = "PRIVATE_SENTINEL_TOKEN_98765"
        bad_payloads = [
            f"not json at all {sentinel}",
            "[]",
            json.dumps({"verdict": "maybe", "confidence": 0.5, "rationale": sentinel}),
            json.dumps({"verdict": "repetition", "confidence": True, "rationale": sentinel}),
            json.dumps({"verdict": "repetition", "confidence": -0.1, "rationale": sentinel}),
            json.dumps({"verdict": "repetition", "confidence": 1.1, "rationale": sentinel}),
            '{"verdict": "repetition", "confidence": NaN, "rationale": "' + sentinel + '"}',
            '{"verdict": "repetition", "confidence": Infinity, "rationale": "' + sentinel + '"}',
            json.dumps({"verdict": "repetition", "confidence": 0.5, "rationale": "   "}),
            json.dumps({"verdict": "repetition", "confidence": 0.5, "rationale": 42}),
            json.dumps({"verdict": "repetition", "confidence": "0.5", "rationale": sentinel}),
        ]
        for raw in bad_payloads:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as ctx:
                    parse_recap_response(raw)
                self.assertNotIn(sentinel, str(ctx.exception))


class LLMClassificationAndSuppressionTests(unittest.TestCase):
    def test_non_recap_pairs_use_llm_for_both_verdicts(self):
        calls: list[dict] = []
        responses = [
            json.dumps({"verdict": "repetition", "confidence": 0.91, "rationale": "Unneeded duplicate."}),
            "```json\n"
            + json.dumps({"verdict": "intentional_recap", "confidence": 0.82, "rationale": "Explicit callback."})
            + "\n```",
        ]
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport(responses, calls))
        p1 = _pair("n1", "n2", "s1", "s2", 0.95)
        p2 = _pair("n3", "n4", "s1", "s3", 0.92)
        contexts = {
            "n1": _ctx("n1", "s1", "background", "Latency peaked at 40 ms."),
            "n2": _ctx("n2", "s2", "analysis", "Latency peaked at 40 ms."),
            "n3": _ctx("n3", "s1", "background", "The baseline policy expires in June."),
            "n4": _ctx("n4", "s3", "discussion", "As noted earlier, the baseline policy expires in June."),
        }
        sampling = SamplingParams(seed=3, temperature=0.0, top_p=1.0, max_tokens=128)
        verdicts = classify_redundant_pairs([p1, p2], contexts, client=client, sampling=sampling)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["seed"], 3)
        self.assertEqual(calls[0]["temperature"], 0.0)
        self.assertEqual([v.verdict for v in verdicts], [VERDICT_REPETITION, VERDICT_INTENTIONAL_RECAP])
        self.assertEqual([v.source for v in verdicts], ["llm", "llm"])

    def test_suppressed_pairs_skipped_before_llm_call(self):
        calls: list[dict] = []
        reply = json.dumps({"verdict": "repetition", "confidence": 0.88, "rationale": "Repeated claim."})
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport([reply], calls))
        with tempfile.TemporaryDirectory() as tmp:
            store = SuppressionStore(os.path.join(tmp, "suppressions.jsonl"))
            store.mark("doc-1", "n2", "n1")  # reversed order must still suppress
            suppressed = store.suppressed("doc-1")

        p1 = _pair("n1", "n2", "s1", "s2", 0.96)
        p2 = _pair("n3", "n4", "s1", "s3", 0.91)
        contexts = {
            "n1": _ctx("n1", "s1", "body", "First."),
            "n2": _ctx("n2", "s2", "body", "Second."),
            "n3": _ctx("n3", "s1", "body", "Third."),
            "n4": _ctx("n4", "s3", "body", "Fourth."),
        }
        verdicts = classify_redundant_pairs([p1, p2], contexts, client=client, suppressed=suppressed)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(verdicts), 1)
        self.assertEqual(verdicts[0].pair, p2)


class EmitSignalsAndPipelineTests(unittest.TestCase):
    def test_emit_redundancy_signals_default_flags_off_i6(self):
        verdict = RecapVerdict(_pair(), VERDICT_REPETITION, 0.9, "Unneeded repeat.", "llm")
        contexts = {
            "n1": _ctx("n1", "s1", "body", "A."),
            "n2": _ctx("n2", "s2", "body", "A."),
        }
        self.assertEqual(
            emit_redundancy_signals([verdict], contexts, computed_at="2026-12-15T09:00:00Z"),
            (),
        )
        flags = default_flags()
        self.assertFalse(flags["redundancy"].enabled)
        self.assertEqual(
            emit_redundancy_signals([verdict], contexts, computed_at="2026-12-15T09:00:00Z", flags=flags),
            (),
        )
        self.assertEqual(
            emit_redundancy_signals([verdict], contexts, computed_at="2026-12-15T09:00:00Z", flags={}),
            (),
        )

    def test_emit_redundancy_signals_emits_only_repetitions_when_enabled(self):
        p_rep = _pair("n1", "n2", "s1", "s2", 0.95)
        p_recap = _pair("n1", "n3", "s1", "s3", 0.93)
        v_rep = RecapVerdict(p_rep, VERDICT_REPETITION, 0.87, "Duplicate statement.", "llm")
        v_recap = RecapVerdict(p_recap, VERDICT_INTENTIONAL_RECAP, 1.0, "restate-by-design section type", "section_rule")
        contexts = {
            "n1": _ctx("n1", "s1", "body", "A.", level="block"),
            "n2": _ctx("n2", "s2", "body", "A.", level="block"),
            "n3": _ctx("n3", "s3", "conclusion", "A.", level="block"),
        }
        flags = dict(default_flags())
        flags["redundancy"] = SignalFlag("redundancy", ("G-04",), enabled=True)
        signals = emit_redundancy_signals(
            [v_rep, v_recap],
            contexts,
            computed_at="2026-12-15T09:00:00Z",
            flags=flags,
        )
        self.assertEqual(len(signals), 1)
        sig = signals[0]
        self.assertEqual(sig.node_id, "n2")
        self.assertEqual(sig.level, "block")
        self.assertEqual(sig.kind, "redundancy")
        self.assertEqual(sig.layer, "confirmed")
        self.assertEqual(sig.method_ref, METHOD_REF)
        self.assertEqual(sig.confidence, 0.87)
        self.assertEqual(sig.computed_at, "2026-12-15T09:00:00Z")
        self.assertEqual(
            sig.value,
            {
                "other_node_id": "n1",
                "first_section": "s1",
                "second_section": "s2",
                "similarity": 0.95,
                "verdict": VERDICT_REPETITION,
                "rationale": "Duplicate statement.",
                "source": "llm",
            },
        )

    def test_end_to_end_pipeline_rd01_rd03_rd02_signals(self):
        units = [
            Unit("u1", "s1", 0, LevelVector(Level.SENTENCE, (1.0, 0.0))),
            Unit("u_sep", "s1", 1, LevelVector(Level.SENTENCE, (0.0, 1.0))),
            Unit("u2", "s2", 2, LevelVector(Level.SENTENCE, (1.0, 0.0))),
            Unit("u3", "s3", 4, LevelVector(Level.SENTENCE, (1.0, 0.0))),
            Unit("u4", "s4", 6, LevelVector(Level.SENTENCE, (1.0, 0.0))),
        ]
        pairs = redundant_pairs(units, threshold=0.95)
        # Expected pairs: (u1,u2), (u1,u3), (u1,u4), (u2,u3), (u2,u4), (u3,u4)
        self.assertEqual(len(pairs), 6)

        with tempfile.TemporaryDirectory() as tmp:
            store = SuppressionStore(os.path.join(tmp, "suppressions.jsonl"))
            store.mark("doc-e2e", "u1", "u2")
            suppressed = store.suppressed("doc-e2e")

        contexts = {
            "u1": _ctx("u1", "s1", "methods", "Costs fell by 10%."),
            "u2": _ctx("u2", "s2", "results", "Costs fell by 10%."),
            "u3": _ctx("u3", "s3", "discussion", "Costs fell by 10%."),
            "u4": _ctx("u4", "s4", "conclusion", "Costs fell by 10%."),
        }
        # Remaining pairs after suppressing (u1, u2):
        # (u1, u3) -> non-recap -> LLM -> repetition
        # (u1, u4) -> conclusion -> section_rule -> intentional_recap
        # (u2, u3) -> non-recap -> LLM -> intentional_recap
        # (u2, u4) -> conclusion -> section_rule -> intentional_recap
        # (u3, u4) -> conclusion -> section_rule -> intentional_recap
        calls: list[dict] = []
        responses = [
            json.dumps({"verdict": "repetition", "confidence": 0.9, "rationale": "Restates methods in discussion."}),
            json.dumps({"verdict": "intentional_recap", "confidence": 0.75, "rationale": "Callbacks results."}),
        ]
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport(responses, calls))
        verdicts = classify_redundant_pairs(pairs, contexts, client=client, suppressed=suppressed)
        self.assertEqual(len(verdicts), 5)
        self.assertEqual(len(calls), 2)

        flags = dict(default_flags())
        flags["redundancy"] = SignalFlag("redundancy", ("G-04",), enabled=True)
        signals = emit_redundancy_signals(
            verdicts,
            contexts,
            computed_at="2026-12-15T09:05:00Z",
            flags=flags,
        )
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0].node_id, "u3")
        self.assertEqual(signals[0].value["other_node_id"], "u1")


class ValidationAndBoundaryTests(unittest.TestCase):
    def test_unit_context_validation(self):
        for kwargs in (
            dict(node_id="", section_id="s1", section_type="body", text="ok"),
            dict(node_id="n1", section_id=" ", section_type="body", text="ok"),
            dict(node_id="n1", section_id="s1", section_type="", text="ok"),
            dict(node_id="n1", section_id="s1", section_type="body", text="   "),
            dict(node_id="n1", section_id="s1", section_type="body", text="ok", level="document"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                UnitContext(**kwargs)

    def test_recap_verdict_validation(self):
        pair = _pair()
        with self.assertRaises(TypeError):
            RecapVerdict("not-a-pair", VERDICT_REPETITION, 0.5, "reason", "llm")
        for args in (
            (pair, "unknown", 0.5, "reason", "llm"),
            (pair, VERDICT_REPETITION, True, "reason", "llm"),
            (pair, VERDICT_REPETITION, float("nan"), "reason", "llm"),
            (pair, VERDICT_REPETITION, float("inf"), "reason", "llm"),
            (pair, VERDICT_REPETITION, -0.01, "reason", "llm"),
            (pair, VERDICT_REPETITION, 1.01, "reason", "llm"),
            (pair, VERDICT_REPETITION, 0.5, "  ", "llm"),
            (pair, VERDICT_REPETITION, 0.5, "reason", "heuristic"),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                RecapVerdict(*args)

    def test_classify_pair_rejects_cross_level_and_mismatched_ids(self):
        pair = _pair("n1", "n2", "s1", "s2")
        # Cross-level (I2)
        with self.assertRaises(ValueError):
            classify_pair(
                pair,
                _ctx("n1", "s1", "body", "A", level="sentence"),
                _ctx("n2", "s2", "summary", "B", level="block"),
            )
        # Mismatched node_id
        with self.assertRaises(ValueError):
            classify_pair(
                pair,
                _ctx("wrong", "s1", "body", "A"),
                _ctx("n2", "s2", "summary", "B"),
            )
        # Mismatched section_id
        with self.assertRaises(ValueError):
            classify_pair(
                pair,
                _ctx("n1", "s1", "body", "A"),
                _ctx("n2", "wrong-sec", "summary", "B"),
            )
        # Missing client when LLM call is needed
        with self.assertRaises(TypeError):
            classify_pair(
                pair,
                _ctx("n1", "s1", "body", "A"),
                _ctx("n2", "s2", "body", "B"),
                client=None,
            )

    def test_classify_redundant_pairs_missing_context_raises_key_error(self):
        pair = _pair("n1", "n2", "s1", "s2")
        with self.assertRaises(KeyError):
            classify_redundant_pairs([pair], {"n1": _ctx("n1", "s1", "summary", "A")})

    def test_remote_llm_url_rejected_without_opt_in_i9(self):
        with self.assertRaisesRegex(ValueError, "remote"):
            LLMClient("https://example.com/v1", "remote-model")


class TwoLayerFastFirstTests(unittest.TestCase):
    def test_fast_recap_score_validation(self):
        valid = FastRecapScore(repetition_prob=0.82, rationale="High overlap across body sections.")
        self.assertEqual(valid.repetition_prob, 0.82)
        self.assertEqual(valid.rationale, "High overlap across body sections.")
        int_bound = FastRecapScore(repetition_prob=1, rationale="Boundary probability.")
        self.assertIsInstance(int_bound.repetition_prob, float)
        self.assertEqual(int_bound.repetition_prob, 1.0)

        for prob, rationale in (
            (True, "ok"),
            (False, "ok"),
            (float("nan"), "ok"),
            (float("inf"), "ok"),
            (float("-inf"), "ok"),
            (-0.01, "ok"),
            (1.01, "ok"),
            ("0.5", "ok"),
            (0.5, ""),
            (0.5, "   "),
            (0.5, None),
        ):
            with self.subTest(prob=prob, rationale=rationale), self.assertRaises(ValueError):
                FastRecapScore(repetition_prob=prob, rationale=rationale)

    def test_fast_method_ref_and_payload_keys_have_no_banned_i8_words(self):
        for word in BANNED_WORDS:
            self.assertNotIn(word, FAST_METHOD_REF.lower())
            self.assertNotIn(word, METHOD_REF.lower())

    def test_two_layer_section_rule_short_circuits_fast_and_llm(self):
        fast_calls: list[tuple] = []
        llm_calls: list[dict] = []

        def fast_scorer(pair, first, second):
            fast_calls.append((pair, first, second))
            return FastRecapScore(0.95, "Fast model output.")

        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport([], llm_calls))
        verdict = classify_pair_two_layer(
            _pair(),
            _ctx("n1", "s1", "methods", "We audited forty sites."),
            _ctx("n2", "s2", "conclusion", "Forty sites were audited."),
            fast_scorer=fast_scorer,
            client=client,
        )
        self.assertEqual(verdict.verdict, VERDICT_INTENTIONAL_RECAP)
        self.assertEqual(verdict.confidence, 1.0)
        self.assertEqual(verdict.source, "section_rule")
        self.assertEqual(fast_calls, [])
        self.assertEqual(llm_calls, [])

    def test_two_layer_high_confidence_fast_repetition_skips_llm(self):
        llm_calls: list[dict] = []
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport([], llm_calls))

        def fast_scorer(pair, first, second):
            return FastRecapScore(0.88, "Duplicate claim across body sections.")

        verdict = classify_pair_two_layer(
            _pair(),
            _ctx("n1", "s1", "background", "Latency peaked at 40 ms."),
            _ctx("n2", "s2", "analysis", "Latency peaked at 40 ms."),
            fast_scorer=fast_scorer,
            client=client,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual(verdict.verdict, VERDICT_REPETITION)
        self.assertAlmostEqual(verdict.confidence, 0.88)
        self.assertEqual(verdict.rationale, "Duplicate claim across body sections.")
        self.assertEqual(verdict.source, "fast_scorer")
        self.assertEqual(llm_calls, [])

        # Exact boundary prob == high_threshold also skips LLM
        boundary = classify_pair_two_layer(
            _pair(),
            _ctx("n1", "s1", "background", "Latency peaked at 40 ms."),
            _ctx("n2", "s2", "analysis", "Latency peaked at 40 ms."),
            fast_scorer=lambda p, a, b: FastRecapScore(0.75, "At high threshold."),
            client=client,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual(boundary.verdict, VERDICT_REPETITION)
        self.assertAlmostEqual(boundary.confidence, 0.75)
        self.assertEqual(boundary.source, "fast_scorer")
        self.assertEqual(llm_calls, [])

    def test_two_layer_low_confidence_fast_recap_skips_llm(self):
        llm_calls: list[dict] = []
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport([], llm_calls))

        verdict = classify_pair_two_layer(
            _pair(),
            _ctx("n1", "s1", "background", "Baseline policy expires in June."),
            _ctx("n2", "s2", "discussion", "As noted earlier, the policy expires in June."),
            fast_scorer=lambda p, a, b: FastRecapScore(0.15, "Explicit callback phrase."),
            client=client,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual(verdict.verdict, VERDICT_INTENTIONAL_RECAP)
        self.assertAlmostEqual(verdict.confidence, 0.85)
        self.assertEqual(verdict.rationale, "Explicit callback phrase.")
        self.assertEqual(verdict.source, "fast_scorer")
        self.assertEqual(llm_calls, [])

        # Exact boundary prob == low_threshold also skips LLM
        boundary = classify_pair_two_layer(
            _pair(),
            _ctx("n1", "s1", "background", "Baseline policy expires in June."),
            _ctx("n2", "s2", "discussion", "As noted earlier, the policy expires in June."),
            fast_scorer=lambda p, a, b: FastRecapScore(0.25, "At low threshold."),
            client=client,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual(boundary.verdict, VERDICT_INTENTIONAL_RECAP)
        self.assertAlmostEqual(boundary.confidence, 0.75)
        self.assertEqual(boundary.source, "fast_scorer")
        self.assertEqual(llm_calls, [])

    def test_two_layer_uncertain_band_escalates_to_llm_when_client_provided(self):
        llm_calls: list[dict] = []
        reply = json.dumps({
            "verdict": "repetition",
            "confidence": 0.91,
            "rationale": "Restates earlier finding without synthesis.",
        })
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport([reply], llm_calls))
        sampling = SamplingParams(seed=7, temperature=0.0, top_p=1.0, max_tokens=128)

        verdict = classify_pair_two_layer(
            _pair(),
            _ctx("n1", "s1", "methods", "Costs fell by 10%."),
            _ctx("n2", "s2", "discussion", "Costs dropped by ten percent."),
            fast_scorer=lambda p, a, b: FastRecapScore(0.52, "Borderline overlap."),
            client=client,
            sampling=sampling,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual(len(llm_calls), 1)
        self.assertEqual(llm_calls[0]["seed"], 7)
        self.assertEqual(verdict.verdict, VERDICT_REPETITION)
        self.assertAlmostEqual(verdict.confidence, 0.91)
        self.assertEqual(verdict.source, "llm")

    def test_two_layer_uncertain_band_falls_back_deterministically_without_client(self):
        pair = _pair()
        first = _ctx("n1", "s1", "methods", "Costs fell by 10%.")
        second = _ctx("n2", "s2", "discussion", "Costs dropped by ten percent.")

        v_rep = classify_pair_two_layer(
            pair,
            first,
            second,
            fast_scorer=lambda p, a, b: FastRecapScore(0.60, "Leans toward repetition."),
            client=None,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual(v_rep.verdict, VERDICT_REPETITION)
        self.assertAlmostEqual(v_rep.confidence, 0.60)
        self.assertEqual(v_rep.source, "fast_scorer")

        v_tie = classify_pair_two_layer(
            pair,
            first,
            second,
            fast_scorer=lambda p, a, b: FastRecapScore(0.50, "Exact midpoint."),
            client=None,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual(v_tie.verdict, VERDICT_REPETITION)
        self.assertAlmostEqual(v_tie.confidence, 0.50)
        self.assertEqual(v_tie.source, "fast_scorer")

        v_recap = classify_pair_two_layer(
            pair,
            first,
            second,
            fast_scorer=lambda p, a, b: FastRecapScore(0.40, "Leans toward recap."),
            client=None,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual(v_recap.verdict, VERDICT_INTENTIONAL_RECAP)
        self.assertAlmostEqual(v_recap.confidence, 0.60)
        self.assertEqual(v_recap.source, "fast_scorer")

    def test_two_layer_validation_errors(self):
        pair = _pair("n1", "n2", "s1", "s2")
        first = _ctx("n1", "s1", "body", "A.")
        second = _ctx("n2", "s2", "body", "B.")
        ok_fast = lambda p, a, b: FastRecapScore(0.8, "Repeat.")

        # Cross-level I2 rejection
        with self.assertRaises(ValueError):
            classify_pair_two_layer(
                pair,
                _ctx("n1", "s1", "body", "A.", level="sentence"),
                _ctx("n2", "s2", "body", "B.", level="block"),
                fast_scorer=ok_fast,
            )
        # Non-callable fast_scorer
        with self.assertRaises(TypeError):
            classify_pair_two_layer(pair, first, second, fast_scorer="not-callable")
        # Wrong return type from fast_scorer
        with self.assertRaises(TypeError):
            classify_pair_two_layer(pair, first, second, fast_scorer=lambda p, a, b: (0.9, "bad"))
        # Invalid thresholds
        for lo, hi in (
            (-0.1, 0.75),
            (0.25, 1.1),
            (0.8, 0.2),
            (True, 0.75),
            (0.25, False),
            (float("nan"), 0.75),
            (0.25, float("inf")),
        ):
            with self.subTest(lo=lo, hi=hi), self.assertRaises(ValueError):
                classify_pair_two_layer(
                    pair, first, second, fast_scorer=ok_fast, low_threshold=lo, high_threshold=hi
                )

    def test_classify_redundant_pairs_two_layer_suppression_and_ordering(self):
        p1 = _pair("n1", "n2", "s1", "s2", 0.96)  # suppressed
        p2 = _pair("n1", "n3", "s1", "s3", 0.94)  # conclusion -> section_rule
        p3 = _pair("n2", "n4", "s2", "s4", 0.93)  # high fast -> fast_scorer repetition
        p4 = _pair("n1", "n4", "s1", "s4", 0.91)  # uncertain -> llm
        contexts = {
            "n1": _ctx("n1", "s1", "methods", "Alpha."),
            "n2": _ctx("n2", "s2", "analysis", "Beta."),
            "n3": _ctx("n3", "s3", "conclusion", "Gamma."),
            "n4": _ctx("n4", "s4", "discussion", "Delta."),
        }
        with tempfile.TemporaryDirectory() as tmp:
            store = SuppressionStore(os.path.join(tmp, "suppressions.jsonl"))
            store.mark("doc-2l", "n2", "n1")
            suppressed = store.suppressed("doc-2l")

        fast_probs = {("n2", "n4"): 0.90, ("n1", "n4"): 0.55}
        fast_seen: list[tuple[str, str]] = []

        def fast_scorer(pair, first, second):
            key = (pair.first, pair.second)
            fast_seen.append(key)
            return FastRecapScore(fast_probs[key], f"Fast estimate for {key[0]}-{key[1]}.")

        llm_calls: list[dict] = []
        reply = json.dumps({"verdict": "intentional_recap", "confidence": 0.84, "rationale": "Callback."})
        client = LLMClient("http://127.0.0.1:8000/v1", "test-model", transport=_make_transport([reply], llm_calls))

        verdicts = classify_redundant_pairs_two_layer(
            [p1, p2, p3, p4],
            contexts,
            fast_scorer=fast_scorer,
            client=client,
            suppressed=suppressed,
            low_threshold=0.25,
            high_threshold=0.75,
        )
        self.assertEqual([v.pair for v in verdicts], [p2, p3, p4])
        self.assertEqual(fast_seen, [("n2", "n4"), ("n1", "n4")])
        self.assertEqual(len(llm_calls), 1)
        self.assertEqual([v.source for v in verdicts], ["section_rule", "fast_scorer", "llm"])
        self.assertEqual(
            [v.verdict for v in verdicts],
            [VERDICT_INTENTIONAL_RECAP, VERDICT_REPETITION, VERDICT_INTENTIONAL_RECAP],
        )

    def test_emit_redundancy_signals_provisional_vs_confirmed_and_i6_flag(self):
        p_fast = _pair("n1", "n2", "s1", "s2", 0.95)
        p_llm = _pair("n1", "n3", "s1", "s3", 0.92)
        v_fast = RecapVerdict(p_fast, VERDICT_REPETITION, 0.89, "Fast repetition match.", "fast_scorer")
        v_llm = RecapVerdict(p_llm, VERDICT_REPETITION, 0.93, "Confirmed repetition.", "llm")
        contexts = {
            "n1": _ctx("n1", "s1", "body", "A."),
            "n2": _ctx("n2", "s2", "body", "A."),
            "n3": _ctx("n3", "s3", "body", "A."),
        }
        # Default flags (G-04 off, I6): emits nothing
        self.assertEqual(
            emit_redundancy_signals([v_fast, v_llm], contexts, computed_at="2026-12-17T15:00:00Z"),
            (),
        )

        # Enabled G-04 flag: fast_scorer -> provisional + FAST_METHOD_REF, llm -> confirmed + METHOD_REF
        flags = dict(default_flags())
        flags["redundancy"] = SignalFlag("redundancy", ("G-04",), enabled=True)
        signals = emit_redundancy_signals(
            [v_fast, v_llm],
            contexts,
            computed_at="2026-12-17T15:00:00Z",
            flags=flags,
        )
        self.assertEqual(len(signals), 2)
        sig_fast, sig_llm = signals
        self.assertEqual(sig_fast.layer, "provisional")
        self.assertEqual(sig_fast.method_ref, FAST_METHOD_REF)
        self.assertEqual(sig_fast.value["source"], "fast_scorer")
        self.assertEqual(sig_llm.layer, "confirmed")
        self.assertEqual(sig_llm.method_ref, METHOD_REF)
        self.assertEqual(sig_llm.value["source"], "llm")
        for sig in signals:
            for key in sig.value:
                for word in BANNED_WORDS:
                    self.assertNotIn(word, key.lower())


class FastScoreAloneByDefaultTests(unittest.TestCase):
    """OOD-09 (D-164): with default arguments the fast score decides alone; a caller that names a band gets the old path."""

    BAND = {"low_threshold": 0.25, "high_threshold": 0.75}
    REPLY = {"verdict": "intentional_recap", "confidence": 0.83, "rationale": "Says so on purpose."}

    def setUp(self):
        self.pair = _pair()
        self.first = _ctx("n1", "s1", "methods", "Costs fell by 10%.")
        self.second = _ctx("n2", "s2", "discussion", "Costs dropped by ten percent.")
        self.asked: list[dict] = []

    def client(self, replies=0):
        transport = _make_transport([json.dumps(self.REPLY)] * replies, self.asked)
        return LLMClient("http://127.0.0.1:9/v1", "test-model", transport=transport)

    def both(self, prob, **kw):
        """The answer of each function, by name, as (verdict, confidence, rationale, source)."""
        kw["fast_scorer"] = lambda p, a, b: FastRecapScore(prob, "Fast estimate.")
        contexts = {"n1": self.first, "n2": self.second}
        (batch,) = classify_redundant_pairs_two_layer([self.pair], contexts, **kw)
        one = classify_pair_two_layer(self.pair, self.first, self.second, **kw)
        return {name: (v.verdict, v.confidence, v.rationale, v.source) for name, v in (("pair", one), ("batch", batch))}

    @staticmethod
    def grid():
        marks = (0.0, 0.25, 0.5, 0.75, 1.0)
        near = {math.nextafter(m, to) for m in marks for to in (0.0, 1.0)}
        return sorted({k / 1000 for k in range(1001)} | set(marks) | near)

    def test_both_functions_take_both_defaults_from_one_constant(self):
        self.assertEqual(getattr(recap, "DEFAULT_FAST_CUTOFF", None), 0.5)
        for function in (classify_pair_two_layer, classify_redundant_pairs_two_layer):
            for name in ("low_threshold", "high_threshold"):
                with self.subTest(function=function.__name__, name=name):
                    self.assertIs(inspect.signature(function).parameters[name].default, recap.DEFAULT_FAST_CUTOFF)

    def test_by_default_the_fast_score_decides_every_probability_and_no_client_is_asked(self):
        for prob in self.grid():
            want = (VERDICT_REPETITION, prob) if prob >= 0.5 else (VERDICT_INTENTIONAL_RECAP, 1.0 - prob)
            for client in (None, self.client(replies=2)):
                with self.subTest(prob=prob, client=client is not None):
                    got = self.both(prob, client=client)
                    self.assertEqual(got, dict.fromkeys(("pair", "batch"), (*want, "Fast estimate.", "fast_scorer")))
        self.assertEqual(self.asked, [])

    def test_the_default_gives_the_answer_the_old_band_gave_without_a_client(self):
        for prob in self.grid():
            with self.subTest(prob=prob):
                self.assertEqual(self.both(prob), self.both(prob, client=None, **self.BAND))

    def test_a_named_wider_band_asks_the_client_strictly_inside_it(self):
        inside = (math.nextafter(0.25, 1), 0.4, math.nextafter(0.5, 0), 0.5, 0.6, math.nextafter(0.75, 0))
        outside = (0.0, math.nextafter(0.25, 0), 0.25, 0.75, math.nextafter(0.75, 1), 1.0)
        said = (*(self.REPLY[k] for k in ("verdict", "confidence", "rationale")), "llm")
        for prob in (*inside, *outside):
            with self.subTest(prob=prob):
                self.asked.clear()
                got = self.both(prob, client=self.client(replies=2), **self.BAND)
                self.assertEqual(len(self.asked), 2 if prob in inside else 0)
                want = said if prob in inside else self.both(prob)["pair"]
                self.assertEqual(got, {"pair": want, "batch": want})

    def test_a_named_wider_band_without_a_client_falls_back_to_the_fast_score(self):
        for prob, verdict, confidence in (
            (0.3, VERDICT_INTENTIONAL_RECAP, 0.7),
            (math.nextafter(0.5, 0), VERDICT_INTENTIONAL_RECAP, 0.5),
            (0.5, VERDICT_REPETITION, 0.5),
            (0.7, VERDICT_REPETITION, 0.7),
        ):
            for got in self.both(prob, **self.BAND).values():
                with self.subTest(prob=prob):
                    self.assertEqual((got[0], got[3]), (verdict, "fast_scorer"))
                    self.assertAlmostEqual(got[1], confidence)

    def test_the_docstrings_say_what_was_measured_and_how_to_map_the_cut_off(self):
        for function in (classify_pair_two_layer, classify_redundant_pairs_two_layer):
            text = " ".join(function.__doc__.split())
            for part in ("public pairs", "no gain", "OOD-08", "LLM-built labels", "5.5625", "0.5", "D-164"):
                with self.subTest(function=function.__name__, part=part):
                    self.assertIn(part, text)


if __name__ == "__main__":
    unittest.main()
