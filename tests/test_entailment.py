"""Synthetic offline unit tests for SP-03 slow-layer entailment check."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict
import io
import json
import unittest

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    LABELS,
    LEVELS,
    METHOD_REF,
    EntailmentResult,
    EntailmentVerdict,
    check_candidate,
    check_candidates,
    emit_confirmed_support_signals,
    llm_entailment_checker,
    parse_entailment_response,
    render_entailment_prompt,
    to_support_map,
)
from analysis.numbers import ConsistencyReport
from analysis.retrieval import Candidate, EvidenceItem, retrieve_candidates
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import BANNED_WORDS, Signal
from analysis.support_signals import SupportLink, SupportMap
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams
from service.vectors import Level, LevelVector

STAMP = "2026-12-15T09:00:00Z"
SUPPORT_ON = {"support": SignalFlag("support", ("G-07",), True)}


def _fake_transport(content: str, captured: list[dict] | None = None):
    def transport(request):
        if captured is not None:
            captured.append(json.loads(request.data.decode("utf-8")))
        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        return io.BytesIO(body)

    return transport


class EntailmentValidationTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(LABELS, frozenset({LABEL_ENTAILS, LABEL_NEUTRAL, LABEL_CONTRADICTS}))
        self.assertEqual(LEVELS, frozenset({"sentence", "block", "section"}))
        self.assertEqual(METHOD_REF, "sp-03-slow-entailment-check")

    def test_entailment_result_frozen_and_validated(self):
        res = EntailmentResult(LABEL_ENTAILS, 0.85, 0.10, 0.05, "direct support")
        with self.assertRaises(FrozenInstanceError):
            res.label = LABEL_NEUTRAL  # type: ignore[misc]

        # Bad label
        for bad_label in ("supported", "", None, 123):
            with self.subTest(label=bad_label), self.assertRaises(ValueError):
                EntailmentResult(bad_label, 1.0, 0.0, 0.0)  # type: ignore[arg-type]

        # Bad probabilities (bool, NaN, inf, out of range, non-numeric)
        for bad_prob in (True, False, float("nan"), float("inf"), -0.1, 1.1, "0.5", None):
            with self.subTest(prob=bad_prob), self.assertRaises(ValueError):
                EntailmentResult(LABEL_ENTAILS, bad_prob, 0.0, 0.0)  # type: ignore[arg-type]

        # Probability sum != 1 (outside 1e-3 tolerance)
        with self.assertRaises(ValueError):
            EntailmentResult(LABEL_ENTAILS, 0.5, 0.5, 0.1)
        with self.assertRaises(ValueError):
            EntailmentResult(LABEL_NEUTRAL, 0.3, 0.3, 0.3)

        # Within 1e-3 tolerance is accepted
        ok = EntailmentResult(LABEL_ENTAILS, 0.333, 0.333, 0.333)
        self.assertEqual(ok.label, LABEL_ENTAILS)

    def test_entailment_verdict_validation(self):
        verdict = EntailmentVerdict(
            claim_id="c1",
            evidence_id="e1",
            source="document",
            label=LABEL_ENTAILS,
            entailment_prob=0.9,
            neutral_prob=0.05,
            contradiction_prob=0.05,
            retrieval_score=0.8,
            rank=1,
            rationale="matches evidence",
        )
        with self.assertRaises(FrozenInstanceError):
            verdict.rank = 2  # type: ignore[misc]

        for field_name in ("claim_id", "evidence_id", "source"):
            kwargs = asdict(verdict)
            kwargs[field_name] = ""
            with self.subTest(empty=field_name), self.assertRaises(ValueError):
                EntailmentVerdict(**kwargs)

        for bad_score in (True, float("nan"), -0.01, 1.01, "0.5"):
            kwargs = asdict(verdict)
            kwargs["retrieval_score"] = bad_score
            with self.subTest(retrieval_score=bad_score), self.assertRaises(ValueError):
                EntailmentVerdict(**kwargs)

        for bad_rank in (0, -1, True, 1.5, "1"):
            kwargs = asdict(verdict)
            kwargs["rank"] = bad_rank
            with self.subTest(rank=bad_rank), self.assertRaises(ValueError):
                EntailmentVerdict(**kwargs)

        kwargs = asdict(verdict)
        kwargs["quantity_report"] = {"ok": True}
        with self.assertRaises(TypeError):
            EntailmentVerdict(**kwargs)


class LLMAdapterTests(unittest.TestCase):
    def test_render_prompt_deterministic_and_free_of_banned_words(self):
        prompt1 = render_entailment_prompt("Yield rose 10%.", "Field trials recorded a 10% yield gain.")
        prompt2 = render_entailment_prompt("Yield rose 10%.", "Field trials recorded a 10% yield gain.")
        self.assertEqual(prompt1, prompt2)
        self.assertIn("Yield rose 10%.", prompt1)
        self.assertIn("Field trials recorded a 10% yield gain.", prompt1)
        lowered = prompt1.lower()
        for banned in BANNED_WORDS:
            self.assertNotIn(banned, lowered)

        with self.assertRaises(ValueError):
            render_entailment_prompt("", "some evidence")
        with self.assertRaises(ValueError):
            render_entailment_prompt("some claim", "   ")

    def test_parse_entailment_response_plain_and_fenced(self):
        payload = {
            "label": LABEL_CONTRADICTS,
            "entailment_prob": 0.05,
            "neutral_prob": 0.15,
            "contradiction_prob": 0.80,
            "rationale": "Evidence states the opposite trend.",
        }
        raw_plain = json.dumps(payload)
        raw_fenced = f"```json\n{raw_plain}\n```"
        raw_generic_fence = f"```\n{raw_plain}\n```"

        for raw in (raw_plain, raw_fenced, raw_generic_fence):
            res = parse_entailment_response(raw)
            self.assertEqual(res.label, LABEL_CONTRADICTS)
            self.assertAlmostEqual(res.contradiction_prob, 0.80)
            self.assertEqual(res.rationale, "Evidence states the opposite trend.")

    def test_parse_entailment_response_rejects_malformed_without_echoing_raw(self):
        secret_marker = "PRIVATE_SENSITIVE_CORPUS_SENTENCE_XYZ"
        bad_inputs = [
            f"not json at all {secret_marker}",
            json.dumps([secret_marker]),
            json.dumps({"label": "unknown", "entailment_prob": 1.0, "neutral_prob": 0.0,
                        "contradiction_prob": 0.0, "rationale": secret_marker}),
            json.dumps({"label": LABEL_ENTAILS, "rationale": secret_marker}),
        ]
        for raw in bad_inputs:
            with self.subTest(raw=raw[:25]), self.assertRaises(ValueError) as ctx:
                parse_entailment_response(raw)
            self.assertNotIn(secret_marker, str(ctx.exception))

    def test_llm_entailment_checker_local_client_and_refusals(self):
        with self.assertRaises(TypeError):
            llm_entailment_checker("not-a-client")  # type: ignore[arg-type]

        # Invariant I9: remote URL rejected by LLMClient without allow_remote=True
        with self.assertRaises(ValueError):
            LLMClient("https://api.example.com/v1", "remote-model")

        captured: list[dict] = []
        content = (
            "```json\n"
            '{"label": "entails", "entailment_prob": 0.9, "neutral_prob": 0.05, '
            '"contradiction_prob": 0.05, "rationale": "Consistent with measurement."}\n'
            "```"
        )
        client = LLMClient(
            "http://127.0.0.1:8000/v1",
            "test-model",
            transport=_fake_transport(content, captured),
        )
        checker = llm_entailment_checker(client)
        result = checker("Measured mass was 500 g.", "The sample weighed 0.5 kg.")
        self.assertEqual(result.label, LABEL_ENTAILS)
        self.assertAlmostEqual(result.entailment_prob, 0.9)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["temperature"], 0.0)
        self.assertEqual(captured[0]["seed"], 0)

        custom = SamplingParams(seed=7, temperature=0.0, top_p=1.0, max_tokens=128)
        checker_custom = llm_entailment_checker(client, sampling=custom)
        checker_custom("Measured mass was 500 g.", "The sample weighed 0.5 kg.")
        self.assertEqual(captured[1]["seed"], 7)
        self.assertEqual(captured[1]["max_tokens"], 128)


class CoreEntailmentTests(unittest.TestCase):
    def test_check_candidate_entails_neutral_contradicts_and_quantities(self):
        cand = Candidate("c1", "e1", "document", 0.88, 1)

        def fn(premise: str, hypothesis: str) -> EntailmentResult:
            self.assertIn("500 g", premise)
            self.assertIn("0.5 kg", hypothesis)
            return EntailmentResult(LABEL_ENTAILS, 0.85, 0.10, 0.05, "matches")

        verdict = check_candidate(
            cand,
            "The sample weighed 0.5 kg.",
            "Lab sheet recorded 500 g.",
            entailment_fn=fn,
            check_quantities=True,
        )
        self.assertEqual(verdict.label, LABEL_ENTAILS)
        self.assertAlmostEqual(verdict.entailment_prob, 0.85)
        self.assertAlmostEqual(verdict.retrieval_score, 0.88)
        self.assertEqual(verdict.rank, 1)
        self.assertIsInstance(verdict.quantity_report, ConsistencyReport)
        self.assertTrue(verdict.quantity_report.ok)

        verdict_no_qty = check_candidate(
            cand,
            "The sample weighed 0.5 kg.",
            "Lab sheet recorded 500 g.",
            entailment_fn=fn,
            check_quantities=False,
        )
        self.assertIsNone(verdict_no_qty.quantity_report)

        # Quantity mismatch stays separate on quantity_report without altering probabilities (I8)
        verdict_mismatch = check_candidate(
            cand,
            "The sample weighed 0.5 kg.",
            "Lab sheet recorded 900 g.",
            entailment_fn=lambda p, h: EntailmentResult(LABEL_NEUTRAL, 0.2, 0.7, 0.1, "unclear"),
            check_quantities=True,
        )
        self.assertEqual(verdict_mismatch.label, LABEL_NEUTRAL)
        self.assertAlmostEqual(verdict_mismatch.entailment_prob, 0.2)
        self.assertIsNotNone(verdict_mismatch.quantity_report)
        self.assertFalse(verdict_mismatch.quantity_report.ok)

    def test_check_candidate_refusals(self):
        cand = Candidate("c1", "e1", "document", 0.7, 1)
        ok_fn = lambda p, h: EntailmentResult(LABEL_ENTAILS, 1.0, 0.0, 0.0)

        with self.assertRaises(TypeError):
            check_candidate(("c1", "e1"), "claim", "evidence", entailment_fn=ok_fn)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_candidate(cand, "", "evidence", entailment_fn=ok_fn)
        with self.assertRaises(ValueError):
            check_candidate(cand, "claim", "   ", entailment_fn=ok_fn)
        with self.assertRaises(TypeError):
            check_candidate(cand, "claim", "evidence", entailment_fn=lambda p, h: "bad")  # type: ignore[return-value]

    def test_check_candidates_missing_text_raises_key_error(self):
        candidates = {"c1": [Candidate("c1", "e1", "document", 0.9, 1)]}
        ok_fn = lambda p, h: EntailmentResult(LABEL_ENTAILS, 1.0, 0.0, 0.0)

        with self.assertRaises(KeyError):
            check_candidates(candidates, {}, {"e1": "evidence"}, entailment_fn=ok_fn)
        with self.assertRaises(KeyError):
            check_candidates(candidates, {"c1": "claim"}, {}, entailment_fn=ok_fn)

    def test_to_support_map_zeroes_contradictions_and_validates_level(self):
        verdicts = {
            "c1": [
                EntailmentVerdict("c1", "e2", "document", LABEL_NEUTRAL, 0.30, 0.60, 0.10, 0.6, 2),
                EntailmentVerdict("c1", "e1", "document", LABEL_ENTAILS, 0.85, 0.10, 0.05, 0.9, 1),
            ],
            "c2": [
                EntailmentVerdict("c2", "e2", "document", LABEL_CONTRADICTS, 0.40, 0.10, 0.50, 0.8, 1),
            ],
        }
        smap = to_support_map(
            verdicts,
            level="sentence",
            claim_ids=("c1", "c2", "c3"),
            evidence_ids=("e1", "e2", "e3"),
        )
        self.assertEqual(smap.level, "sentence")
        self.assertEqual(
            smap.links,
            (
                SupportLink("c1", "e1", 0.85),
                SupportLink("c1", "e2", 0.30),
                SupportLink("c2", "e2", 0.0),
            ),
        )

        with self.assertRaises(ValueError):
            to_support_map(verdicts, level="document", claim_ids=("c1", "c2"), evidence_ids=("e1", "e2"))

    def test_emit_confirmed_support_signals_gating_and_order(self):
        verdicts = {
            "c1": [
                EntailmentVerdict("c1", "e1", "document", LABEL_ENTAILS, 0.85, 0.10, 0.05, 0.9, 1),
            ],
            "c2": [
                EntailmentVerdict(
                    "c2", "e2", "document", LABEL_CONTRADICTS, 0.05, 0.10, 0.85, 0.8, 1, "opposite"
                ),
            ],
            "c3": [
                EntailmentVerdict("c3", "e2", "document", LABEL_NEUTRAL, 0.25, 0.65, 0.10, 0.7, 1),
            ],
        }
        smap = to_support_map(
            verdicts,
            level="sentence",
            claim_ids=("c1", "c2", "c3", "c4"),
            evidence_ids=("e1", "e2", "e3"),
        )

        # Invariant I6: default flags (G-07 not passed) emit nothing
        self.assertEqual(
            emit_confirmed_support_signals(smap, verdicts, computed_at=STAMP),
            (),
        )
        self.assertEqual(
            emit_confirmed_support_signals(smap, verdicts, computed_at=STAMP, flags=default_flags()),
            (),
        )
        self.assertEqual(
            emit_confirmed_support_signals(smap, verdicts, computed_at=STAMP, flags={}),
            (),
        )

        # Enabled: contradicted claims, then unsupported claims, then unused evidence
        signals = emit_confirmed_support_signals(
            smap, verdicts, computed_at=STAMP, flags=SUPPORT_ON, threshold=0.5
        )
        self.assertIsInstance(signals, tuple)
        self.assertEqual(
            [(s.node_id, s.value["status"]) for s in signals],
            [
                ("c2", "contradicted"),
                ("c3", "unsupported"),
                ("c4", "unsupported"),
                ("e2", "evidence_unused"),
                ("e3", "evidence_unused"),
            ],
        )
        for sig in signals:
            self.assertEqual(Signal(**asdict(sig)), sig)
            self.assertEqual(sig.kind, "support")
            self.assertEqual(sig.layer, "confirmed")
            self.assertEqual(sig.level, "sentence")
            self.assertEqual(sig.method_ref, METHOD_REF)
            self.assertEqual(sig.computed_at, STAMP)

        # Contradicted signal details
        self.assertEqual(signals[0].value["evidence_id"], "e2")
        self.assertAlmostEqual(signals[0].value["contradiction_prob"], 0.85)
        self.assertEqual(signals[0].value["rationale"], "opposite")
        self.assertAlmostEqual(signals[0].confidence, 0.85)

        # Unsupported with weak link vs no link
        self.assertAlmostEqual(signals[1].value["best_entailment"], 0.25)
        self.assertAlmostEqual(signals[1].confidence, 0.75)
        self.assertIsNone(signals[2].value["best_entailment"])
        self.assertAlmostEqual(signals[2].confidence, 1.0)

        # Unused evidence with weak link vs no link
        self.assertAlmostEqual(signals[3].value["best_entailment"], 0.25)
        self.assertAlmostEqual(signals[3].confidence, 0.75)
        self.assertIsNone(signals[4].value["best_entailment"])
        self.assertAlmostEqual(signals[4].confidence, 1.0)

    def test_emit_confirmed_support_signals_refusals(self):
        smap = SupportMap("sentence", ("c1",), ("e1",), ())
        for bad_threshold in (0.0, -0.5, 1.1, float("nan"), float("inf"), True, "0.5"):
            with self.subTest(threshold=bad_threshold), self.assertRaises(ValueError):
                emit_confirmed_support_signals(
                    smap, {}, computed_at=STAMP, flags=SUPPORT_ON, threshold=bad_threshold  # type: ignore[arg-type]
                )
        for bad_stamp in ("", "   ", None):
            with self.subTest(computed_at=bad_stamp), self.assertRaises(ValueError):
                emit_confirmed_support_signals(
                    smap, {}, computed_at=bad_stamp, flags=SUPPORT_ON  # type: ignore[arg-type]
                )

    def test_end_to_end_sp02_to_sp03_pipeline(self):
        claims = {
            "c_supported": LevelVector(Level.SENTENCE, (1.0, 0.0)),
            "c_contradicted": LevelVector(Level.SENTENCE, (0.0, 1.0)),
        }
        evidence = [
            EvidenceItem("e_match", LevelVector(Level.SENTENCE, (1.0, 0.0)), "document"),
            EvidenceItem("e_conflict", LevelVector(Level.SENTENCE, (0.0, 1.0)), "src-1"),
            EvidenceItem("e_unused", LevelVector(Level.SENTENCE, (0.5, 0.5)), "src-2"),
        ]
        retrieved = retrieve_candidates(claims, evidence, k=1)

        claim_texts = {
            "c_supported": "Throughput reached 200 units per hour.",
            "c_contradicted": "Throughput dropped to 10 units per hour.",
        }
        evidence_texts = {
            "e_match": "Benchmarks measured 200 units per hour.",
            "e_conflict": "Benchmarks measured 500 units per hour.",
            "e_unused": "Ambient temperature was 20 degrees.",
        }

        def deterministic_nli(premise: str, hypothesis: str) -> EntailmentResult:
            if "200" in premise and "200" in hypothesis:
                return EntailmentResult(LABEL_ENTAILS, 0.92, 0.05, 0.03, "same figure")
            if "500" in premise and "10" in hypothesis:
                return EntailmentResult(LABEL_CONTRADICTS, 0.02, 0.08, 0.90, "conflicting figure")
            return EntailmentResult(LABEL_NEUTRAL, 0.10, 0.80, 0.10, "unrelated")

        verdicts = check_candidates(
            retrieved,
            claim_texts,
            evidence_texts,
            entailment_fn=deterministic_nli,
            check_quantities=True,
        )
        self.assertEqual(verdicts["c_supported"][0].label, LABEL_ENTAILS)
        self.assertTrue(verdicts["c_supported"][0].quantity_report.ok)
        self.assertEqual(verdicts["c_contradicted"][0].label, LABEL_CONTRADICTS)
        self.assertFalse(verdicts["c_contradicted"][0].quantity_report.ok)

        smap = to_support_map(
            verdicts,
            level="sentence",
            claim_ids=tuple(claims.keys()),
            evidence_ids=("e_match", "e_conflict", "e_unused"),
        )
        signals = emit_confirmed_support_signals(
            smap, verdicts, computed_at=STAMP, flags=SUPPORT_ON, threshold=0.5
        )
        self.assertEqual(
            [(s.node_id, s.value["status"]) for s in signals],
            [
                ("c_contradicted", "contradicted"),
                ("e_conflict", "evidence_unused"),
                ("e_unused", "evidence_unused"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
