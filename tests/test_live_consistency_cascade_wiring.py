"""TDD wiring tests for D-211 M3b opt-in consistency cascade in service/live_analysis_server.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.signal_contract import SIGNAL_SCHEMA_V2, validate_signal_v2
from analysis.signals import Signal
from service.contract import node_hash
from service.live_analysis_server import (
    build_live_analysis_service,
    build_parser,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _dummy_classify_fn(nodes: Any, _embeddings: Any) -> tuple[Signal, ...]:
    return tuple(
        Signal(
            node_id=n.node_id,
            level="sentence",
            kind="move",
            value="report_finding_or_observation",
            confidence=0.92,
            method_ref="test-stub-clf",
            layer="provisional",
            computed_at="2026-12-28T00:00:00Z",
        )
        for n in nodes
    )


def _similar_embed_fn(nodes: Any) -> list[list[float]]:
    """Return high-similarity (~0.92) unit vectors for claim sentences so cascade selects them."""
    vecs: list[list[float]] = []
    for idx, node in enumerate(nodes):
        if "unrelated topic" in node.text.lower():
            vecs.append([0.0, 1.0, 0.0, 0.0])
        else:
            # Slight variation around [0.95, 0.31, ...] gives cosine similarity > 0.90
            sign = 1.0 if idx % 2 == 0 else -1.0
            vecs.append([0.96, 0.20, 0.19 * sign, 0.0])
    return vecs


def _post_batch(service: Any, items: list[dict[str, Any]]) -> dict[str, Any]:
    import http.client

    normalized = [
        {**item, "hash": item.get("hash") or node_hash(item["text"])}
        for item in items
    ]
    host, port = service.address
    body = json.dumps({"items": normalized}).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=15.0)
    try:
        conn.request(
            "POST",
            "/v1/batch",
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        raw = resp.read()
        assert resp.status == 200, f"HTTP {resp.status}: {raw!r}"
        return json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


def _collect_consistency_signals(payload: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in payload.get("results", []):
        inner = entry.get("result") if isinstance(entry.get("result"), dict) else entry
        for sig in inner.get("signals", []):
            if sig.get("kind") == "cross_section_consistency":
                out.append(sig)
    return out


class TestLiveConsistencyCascadeWiring(unittest.TestCase):
    def test_default_off_never_calls_cascade_verifier(self) -> None:
        calls: list[str] = []

        def verifier(prompt: str) -> str:
            calls.append(prompt)
            return json.dumps(
                {
                    "label": "scope_shift",
                    "confidence": 0.91,
                    "observation": "Results restrict the effect to a subset while discussion generalizes to all cases.",
                }
            )

        def nli_neutral(_a: str, _b: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_NEUTRAL,
                entailment_prob=0.15,
                neutral_prob=0.60,
                contradiction_prob=0.25,
                rationale="",
            )

        service, handler = build_live_analysis_service(
            classify_fn=_dummy_classify_fn,
            embed_fn=_similar_embed_fn,
            enable_cross_section_consistency=True,
            enable_nli=True,
            nli_fn=nli_neutral,
            cascade_verifier_fn=verifier,
            # enable_consistency_cascade omitted -> default False (I6)
        )
        items = [
            {
                "id": "results::s0",
                "section_id": "results",
                "section_heading": "Results",
                "text": "The catalyst increased yield in high-pressure trials.",
            },
            {
                "id": "discussion::s0",
                "section_id": "discussion",
                "section_heading": "Discussion",
                "text": "The catalyst increased yield across all operating pressures.",
            },
        ]
        try:
            with service:
                payload = _post_batch(service, items)
            self.assertEqual(calls, [], "Default-OFF must make zero cascade verifier calls (I6)")
            self.assertEqual(_collect_consistency_signals(payload), [])
        finally:
            handler.shutdown()

    def test_type_validation_and_gateway_url_validation(self) -> None:
        with self.assertRaises(TypeError):
            build_live_analysis_service(
                classify_fn=_dummy_classify_fn,
                embed_fn=_similar_embed_fn,
                enable_consistency_cascade="yes",  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            build_live_analysis_service(
                classify_fn=_dummy_classify_fn,
                embed_fn=_similar_embed_fn,
                enable_consistency_cascade=1,  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            build_live_analysis_service(
                classify_fn=_dummy_classify_fn,
                embed_fn=_similar_embed_fn,
                enable_consistency_cascade=True,
                cascade_verifier_fn="not-callable",  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            build_live_analysis_service(
                classify_fn=_dummy_classify_fn,
                embed_fn=_similar_embed_fn,
                enable_consistency_cascade=True,
                cascade_llm_url="https://api.openai.com/v1",
                cascade_llm_model="qwen3.8-27b-hq",
            )

    def test_opt_in_emits_symmetric_d198_v2_signals_for_shift_subtypes(self) -> None:
        for subtype in ("scope_shift", "causal_shift", "qualifier_conflict"):
            with self.subTest(subtype=subtype):
                calls: list[str] = []

                def verifier(prompt: str, st: str = subtype) -> str:
                    calls.append(prompt)
                    return json.dumps(
                        {
                            "label": st,
                            "confidence": 0.88,
                            "observation": (
                                "Statement A limits the claim while Statement B states a broader relation."
                            ),
                        }
                    )

                def nli_borderline(_a: str, _b: str) -> EntailmentResult:
                    return EntailmentResult(
                        label=LABEL_NEUTRAL,
                        entailment_prob=0.18,
                        neutral_prob=0.52,
                        contradiction_prob=0.30,
                        rationale="",
                    )

                service, handler = build_live_analysis_service(
                    classify_fn=_dummy_classify_fn,
                    embed_fn=_similar_embed_fn,
                    enable_cross_section_consistency=True,
                    enable_nli=True,
                    nli_fn=nli_borderline,
                    enable_consistency_cascade=True,
                    cascade_verifier_fn=verifier,
                    cascade_llm_model="qwen3.8-27b-hq",
                )
                items = [
                    {
                        "id": "results::s0",
                        "section_id": "results",
                        "section_heading": "Results",
                        "text": "The catalyst correlated with higher yield in acidic media.",
                    },
                    {
                        "id": "conclusion::s0",
                        "section_id": "conclusion",
                        "section_heading": "Conclusion",
                        "text": "The catalyst directly caused higher yield in all media.",
                    },
                ]
                try:
                    with service:
                        payload = _post_batch(service, items)
                    self.assertEqual(len(calls), 1)
                    sigs = _collect_consistency_signals(payload)
                    self.assertEqual(len(sigs), 2, "Expected symmetric D-198 signal pair")
                    node_ids = {s["node_id"] for s in sigs}
                    self.assertEqual(node_ids, {"results::s0", "conclusion::s0"})
                    for sig in sigs:
                        self.assertEqual(sig["schema"], SIGNAL_SCHEMA_V2)
                        validate_signal_v2(sig)
                        self.assertEqual(sig["layer"], "confirmed")
                        self.assertEqual(sig["method_ref"], "slow_cascade:qwen3.8-27b-hq")
                        self.assertEqual(sig["value"]["evidence"]["conflict_subtype"], subtype)
                        self.assertEqual(
                            sig["value"]["evidence"]["verifier_model"], "qwen3.8-27b-hq"
                        )
                        self.assertIn("pair", sig["value"])
                        self.assertEqual(
                            sig["provenance"]["basis"], "llm_slow_cascade_verifier"
                        )
                        self.assertEqual(sig["provenance"]["expert_count"], 0)
                finally:
                    handler.shutdown()

    def test_opt_in_async_nli_path_escalates_and_caches(self) -> None:
        calls: list[str] = []

        def verifier(prompt: str) -> str:
            calls.append(prompt)
            return json.dumps(
                {
                    "label": "scope_shift",
                    "confidence": 0.90,
                    "observation": "Results describe a subgroup whereas conclusion generalizes universally.",
                }
            )

        def nli_borderline(_a: str, _b: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_NEUTRAL,
                entailment_prob=0.10,
                neutral_prob=0.65,
                contradiction_prob=0.25,
                rationale="",
            )

        service, handler = build_live_analysis_service(
            classify_fn=_dummy_classify_fn,
            embed_fn=_similar_embed_fn,
            enable_cross_section_consistency=True,
            enable_nli=True,
            enable_async_nli=True,
            nli_fn=nli_borderline,
            enable_consistency_cascade=True,
            cascade_verifier_fn=verifier,
            cascade_llm_model="qwen3.8-27b-hq",
        )
        items = [
            {
                "id": "results::s0",
                "section_id": "results",
                "section_heading": "Results",
                "text": "The filter attenuated noise in low-frequency bands.",
            },
            {
                "id": "discussion::s0",
                "section_id": "discussion",
                "section_heading": "Discussion",
                "text": "The filter attenuated noise across the entire spectrum.",
            },
        ]
        try:
            with service:
                _ = _post_batch(service, items)
                self.assertTrue(service.async_nli.wait_idle(timeout=5.0))
                payload = _post_batch(service, items)
            self.assertEqual(len(calls), 1)
            sigs = _collect_consistency_signals(payload)
            self.assertEqual(len(sigs), 2)
            self.assertEqual(sigs[0]["value"]["evidence"]["conflict_subtype"], "scope_shift")
        finally:
            handler.shutdown()

    def test_fast_nli_high_contradiction_emits_without_calling_cascade(self) -> None:
        calls: list[str] = []

        def verifier(prompt: str) -> str:
            calls.append(prompt)
            return json.dumps(
                {
                    "label": "direct_contradiction",
                    "confidence": 0.95,
                    "observation": "The two statements oppose each other.",
                }
            )

        def nli_high_contra(_a: str, _b: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_CONTRADICTS,
                entailment_prob=0.02,
                neutral_prob=0.08,
                contradiction_prob=0.90,
                rationale="",
            )

        service, handler = build_live_analysis_service(
            classify_fn=_dummy_classify_fn,
            embed_fn=_similar_embed_fn,
            enable_cross_section_consistency=True,
            enable_nli=True,
            nli_fn=nli_high_contra,
            enable_consistency_cascade=True,
            cascade_verifier_fn=verifier,
        )
        items = [
            {
                "id": "results::s0",
                "section_id": "results",
                "section_heading": "Results",
                "text": "The coating prevented corrosion under saline spray.",
            },
            {
                "id": "conclusion::s0",
                "section_id": "conclusion",
                "section_heading": "Conclusion",
                "text": "The coating accelerated corrosion under saline spray.",
            },
        ]
        try:
            with service:
                payload = _post_batch(service, items)
            self.assertEqual(calls, [], "Fast NLI >= 0.75 should not escalate to slow cascade")
            sigs = _collect_consistency_signals(payload)
            self.assertEqual(len(sigs), 2)
            self.assertTrue(all(s["method_ref"] == "d192-cross-section-nli" for s in sigs))
        finally:
            handler.shutdown()

    def test_silent_on_high_entailment_paraphrases_and_aligned_verdicts(self) -> None:
        calls: list[str] = []

        def verifier(prompt: str) -> str:
            calls.append(prompt)
            return json.dumps(
                {
                    "label": "aligned",
                    "confidence": 0.95,
                    "observation": "Both statements express the same finding.",
                }
            )

        def nli_entails(_a: str, _b: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_ENTAILS,
                entailment_prob=0.92,
                neutral_prob=0.06,
                contradiction_prob=0.02,
                rationale="",
            )

        service, handler = build_live_analysis_service(
            classify_fn=_dummy_classify_fn,
            embed_fn=_similar_embed_fn,
            enable_cross_section_consistency=True,
            enable_nli=True,
            nli_fn=nli_entails,
            enable_consistency_cascade=True,
            cascade_verifier_fn=verifier,
        )
        items = [
            {
                "id": "results::s0",
                "section_id": "results",
                "section_heading": "Results",
                "text": "The alloy retained tensile strength after annealing.",
            },
            {
                "id": "conclusion::s0",
                "section_id": "conclusion",
                "section_heading": "Conclusion",
                "text": "After annealing, the alloy maintained its tensile strength.",
            },
        ]
        try:
            with service:
                payload = _post_batch(service, items)
            self.assertEqual(calls, [], "High-entailment paraphrases must not escalate")
            self.assertEqual(_collect_consistency_signals(payload), [])
        finally:
            handler.shutdown()

        # Now verify neutral pair with "aligned" verifier verdict also stays silent.
        def nli_neutral(_a: str, _b: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_NEUTRAL,
                entailment_prob=0.20,
                neutral_prob=0.65,
                contradiction_prob=0.15,
                rationale="",
            )

        service2, handler2 = build_live_analysis_service(
            classify_fn=_dummy_classify_fn,
            embed_fn=_similar_embed_fn,
            enable_cross_section_consistency=True,
            enable_nli=True,
            nli_fn=nli_neutral,
            enable_consistency_cascade=True,
            cascade_verifier_fn=verifier,
        )
        try:
            with service2:
                payload2 = _post_batch(service2, items)
            self.assertEqual(len(calls), 1)
            self.assertEqual(_collect_consistency_signals(payload2), [])
        finally:
            handler2.shutdown()

    def test_fails_closed_on_verifier_exception(self) -> None:
        def failing_verifier(_prompt: str) -> str:
            raise RuntimeError("gateway timeout")

        def nli_neutral(_a: str, _b: str) -> EntailmentResult:
            return EntailmentResult(
                label=LABEL_NEUTRAL,
                entailment_prob=0.15,
                neutral_prob=0.65,
                contradiction_prob=0.20,
                rationale="",
            )

        service, handler = build_live_analysis_service(
            classify_fn=_dummy_classify_fn,
            embed_fn=_similar_embed_fn,
            enable_cross_section_consistency=True,
            enable_nli=True,
            nli_fn=nli_neutral,
            enable_consistency_cascade=True,
            cascade_verifier_fn=failing_verifier,
        )
        items = [
            {
                "id": "results::s0",
                "section_id": "results",
                "section_heading": "Results",
                "text": "The sensor drifted slightly during cold starts.",
            },
            {
                "id": "conclusion::s0",
                "section_id": "conclusion",
                "section_heading": "Conclusion",
                "text": "The sensor exhibited zero drift across all temperatures.",
            },
        ]
        try:
            with service:
                payload = _post_batch(service, items)
            self.assertEqual(_collect_consistency_signals(payload), [])
        finally:
            handler.shutdown()

    def test_cli_parser_enable_consistency_cascade_default_false(self) -> None:
        parser = build_parser()
        args_default = parser.parse_args(["serve", "--onnx-model", "dummy.onnx"])
        self.assertFalse(args_default.enable_consistency_cascade)
        self.assertIsNone(args_default.cascade_llm_url)
        self.assertIsNone(args_default.cascade_llm_model)

        args_enabled = parser.parse_args(
            [
                "serve",
                "--onnx-model",
                "dummy.onnx",
                "--enable-consistency-cascade",
                "--cascade-llm-url",
                "http://127.0.0.1:9292/v1",
                "--cascade-llm-model",
                "qwen3.8-27b-hq",
            ]
        )
        self.assertTrue(args_enabled.enable_consistency_cascade)
        self.assertEqual(args_enabled.cascade_llm_url, "http://127.0.0.1:9292/v1")
        self.assertEqual(args_enabled.cascade_llm_model, "qwen3.8-27b-hq")

    def test_i9_import_hygiene_clean_subprocess(self) -> None:
        code = (
            "import sys, service.live_analysis_server; "
            "bad = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
            "assert not bad, f'Forbidden top-level imports loaded: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"I9 import hygiene failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}",
        )


if __name__ == "__main__":
    unittest.main()
