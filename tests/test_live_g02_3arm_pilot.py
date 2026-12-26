"""Offline unit tests for generation/live_g02_3arm_pilot.py (R313/A789)."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from generation.live_g02_3arm_pilot import (
    LocalGatewayLLMClient,
    build_synthetic_3arm_dataset,
    main,
    run_g02_3arm_pilot,
    stratified_sample_cases,
    validate_local_gateway_url,
    validate_public_input_path,
    validate_safe_out_dir,
)
from generation.run_record import SamplingParams
from service.verify_panel import AXIS_ORDER, AxisEntry, build_panel


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestLiveG02ThreeArmPilot(unittest.TestCase):
    def test_no_top_level_heavy_imports(self) -> None:
        src = Path("generation/live_g02_3arm_pilot.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"numpy", "onnxruntime", "torch", "transformers", "scipy", "sklearn"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                self.assertNotIn(root, forbidden)

    def test_local_gateway_url_guard_i9(self) -> None:
        self.assertEqual(
            validate_local_gateway_url("http://127.0.0.1:9292/v1"),
            "http://127.0.0.1:9292/v1",
        )
        self.assertEqual(
            validate_local_gateway_url("http://localhost:9292/v1/"),
            "http://127.0.0.1:9292/v1",
        )
        self.assertEqual(
            validate_local_gateway_url("http://[::1]:9292/v1"),
            "http://[::1]:9292/v1",
        )
        # RFC1918 LAN refused by default, allowed with explicit allow_lan=True.
        with self.assertRaises(ValueError):
            validate_local_gateway_url("http://192.168.0.94:9292/v1", allow_lan=False)
        self.assertEqual(
            validate_local_gateway_url("http://192.168.0.94:9292/v1", allow_lan=True),
            "http://192.168.0.94:9292/v1",
        )
        # Public hosts, credentials, query/fragment, and IPv4-mapped IPv6 always refused.
        for bad in (
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?x=1",
            "http://127.0.0.1:9292/v1#frag",
            "ftp://127.0.0.1:9292/v1",
        ):
            with self.assertRaises(ValueError, msg=f"should reject {bad}"):
                validate_local_gateway_url(bad, allow_lan=True)

    def test_local_gateway_client_auth_header_and_think_stripping(self) -> None:
        seen_headers: list[dict[str, str]] = []
        seen_models: list[str] = []

        def fake_transport(req):
            seen_headers.append(dict(req.header_items()))
            body = json.loads(req.data.decode("utf-8"))
            seen_models.append(body["model"])
            resp = {
                "choices": [
                    {
                        "message": {
                            "content": "<thought>internal reasoning</thought>Rewritten passage preserving 0.14 mV."
                        }
                    }
                ]
            }
            return _FakeHTTPResponse(json.dumps(resp).encode("utf-8"))

        client = LocalGatewayLLMClient(
            "http://192.168.0.94:9292/v1",
            "gemma-26b-gguf",
            allow_lan=True,
            api_key="test-local-token",
            transport=fake_transport,
        )
        out = client.complete(
            "Rewrite this passage.",
            SamplingParams(seed=42, temperature=0.3, top_p=0.9, max_tokens=128),
        )
        self.assertEqual(out, "Rewritten passage preserving 0.14 mV.")
        self.assertEqual(seen_models, ["gemma-26b-gguf"])
        auth_val = {k.lower(): v for k, v in seen_headers[0].items()}.get("authorization")
        self.assertEqual(auth_val, "Bearer test-local-token")
        self.assertEqual(len(client.call_latencies_ms), 1)

    def test_path_guards_refuse_private_and_tracked_paths(self) -> None:
        with self.assertRaises(ValueError):
            validate_public_input_path("/work/embed-write/corpus/secret.jsonl")
        with self.assertRaises(ValueError):
            validate_public_input_path("/work/embed-write/.env")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(Path(__file__).resolve().parents[1] / "docs")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(Path(__file__).resolve().parents[1] / "generation")

    def test_deterministic_stratified_sampling_and_zero_train_overlap(self) -> None:
        dataset = build_synthetic_3arm_dataset(count=6, pca_dims=6, seed=42)
        self.assertEqual(len(dataset.train_docs & dataset.held_out_docs), 0)
        self.assertEqual(len(dataset.cases), 6)
        self.assertEqual(dataset.pca_index.dimension, 6)

        # Deterministic across repeated calls with same seed.
        s1 = stratified_sample_cases(dataset.all_held_out_cases, count=6, seed=7)
        s2 = stratified_sample_cases(dataset.all_held_out_cases, count=6, seed=7)
        self.assertEqual([c.case_id for c in s1], [c.case_id for c in s2])
        # Covers multiple move labels.
        self.assertGreaterEqual(len({c.move for c in s1}), 3)

    def test_three_arm_pilot_execution_ge06_i6_i8_and_zero_leaks(self) -> None:
        dataset = build_synthetic_3arm_dataset(count=4, pca_dims=6, seed=42)
        call_idx = {"n": 0}

        def fake_transport(req):
            call_idx["n"] += 1
            body = json.loads(req.data.decode("utf-8"))
            prompt = body["messages"][-1]["content"]
            has_exemplars = '"document_id"' in prompt
            seed = body.get("seed", 0)
            if has_exemplars:
                text = (
                    f"Exemplar-guided rewrite variant {call_idx['n']} (seed {seed}) "
                    "keeping 0.14 mV and 4 cycles intact."
                )
            else:
                text = (
                    f"Plain rewrite variant {call_idx['n']} (seed {seed}) "
                    "keeping 0.14 mV and 4 cycles intact."
                )
            return _FakeHTTPResponse(
                json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8")
            )

        client = LocalGatewayLLMClient(
            "http://127.0.0.1:9292/v1",
            "gemma-26b-gguf",
            allow_lan=False,
            api_key="",
            transport=fake_transport,
        )
        result = run_g02_3arm_pilot(
            dataset=dataset,
            client=client,
            base_sampling=SamplingParams(seed=42, temperature=0.3, top_p=0.9, max_tokens=128),
            n_candidates=2,
            exemplar_limit=3,
            max_per_document=1,
            cutoff=0.95,
            dry_run=False,
        )
        summary = result["summary"]
        self.assertEqual(summary["reference_provenance"], "llm_built")
        self.assertEqual(summary["expert_count"], 0)
        self.assertEqual(summary["cost_usd"], 0.0)
        self.assertTrue(summary["not_a_gate_verdict"])
        self.assertTrue(summary["offline_local_only"])
        self.assertEqual(summary["i6_default_enabled_signals"], 0)
        self.assertTrue(summary["i8_zero_aggregate_verified"])
        self.assertEqual(summary["split"]["train_held_out_overlap"], 0)

        for arm_name in ("plain", "exemplars", "exemplars_critic"):
            arm = summary["arms"][arm_name]
            self.assertEqual(arm["requests_attempted"], 4)
            self.assertEqual(arm["requests_succeeded"], 4)
            self.assertEqual(arm["requests_failed"], 0)
            self.assertEqual(arm["generation_success_rate"], 1.0)
            self.assertEqual(arm["same_document_exemplar_leaks"], 0)
            self.assertEqual(arm["max_per_document_violations"], 0)
            self.assertTrue(arm["ge06_reproducibility_verified"])
            self.assertTrue(arm["gated_axes_all_not_available"])
            self.assertIn("median_ms", arm["latency_ms"])
            self.assertIn("p95_ms", arm["latency_ms"])

        self.assertEqual(summary["arms"]["plain"]["exemplars_retrieved_total"], 0)
        self.assertGreater(summary["arms"]["exemplars"]["exemplars_retrieved_total"], 0)
        # Under default-OFF I6 gating, gated axes are not_available so rerank preserves order.
        rerank = summary["arms"]["exemplars_critic"]["vf09_rerank"]
        self.assertEqual(rerank["gate_active_requests"], 0)
        self.assertEqual(rerank["hidden_candidates_total"], 0)
        self.assertEqual(rerank["top_1_shift_rate"], 0.0)
        self.assertEqual(rerank["ordering_kind"], "default")
        self.assertEqual(rerank["criteria"], ["move_preserved", "register_fit"])

        # Counts-only summary must not contain raw candidate text or prompt text.
        summary_str = json.dumps(summary)
        self.assertNotIn("Plain rewrite variant", summary_str)
        self.assertNotIn("Exemplar-guided rewrite variant", summary_str)

    def test_vf09_rerank_shift_rate_when_critic_axes_populated(self) -> None:
        dataset = build_synthetic_3arm_dataset(count=2, pca_dims=6, seed=42)
        counter = {"n": 0}

        def fake_transport(req):
            counter["n"] += 1
            text = f"Candidate rewrite {counter['n']} with distinct phrasing and 0.14 mV."
            return _FakeHTTPResponse(
                json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8")
            )

        client = LocalGatewayLLMClient(
            "http://127.0.0.1:9292/v1",
            "gemma-26b-gguf",
            transport=fake_transport,
        )

        # Inject a panel_hook that gives candidate index 1 Move preserved=True and index 0 False,
        # proving VF-09 rerank shifts top-1 with zero aggregate quality score.
        def critic_panel_hook(original: str, candidates: tuple[str, ...]):
            panels = []
            for idx, cand in enumerate(candidates):
                move_entry = AxisEntry(
                    axis="Move preserved",
                    status="ok",
                    value={"preserved": idx == 1, "confidence": 0.9 if idx == 1 else 0.2},
                    confidence="0.9000" if idx == 1 else "0.2000",
                    method_link="docs/architecture.md#59-proposals-and-verification",
                    implementation="service/move_check.py",
                    note="test stub",
                )
                panels.append(build_panel(original, cand, axis_entries={"Move preserved": move_entry}))
            return tuple(panels)

        result = run_g02_3arm_pilot(
            dataset=dataset,
            client=client,
            base_sampling=SamplingParams(seed=42, temperature=0.3, top_p=0.9, max_tokens=128),
            n_candidates=2,
            exemplar_limit=3,
            max_per_document=1,
            cutoff=0.99,
            critic_panel_hook=critic_panel_hook,
        )
        rerank = result["summary"]["arms"]["exemplars_critic"]["vf09_rerank"]
        self.assertEqual(rerank["evaluated_requests"], 2)
        self.assertEqual(rerank["top_1_shifts"], 2)
        self.assertEqual(rerank["top_1_shift_rate"], 1.0)

    def test_cli_dry_run_atomic_0600_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "out"
            rc = main(
                [
                    "run",
                    "--synthetic",
                    "--dry-run",
                    "--count",
                    "4",
                    "--pca-dims",
                    "6",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "g02-live-3arm-steering-pilot/1")
            self.assertEqual(payload["expert_count"], 0)
            self.assertEqual(payload["cost_usd"], 0.0)
            self.assertEqual(payload["i6_default_enabled_signals"], 0)
            self.assertEqual(payload["arms"]["plain"]["same_document_exemplar_leaks"], 0)
            self.assertEqual(payload["arms"]["exemplars"]["same_document_exemplar_leaks"], 0)


if __name__ == "__main__":
    unittest.main()
