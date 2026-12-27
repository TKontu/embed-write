"""Offline unit tests for generation/live_g02_3arm_pilot.py (R313/A789, A800)."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from analysis.bundle_fast_path import BundlePrediction
from analysis.register_profile import StyleSample, build_genre_profile
from generation.live_g02_3arm_pilot import (
    BgeM3DenseEmbedder,
    DEFAULT_HF_MODEL_DIR,
    FAST_CLASSIFIER_CHOICES,
    HashedVectorEmbedder,
    LocalGatewayLLMClient,
    _build_arg_parser,
    _build_modernbert_sentence_move_predictor,
    build_dedup_embedder,
    build_synthetic_3arm_dataset,
    compare_dedup_embedders,
    main,
    run_g02_3arm_pilot,
    run_paired_classifier_ablation,
    stratified_sample_cases,
    validate_local_gateway_url,
    validate_public_input_path,
    validate_safe_out_dir,
)
from generation.run_record import GenerationRunRecord, SamplingParams, compute_run_id, to_json
from service.move_check import LAYER_PROVISIONAL, MovePrediction
from service.vectors import Level, LevelVector
from service.verify_panel import AxisEntry, build_panel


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

    def test_arm_c_exception_does_not_overwrite_arm_b_under_continue_on_error(self) -> None:
        dataset = build_synthetic_3arm_dataset(count=2, pca_dims=6, seed=42)
        counter = {"n": 0}

        def fake_transport(req):
            counter["n"] += 1
            text = f"Candidate rewrite {counter['n']} preserving 0.14 mV and 4 cycles."
            return _FakeHTTPResponse(
                json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8")
            )

        client = LocalGatewayLLMClient(
            "http://127.0.0.1:9292/v1",
            "gemma-26b-gguf",
            transport=fake_transport,
        )
        hook_calls = {"n": 0}

        def failing_arm_c_hook(original: str, candidates: tuple[str, ...]):
            hook_calls["n"] += 1
            if hook_calls["n"] == 1:
                raise RuntimeError("arm c critic failure")
            return tuple(build_panel(original, c) for c in candidates)

        result = run_g02_3arm_pilot(
            dataset=dataset,
            client=client,
            base_sampling=SamplingParams(seed=42, temperature=0.3, top_p=0.9, max_tokens=128),
            n_candidates=2,
            exemplar_limit=3,
            max_per_document=1,
            cutoff=0.99,
            continue_on_error=True,
            critic_panel_hook=failing_arm_c_hook,
        )
        summary = result["summary"]
        arm_b = summary["arms"]["exemplars"]
        arm_c = summary["arms"]["exemplars_critic"]
        self.assertEqual(arm_b["requests_succeeded"], 2)
        self.assertEqual(arm_b["requests_failed"], 0)
        self.assertEqual(arm_c["requests_succeeded"], 1)
        self.assertEqual(arm_c["requests_failed"], 1)
        self.assertEqual(summary["cases"][0]["arms"]["exemplars"]["status"], "ok")
        self.assertEqual(summary["cases"][0]["arms"]["exemplars_critic"]["status"], "error")
        self.assertEqual(
            summary["cases"][0]["arms"]["exemplars_critic"]["error_type"], "RuntimeError"
        )
        self.assertEqual(summary["cases"][1]["arms"]["exemplars_critic"]["status"], "ok")

    def test_dedup_embedder_dispatch_and_comparison_i2_block_level(self) -> None:
        hashed = build_dedup_embedder("hashed")
        self.assertIsInstance(hashed, HashedVectorEmbedder)
        vecs = hashed(["First passage about 0.14 mV.", "Second distinct passage."])
        self.assertEqual(len(vecs), 2)
        self.assertTrue(all(v.level is Level.BLOCK for v in vecs))

        # Constructing BgeM3DenseEmbedder must not eagerly import torch/transformers (I9).
        had_torch = "torch" in sys.modules
        dense = build_dedup_embedder("bge_m3")
        self.assertIsInstance(dense, BgeM3DenseEmbedder)
        if not had_torch:
            self.assertNotIn("torch", sys.modules)

        with self.assertRaises(ValueError):
            build_dedup_embedder("unknown_embedder")

        # Injected dense embedder with Level.BLOCK triggers dedup on near-identical vectors.
        def fake_dense_embed(texts: list[str]) -> list[LevelVector]:
            out: list[LevelVector] = []
            for idx, txt in enumerate(texts):
                if "near-dup" in txt:
                    out.append(LevelVector(Level.BLOCK, (1.0, 0.0, 0.0, 0.0)))
                else:
                    out.append(
                        LevelVector(
                            Level.BLOCK,
                            (1.0, 0.0, 0.0, 0.0) if idx % 2 == 0 else (0.0, 1.0, 0.0, 0.0),
                        )
                    )
            return out

        batches = [
            ["near-dup rewrite alpha with extra words", "near-dup rewrite beta different words"],
            ["orthogonal candidate one", "orthogonal candidate two"],
        ]
        comp = compare_dedup_embedders(
            batches,
            cutoff=0.95,
            hashed_embed=hashed,
            dense_embed=fake_dense_embed,
        )
        self.assertEqual(comp["hashed"]["raw_candidates_total"], 4)
        self.assertEqual(comp["dense"]["raw_candidates_total"], 4)
        self.assertEqual(comp["dense"]["dropped_near_duplicates_total"], 1)
        self.assertEqual(comp["dense"]["deduplication_rate"], 0.25)
        self.assertIn("median", comp["dense"]["pairwise_cosine"])
        self.assertIn("median", comp["hashed"]["pairwise_cosine"])

        # Cross-level embedder (Level.SENTENCE) must be rejected (I2).
        def bad_sentence_embed(texts: list[str]) -> list[LevelVector]:
            return [LevelVector(Level.SENTENCE, (1.0, 0.0, 0.0, 0.0)) for _ in texts]

        with self.assertRaises(ValueError):
            compare_dedup_embedders(
                batches,
                cutoff=0.95,
                hashed_embed=hashed,
                dense_embed=bad_sentence_embed,
            )

    def test_provisional_critic_ablation_default_off_i6_and_opt_in_vf09_i8(self) -> None:
        dataset = build_synthetic_3arm_dataset(count=2, pca_dims=6, seed=42)
        counter = {"n": 0}

        def fake_transport(req):
            counter["n"] += 1
            # Candidate 1 (even) is slightly better aligned; candidate 0 (odd) is off-move.
            tag = "aligned" if counter["n"] % 2 == 0 else "drifted"
            text = f"Candidate {tag} rewrite {counter['n']} preserving 0.14 mV and 4 cycles."
            return _FakeHTTPResponse(
                json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8")
            )

        client_off = LocalGatewayLLMClient(
            "http://127.0.0.1:9292/v1",
            "gemma-26b-gguf",
            transport=fake_transport,
        )
        res_off = run_g02_3arm_pilot(
            dataset=dataset,
            client=client_off,
            base_sampling=SamplingParams(seed=42, temperature=0.3, top_p=0.9, max_tokens=128),
            n_candidates=2,
            exemplar_limit=3,
            max_per_document=1,
            cutoff=0.99,
        )
        self.assertNotIn("provisional_critic_ablation", res_off["summary"])
        self.assertEqual(res_off["summary"]["i6_default_enabled_signals"], 0)
        self.assertTrue(res_off["summary"]["arms"]["exemplars_critic"]["gated_axes_all_not_available"])
        self.assertEqual(
            res_off["summary"]["arms"]["exemplars_critic"]["vf09_rerank"]["top_1_shift_rate"],
            0.0,
        )

        # Build synthetic train-split GenreRegisterProfile (level="block", dim=4).
        samples = []
        for doc_idx in range(1, 5):
            for move in {c.move for c in dataset.cases}:
                samples.append(
                    StyleSample(
                        document_id=f"syn-train-doc-{doc_idx}",
                        genre="synthetic",
                        move=move,
                        level="block",
                        vector=(1.0, 0.0, 0.0, 0.0),
                    )
                )
        reg_profile = build_genre_profile(samples, genre="synthetic", level="block", min_support=3)

        def stub_block_embed(texts: list[str]) -> list[LevelVector]:
            vecs = []
            for t in texts:
                if "aligned" in t:
                    vecs.append(LevelVector(Level.BLOCK, (0.99, 0.14, 0.0, 0.0)))
                else:
                    vecs.append(LevelVector(Level.BLOCK, (0.2, 0.98, 0.0, 0.0)))
            return vecs

        def stub_move_predict(text: str, intended_move: str) -> MovePrediction:
            if "aligned" in text:
                return MovePrediction(
                    move=intended_move,
                    confidence=0.92,
                    layer=LAYER_PROVISIONAL,
                    source="onnx:stub",
                )
            return MovePrediction(
                move="other",
                confidence=0.55,
                layer=LAYER_PROVISIONAL,
                source="onnx:stub",
            )

        counter["n"] = 0
        client_on = LocalGatewayLLMClient(
            "http://127.0.0.1:9292/v1",
            "gemma-26b-gguf",
            transport=fake_transport,
        )
        res_on = run_g02_3arm_pilot(
            dataset=dataset,
            client=client_on,
            base_sampling=SamplingParams(seed=42, temperature=0.3, top_p=0.9, max_tokens=128),
            n_candidates=2,
            exemplar_limit=3,
            max_per_document=1,
            cutoff=0.99,
            provisional_critic_ablation=True,
            ablation_block_embed=stub_block_embed,
            ablation_move_predictor=stub_move_predict,
            ablation_register_profiles={"synthetic": reg_profile},
        )
        summary = res_on["summary"]
        # Default-OFF I6 behavior in Arm C remains 100% preserved.
        self.assertEqual(summary["i6_default_enabled_signals"], 0)
        self.assertTrue(summary["arms"]["exemplars_critic"]["gated_axes_all_not_available"])
        self.assertEqual(
            summary["arms"]["exemplars_critic"]["vf09_rerank"]["top_1_shift_rate"],
            0.0,
        )

        ablation = summary["provisional_critic_ablation"]
        self.assertTrue(ablation["not_a_gate_verdict"])
        self.assertEqual(ablation["i6_default_enabled_signals"], 0)
        self.assertTrue(ablation["i6_default_gate_off_verified"])
        self.assertTrue(ablation["i8_zero_aggregate_verified"])
        self.assertEqual(ablation["reference_provenance"], "llm_built")
        self.assertEqual(ablation["expert_count"], 0)
        self.assertEqual(ablation["vf09_rerank"]["evaluated_requests"], 2)
        self.assertEqual(ablation["vf09_rerank"]["top_1_shifts"], 2)
        self.assertEqual(ablation["vf09_rerank"]["top_1_shift_rate"], 1.0)
        self.assertIn("median_ms", ablation["vf09_rerank"]["rerank_overhead_ms"])
        self.assertEqual(ablation["vf01_move_preserved"]["evaluated_candidates"], 4)
        self.assertEqual(ablation["vf01_move_preserved"]["preserved_candidates"], 2)
        self.assertEqual(ablation["vf04_register_fit"]["evaluated_candidates"], 4)
        self.assertIn("median", ablation["vf04_register_fit"]["distance_after"])
        # Zero raw text leaked into counts-only summary.
        summary_str = json.dumps(summary)
        self.assertNotIn("Candidate aligned rewrite", summary_str)
        self.assertNotIn("Candidate drifted rewrite", summary_str)

    def test_provisional_critic_ablation_default_hashed_wiring_and_close(self) -> None:
        dataset = build_synthetic_3arm_dataset(count=2, pca_dims=6, seed=42)
        profile_dim = len(dataset.cases[0].vector)
        counter = {"n": 0}

        def fake_transport(req):
            counter["n"] += 1
            tag = "aligned" if counter["n"] % 2 == 0 else "drifted"
            text = f"Candidate {tag} rewrite {counter['n']}. Preserves 0.14 mV and 4 cycles."
            return _FakeHTTPResponse(
                json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8")
            )

        created_embedders: list[_StubBgeM3] = []

        class _StubBgeM3:
            def __init__(self, *, level: Level = Level.BLOCK, **kwargs) -> None:
                self.init_level = level
                self.calls: list[tuple[Level, int]] = []
                self.close_count = 0
                created_embedders.append(self)

            def embed_with_level(self, texts, *, level: Level) -> list[LevelVector]:
                self.calls.append((level, len(texts)))
                out: list[LevelVector] = []
                for t in texts:
                    vec = [0.0] * profile_dim
                    if "aligned" in t:
                        vec[0] = 1.0
                    else:
                        vec[1] = 1.0
                    out.append(LevelVector(level, tuple(vec)))
                return out

            def __call__(self, texts: list[str]) -> list[LevelVector]:
                return self.embed_with_level(texts, level=self.init_level)

            def close(self) -> None:
                self.close_count += 1

        sentence_levels_seen: list[Level] = []

        def fake_build_onnx_predictor(onnx_path, *, sentence_embed):
            def _predict(candidate_text: str, intended_move: str) -> MovePrediction:
                vecs = sentence_embed([candidate_text])
                self.assertEqual(len(vecs), 1)
                sentence_levels_seen.append(vecs[0].level)
                self.assertIs(vecs[0].level, Level.SENTENCE)
                return MovePrediction(
                    move=intended_move if "aligned" in candidate_text else "other",
                    confidence=0.9 if "aligned" in candidate_text else 0.5,
                    layer=LAYER_PROVISIONAL,
                    source="onnx:stub",
                )

            return _predict

        client = LocalGatewayLLMClient(
            "http://127.0.0.1:9292/v1",
            "gemma-26b-gguf",
            transport=fake_transport,
        )
        with (
            mock.patch("generation.live_g02_3arm_pilot.BgeM3DenseEmbedder", _StubBgeM3),
            mock.patch(
                "generation.live_g02_3arm_pilot._build_onnx_sentence_move_predictor",
                side_effect=fake_build_onnx_predictor,
            ),
        ):
            res = run_g02_3arm_pilot(
                dataset=dataset,
                client=client,
                base_sampling=SamplingParams(seed=42, temperature=0.3, top_p=0.9, max_tokens=128),
                n_candidates=2,
                exemplar_limit=3,
                max_per_document=1,
                cutoff=0.99,
                dedup_embedder="hashed",
                provisional_critic_ablation=True,
                onnx_path=Path("/tmp/fake-onnx-stub.onnx"),
            )

        self.assertEqual(len(created_embedders), 1)
        stub = created_embedders[0]
        self.assertEqual(stub.close_count, 1)
        levels_called = {lvl for lvl, _ in stub.calls}
        self.assertIn(Level.BLOCK, levels_called)
        self.assertIn(Level.SENTENCE, levels_called)
        self.assertTrue(sentence_levels_seen)
        self.assertTrue(all(lvl is Level.SENTENCE for lvl in sentence_levels_seen))
        ablation = res["summary"]["provisional_critic_ablation"]
        self.assertEqual(ablation["vf01_move_preserved"]["evaluated_candidates"], 4)
        self.assertEqual(ablation["vf04_register_fit"]["evaluated_candidates"], 4)

    def test_i9_import_isolation_in_fresh_process(self) -> None:
        code = (
            "import sys, generation.live_g02_3arm_pilot; "
            "forbidden = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
            "assert not forbidden, f'I9 violation: {forbidden}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")

    def test_fast_classifier_cli_parsing_and_backward_compatibility(self) -> None:
        self.assertEqual(FAST_CLASSIFIER_CHOICES, ("onnx", "modernbert-hf"))
        parser = _build_arg_parser()

        # Default backward-compatible flags on run and ablate.
        run_default = parser.parse_args(["run", "--dry-run"])
        self.assertEqual(run_default.fast_classifier, "onnx")
        self.assertEqual(run_default.hf_model_dir, DEFAULT_HF_MODEL_DIR)
        self.assertEqual(run_default.device, "cuda")

        run_mb = parser.parse_args(
            [
                "run",
                "--dry-run",
                "--fast-classifier",
                "modernbert-hf",
                "--hf-model-dir",
                "/tmp/output/hf-stub",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(run_mb.fast_classifier, "modernbert-hf")
        self.assertEqual(run_mb.hf_model_dir, Path("/tmp/output/hf-stub"))
        self.assertEqual(run_mb.device, "cpu")

        ablate_default = parser.parse_args(["ablate", "--candidates", "/tmp/output/c.json"])
        self.assertEqual(ablate_default.fast_classifier, "onnx")
        self.assertEqual(ablate_default.hf_model_dir, DEFAULT_HF_MODEL_DIR)
        self.assertEqual(ablate_default.device, "cuda")
        self.assertFalse(ablate_default.paired_classifier_ablation)

        ablate_paired = parser.parse_args(
            [
                "ablate",
                "--candidates",
                "/tmp/output/c.json",
                "--fast-classifier",
                "modernbert-hf",
                "--paired-classifier-ablation",
                "--device",
                "cuda",
            ]
        )
        self.assertEqual(ablate_paired.fast_classifier, "modernbert-hf")
        self.assertTrue(ablate_paired.paired_classifier_ablation)

        with self.assertRaises(SystemExit):
            parser.parse_args(["run", "--fast-classifier", "invalid-clf"])

    def test_modernbert_sentence_move_predictor_lazy_and_majority_vote(self) -> None:
        class _StubScorer:
            model_version = "hf-stub:v1"
            device = "cpu"
            precision = "fp32"
            model_load_seconds = 0.01

            def __init__(self) -> None:
                self.calls = 0

            def score_section(self, section_id, nodes, *, section_heading="", live=True):
                self.calls += 1
                out = {}
                for idx, node in enumerate(nodes):
                    # First two sentences vote describe_method_or_procedure, third votes other.
                    label = "describe_method_or_procedure" if idx < 2 else "other"
                    conf = 0.91 if idx == 0 else (0.85 if idx == 1 else 0.60)
                    out[node.node_id] = BundlePrediction(
                        node_id=node.node_id,
                        role_label=label,
                        role_confidence=conf,
                        role_accepted=True,
                        role_probs={label: conf},
                        marks={},
                    )
                return out

        stub = _StubScorer()
        pred_fn = _build_modernbert_sentence_move_predictor(device="cpu", scorer=stub)
        pred = pred_fn(
            "We measure the voltage first. Then we calibrate the probe. Finally note this caveat.",
            "describe_method_or_procedure",
        )
        self.assertEqual(stub.calls, 1)
        self.assertEqual(pred.move, "describe_method_or_procedure")
        self.assertAlmostEqual(pred.confidence, 0.88, places=4)
        self.assertEqual(pred.layer, LAYER_PROVISIONAL)
        self.assertTrue(pred.source.startswith("modernbert-hf:"))

    def test_paired_classifier_ablation_onnx_vs_modernbert_i6_i8_zero_prose(self) -> None:
        samples = [
            StyleSample(
                document_id=f"syn-train-doc-{d}",
                genre="synthetic",
                move=m,
                level="block",
                vector=(1.0, 0.0, 0.0, 0.0),
            )
            for d in range(1, 5)
            for m in ("describe_method_or_procedure", "report_finding_or_observation")
        ]
        reg_profile = build_genre_profile(samples, genre="synthetic", level="block", min_support=3)

        def _make_record(cands: tuple[str, ...], case_id: str) -> GenerationRunRecord:
            sampling = tuple(
                SamplingParams(seed=42 + i, temperature=0.3, top_p=0.9, max_tokens=128)
                for i in range(len(cands))
            )
            draft = GenerationRunRecord(
                run_id="",
                prompt=f"prompt-{case_id}",
                exemplar_ids=("ex-1",),
                model="gemma-26b-gguf",
                sampling=sampling,
                candidates=cands,
            )
            return GenerationRunRecord(
                run_id=compute_run_id(draft),
                prompt=draft.prompt,
                exemplar_ids=draft.exemplar_ids,
                model=draft.model,
                sampling=draft.sampling,
                candidates=draft.candidates,
            )

        # Case 1 (2 candidates): ONNX prefers cand 0 (no shift), ModernBERT prefers cand 1 (shifts!).
        # Case 2 (1 candidate): both agree on preserved=True (cannot shift).
        plain_items = [
            {
                "case_id": "case-1",
                "genre": "synthetic",
                "move": "describe_method_or_procedure",
                "original_text": "SECRET_ORIG_PROSE_1 measuring 0.14 mV.",
                "candidates": ("SECRET_PLAIN_CAND_1A.", "SECRET_PLAIN_CAND_1B."),
                "record": _make_record(("SECRET_PLAIN_CAND_1A.", "SECRET_PLAIN_CAND_1B."), "p1"),
                "dropped_count": 0,
            },
            {
                "case_id": "case-2",
                "genre": "synthetic",
                "move": "report_finding_or_observation",
                "original_text": "SECRET_ORIG_PROSE_2 reporting 62% gain.",
                "candidates": ("SECRET_PLAIN_CAND_2A.",),
                "record": _make_record(("SECRET_PLAIN_CAND_2A.",), "p2"),
                "dropped_count": 1,
            },
        ]
        exemplars_items = [
            {
                "case_id": "case-1",
                "genre": "synthetic",
                "move": "describe_method_or_procedure",
                "original_text": "SECRET_ORIG_PROSE_1 measuring 0.14 mV.",
                "candidates": ("SECRET_EX_CAND_1A_ONNX_ONLY.", "SECRET_EX_CAND_1B_MB_ONLY."),
                "record": _make_record(
                    ("SECRET_EX_CAND_1A_ONNX_ONLY.", "SECRET_EX_CAND_1B_MB_ONLY."), "e1"
                ),
                "dropped_count": 0,
            },
            {
                "case_id": "case-2",
                "genre": "synthetic",
                "move": "report_finding_or_observation",
                "original_text": "SECRET_ORIG_PROSE_2 reporting 62% gain.",
                "candidates": ("SECRET_EX_CAND_2A_BOTH.",),
                "record": _make_record(("SECRET_EX_CAND_2A_BOTH.",), "e2"),
                "dropped_count": 1,
            },
        ]

        def stub_block_embed(texts: list[str]) -> list[LevelVector]:
            return [LevelVector(Level.BLOCK, (0.95, 0.31, 0.0, 0.0)) for _ in texts]

        def stub_onnx_predict(text: str, intended_move: str) -> MovePrediction:
            if "ONNX_ONLY" in text or "BOTH" in text or "PLAIN_CAND_2A" in text:
                return MovePrediction(
                    move=intended_move,
                    confidence=0.72,
                    layer=LAYER_PROVISIONAL,
                    source="onnx:stub",
                )
            return MovePrediction(
                move="other",
                confidence=0.51,
                layer=LAYER_PROVISIONAL,
                source="onnx:stub",
            )

        class _StubModernBertScorer:
            model_version = "modernbert-hf:stub"
            device = "cpu"
            precision = "fp32"
            model_load_seconds = 0.02

            def score_section(self, section_id, nodes, *, section_heading="", live=True):
                out = {}
                for node in nodes:
                    t = node.text
                    if "MB_ONLY" in t or "PLAIN_CAND_1B" in t:
                        lbl, conf = "describe_method_or_procedure", 0.94
                    elif "BOTH" in t or "PLAIN_CAND_2A" in t:
                        lbl, conf = "report_finding_or_observation", 0.91
                    else:
                        lbl, conf = "other", 0.62
                    out[node.node_id] = BundlePrediction(
                        node_id=node.node_id,
                        role_label=lbl,
                        role_confidence=conf,
                        role_accepted=True,
                        role_probs={lbl: conf},
                        marks={},
                    )
                return out

        paired = run_paired_classifier_ablation(
            plain_case_items=plain_items,
            exemplars_case_items=exemplars_items,
            block_embed=stub_block_embed,
            onnx_move_predictor=stub_onnx_predict,
            modernbert_scorer=_StubModernBertScorer(),
            device="cpu",
            register_profiles={"synthetic": reg_profile},
        )
        self.assertTrue(paired["not_a_gate_verdict"])
        self.assertEqual(paired["expert_count"], 0)
        self.assertEqual(paired["cost_usd"], 0.0)
        self.assertEqual(paired["i6_default_enabled_signals"], 0)
        self.assertTrue(paired["i6_default_gate_off_verified"])
        self.assertTrue(paired["i8_zero_aggregate_verified"])

        # ONNX did not shift case-1; ModernBERT shifted case-1 (1/2 overall, 1/1 multi-candidate).
        onnx_r = paired["classifiers"]["onnx"]["exemplars_critic"]["vf09_rerank"]
        mb_r = paired["classifiers"]["modernbert-hf"]["exemplars_critic"]["vf09_rerank"]
        self.assertEqual(onnx_r["top_1_shifts"], 0)
        self.assertEqual(onnx_r["top_1_shift_rate"], 0.0)
        self.assertEqual(onnx_r["multi_candidate_requests"], 1)
        self.assertEqual(onnx_r["multi_candidate_top_1_shift_rate"], 0.0)

        self.assertEqual(mb_r["top_1_shifts"], 1)
        self.assertEqual(mb_r["top_1_shift_rate"], 0.5)
        self.assertEqual(mb_r["multi_candidate_requests"], 1)
        self.assertEqual(mb_r["multi_candidate_top_1_shifts"], 1)
        self.assertEqual(mb_r["multi_candidate_top_1_shift_rate"], 1.0)

        # 3-arm VF-01 progression under ModernBERT: exemplars_critic top-1 is 2/2 = 1.0.
        mb_arms = paired["classifiers"]["modernbert-hf"]["vf01_by_arm"]
        self.assertEqual(mb_arms["exemplars"]["top_1_preserved_rate"], 0.5)
        self.assertEqual(mb_arms["exemplars_critic"]["top_1_preserved_rate"], 1.0)

        # Paired deltas and agreement are populated.
        deltas = paired["paired_deltas"]
        self.assertAlmostEqual(
            deltas["vf09_top_1_shift_rate_delta_modernbert_minus_onnx"], 0.5, places=4
        )
        self.assertAlmostEqual(
            deltas["vf09_multi_candidate_top_1_shift_rate_delta_modernbert_minus_onnx"],
            1.0,
            places=4,
        )
        self.assertIn("all_candidates", paired["classifier_agreement"])
        self.assertIn("confidence_delta_modernbert_minus_onnx", paired["classifier_agreement"]["all_candidates"])

        # Zero prose leaked anywhere in counts-only JSON.
        serialized = json.dumps(paired)
        self.assertNotIn("SECRET_ORIG_PROSE", serialized)
        self.assertNotIn("SECRET_PLAIN_CAND", serialized)
        self.assertNotIn("SECRET_EX_CAND", serialized)

    def test_ablate_cli_paired_mode_atomic_0600_and_tracked_path_refusal(self) -> None:
        dataset = build_synthetic_3arm_dataset(count=2, pca_dims=6, seed=42)
        profile_dim = len(dataset.cases[0].vector)

        def _make_record_json(cands: list[str], tag: str) -> str:
            sampling = tuple(
                SamplingParams(seed=42 + i, temperature=0.3, top_p=0.9, max_tokens=128)
                for i in range(len(cands))
            )
            draft = GenerationRunRecord(
                run_id="",
                prompt=f"prompt-{tag}",
                exemplar_ids=("ex-1",),
                model="gemma-26b-gguf",
                sampling=sampling,
                candidates=tuple(cands),
            )
            rec = GenerationRunRecord(
                run_id=compute_run_id(draft),
                prompt=draft.prompt,
                exemplar_ids=draft.exemplar_ids,
                model=draft.model,
                sampling=draft.sampling,
                candidates=draft.candidates,
            )
            return to_json(rec)

        class _StubBge:
            def __init__(self, *, level: Level = Level.BLOCK, **kwargs) -> None:
                self.level = level

            def embed_with_level(self, texts, *, level: Level) -> list[LevelVector]:
                out = []
                for idx, _ in enumerate(texts):
                    v = [0.0] * profile_dim
                    v[idx % profile_dim] = 1.0
                    out.append(LevelVector(level, tuple(v)))
                return out

            def __call__(self, texts: list[str]) -> list[LevelVector]:
                return self.embed_with_level(texts, level=self.level)

            def telemetry(self) -> dict[str, object]:
                return {"model_id": "BAAI/bge-m3", "dim": profile_dim, "precision": "bf16"}

            def close(self) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir) / "output"
            out_root.mkdir(parents=True, exist_ok=True)
            cand_path = out_root / "step_a_candidates.json"
            fake_onnx = out_root / "fake.onnx"
            fake_onnx.write_bytes(b"fake-onnx")
            fake_hf = out_root / "hf-stub"
            fake_hf.mkdir()
            (fake_hf / "config.json").write_text("{}", encoding="utf-8")

            cases_payload = []
            for idx, case in enumerate(dataset.cases):
                p_cands = [f"PROSE_PLAIN_{idx}_A.", f"PROSE_PLAIN_{idx}_B."]
                e_cands = [f"PROSE_EX_{idx}_A.", f"PROSE_EX_{idx}_B."]
                cases_payload.append(
                    {
                        "case_id": case.case_id,
                        "document_id": case.document_id,
                        "genre": case.genre,
                        "section_type": case.section_type,
                        "move": case.move,
                        "area": case.area,
                        "original_text": f"PROSE_ORIG_{idx}.",
                        "plain_raw_candidates": p_cands,
                        "plain_record_json": _make_record_json(p_cands, f"p{idx}"),
                        "exemplars_raw_candidates": e_cands,
                        "exemplars_record_json": _make_record_json(e_cands, f"e{idx}"),
                    }
                )
            cand_path.write_text(
                json.dumps({"model": "gemma-26b-gguf", "split": {}, "cases": cases_payload}),
                encoding="utf-8",
            )

            def fake_onnx_builder(_onnx_path, *, sentence_embed):
                def _p(text: str, intended: str) -> MovePrediction:
                    return MovePrediction(
                        move=intended if "_A" in text else "other",
                        confidence=0.65,
                        layer=LAYER_PROVISIONAL,
                        source="onnx:stub",
                    )

                return _p

            def fake_mb_builder(hf_model_dir, *, device="cuda", scorer=None):
                def _p(text: str, intended: str) -> MovePrediction:
                    return MovePrediction(
                        move=intended if "_B" in text else "other",
                        confidence=0.92,
                        layer=LAYER_PROVISIONAL,
                        source="modernbert-hf:stub",
                    )

                _p.telemetry = lambda: {"device": device, "precision": "fp32", "peak_vram_mb": 0.0}
                _p.close = lambda: None
                return _p

            out_dir = out_root / "modernbert"
            with (
                mock.patch("generation.live_g02_3arm_pilot.load_distill_3arm_dataset", return_value=dataset),
                mock.patch("generation.live_g02_3arm_pilot.BgeM3DenseEmbedder", _StubBge),
                mock.patch(
                    "generation.live_g02_3arm_pilot._build_onnx_sentence_move_predictor",
                    side_effect=fake_onnx_builder,
                ),
                mock.patch(
                    "generation.live_g02_3arm_pilot._build_modernbert_sentence_move_predictor",
                    side_effect=fake_mb_builder,
                ),
            ):
                rc = main(
                    [
                        "ablate",
                        "--candidates",
                        str(cand_path),
                        "--onnx-path",
                        str(fake_onnx),
                        "--hf-model-dir",
                        str(fake_hf),
                        "--device",
                        "cpu",
                        "--paired-classifier-ablation",
                        "--out",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            summary_path = out_dir / "paired_modernbert_ablation_summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            raw_text = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("PROSE_ORIG_", raw_text)
            self.assertNotIn("PROSE_PLAIN_", raw_text)
            self.assertNotIn("PROSE_EX_", raw_text)
            data = json.loads(raw_text)
            self.assertEqual(data["schema"], "g02-paired-modernbert-critic-ablation/1")
            self.assertEqual(data["i6_default_enabled_signals"], 0)
            self.assertTrue(data["i8_zero_aggregate_verified"])
            self.assertIn("paired_classifier_ablation", data)

            # Tracked-repo output path must be refused.
            with self.assertRaises(ValueError):
                main(
                    [
                        "ablate",
                        "--candidates",
                        str(cand_path),
                        "--paired-classifier-ablation",
                        "--out",
                        str(Path(__file__).resolve().parents[1] / "docs"),
                    ]
                )


if __name__ == "__main__":
    unittest.main()
