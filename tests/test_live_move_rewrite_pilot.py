"""Offline TDD unit tests for VF-01 same-doc rewrite move-check pilot (R313/A805).

All tests run strictly offline with zero network calls, zero private corpus data,
and zero heavy ML dependencies (no torch/transformers/onnxruntime/numpy), using
deterministic fake embedders, fake fast classifiers, and fake HTTP transports.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any

from scripts import lint_no_aggregate
from service import live_move_rewrite_pilot as pilot
from service.move_check import LAYER_PROVISIONAL, MovePrediction

_FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset(
    {"numpy", "torch", "transformers", "onnxruntime", "lmdb", "requests", "httpx"}
)

_SYNTHETIC_SENTENCES: tuple[tuple[str, str, str, str], ...] = (
    (
        "docA__s0",
        "arxiv_cs__docA",
        "provide_background_or_context",
        "SYNTH_BG_A0: Distributed task queues decouple message producers from asynchronous worker pools across cluster nodes.",
    ),
    (
        "docA__s1",
        "arxiv_cs__docA",
        "define_or_classify",
        "SYNTH_DEF_A1: A bounded lease defines a time-limited claim over one compute device.",
    ),
    (
        "docA__s2",
        "arxiv_cs__docA",
        "describe_method_or_procedure",
        "SYNTH_METH_A2: Each scheduler worker polls one pending job and logs its completion latency.",
    ),
    (
        "docA__s3",
        "arxiv_cs__docA",
        "report_finding_or_observation",
        "SYNTH_FIND_A3: Median queue latency stayed near four milliseconds across five hundred trials.",
    ),
    (
        "docB__s0",
        "arxiv_stat__docB",
        "explain_mechanism_or_cause",
        "SYNTH_EXPL_B0: Thread oversubscription increases cache contention because cores repeatedly swap active matrices.",
    ),
    (
        "docB__s1",
        "arxiv_stat__docB",
        "compare_or_contrast",
        "SYNTH_COMP_B1: Unlike batch pipelines, streaming schedulers process individual events with lower tail latency.",
    ),
    (
        "docB__s2",
        "arxiv_stat__docB",
        "state_limitation_or_caveat",
        "SYNTH_LIM_B2: Our benchmark measurements excluded sudden burst traffic above ten kilohertz.",
    ),
    (
        "docB__s3",
        "arxiv_stat__docB",
        "propose_or_recommend",
        "SYNTH_PROP_B3: Future deployments should enforce strict per-job thread caps during shared CPU runs.",
    ),
    (
        "docC__s0",
        "gutenberg_essays__docC",
        "other",
        "SYNTH_OTH_C0: See Appendix B for the complete archive of historical printing plates.",
    ),
    (
        "docC__s1",
        "gutenberg_essays__docC",
        "report_finding_or_observation",
        "SYNTH_FIND_C1: Fourteen collated editions differed only in marginal punctuation marks.",
    ),
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self._buf.close()


def _make_chat_response(content: str) -> _FakeHTTPResponse:
    payload = {"choices": [{"message": {"content": content}}]}
    return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))


def _write_synthetic_distill_dir(base_tmp: Path, dim: int = 8) -> Path:
    distill_dir = base_tmp / "output" / "distill-synth"
    distill_dir.mkdir(parents=True, exist_ok=True)
    with (distill_dir / "documents.jsonl").open("w", encoding="utf-8") as f_doc, (
        distill_dir / "labels.jsonl"
    ).open("w", encoding="utf-8") as f_lbl, (
        distill_dir / "vectors.jsonl"
    ).open("w", encoding="utf-8") as f_vec:
        for idx, (nid, did, label, text) in enumerate(_SYNTHETIC_SENTENCES):
            f_doc.write(
                json.dumps({"node_id": nid, "document_id": did, "text": text}) + "\n"
            )
            f_lbl.write(
                json.dumps(
                    {
                        "node_id": nid,
                        "label": label,
                        "source": "llm_consensus",
                        "model_version": "synth-v1",
                        "timestamp": 1700000000.0 + idx,
                    }
                )
                + "\n"
            )
            vec = [0.0] * dim
            vec[idx % dim] = 1.0
            f_vec.write(json.dumps({"node_id": nid, "vector": vec}) + "\n")
    (distill_dir / "r313-mlp-candidate.onnx").write_bytes(b"fake-onnx")
    return distill_dir


class TestStaticInvariants(unittest.TestCase):
    def test_zero_top_level_heavy_ml_imports_i9(self) -> None:
        source_path = Path(pilot.__file__).resolve()
        tree = ast.parse(
            source_path.read_text(encoding="utf-8"), filename=str(source_path)
        )
        top_level_modules: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_modules.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_modules.add(node.module.split(".", 1)[0])
        self.assertEqual(
            top_level_modules & _FORBIDDEN_TOP_LEVEL_IMPORTS,
            set(),
            "service/live_move_rewrite_pilot.py must not import heavy ML/HTTP libs at top level (I9)",
        )

    def test_lint_no_aggregate_clean_i8(self) -> None:
        source_path = Path(pilot.__file__).resolve()
        findings = lint_no_aggregate.findings(
            source_path.read_text(encoding="utf-8"), str(source_path)
        )
        self.assertEqual(findings, [])


class TestGuardsAndTransport(unittest.TestCase):
    def test_validate_gateway_url_accepts_local_and_rejects_remote(self) -> None:
        for ok in (
            "http://127.0.0.1:9292/v1",
            "http://localhost:9292/v1/",
            "http://[::1]:9292/v1",
            "http://192.168.0.94:9292/v1",
            "http://10.0.0.5:8000/v1",
            "http://172.16.1.2:8000/v1",
        ):
            self.assertEqual(pilot.validate_gateway_url(ok), ok.rstrip("/"))

        for bad in (
            "",
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?x=1",
            "http://127.0.0.1:9292/v1#frag",
            "file:///etc/passwd",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pilot.validate_gateway_url(bad)

    def test_no_redirect_handler_refuses_redirects(self) -> None:
        handler = pilot._NoRedirectHandler()
        req = urllib.request.Request("http://127.0.0.1:9292/v1/chat/completions")
        with self.assertRaises(ValueError):
            handler.redirect_request(
                req, None, 302, "Found", {}, "https://evil.example.com"
            )

    def test_bounded_http_response_enforces_max_bytes(self) -> None:
        small = pilot._BoundedHTTPResponse(_FakeHTTPResponse(b"hello"), max_bytes=10)
        with small as resp:
            self.assertEqual(resp.read(), b"hello")

        oversized = pilot._BoundedHTTPResponse(
            _FakeHTTPResponse(b"x" * 25), max_bytes=10
        )
        with oversized as resp:
            with self.assertRaises(ValueError):
                resp.read()

    def test_public_input_and_non_tracked_output_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_name in ("corpus", "private", "test_half", "annotations", "edit_log"):
                bad_dir = root / "output" / bad_name
                bad_dir.mkdir(parents=True, exist_ok=True)
                with self.assertRaises(ValueError):
                    pilot.validate_distill_dir(bad_dir)

            non_output = root / "data" / "distill"
            non_output.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                pilot.validate_distill_dir(non_output)

        repo_root = Path(pilot.__file__).resolve().parents[1]
        for tracked in (repo_root / "service", repo_root / "docs", repo_root / "tests"):
            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(tracked)


class TestNonVerbatimAndJaccard(unittest.TestCase):
    def test_non_verbatim_guard_and_jaccard(self) -> None:
        orig = "Distributed queues decouple producers from worker pools across cluster nodes."
        # Exact copy -> rejected
        ok_exact, jac_exact, reason_exact = pilot.check_non_verbatim_rewrite(orig, orig)
        self.assertFalse(ok_exact)
        self.assertAlmostEqual(jac_exact, 1.0)
        self.assertEqual(reason_exact, "verbatim")

        # Case / whitespace only -> rejected
        ok_ws, jac_ws, _ = pilot.check_non_verbatim_rewrite(orig, "  " + orig.upper() + " ")
        self.assertFalse(ok_ws)
        self.assertAlmostEqual(jac_ws, 1.0)

        # High overlap >= 0.90 -> rejected (10 identical tokens out of 11 total)
        nearly_same = "Distributed queues decouple producers from worker pools across cluster nodes today."
        ok_hi, jac_hi, reason_hi = pilot.check_non_verbatim_rewrite(
            orig, nearly_same, max_jaccard=0.90
        )
        self.assertFalse(ok_hi)
        self.assertGreaterEqual(jac_hi, 0.90)
        self.assertEqual(reason_hi, "jaccard_above_threshold")

        # Genuine paraphrase with moderate overlap -> accepted
        paraphrase = (
            "Message brokers separate upstream producers from downstream cluster workers."
        )
        ok_para, jac_para, reason_para = pilot.check_non_verbatim_rewrite(
            orig, paraphrase, max_jaccard=0.90
        )
        self.assertTrue(ok_para)
        self.assertLess(jac_para, 0.90)
        self.assertGreater(jac_para, 0.0)
        self.assertEqual(reason_para, "ok")

    def test_jaccard_distribution_summary_fields(self) -> None:
        dist = pilot.summarize_distribution([0.2, 0.4, 0.5, 0.8])
        for key in ("count", "min", "median", "p75", "max", "mean"):
            self.assertIn(key, dist)
        self.assertEqual(dist["count"], 4)
        self.assertAlmostEqual(dist["min"], 0.2)
        self.assertAlmostEqual(dist["max"], 0.8)


class TestEndToEndGenerateEmbedEvaluate(unittest.TestCase):
    def test_generate_embed_evaluate_offline_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill_dir = _write_synthetic_distill_dir(root, dim=8)
            out_dir = root / "out-rewrite-pilot"

            # Fake transport for `generate`:
            # First same-move call returns verbatim copy to verify retry logic;
            # subsequent calls return distinct non-verbatim rewrites.
            gen_calls = 0

            def fake_generate_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
                nonlocal gen_calls
                gen_calls += 1
                body = json.loads((req.data or b"{}").decode("utf-8"))
                prompt_text = body["messages"][0]["content"]
                is_shifted = "Target rhetorical move:" in prompt_text

                # Find which synthetic sentence is being rewritten
                matched_text = ""
                matched_idx = 0
                for idx, (_, _, _, text) in enumerate(_SYNTHETIC_SENTENCES):
                    if text in prompt_text:
                        matched_text = text
                        matched_idx = idx
                        break

                if gen_calls == 1:
                    # Force retry on first call by echoing verbatim original
                    return _make_chat_response(json.dumps({"rewrite": matched_text}))

                if is_shifted:
                    rewritten = (
                        f"Shifted framing for item {matched_idx} covering shared cluster "
                        f"queues while explicitly introducing a contrasting methodological caveat."
                    )
                else:
                    rewritten = (
                        f"Fresh paraphrase for item {matched_idx} keeping the original "
                        f"cluster queues meaning with distinct wording."
                    )
                return _make_chat_response(json.dumps({"rewrite": rewritten}))

            gen_meta = pilot.run_generate(
                distill_dir=distill_dir,
                out_dir=out_dir,
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                n_originals=6,
                seed=7,
                held_out_fraction=1.0,
                lease_id="lease-gen-001",
                transport=fake_generate_transport,
            )

            self.assertEqual(gen_meta["n_originals"], 6)
            self.assertEqual(gen_meta["n_same_move"], 6)
            self.assertEqual(gen_meta["n_shifted_move"], 6)
            self.assertEqual(gen_meta["total_pairs"], 12)
            self.assertEqual(gen_meta["non_verbatim_ok_count"], 12)
            self.assertGreaterEqual(gen_meta["retries_used"], 1)
            self.assertEqual(gen_meta["lease_id"], "lease-gen-001")
            self.assertIn("same_move", gen_meta["lexical_jaccard"])
            self.assertIn("shifted_move", gen_meta["lexical_jaccard"])
            for cond in ("same_move", "shifted_move"):
                for stat_key in ("min", "median", "p75", "max"):
                    self.assertIn(stat_key, gen_meta["lexical_jaccard"][cond])

            rewrites_path = out_dir / "rewrites.jsonl"
            self.assertTrue(rewrites_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(rewrites_path).st_mode), 0o600)

            # Step B: `embed` with deterministic fake embedder (zero torch/CUDA)
            def fake_embed_fn(
                texts: list[str],
                *,
                model_id: str,
                precision: str,
                batch_size: int,
                max_length: int,
            ) -> tuple[list[list[float]], dict[str, Any]]:
                vecs: list[list[float]] = []
                for idx, txt in enumerate(texts):
                    v = [0.0] * 8
                    v[idx % 8] = 1.0
                    vecs.append(v)
                return vecs, {
                    "model_id": model_id,
                    "dim": 8,
                    "precision": precision,
                    "device": "fake-cuda",
                    "card": "Fake RTX 3090",
                    "load_s": 0.01,
                    "infer_s": 0.02,
                    "peak_vram_mb": 128.0,
                    "batch_size": batch_size,
                }

            embed_meta = pilot.run_embed(
                out_dir=out_dir,
                lease_id="lease-emb-002",
                embed_fn=fake_embed_fn,
            )
            self.assertEqual(embed_meta["n_originals"], 6)
            self.assertEqual(embed_meta["n_candidates"], 12)
            self.assertEqual(embed_meta["total_embedded"], 18)
            self.assertEqual(embed_meta["lease_id"], "lease-emb-002")
            vec_path = out_dir / "rewrite_vectors.jsonl"
            self.assertTrue(vec_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(vec_path).st_mode), 0o600)

            # Step C: `evaluate` with injectable fast ONNX scorer & slow LLM transport
            rewrites = [
                json.loads(line)
                for line in rewrites_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            cand_to_row = {row["candidate_text"]: row for row in rewrites}

            def fake_fast_factory(_onnx_path: Path) -> Any:
                def _predict(vec: tuple[float, ...], text: str) -> MovePrediction:
                    row = cand_to_row[text]
                    # Simulate fast ONNX getting shifted_move wrong on half the pairs
                    if row["condition"] == "shifted_move":
                        pred_move = row["intended_move"]
                    else:
                        pred_move = row["intended_move"]
                    return MovePrediction(
                        move=pred_move,
                        confidence=0.72,
                        layer=LAYER_PROVISIONAL,
                        source="fake_onnx",
                    )

                return _predict

            slow_calls = 0

            def fake_eval_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
                nonlocal slow_calls
                slow_calls += 1
                body = json.loads((req.data or b"{}").decode("utf-8"))
                prompt_text = body["messages"][0]["content"]
                # Inject 1 malformed slow response on call #2 to verify LY-04 fallback
                if slow_calls == 2:
                    return _make_chat_response("NOT_VALID_JSON")
                for cand_text, row in cand_to_row.items():
                    if cand_text in prompt_text:
                        return _make_chat_response(
                            json.dumps({"move": row["target_move"], "confidence": 0.91})
                        )
                return _make_chat_response(
                    json.dumps({"move": "other", "confidence": 0.5})
                )

            summary = pilot.run_evaluate(
                out_dir=out_dir,
                onnx_path=distill_dir / "r313-mlp-candidate.onnx",
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                seed=7,
                lease_id="lease-eval-003",
                fast_predictor_factory=fake_fast_factory,
                transport=fake_eval_transport,
            )

            # Basis & provenance
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])
            self.assertIn("LLM-built", summary["basis"])
            self.assertEqual(summary["leases"]["generate"], "lease-gen-001")
            self.assertEqual(summary["leases"]["embed"], "lease-emb-002")
            self.assertEqual(summary["leases"]["evaluate"], "lease-eval-003")

            # I6 default-OFF verification
            i6 = summary["i6_gate_check"]
            self.assertTrue(i6["all_not_available"])
            self.assertEqual(i6["fast_calls_under_gate"], 0)
            self.assertEqual(i6["slow_calls_under_gate"], 0)

            # LY-04 precedence & zero confidence blending
            ly04 = summary["ly04_reconciliation"]
            self.assertEqual(ly04["confirmed_count"], 11)
            self.assertEqual(ly04["provisional_fallback_count"], 1)
            self.assertEqual(ly04["slow_parse_errors"], 1)
            self.assertTrue(ly04["confirmed_supersedes_provisional_verified"])
            self.assertTrue(ly04["no_confidence_blending_verified"])

            # VF-07 + VF-09 default lexicographic rerank
            pr = summary["vf07_vf09_panel_rerank"]
            self.assertEqual(pr["ordering_kind"], "default")
            self.assertEqual(pr["criteria"], ["move_preserved", "register_fit"])
            self.assertFalse(pr["g08_gate_active"])
            self.assertEqual(pr["hidden_count"], 0)
            self.assertTrue(pr["preserved_ranked_before_not_preserved"])
            self.assertTrue(pr["i6_panel_move_axis_not_available"])

            # Counts-only summary.json: 0o600, zero raw text, zero aggregate score keys (I8)
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            raw_summary = summary_path.read_text(encoding="utf-8")
            for _, _, _, text in _SYNTHETIC_SENTENCES:
                self.assertNotIn(text, raw_summary)
                self.assertNotIn(text.split(":", 1)[0], raw_summary)
            for row in rewrites:
                self.assertNotIn(row["candidate_text"], raw_summary)

            def _walk_keys(obj: Any) -> list[str]:
                keys: list[str] = []
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        keys.append(str(k))
                        keys.extend(_walk_keys(v))
                elif isinstance(obj, list):
                    for item in obj:
                        keys.extend(_walk_keys(item))
                return keys

            for key in _walk_keys(json.loads(raw_summary)):
                self.assertIsNone(
                    lint_no_aggregate.NAME_RE.search(key),
                    f"Forbidden aggregate-score key found in summary.json: {key!r}",
                )


if __name__ == "__main__":
    unittest.main()
