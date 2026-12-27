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
import subprocess
import sys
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


def _write_synthetic_public_and_rewrites(base_tmp: Path) -> tuple[Path, Path]:
    """Create synthetic public.jsonl (multi-sentence sections) and rewrites.jsonl."""
    public_path = base_tmp / "output" / "moves" / "public.jsonl"
    public_path.parent.mkdir(parents=True, exist_ok=True)
    # Build two public sections matching the node_id scheme in load_public_sentences:
    # f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
    sec_rows = [
        {
            "doc": "arxiv_cs__docA",
            "section": "sec1",
            "area": "cs",
            "use": "ood",
            "source": "arxiv",
            "heading": "System Design",
            "paragraphs": [
                {
                    "frame": [
                        "SYNTH_SEC_A_P0S0: Distributed task queues decouple message producers from asynchronous worker pools across cluster nodes.",
                        "SYNTH_SEC_A_P0S1: A bounded lease defines a time-limited claim over one compute device.",
                    ],
                    "text": "",
                },
                {
                    "frame": [
                        "SYNTH_SEC_A_P1S0: Each scheduler worker polls one pending job and logs its completion latency.",
                        "SYNTH_SEC_A_P1S1: Median queue latency stayed near four milliseconds across five hundred trials.",
                    ],
                    "text": "",
                },
            ],
        },
        {
            "doc": "arxiv_stat__docB",
            "section": "sec2",
            "area": "stat",
            "use": "ood",
            "source": "arxiv",
            "heading": "Analysis and Limits",
            "paragraphs": [
                {
                    "frame": [
                        "SYNTH_SEC_B_P0S0: Thread oversubscription increases cache contention because cores repeatedly swap active matrices.",
                        "SYNTH_SEC_B_P0S1: Unlike batch pipelines, streaming schedulers process individual events with lower tail latency.",
                    ],
                    "text": "",
                },
            ],
        },
    ]
    with public_path.open("w", encoding="utf-8") as fh:
        for row in sec_rows:
            fh.write(json.dumps(row) + "\n")

    rewrites_dir = base_tmp / "output" / "vf01-rewrites-synth"
    rewrites_dir.mkdir(parents=True, exist_ok=True)
    rewrites = [
        {
            "pair_id": "same-01",
            "condition": "same_move",
            "expected_preserved": True,
            "original_node_id": "arxiv_cs__docA__sec1__p0000__s0001",
            "document_id": "arxiv_cs__docA",
            "intended_move": "define_or_classify",
            "target_move": "define_or_classify",
            "original_text": "SYNTH_SEC_A_P0S1: A bounded lease defines a time-limited claim over one compute device.",
            "candidate_text": "CAND_SAME_01: A lease specifies a fixed-duration reservation for a single compute device.",
            "token_jaccard": 0.35,
            "non_verbatim_ok": True,
            "non_verbatim_reason": "ok",
            "attempts": 1,
        },
        {
            "pair_id": "shifted-01",
            "condition": "shifted_move",
            "expected_preserved": False,
            "original_node_id": "arxiv_cs__docA__sec1__p0000__s0001",
            "document_id": "arxiv_cs__docA",
            "intended_move": "define_or_classify",
            "target_move": "state_limitation_or_caveat",
            "original_text": "SYNTH_SEC_A_P0S1: A bounded lease defines a time-limited claim over one compute device.",
            "candidate_text": "CAND_SHIFT_01: Our bounded lease protocol does not handle multi-node failover during network splits.",
            "token_jaccard": 0.30,
            "non_verbatim_ok": True,
            "non_verbatim_reason": "ok",
            "attempts": 1,
        },
        {
            "pair_id": "same-02",
            "condition": "same_move",
            "expected_preserved": True,
            "original_node_id": "arxiv_stat__docB__sec2__p0000__s0000",
            "document_id": "arxiv_stat__docB",
            "intended_move": "explain_mechanism_or_cause",
            "target_move": "explain_mechanism_or_cause",
            "original_text": "SYNTH_SEC_B_P0S0: Thread oversubscription increases cache contention because cores repeatedly swap active matrices.",
            "candidate_text": "CAND_SAME_02: Running too many math threads degrades cache locality as cores evict active matrix blocks.",
            "token_jaccard": 0.28,
            "non_verbatim_ok": True,
            "non_verbatim_reason": "ok",
            "attempts": 1,
        },
        {
            "pair_id": "shifted-02",
            "condition": "shifted_move",
            "expected_preserved": False,
            "original_node_id": "arxiv_stat__docB__sec2__p0000__s0000",
            "document_id": "arxiv_stat__docB",
            "intended_move": "explain_mechanism_or_cause",
            "target_move": "propose_or_recommend",
            "original_text": "SYNTH_SEC_B_P0S0: Thread oversubscription increases cache contention because cores repeatedly swap active matrices.",
            "candidate_text": "CAND_SHIFT_02: Shared hosts should cap OpenBLAS and OMP threads to match each leased CPU quota.",
            "token_jaccard": 0.22,
            "non_verbatim_ok": True,
            "non_verbatim_reason": "ok",
            "attempts": 1,
        },
    ]
    with (rewrites_dir / "rewrites.jsonl").open("w", encoding="utf-8") as fh:
        for row in rewrites:
            fh.write(json.dumps(row) + "\n")
    (rewrites_dir / "generate_meta.json").write_text(
        json.dumps({"lease_id": "lease-gen-synth", "model": "gemma-26b-gguf"}),
        encoding="utf-8",
    )
    return public_path, rewrites_dir


class TestModernBertScoreAndEvaluate(unittest.TestCase):
    def test_score_modernbert_in_section_vs_standalone_and_guards(self) -> None:
        heavy_mods = ("torch", "transformers", "numpy", "onnxruntime")
        preloaded = {m for m in heavy_mods if m in sys.modules}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, rewrites_dir = _write_synthetic_public_and_rewrites(root)
            out_dir = root / "output" / "vf01-rewrites-synth" / "modernbert"

            # Tracked repo output path must be refused
            repo_root = Path(pilot.__file__).resolve().parents[1]
            with self.assertRaises(ValueError):
                pilot.run_score_modernbert(
                    rewrites_dir=rewrites_dir,
                    public_jsonl=public_path,
                    out_dir=repo_root / "docs",
                    device="cpu",
                    section_scorer=lambda *_a, **_k: {},
                )

            recorded_calls: list[dict[str, Any]] = []

            def fake_section_scorer(
                section_id: str,
                nodes: Any,
                *,
                section_heading: str = "",
                dirty_node_ids: Any = None,
                live: bool = False,
            ) -> dict[str, dict[str, Any]]:
                node_list = list(nodes)
                recorded_calls.append(
                    {
                        "section_id": section_id,
                        "section_heading": section_heading,
                        "n_nodes": len(node_list),
                        "node_ids": [n.node_id for n in node_list],
                        "texts": [n.text for n in node_list],
                        "dirty_node_ids": tuple(dirty_node_ids) if dirty_node_ids else (),
                    }
                )
                preds: dict[str, dict[str, Any]] = {}
                is_in_section = len(node_list) > 1
                for n in node_list:
                    if "CAND_SAME_01" in n.text:
                        move = "define_or_classify"
                        conf = 0.94 if is_in_section else 0.71
                    elif "CAND_SHIFT_01" in n.text:
                        move = "state_limitation_or_caveat" if is_in_section else "define_or_classify"
                        conf = 0.89 if is_in_section else 0.62
                    elif "CAND_SAME_02" in n.text:
                        move = "explain_mechanism_or_cause"
                        conf = 0.92 if is_in_section else 0.68
                    elif "CAND_SHIFT_02" in n.text:
                        move = "propose_or_recommend"
                        conf = 0.95 if is_in_section else 0.75
                    else:
                        move = "provide_background_or_context"
                        conf = 0.80
                    preds[n.node_id] = {"move": move, "confidence": conf}
                return preds

            result = pilot.run_score_modernbert(
                rewrites_dir=rewrites_dir,
                public_jsonl=public_path,
                out_dir=out_dir,
                device="cpu",
                lease_id="lease-mb-001",
                section_scorer=fake_section_scorer,
            )

            # 4 rewrites x 2 arms (in_section + standalone) = 8 scorer calls
            self.assertEqual(len(recorded_calls), 8)
            in_sec_calls = [c for c in recorded_calls if c["n_nodes"] > 1]
            standalone_calls = [c for c in recorded_calls if c["n_nodes"] == 1]
            self.assertEqual(len(in_sec_calls), 4)
            self.assertEqual(len(standalone_calls), 4)

            # Verify parent-section substitution: sibling sentences preserved, candidate substituted at original_node_id
            first_in_sec = in_sec_calls[0]
            self.assertEqual(first_in_sec["n_nodes"], 4)
            self.assertEqual(first_in_sec["section_heading"], "System Design")
            self.assertIn("SYNTH_SEC_A_P0S0", first_in_sec["texts"][0])
            self.assertIn("CAND_SAME_01", first_in_sec["texts"][1])
            self.assertNotIn("SYNTH_SEC_A_P0S1", first_in_sec["texts"][1])
            self.assertIn("SYNTH_SEC_A_P1S0", first_in_sec["texts"][2])

            # Verify standalone is 1-sentence SectionNode containing only candidate_text
            first_standalone = standalone_calls[0]
            self.assertEqual(first_standalone["n_nodes"], 1)
            self.assertIn("CAND_SAME_01", first_standalone["texts"][0])

            # Verify 0o600 atomic counts-only output with zero leaked prose
            scores_path = out_dir / "modernbert_fast_scores.json"
            self.assertTrue(scores_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(scores_path).st_mode), 0o600)
            self.assertEqual(result["gq_lease_id"], "lease-mb-001")
            self.assertEqual(len(result["scores"]), 4)

            raw_scores = scores_path.read_text(encoding="utf-8")
            for forbidden_snippet in (
                "SYNTH_SEC_A",
                "SYNTH_SEC_B",
                "CAND_SAME_01",
                "CAND_SHIFT_01",
                "CAND_SAME_02",
                "CAND_SHIFT_02",
            ):
                self.assertNotIn(forbidden_snippet, raw_scores)

            # Strict I9: heavy ML modules remain absent from sys.modules (when not preloaded)
            # and in a clean subprocess importing the module-under-test.
            for mod in heavy_mods:
                if mod not in preloaded:
                    self.assertNotIn(mod, sys.modules)
            code = (
                "import sys, service.live_move_rewrite_pilot; "
                "bad = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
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

    def test_evaluate_modernbert_hf_single_slow_call_and_validation(self) -> None:
        heavy_mods = ("torch", "transformers", "numpy", "onnxruntime")
        preloaded = {m for m in heavy_mods if m in sys.modules}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, rewrites_dir = _write_synthetic_public_and_rewrites(root)
            out_dir = root / "output" / "vf01-rewrites-synth" / "modernbert"

            def fake_section_scorer(
                section_id: str,
                nodes: Any,
                *,
                section_heading: str = "",
                dirty_node_ids: Any = None,
                live: bool = False,
            ) -> dict[str, dict[str, Any]]:
                node_list = list(nodes)
                is_in_section = len(node_list) > 1
                preds: dict[str, dict[str, Any]] = {}
                for n in node_list:
                    if "CAND_SAME_01" in n.text:
                        preds[n.node_id] = {"move": "define_or_classify", "confidence": 0.94}
                    elif "CAND_SHIFT_01" in n.text:
                        # in_section catches the shift; standalone misses it
                        preds[n.node_id] = {
                            "move": "state_limitation_or_caveat" if is_in_section else "define_or_classify",
                            "confidence": 0.88 if is_in_section else 0.61,
                        }
                    elif "CAND_SAME_02" in n.text:
                        preds[n.node_id] = {"move": "explain_mechanism_or_cause", "confidence": 0.91}
                    elif "CAND_SHIFT_02" in n.text:
                        preds[n.node_id] = {"move": "propose_or_recommend", "confidence": 0.93}
                    else:
                        preds[n.node_id] = {"move": "provide_background_or_context", "confidence": 0.80}
                return preds

            pilot.run_score_modernbert(
                rewrites_dir=rewrites_dir,
                public_jsonl=public_path,
                out_dir=out_dir,
                device="cpu",
                lease_id="lease-mb-score",
                section_scorer=fake_section_scorer,
            )
            scores_path = out_dir / "modernbert_fast_scores.json"

            # 1. Refusal on pair_id mismatch
            bad_scores_path = out_dir / "bad_scores.json"
            bad_payload = json.loads(scores_path.read_text(encoding="utf-8"))
            bad_payload["scores"][0]["pair_id"] = "wrong-pair-id"
            bad_scores_path.write_text(json.dumps(bad_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.run_evaluate(
                    out_dir=out_dir,
                    rewrites_dir=rewrites_dir,
                    fast_classifier="modernbert-hf",
                    fast_scores_json=bad_scores_path,
                    model="gemma-26b-gguf",
                    base_url="http://127.0.0.1:9292/v1",
                    transport=lambda _r: _make_chat_response("{}"),
                )

            # 2. Refusal on prose key leakage in fast_scores_json
            prose_scores_path = out_dir / "prose_scores.json"
            prose_payload = json.loads(scores_path.read_text(encoding="utf-8"))
            prose_payload["scores"][0]["candidate_text"] = "leaked"
            prose_scores_path.write_text(json.dumps(prose_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.run_evaluate(
                    out_dir=out_dir,
                    rewrites_dir=rewrites_dir,
                    fast_classifier="modernbert-hf",
                    fast_scores_json=prose_scores_path,
                    model="gemma-26b-gguf",
                    base_url="http://127.0.0.1:9292/v1",
                    transport=lambda _r: _make_chat_response("{}"),
                )

            # 3. Full paired evaluation: exactly 1 slow LLM call per rewrite (4 calls, NOT 8)
            slow_calls = 0

            def fake_slow_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
                nonlocal slow_calls
                slow_calls += 1
                body = json.loads((req.data or b"{}").decode("utf-8"))
                prompt_text = body["messages"][0]["content"]
                # Inject 1 malformed response on call #4 to verify LY-04 provisional fallback
                if slow_calls == 4:
                    return _make_chat_response("NOT_JSON")
                if "CAND_SAME_01" in prompt_text:
                    return _make_chat_response(json.dumps({"move": "define_or_classify", "confidence": 0.90}))
                if "CAND_SHIFT_01" in prompt_text:
                    return _make_chat_response(json.dumps({"move": "state_limitation_or_caveat", "confidence": 0.87}))
                if "CAND_SAME_02" in prompt_text:
                    return _make_chat_response(json.dumps({"move": "explain_mechanism_or_cause", "confidence": 0.89}))
                return _make_chat_response(json.dumps({"move": "propose_or_recommend", "confidence": 0.92}))

            summary = pilot.run_evaluate(
                out_dir=out_dir,
                rewrites_dir=rewrites_dir,
                fast_classifier="modernbert-hf",
                fast_scores_json=scores_path,
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                seed=7,
                lease_id="lease-mb-eval",
                transport=fake_slow_transport,
            )

            # Exactly 4 slow LLM calls (shared across in_section + standalone)
            self.assertEqual(slow_calls, 4)
            self.assertEqual(summary["config"]["fast_classifier"], "modernbert-hf")
            self.assertEqual(summary["leases"]["modernbert_score"], "lease-mb-score")
            self.assertEqual(summary["leases"]["evaluate"], "lease-mb-eval")

            # I6 default-OFF
            i6 = summary["i6_gate_check"]
            self.assertTrue(i6["all_not_available"])
            self.assertEqual(i6["fast_calls_under_gate"], 0)
            self.assertEqual(i6["slow_calls_under_gate"], 0)

            # Both arms present and paired: in_section beats standalone on shifted-01
            in_sec = summary["arms"]["in_section"]
            standalone = summary["arms"]["standalone"]
            self.assertEqual(in_sec["ly04_reconciliation"]["confirmed_count"], 3)
            self.assertEqual(in_sec["ly04_reconciliation"]["provisional_fallback_count"], 1)
            self.assertEqual(standalone["ly04_reconciliation"]["confirmed_count"], 3)
            self.assertEqual(standalone["ly04_reconciliation"]["provisional_fallback_count"], 1)
            self.assertTrue(in_sec["ly04_reconciliation"]["confirmed_supersedes_provisional_verified"])
            self.assertTrue(in_sec["ly04_reconciliation"]["no_confidence_blending_verified"])
            self.assertTrue(standalone["ly04_reconciliation"]["confirmed_supersedes_provisional_verified"])
            self.assertTrue(standalone["ly04_reconciliation"]["no_confidence_blending_verified"])

            # in_section F1 = 1.0 (4/4), standalone F1 = 0.8 (fp=1 on shifted-01)
            self.assertAlmostEqual(in_sec["preservation_metrics"]["fast_only"]["f1"], 1.0)
            self.assertLess(
                standalone["preservation_metrics"]["fast_only"]["f1"],
                in_sec["preservation_metrics"]["fast_only"]["f1"],
            )
            self.assertEqual(in_sec["ly04_reconciliation"]["layers_agree_count"], 3)
            self.assertEqual(standalone["ly04_reconciliation"]["layers_agree_count"], 2)

            # VF-07 + VF-09 rerank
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
            for forbidden_snippet in (
                "SYNTH_SEC_A",
                "SYNTH_SEC_B",
                "CAND_SAME_01",
                "CAND_SHIFT_01",
                "CAND_SAME_02",
                "CAND_SHIFT_02",
            ):
                self.assertNotIn(forbidden_snippet, raw_summary)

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

            # Strict I9: heavy ML modules remain absent from sys.modules (when not preloaded)
            # and in a clean subprocess importing the module-under-test.
            for mod in heavy_mods:
                if mod not in preloaded:
                    self.assertNotIn(mod, sys.modules)
            repo_root = Path(__file__).resolve().parent.parent
            code = (
                "import sys, service.live_move_rewrite_pilot; "
                "bad = [m for m in ('torch', 'transformers', 'numpy', 'onnxruntime') if m in sys.modules]; "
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


if __name__ == "__main__":
    unittest.main()
