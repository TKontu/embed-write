"""Offline TDD unit tests for RG-03 live style-features vs BAAI/bge-m3 register pilot.

Covers:
- Invariant I9: AST check forbidding top-level torch/transformers/onnxruntime/numpy imports.
- Strict public-only input path guard, non-tracked output path guard, and loopback/RFC1918
  local LAN gateway guard (no proxies, no redirects, bounded response size).
- Pure-stdlib style feature extractor wrapping analysis.register_features.sentence_features
  plus deterministic style ratios, and train-split-only z-score standardization (verifying
  zero held-out leakage).
- 4-arm feature builders (arm_a_bge_m3, arm_b_style_features, arm_c_combined,
  arm_d_block_l2_combined) with I2 sentence-level enforcement (CrossLevelError on
  non-sentence level) and equal-norm block L2 scaling.
- Offline generate / embed / evaluate pipeline on synthetic fixtures with LogisticRegression
  and MLP (analysis.classifier_head), verifying exact Mann-Whitney ROC-AUC, macro-F1,
  RG-04 compare() Cohen's d, I6 (G-06 default-OFF, 0 default signals), I8/D-197
  (BANNED_WORDS clean, lint_no_aggregate/lint_levels clean), and atomic 0o600 counts-only
  summary.json with zero raw corpus text.
"""

from __future__ import annotations

import ast
import io
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.request

from analysis import live_register_style_pilot as pilot
from analysis.register_features import sentence_features
from analysis.signals import BANNED_WORDS
from analysis.training_set import _held_out
from scripts import lint_levels, lint_no_aggregate
from service.vectors import CrossLevelError


def _make_synthetic_fixture(root: Path) -> tuple[Path, Path, Path]:
    """Create a synthetic public-OOD fixture under root/output/ with train + held-out docs."""
    output_root = root / "output"
    public_dir = output_root / "public_data"
    distill_dir = output_root / "distill_fixture"
    out_dir = output_root / "style_pilot_out"
    public_dir.mkdir(parents=True, exist_ok=True)
    distill_dir.mkdir(parents=True, exist_ok=True)

    train_doc_ids: list[str] = []
    held_out_doc_ids: list[str] = []
    idx = 0
    while len(train_doc_ids) < 6 or len(held_out_doc_ids) < 3:
        doc_id = f"arxiv_cs__2612.{20000 + idx}"
        if _held_out(doc_id, 0, 0.2):
            if len(held_out_doc_ids) < 3:
                held_out_doc_ids.append(doc_id)
        else:
            if len(train_doc_ids) < 6:
                train_doc_ids.append(doc_id)
        idx += 1

    all_doc_ids = train_doc_ids + held_out_doc_ids
    moves = ("describe_method_or_procedure", "report_finding_or_observation")

    public_path = public_dir / "public.jsonl"
    docs_path = distill_dir / "documents.jsonl"
    labels_path = distill_dir / "labels.jsonl"

    public_lines: list[str] = []
    doc_lines: list[str] = []
    label_lines: list[str] = []

    for d_idx, doc_id in enumerate(all_doc_ids):
        para_sents: list[str] = []
        for s_idx in range(3):
            move = moves[s_idx % len(moves)]
            node_id = f"{doc_id}__sec-1__p0000__s{s_idx:04d}"
            text = (
                f"In experiment {d_idx + 1} trial {s_idx + 1}, the estimator was "
                f"evaluated on held-out folds; however, variance may remain near 12%."
            )
            para_sents.append(text)
            doc_lines.append(json.dumps({"node_id": node_id, "document_id": doc_id}))
            label_lines.append(
                json.dumps(
                    {
                        "node_id": node_id,
                        "label": move,
                        "source": "llm_consensus",
                        "model_version": "fixture",
                        "timestamp": 1700000000.0,
                    }
                )
            )
        public_lines.append(
            json.dumps(
                {
                    "doc": doc_id,
                    "section": "sec-1",
                    "use": "main",
                    "source": "arxiv",
                    "paragraphs": [{"frame": para_sents}],
                }
            )
        )

    public_path.write_text("\n".join(public_lines) + "\n", encoding="utf-8")
    docs_path.write_text("\n".join(doc_lines) + "\n", encoding="utf-8")
    labels_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    return public_path, distill_dir, out_dir


class _FakeHTTPResponse:
    def __init__(self, payload_bytes: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(payload_bytes)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _assert_no_banned_keys(obj: object) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            low = str(k).lower()
            for tok in BANNED_WORDS:
                assert tok not in low, f"banned token {tok!r} in key {k!r}"
            _assert_no_banned_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_banned_keys(item)


class TestStaticInvariantsAndLints(unittest.TestCase):
    def test_zero_top_level_ml_or_numpy_imports(self) -> None:
        module_path = Path(pilot.__file__).resolve()
        tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
        forbidden = {"torch", "transformers", "onnxruntime", "numpy"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden, f"top-level import {alias.name!r} forbidden (I9)")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                self.assertNotIn(top, forbidden, f"top-level from-import {node.module!r} forbidden (I9)")

    def test_lint_levels_and_no_aggregate_clean(self) -> None:
        module_path = Path(pilot.__file__).resolve()
        source = module_path.read_text(encoding="utf-8")
        self.assertEqual(list(lint_levels.findings(source, str(module_path))), [])
        self.assertEqual(list(lint_no_aggregate.findings(source, str(module_path))), [])


class TestGatewayAndPathGuards(unittest.TestCase):
    def test_local_and_rfc1918_urls_allowed(self) -> None:
        for url in (
            "http://127.0.0.1:9292/v1",
            "http://localhost:9292/v1",
            "http://[::1]:9292/v1",
            "http://192.168.0.94:9292/v1",
            "http://10.0.0.5:8080/v1",
            "http://172.16.1.2:9292/v1",
        ):
            self.assertEqual(pilot.validate_local_gateway_url(url), url.rstrip("/"))

    def test_non_local_and_unsafe_urls_rejected(self) -> None:
        for bad_url in (
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://169.254.169.254/latest/meta-data",
            "http://[::ffff:8.8.8.8]:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "file:///etc/passwd",
            "ftp://127.0.0.1:9292/v1",
            "http:///v1",
        ):
            with self.subTest(url=bad_url):
                with self.assertRaises(ValueError):
                    pilot.validate_local_gateway_url(bad_url)

    def test_no_redirect_handler_refuses_redirects(self) -> None:
        handler = pilot._NoRedirect()
        req = urllib.request.Request("http://127.0.0.1:9292/v1/chat/completions")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "https://example.com")

    def test_local_transport_wires_empty_proxy_handler_and_no_redirect(self) -> None:
        with mock.patch("urllib.request.build_opener") as mock_build:
            pilot._make_local_transport(timeout_s=30.0)
            self.assertEqual(mock_build.call_count, 1)
            handlers = mock_build.call_args.args
            proxy_handlers = [
                h for h in handlers if isinstance(h, urllib.request.ProxyHandler)
            ]
            redirect_handlers = [h for h in handlers if isinstance(h, pilot._NoRedirect)]
            self.assertEqual(len(proxy_handlers), 1)
            self.assertEqual(proxy_handlers[0].proxies, {})
            self.assertEqual(len(redirect_handlers), 1)

    def test_bounded_response_size_enforced(self) -> None:
        oversized = b"x" * 2048

        def fake_transport(_req: urllib.request.Request) -> _FakeHTTPResponse:
            return _FakeHTTPResponse(oversized)

        with self.assertRaises(ValueError):
            pilot.call_local_chat_completion(
                base_url="http://127.0.0.1:9292/v1",
                model="test-model",
                system_prompt="sys",
                user_prompt="usr",
                max_response_bytes=1024,
                transport=fake_transport,
            )

    def test_input_and_output_path_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_corpus = root / "output" / "corpus" / "doc.jsonl"
            bad_corpus.parent.mkdir(parents=True, exist_ok=True)
            bad_corpus.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.validate_public_input_path(bad_corpus)

            outside = root / "misc" / "public.jsonl"
            outside.parent.mkdir(parents=True, exist_ok=True)
            outside.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.validate_public_input_path(outside)

            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(pilot.REPO_ROOT / "docs" / "bad_out")

            ro_dir = root / "output" / "distill_ro"
            ro_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(ro_dir, readonly_dirs=(ro_dir,))

            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(root / "output" / "test_half_out")


class TestStyleFeaturesAndScaler(unittest.TestCase):
    def test_extract_style_features_exact_fields_and_ratios(self) -> None:
        formal = (
            "However, the estimator was evaluated on 12 samples; "
            "it may indicate a 5% reduction."
        )
        casual = "Honestly, we can't say it's huge, I'm just guessing here!"

        f_feat = pilot.extract_style_features(formal)
        c_feat = pilot.extract_style_features(casual)

        self.assertEqual(tuple(f_feat.keys()), pilot.STYLE_FEATURE_NAMES)
        self.assertEqual(f_feat["word_count"], 14.0)
        self.assertEqual(f_feat["hedge_count"], 2.0)  # may, indicate
        self.assertEqual(f_feat["passive_count"], 1.0)  # was evaluated
        self.assertEqual(f_feat["number_count"], 2.0)  # 12, 5%
        self.assertEqual(f_feat["connective_count"], 1.0)  # However
        self.assertGreater(f_feat["mean_word_len"], 4.0)
        self.assertGreater(f_feat["clause_punct_per_word"], 0.0)
        self.assertEqual(f_feat["contraction_count"], 0.0)
        self.assertEqual(f_feat["first_person_count"], 0.0)

        self.assertEqual(c_feat["contraction_count"], 3.0)  # can't, it's, I'm
        self.assertEqual(c_feat["first_person_count"], 2.0)  # we, I'm
        self.assertGreater(c_feat["punct_per_word"], 0.0)

        # Empty sentence must not divide by zero
        empty = pilot.extract_style_features("")
        self.assertTrue(all(v == 0.0 for v in empty.values()))

    def test_curly_apostrophe_tokenization_matches_register_features(self) -> None:
        text = "We can\u2019t assume it\u2019s settled, however."
        reg = sentence_features(text)
        feats = pilot.extract_style_features(text)
        words = pilot._WORD_RE.findall(text)
        self.assertEqual(len(words), reg["words"])
        self.assertEqual(feats["word_count"], float(reg["words"]))
        expected_mean_len = sum(len(w) for w in words) / len(words)
        self.assertAlmostEqual(feats["mean_word_len"], expected_mean_len, places=9)
        self.assertEqual(feats["contraction_count"], 2.0)

    def test_unfitted_scaler_and_ragged_rows_rejected(self) -> None:
        unfitted = pilot.StyleFeatureScaler()
        with self.assertRaises(RuntimeError):
            unfitted.transform((1.0, 2.0))

        with self.assertRaises(ValueError):
            pilot.StyleFeatureScaler().fit([(1.0, 2.0), (3.0,)])
        with self.assertRaises(ValueError):
            pilot.StyleFeatureScaler().fit([(1.0, 2.0), (3.0, 4.0, 5.0)])

    def test_train_only_zscore_standardization_zero_heldout_leakage(self) -> None:
        train_vecs = [
            (2.0, 10.0, 5.0),
            (4.0, 20.0, 5.0),
            (6.0, 30.0, 5.0),
        ]
        # Extreme held-out outlier must NOT affect train mean/std
        held_out_vec = (1000.0, -500.0, 99.0)

        scaler = pilot.StyleFeatureScaler().fit(train_vecs)
        self.assertEqual(scaler.means, (4.0, 20.0, 5.0))
        # Population std of [2, 4, 6] is sqrt(8/3)
        expected_std_0 = math.sqrt(8.0 / 3.0)
        self.assertAlmostEqual(scaler.stds[0], expected_std_0, places=9)
        # Constant feature falls back to std = 1.0 (no division by zero)
        self.assertEqual(scaler.stds[2], 1.0)

        z_train_0 = scaler.transform(train_vecs[0])
        self.assertAlmostEqual(z_train_0[0], (2.0 - 4.0) / expected_std_0, places=9)
        self.assertEqual(z_train_0[2], 0.0)

        z_held = scaler.transform(held_out_vec)
        self.assertAlmostEqual(z_held[0], (1000.0 - 4.0) / expected_std_0, places=9)
        self.assertEqual(z_held[2], 94.0)

        # Refitting on train_vecs only gives identical transform regardless of held_out_vec
        scaler2 = pilot.StyleFeatureScaler().fit(train_vecs)
        self.assertEqual(scaler2.transform(held_out_vec), z_held)

    def test_four_arm_builders_and_i2_level_enforcement(self) -> None:
        emb = (0.5, -0.5, 0.25)
        sty = (1.0, -1.0)
        self.assertEqual(pilot.arm_a_bge_m3(emb, sty), (0.5, -0.5, 0.25))
        self.assertEqual(pilot.arm_b_style_features(emb, sty), (1.0, -1.0))
        self.assertEqual(pilot.arm_c_combined(emb, sty), (0.5, -0.5, 0.25, 1.0, -1.0))

        # Block-L2 combined arm: equal L2 norms per block at default alpha=0.5
        # even when raw magnitudes differ dramatically (0.03 vs 10.0)
        small_emb = tuple(0.03 for _ in range(16))
        large_sty = (10.0, -10.0, 5.0, -5.0)
        block_vec = pilot.arm_d_block_l2_combined(small_emb, large_sty)
        self.assertEqual(len(block_vec), len(small_emb) + len(large_sty))
        emb_part = block_vec[: len(small_emb)]
        sty_part = block_vec[len(small_emb) :]
        emb_norm = math.sqrt(sum(x * x for x in emb_part))
        sty_norm = math.sqrt(sum(x * x for x in sty_part))
        total_norm = math.sqrt(sum(x * x for x in block_vec))
        self.assertAlmostEqual(emb_norm, math.sqrt(0.5), places=9)
        self.assertAlmostEqual(sty_norm, math.sqrt(0.5), places=9)
        self.assertAlmostEqual(emb_norm, sty_norm, places=9)
        self.assertAlmostEqual(total_norm, 1.0, places=9)

        # Custom alpha=0.25 gives 75% L2 energy to embedding, 25% to style
        weighted_vec = pilot.arm_d_block_l2_combined(small_emb, large_sty, alpha=0.25)
        w_emb_norm = math.sqrt(sum(x * x for x in weighted_vec[: len(small_emb)]))
        w_sty_norm = math.sqrt(sum(x * x for x in weighted_vec[len(small_emb) :]))
        self.assertAlmostEqual(w_emb_norm, math.sqrt(0.75), places=9)
        self.assertAlmostEqual(w_sty_norm, math.sqrt(0.25), places=9)

        # Zero style block must not divide by zero
        zero_sty_vec = pilot.arm_d_block_l2_combined(small_emb, (0.0, 0.0, 0.0))
        self.assertEqual(zero_sty_vec[len(small_emb) :], (0.0, 0.0, 0.0))

        # Invalid alpha rejected
        for bad_alpha in (-0.1, 1.1, float("nan"), True):
            with self.assertRaises(ValueError):
                pilot.arm_d_block_l2_combined(emb, sty, alpha=bad_alpha)  # type: ignore[arg-type]

        with self.assertRaises(CrossLevelError):
            pilot.arm_a_bge_m3(emb, sty, level="block")
        with self.assertRaises(CrossLevelError):
            pilot.arm_b_style_features(emb, sty, level="section")
        with self.assertRaises(CrossLevelError):
            pilot.arm_c_combined(emb, sty, level="block")
        with self.assertRaises(CrossLevelError):
            pilot.arm_d_block_l2_combined(emb, sty, level="block")


class TestExactMetrics(unittest.TestCase):
    def test_exact_roc_auc_with_ties_and_perfect_separation(self) -> None:
        self.assertAlmostEqual(
            pilot.exact_roc_auc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) or 0.0,
            1.0,
            places=9,
        )
        # Complete tie -> 0.5
        self.assertAlmostEqual(
            pilot.exact_roc_auc([0.5, 0.5, 0.5, 0.5], [False, True, False, True]) or 0.0,
            0.5,
            places=9,
        )
        # Single class -> None
        self.assertIsNone(pilot.exact_roc_auc([0.2, 0.8], [True, True]))


class TestOfflineGenerateEmbedEvaluatePipeline(unittest.TestCase):
    def test_full_offline_pipeline_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, distill_dir, out_dir = _make_synthetic_fixture(root)

            seen_requests: list[tuple[str, dict[str, str]]] = []

            def fake_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
                body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
                headers = {k.lower(): v for k, v in req.header_items()}
                seen_requests.append((req.full_url, headers))
                sys_prompt = body["messages"][0]["content"].lower()
                if "casual" in sys_prompt:
                    reply = (
                        "Honestly, we can't tell yet—I'm pretty sure it's just "
                        "about 12% better on our leftover splits!"
                    )
                elif "formal" in sys_prompt:
                    reply = (
                        "Consequently, the proposed estimator was evaluated across "
                        "12 held-out folds; furthermore, variance may decrease by 12%."
                    )
                else:
                    reply = (
                        "The estimator was tested on held-out folds and showed "
                        "about 12% variance change in the trial."
                    )
                payload = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
                return _FakeHTTPResponse(payload)

            # Step A: generate (12 sentences across 9 synthetic docs -> 36 LLM calls)
            gen_meta = pilot.run_generate(
                public_jsonl=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                base_url="http://192.168.0.94:9292/v1",
                model="test-gemma-26b-gguf",
                count=12,
                seed=0,
                api_key="secret-test-key",
                transport=fake_transport,
            )
            self.assertEqual(len(seen_requests), 36)
            self.assertEqual(gen_meta["counts"]["sampled_sentences"], 12)
            self.assertEqual(gen_meta["counts"]["ok_triples"], 12)
            self.assertEqual(gen_meta["counts"]["formal_casual_rewrites"], 24)
            self.assertEqual(gen_meta["counts"]["neutral_rewrites"], 12)
            self.assertEqual(gen_meta["sampling"]["train_documents"], 6)
            self.assertEqual(gen_meta["sampling"]["held_out_documents"], 3)
            self.assertTrue(gen_meta["sampling"]["zero_doc_leakage"])

            # Verify secret is never persisted
            gen_meta_text = (out_dir / "generate_meta.json").read_text(encoding="utf-8")
            self.assertNotIn("secret-test-key", gen_meta_text)

            # Step B: embed with fake offline embedder (semantic embeddings intentionally
            # nearly identical across formal/casual rewrites to mimic BGE-M3 behavior!)
            def fake_embedder(
                texts: list[str],
                *,
                model_id: str,
                precision: str,
                batch_size: int,
                max_length: int,
            ) -> tuple[list[list[float]], dict[str, object]]:
                vecs = [[0.5, 0.5, 0.5, 0.5] for _ in texts]
                meta = {
                    "model_id": model_id,
                    "precision": precision,
                    "batch_size": batch_size,
                    "max_length": max_length,
                    "dim": 4,
                    "device": "fake-cuda",
                    "peak_vram_mb": 123.45,
                    "load_s": 0.01,
                    "infer_s": 0.02,
                }
                return vecs, meta

            embed_meta = pilot.run_embed(
                out_dir=out_dir,
                embedder=fake_embedder,
            )
            self.assertEqual(embed_meta["counts"]["embedded_sentences"], 48)  # 12 * 4
            self.assertEqual(embed_meta["dim"], 4)

            # Step C: evaluate
            summary = pilot.run_evaluate(out_dir=out_dir, seed=0, epochs=120)

            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)

            raw_summary_text = summary_path.read_text(encoding="utf-8")
            # Zero raw corpus or rewrite text in counts-only summary.json
            self.assertNotIn("leftover splits", raw_summary_text)
            self.assertNotIn("proposed estimator", raw_summary_text)
            self.assertNotIn("secret-test-key", raw_summary_text)

            parsed = json.loads(raw_summary_text)
            _assert_no_banned_keys(parsed)

            # Invariants verified
            inv = parsed["invariants"]
            self.assertTrue(inv["i2_cross_level_error_verified"])
            self.assertTrue(inv["i6_g06_default_off_verified"])
            self.assertEqual(inv["i6_default_signals_emitted"], 0)
            self.assertTrue(inv["i8_d197_no_aggregate_metric"])
            self.assertTrue(inv["i9_offline_local_only"])
            self.assertFalse(inv["private_corpus_touched"])
            self.assertFalse(inv["test_half_touched"])

            # Both tasks evaluated across all 4 arms and both models (logreg, mlp)
            for task_name in ("formal_vs_casual", "corpus_vs_neutral_llm"):
                task_res = parsed["tasks"][task_name]
                for arm_name in (
                    "bge_m3_only",
                    "style_features_only",
                    "bge_m3_plus_style",
                    "bge_m3_plus_style_block_l2",
                ):
                    for model_kind in ("logreg", "mlp"):
                        m = task_res["arms"][arm_name][model_kind]
                        self.assertIn("macro_f1", m)
                        self.assertIn("roc_auc", m)
                        self.assertGreaterEqual(m["macro_f1"], 0.0)
                        self.assertLessEqual(m["macro_f1"], 1.0)

            # On synthetic fixture where embeddings are identical across formal/casual
            # but style features differ sharply, style_features_only and both combined
            # arms must beat bge_m3_only!
            fc_arms = parsed["tasks"]["formal_vs_casual"]["arms"]
            self.assertAlmostEqual(fc_arms["bge_m3_only"]["logreg"]["roc_auc"], 0.5, places=6)
            self.assertGreater(fc_arms["style_features_only"]["logreg"]["roc_auc"], 0.9)
            self.assertGreater(fc_arms["bge_m3_plus_style"]["logreg"]["roc_auc"], 0.9)
            self.assertGreater(fc_arms["bge_m3_plus_style_block_l2"]["logreg"]["roc_auc"], 0.9)

            # RG-04 compare() Cohen's d report present for both tasks
            self.assertIn("formal_vs_casual", parsed["rg04_feature_reports"])
            self.assertIn("corpus_vs_neutral_llm", parsed["rg04_feature_reports"])
            self.assertEqual(len(parsed["rg04_feature_reports"]["formal_vs_casual"]), 5)


class TestModernBertScoreAndSweep(unittest.TestCase):
    def _build_synthetic_n160_like_dir(self, root: Path) -> tuple[Path, Path, Path]:
        public_path, distill_dir, input_dir = _make_synthetic_fixture(root)

        def fake_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
            sys_prompt = body["messages"][0]["content"].lower()
            if "casual" in sys_prompt:
                reply = (
                    "Honestly, we can't tell yet—I'm pretty sure it's just "
                    "about 12% better on our leftover splits!"
                )
            elif "formal" in sys_prompt:
                reply = (
                    "Consequently, the proposed estimator was evaluated across "
                    "12 held-out folds; furthermore, variance may decrease by 12%."
                )
            else:
                reply = (
                    "The estimator was tested on held-out folds and showed "
                    "about 12% variance change in the trial."
                )
            payload = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
            return _FakeHTTPResponse(payload)

        pilot.run_generate(
            public_jsonl=public_path,
            distill_dir=distill_dir,
            out_dir=input_dir,
            base_url="http://192.168.0.94:9292/v1",
            model="test-gemma-26b-gguf",
            count=12,
            seed=0,
            api_key="",
            transport=fake_transport,
        )

        def fake_embedder(
            texts: list[str],
            *,
            model_id: str,
            precision: str,
            batch_size: int,
            max_length: int,
        ) -> tuple[list[list[float]], dict[str, object]]:
            vecs = [[0.5, 0.5, 0.5, 0.5] for _ in texts]
            return vecs, {
                "model_id": model_id,
                "precision": precision,
                "batch_size": batch_size,
                "max_length": max_length,
                "dim": 4,
                "device": "fake-cuda",
                "peak_vram_mb": 100.0,
                "load_s": 0.01,
                "infer_s": 0.02,
            }

        pilot.run_embed(out_dir=input_dir, embedder=fake_embedder)
        hf_dir = root / "output" / "fake_hf_model"
        hf_dir.mkdir(parents=True, exist_ok=True)
        out_dir = input_dir / "modernbert"
        return input_dir, hf_dir, out_dir

    @staticmethod
    def _fake_modernbert_scorer(
        items: list[tuple[str, str]],
        *,
        hf_model_dir: Path,
        device: str,
        precision: str | None,
        operating_point: str,
    ) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
        del hf_model_dir
        roles = pilot.MODERNBERT_ROLE_NAMES
        marks = pilot.MODERNBERT_MARK_NAMES
        out: dict[str, dict[str, object]] = {}
        for idx, (key, _text) in enumerate(items):
            variant = key.rsplit("::", 1)[-1]
            jitter = ((idx % 5) - 2) * 0.01
            if variant == "casual":
                role_vals = [0.05] * len(roles)
                role_vals[-1] = 0.60
                mark_vals = {
                    "hedged": min(0.95, max(0.05, 0.80 + jitter)),
                    "cites_source": min(0.95, max(0.05, 0.10 + jitter)),
                    "quantified": min(0.95, max(0.05, 0.20 + jitter)),
                    "evaluative": min(0.95, max(0.05, 0.75 + jitter)),
                    "comparative_or_contrastive": min(0.95, max(0.05, 0.25 + jitter)),
                    "causal_or_explanatory": min(0.95, max(0.05, 0.30 + jitter)),
                    "signposting_or_metadiscourse": min(0.95, max(0.05, 0.15 + jitter)),
                    "states_own_conclusion": min(0.95, max(0.05, 0.65 + jitter)),
                }
            elif variant == "formal":
                role_vals = [0.05] * len(roles)
                role_vals[4] = 0.60
                mark_vals = {
                    "hedged": min(0.95, max(0.05, 0.25 + jitter)),
                    "cites_source": min(0.95, max(0.05, 0.70 + jitter)),
                    "quantified": min(0.95, max(0.05, 0.85 + jitter)),
                    "evaluative": min(0.95, max(0.05, 0.20 + jitter)),
                    "comparative_or_contrastive": min(0.95, max(0.05, 0.55 + jitter)),
                    "causal_or_explanatory": min(0.95, max(0.05, 0.60 + jitter)),
                    "signposting_or_metadiscourse": min(0.95, max(0.05, 0.50 + jitter)),
                    "states_own_conclusion": min(0.95, max(0.05, 0.30 + jitter)),
                }
            elif variant == "neutral":
                role_vals = [0.05] * len(roles)
                role_vals[5] = 0.60
                mark_vals = {m: min(0.95, max(0.05, 0.45 + jitter)) for m in marks}
                mark_vals["hedged"] = min(0.95, max(0.05, 0.35 + jitter))
            else:
                role_vals = [0.05] * len(roles)
                role_vals[4] = 0.60
                mark_vals = {m: min(0.95, max(0.05, 0.50 + jitter)) for m in marks}
                mark_vals["hedged"] = min(0.95, max(0.05, 0.60 + jitter))

            role_probs = {r: role_vals[i] for i, r in enumerate(roles)}
            best_role = max(role_probs.items(), key=lambda kv: kv[1])
            out[key] = {
                "role_label": best_role[0],
                "role_confidence": best_role[1],
                "role_accepted": False,
                "role_probs": role_probs,
                "mark_probs": mark_vals,
            }
        hw_meta = {
            "model_version": "hf:strict_5pct:d191=1:fake",
            "operating_point": operating_point,
            "device": device,
            "precision": precision or ("bf16" if device == "cuda" else "fp32"),
            "role_names": list(roles),
            "mark_names": list(marks),
            "peak_vram_mb": 1950.5,
            "load_s": 0.12,
            "infer_s": 0.34,
        }
        return out, hw_meta

    def test_i9_runtime_sys_modules_isolation(self) -> None:
        # Verify in a clean child interpreter so earlier tests in single-process
        # `unittest discover` (which legitimately import numpy) cannot cause false positives.
        code = (
            "import sys; "
            "from analysis import live_register_style_pilot as pilot; "
            "pilot.extract_style_features('However, the estimator was evaluated on 12 samples.'); "
            "pilot._build_parser(); "
            "bad = [m for m in ('torch', 'transformers', 'onnxruntime', 'numpy') if m in sys.modules]; "
            "assert not bad, f'disallowed imports loaded by live_register_style_pilot (I9): {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(pilot.REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_score_modernbert_atomic_0o600_no_prose_and_path_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir, hf_dir, out_dir = self._build_synthetic_n160_like_dir(root)

            # Fail-closed output path refusals
            with self.assertRaises(ValueError):
                pilot.run_score_modernbert(
                    input_dir=input_dir,
                    hf_model_dir=hf_dir,
                    out_dir=input_dir,  # refusing to write into input_dir directly
                    scorer=self._fake_modernbert_scorer,
                )
            with self.assertRaises(ValueError):
                pilot.run_score_modernbert(
                    input_dir=input_dir,
                    hf_model_dir=hf_dir,
                    out_dir=pilot.REPO_ROOT / "docs" / "bad_modernbert",
                    scorer=self._fake_modernbert_scorer,
                )
            with self.assertRaises(ValueError):
                pilot.run_score_modernbert(
                    input_dir=input_dir,
                    hf_model_dir=hf_dir,
                    out_dir=root / "output" / "private_modernbert",
                    scorer=self._fake_modernbert_scorer,
                )

            payload = pilot.run_score_modernbert(
                input_dir=input_dir,
                hf_model_dir=hf_dir,
                device="cuda",
                out_dir=out_dir,
                scorer=self._fake_modernbert_scorer,
            )

            feat_path = out_dir / "modernbert_epistemic_features.json"
            self.assertTrue(feat_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(feat_path).st_mode), 0o600)

            raw_text = feat_path.read_text(encoding="utf-8")
            # Zero raw sentence text leaked into JSON
            self.assertNotIn("leftover splits", raw_text)
            self.assertNotIn("proposed estimator", raw_text)
            self.assertNotIn("variance may remain", raw_text)

            parsed = json.loads(raw_text)
            _assert_no_banned_keys(parsed)
            self.assertEqual(parsed["role_names"], list(pilot.MODERNBERT_ROLE_NAMES))
            self.assertEqual(parsed["mark_names"], list(pilot.MODERNBERT_MARK_NAMES))
            self.assertEqual(parsed["epistemic_dim"], 17)
            self.assertEqual(parsed["counts"]["feature_sentences"], 48)
            self.assertEqual(len(parsed["features"]), 48)
            self.assertEqual(
                parsed["input_rewrites_jsonl"]["sha256"],
                pilot._sha256_file(input_dir / "rewrites.jsonl"),
            )
            self.assertEqual(parsed["peak_vram_mb"], 1950.5)
            self.assertIn("load_s", parsed["timing"])
            self.assertIn("infer_s", parsed["timing"])
            self.assertEqual(len(parsed["features"][0]["role_probs"]), 9)
            self.assertEqual(len(parsed["features"][0]["mark_probs"]), 8)
            self.assertEqual(payload["epistemic_dim"], 17)

    def test_sweep_modernbert_all_arms_alphas_mark_shifts_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir, hf_dir, out_dir = self._build_synthetic_n160_like_dir(root)

            pilot.run_score_modernbert(
                input_dir=input_dir,
                hf_model_dir=hf_dir,
                device="cuda",
                out_dir=out_dir,
                scorer=self._fake_modernbert_scorer,
            )
            feat_path = out_dir / "modernbert_epistemic_features.json"

            summary = pilot.run_sweep_modernbert(
                input_dir=input_dir,
                modernbert_features=feat_path,
                out_dir=out_dir,
                seed=0,
                epochs=80,
            )

            sweep_path = out_dir / "sweep_summary.json"
            self.assertTrue(sweep_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(sweep_path).st_mode), 0o600)

            raw_text = sweep_path.read_text(encoding="utf-8")
            self.assertNotIn("leftover splits", raw_text)
            self.assertNotIn("proposed estimator", raw_text)

            parsed = json.loads(raw_text)
            _assert_no_banned_keys(parsed)
            self.assertEqual(parsed["alphas"], [0.1, 0.25, 0.5, 0.75, 0.9])

            inv = parsed["invariants"]
            self.assertTrue(inv["i2_cross_level_error_verified"])
            self.assertTrue(inv["i4_signal_contracts_preserved"])
            self.assertTrue(inv["i6_g06_default_off_verified"])
            self.assertEqual(inv["i6_default_signals_emitted"], 0)
            self.assertFalse(inv["g06_gate_passed"])
            self.assertTrue(inv["i8_d197_no_aggregate_metric"])
            self.assertTrue(inv["i9_offline_local_only"])
            self.assertFalse(inv["private_corpus_touched"])
            self.assertFalse(inv["test_half_touched"])

            for task_name in ("formal_vs_casual", "corpus_vs_neutral_llm"):
                task_res = parsed["tasks"][task_name]
                self.assertTrue(task_res["zero_doc_leakage"])
                self.assertEqual(task_res["scaler_fit_split"], "train_only")

                baselines = task_res["baselines"]
                self.assertEqual(baselines["bge_m3_only"]["logreg"]["dim"], 4)
                self.assertEqual(baselines["style_features_only"]["logreg"]["dim"], 10)
                self.assertEqual(baselines["modernbert_epistemic_only"]["logreg"]["dim"], 17)
                self.assertEqual(
                    baselines["style_plus_modernbert_epistemic"]["logreg"]["dim"], 27
                )
                for arm_name in (
                    "bge_m3_only",
                    "style_features_only",
                    "modernbert_epistemic_only",
                    "style_plus_modernbert_epistemic",
                ):
                    for mk in ("logreg", "mlp"):
                        self.assertIn("roc_auc", baselines[arm_name][mk])
                        self.assertIn("macro_f1", baselines[arm_name][mk])

                sweeps = task_res["alpha_sweeps"]
                for sweep_arm, expected_dim in (
                    ("bge_m3_plus_style_block_l2", 14),
                    ("bge_m3_plus_style_and_modernbert_block_l2", 31),
                ):
                    by_alpha = sweeps[sweep_arm]
                    self.assertEqual(len(by_alpha), 5)
                    for alpha_key in ("0.1", "0.25", "0.5", "0.75", "0.9"):
                        self.assertIn(alpha_key, by_alpha)
                        for mk in ("logreg", "mlp"):
                            self.assertEqual(by_alpha[alpha_key][mk]["dim"], expected_dim)
                            self.assertIn("roc_auc", by_alpha[alpha_key][mk])

                # Mark shift Cohen's d report for all 8 G-04 marks
                shifts = parsed["mark_shift_reports"][task_name]
                self.assertEqual(len(shifts), 8)
                self.assertEqual(
                    {row["mark"] for row in shifts},
                    set(pilot.MODERNBERT_MARK_NAMES),
                )
                for row in shifts:
                    for field in ("mark", "mean_a", "mean_b", "mean_diff", "cohens_d"):
                        self.assertIn(field, row)

            # On synthetic fixture, epistemic features separate formal vs casual cleanly
            fc_epi = summary["tasks"]["formal_vs_casual"]["baselines"][
                "modernbert_epistemic_only"
            ]["logreg"]["roc_auc"]
            self.assertGreater(fc_epi, 0.9)

            # Tampered document_id alignment must fail closed
            tampered = json.loads(feat_path.read_text(encoding="utf-8"))
            tampered["features"][0]["document_id"] = "wrong_doc_id"
            bad_feat_path = out_dir / "tampered.json"
            bad_feat_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.run_sweep_modernbert(
                    input_dir=input_dir,
                    modernbert_features=bad_feat_path,
                    out_dir=out_dir,
                )

    def test_backward_compat_cli_subcommands_and_default_alpha(self) -> None:
        parser = pilot._build_parser()
        eval_args = parser.parse_args(["evaluate"])
        self.assertEqual(eval_args.command, "evaluate")
        self.assertEqual(eval_args.block_l2_alpha, 0.5)

        gen_args = parser.parse_args(["generate", "--model", "gemma-26b-gguf"])
        self.assertEqual(gen_args.command, "generate")
        self.assertEqual(gen_args.model, "gemma-26b-gguf")

        emb_args = parser.parse_args(["embed"])
        self.assertEqual(emb_args.command, "embed")

        score_args = parser.parse_args(
            [
                "score-modernbert",
                "--input-dir",
                "/tmp/in",
                "--hf-model-dir",
                "/tmp/hf",
                "--device",
                "cuda",
                "--out-dir",
                "/tmp/out",
            ]
        )
        self.assertEqual(score_args.command, "score-modernbert")
        self.assertEqual(score_args.device, "cuda")

        sweep_args = parser.parse_args(
            [
                "sweep-modernbert",
                "--input-dir",
                "/tmp/in",
                "--modernbert-features",
                "/tmp/out/modernbert_epistemic_features.json",
                "--out-dir",
                "/tmp/out",
            ]
        )
        self.assertEqual(sweep_args.command, "sweep-modernbert")


if __name__ == "__main__":
    unittest.main()
