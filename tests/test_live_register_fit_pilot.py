"""Offline TDD unit tests for VF-04 live public-OOD register-fit & critic-rerank pilot.

Covers:
- Local/RFC1918 URL validation and no-redirect / no-proxy transport guard (I9).
- Public-only input and non-tracked output path guards (I9).
- Offline ``generate`` with fake HTTP transport (seed-pinned sampling, 2 controlled
  rewrites per sentence, atomic 0o600 output, Authorization header).
- Offline ``score`` with fake embedder verifying RG-01 profile fitting on train docs,
  VF-04 ``compare_register_fit`` & ``register_fit_axis_entry``, VF-07 ``build_full_panel``,
  VF-09 ``rerank_filtered``, I2/I5/I6/I8/I9 invariants, and counts-only ``summary.json``
  with zero raw sentence/rewrite text.
"""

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
import urllib.request

from analysis.live_register_style_pilot import (
    MODERNBERT_MARK_NAMES,
    MODERNBERT_ROLE_NAMES,
    STYLE_FEATURE_NAMES,
)
from analysis.signals import BANNED_WORDS
from analysis.training_set import _held_out
from scripts import lint_levels, lint_no_aggregate
from service import live_register_fit_pilot as pilot


def _make_synthetic_fixture(root: Path) -> tuple[Path, Path, Path]:
    """Create a synthetic public-OOD fixture under ``root/output/`` with train + held-out docs."""
    output_root = root / "output"
    public_dir = output_root / "public_data"
    distill_dir = output_root / "distill_fixture"
    out_dir = output_root / "pilot_out"
    public_dir.mkdir(parents=True, exist_ok=True)
    distill_dir.mkdir(parents=True, exist_ok=True)

    # Pick enough doc IDs so _held_out(doc_id, seed=0, fraction=0.2) produces both train and held-out.
    train_doc_ids: list[str] = []
    held_out_doc_ids: list[str] = []
    idx = 0
    while len(train_doc_ids) < 6 or len(held_out_doc_ids) < 3:
        doc_id = f"arxiv_cs__2612.{10000 + idx}"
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
    vectors_path = distill_dir / "vectors.jsonl"

    public_lines: list[str] = []
    doc_lines: list[str] = []
    label_lines: list[str] = []
    vec_lines: list[str] = []

    for d_idx, doc_id in enumerate(all_doc_ids):
        para_sents: list[str] = []
        for s_idx in range(4):
            move = moves[s_idx % len(moves)]
            node_id = f"{doc_id}__sec-1__p0000__s{s_idx:04d}"
            text = (
                f"In experiment {d_idx + 1} step {s_idx + 1}, the proposed estimator "
                f"reduces variance across held-out folds by 12 percent under fixed budgets."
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
            # Formal technical register centroid for move 0 is near (1, 0, 0, 0);
            # move 1 is near (0, 1, 0, 0).
            if move == moves[0]:
                vec = [0.96, 0.20, 0.15, 0.10]
            else:
                vec = [0.20, 0.96, 0.15, 0.10]
            vec_lines.append(json.dumps({"node_id": node_id, "vector": vec}))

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
    vectors_path.write_text("\n".join(vec_lines) + "\n", encoding="utf-8")
    return public_path, distill_dir, out_dir


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object], status: int = 200) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))
        self.status = status

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class TestGatewayAndPathGuards(unittest.TestCase):
    def test_local_and_rfc1918_urls_allowed(self) -> None:
        for url in (
            "http://127.0.0.1:9292/v1",
            "http://localhost:9292/v1",
            "http://[::1]:9292/v1",
            "http://192.168.0.94:9292/v1",
            "http://10.0.0.12:8080/v1",
            "http://172.16.5.4:9292/v1",
        ):
            resolved = pilot.validate_local_gateway_url(url)
            self.assertEqual(resolved, url.rstrip("/"))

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

    def test_input_and_output_path_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Forbidden private tokens in input
            bad_corpus = root / "output" / "corpus" / "doc.jsonl"
            bad_corpus.parent.mkdir(parents=True, exist_ok=True)
            bad_corpus.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.validate_public_input_path(bad_corpus)

            # Input outside output/
            outside = root / "misc" / "public.jsonl"
            outside.parent.mkdir(parents=True, exist_ok=True)
            outside.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.validate_public_input_path(outside)

            # Output inside tracked repo outside output/
            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(pilot.REPO_ROOT / "docs" / "bad_out")

            # Output targeting read-only distill dir
            ro_dir = root / "output" / "distill_ro"
            ro_dir.mkdir(parents=True, exist_ok=True)
            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(ro_dir, readonly_dirs=(ro_dir,))

            # Forbidden private token in output
            with self.assertRaises(ValueError):
                pilot.validate_safe_out_dir(root / "output" / "test_half_leak")


class TestOfflineGenerateAndScore(unittest.TestCase):
    def test_end_to_end_offline_generate_and_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, distill_dir, out_dir = _make_synthetic_fixture(root)

            seen_requests: list[tuple[str, dict[str, str], dict[str, object]]] = []

            def fake_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
                body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
                headers = {k.lower(): v for k, v in req.header_items()}
                seen_requests.append((req.full_url, headers, body))
                prompt_text = body["messages"][-1]["content"]
                if "formal" in prompt_text.lower() or "academic" in prompt_text.lower():
                    reply = (
                        "FORMAL_TAG: The estimator demonstrates a 12 percent variance "
                        "reduction across held-out folds under fixed computational budgets."
                    )
                else:
                    reply = (
                        "CASUAL_TAG: Honestly, this trick cuts the scatter by about "
                        "12 percent on the leftover splits without spending extra time."
                    )
                return _FakeHTTPResponse(
                    {"choices": [{"message": {"content": reply}}]}
                )

            gen_meta = pilot.run_generate(
                public_jsonl=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                base_url="http://192.168.0.94:9292/v1",
                model="test-gemma-26b",
                count=6,
                seed=0,
                api_key="unit-test-secret-token",
                transport=fake_transport,
            )

            # 6 sentences * 2 rewrites = 12 requests
            self.assertEqual(len(seen_requests), 12)
            self.assertEqual(gen_meta["counts"]["sampled_sentences"], 6)
            self.assertEqual(gen_meta["counts"]["ok_pairs"], 6)
            self.assertEqual(gen_meta["counts"]["total_rewrites"], 12)
            self.assertEqual(gen_meta["expert_count"], 0)
            self.assertEqual(gen_meta["cost_usd"], 0.0)

            # Auth header sent, secret NOT written to generate_meta.json
            for url, headers, _body in seen_requests:
                self.assertTrue(url.endswith("/chat/completions"))
                self.assertEqual(
                    headers.get("authorization"), "Bearer unit-test-secret-token"
                )
            gen_meta_raw = (out_dir / "generate_meta.json").read_text(encoding="utf-8")
            self.assertNotIn("unit-test-secret-token", gen_meta_raw)
            self.assertNotIn("FORMAL_TAG", gen_meta_raw)
            self.assertNotIn("CASUAL_TAG", gen_meta_raw)

            # Atomic 0o600 permissions on rewrites.jsonl and generate_meta.json
            rewrites_path = out_dir / "rewrites.jsonl"
            self.assertTrue(rewrites_path.is_file())
            self.assertEqual(stat.S_IMODE(rewrites_path.stat().st_mode), 0o600)
            self.assertEqual(
                stat.S_IMODE((out_dir / "generate_meta.json").stat().st_mode), 0o600
            )

            # Fake embedder: formal rewrites align closely with the formal centroid,
            # casual rewrites are far from the formal centroid.
            def fake_embed(texts: list[str]) -> list[list[float]]:
                vecs: list[list[float]] = []
                for txt in texts:
                    if "FORMAL_TAG" in txt:
                        vecs.append([0.70, 0.70, 0.10, 0.10])
                    elif "CASUAL_TAG" in txt:
                        vecs.append([0.05, 0.05, 0.70, 0.70])
                    else:
                        vecs.append([0.55, 0.55, 0.45, 0.45])
                return vecs

            summary = pilot.run_score(
                out_dir=out_dir,
                distill_dir=distill_dir,
                embed_fn=fake_embed,
            )

            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(summary_path.stat().st_mode), 0o600)

            # Invariants I2, I5, I6, I8, I9
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertFalse(summary["g06_gate_passed"])
            self.assertTrue(summary["offline"])
            self.assertFalse(summary["private_corpus_touched"])
            self.assertFalse(summary["test_half_touched"])
            self.assertTrue(summary["profile"]["zero_doc_leakage"])
            self.assertEqual(summary["profile"]["train_documents"], 6)

            inv = summary["invariants"]
            self.assertTrue(inv["i2_cross_level_error_verified"])
            self.assertTrue(inv["i5_reporting_only_ordering_default"])
            self.assertTrue(inv["i6_g06_default_off_verified"])
            self.assertEqual(inv["i6_active_fit_entries_when_gated"], 0)
            self.assertTrue(inv["i8_no_aggregate_metric"])
            self.assertTrue(inv["i9_local_only"])

            # Metrics: formal clearly closer than casual -> 100% win rate, AUROC 1.0, VF-09 100%
            rf = summary["register_fit_metrics"]
            self.assertEqual(rf["evaluated_pairs"], 6)
            self.assertEqual(rf["paired_formal_closer_count"], 6)
            self.assertAlmostEqual(rf["paired_formal_win_rate"], 1.0)
            self.assertAlmostEqual(rf["formal_vs_casual_auroc"], 1.0)
            self.assertLess(rf["formal_distance"]["mean"], rf["casual_distance"]["mean"])

            rerank = summary["vf09_rerank"]
            self.assertEqual(rerank["evaluated_proposals"], 6)
            self.assertEqual(rerank["formal_ranked_first_count"], 6)
            self.assertAlmostEqual(rerank["formal_ranked_first_rate"], 1.0)
            self.assertEqual(rerank["ordering_kind"], "default")

            # Counts-only summary.json: zero raw text and zero banned I8 keys
            summary_raw = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("FORMAL_TAG", summary_raw)
            self.assertNotIn("CASUAL_TAG", summary_raw)
            self.assertNotIn("proposed estimator", summary_raw)
            self._assert_no_banned_keys(summary)

    def _assert_no_banned_keys(self, obj: object) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                low = str(key).lower()
                for tok in BANNED_WORDS:
                    self.assertNotIn(tok, low, f"banned token {tok!r} in key {key!r}")
                self._assert_no_banned_keys(val)
        elif isinstance(obj, list):
            for item in obj:
                self._assert_no_banned_keys(item)


class TestStaticInvariants(unittest.TestCase):
    def test_zero_top_level_heavy_ml_imports(self) -> None:
        src_path = Path(pilot.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        forbidden = {"numpy", "torch", "transformers", "scipy", "sklearn"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, forbidden)

    def test_lint_no_aggregate_and_lint_levels_clean(self) -> None:
        src_path = Path(pilot.__file__)
        source = src_path.read_text(encoding="utf-8")
        self.assertEqual(lint_no_aggregate.findings(source, str(src_path)), [])
        self.assertEqual(list(lint_levels.findings(source, str(src_path))), [])

    def test_runtime_sys_modules_i9_isolation(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            f"import sys, {pilot.__name__}; "
            "heavy = {'torch', 'transformers', 'numpy'} & set(sys.modules); "
            "assert not heavy, f'I9 violation: {sorted(heavy)} imported into sys.modules'; "
            "print('I9_CLEAN')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("I9_CLEAN", proc.stdout)


class TestModernBertExtractAndAblation(unittest.TestCase):
    def _make_rewrites_and_hf_fixture(
        self, root: Path
    ) -> tuple[Path, Path, Path, Path, Path]:
        public_path, distill_dir, base_out = _make_synthetic_fixture(root)
        hf_dir = root / "output" / "hf_mock_model"
        hf_dir.mkdir(parents=True, exist_ok=True)
        (hf_dir / "config.json").write_text("{}", encoding="utf-8")

        modernbert_out = base_out / "modernbert"

        def fake_transport(req: urllib.request.Request) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
            prompt_text = body["messages"][-1]["content"]
            if "formal" in prompt_text.lower() or "academic" in prompt_text.lower():
                reply = (
                    "FORMAL_TAG: Consequently, the proposed estimator reduces "
                    "variance across held-out folds by 12 percent under fixed budgets."
                )
            else:
                reply = (
                    "CASUAL_TAG: Hey, we don't spend extra time and I think it's "
                    "basically cutting scatter by like 12 percent!"
                )
            return _FakeHTTPResponse({"choices": [{"message": {"content": reply}}]})

        pilot.run_generate(
            public_jsonl=public_path,
            distill_dir=distill_dir,
            out_dir=base_out,
            base_url="http://192.168.0.94:9292/v1",
            model="test-gemma-26b",
            count=6,
            seed=0,
            api_key="unit-test-secret",
            transport=fake_transport,
        )
        rewrites_path = base_out / "rewrites.jsonl"
        return public_path, distill_dir, rewrites_path, hf_dir, modernbert_out

    def test_extract_modernbert_and_ablate_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, distill_dir, rewrites_path, hf_dir, mb_out = (
                self._make_rewrites_and_hf_fixture(root)
            )

            # Mock ModernBERT scorer returning shuffled role/mark dicts to verify
            # deterministic 17-dim ordering (MODERNBERT_ROLE_NAMES + MODERNBERT_MARK_NAMES).
            def fake_mb_scorer(
                items: list[tuple[str, str]],
                *,
                hf_model_dir: Path,
                device: str,
                precision: str | None,
                operating_point: str,
            ) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
                per_key: dict[str, dict[str, object]] = {}
                for key, text in items:
                    is_casual = "CASUAL_TAG" in text
                    # Reversed insertion order on purpose to verify deterministic ordering
                    role_probs = {
                        r: (0.05 if i > 0 else 0.60)
                        for i, r in enumerate(reversed(MODERNBERT_ROLE_NAMES))
                    }
                    if is_casual:
                        role_probs = {
                            r: (0.60 if r == "other" else 0.05)
                            for r in reversed(MODERNBERT_ROLE_NAMES)
                        }
                    else:
                        role_probs = {
                            r: (0.60 if r == "report_finding_or_observation" else 0.05)
                            for r in reversed(MODERNBERT_ROLE_NAMES)
                        }
                    mark_probs = {
                        m: (0.10 if is_casual else 0.85)
                        for m in reversed(MODERNBERT_MARK_NAMES)
                    }
                    per_key[key] = {
                        "role_label": (
                            "other" if is_casual else "report_finding_or_observation"
                        ),
                        "role_confidence": 0.60,
                        "role_accepted": True,
                        "role_probs": role_probs,
                        "mark_probs": mark_probs,
                    }
                hw_meta = {
                    "model_version": "mock-modernbert-v1",
                    "operating_point": operating_point,
                    "device": device,
                    "precision": precision or "bf16",
                    "role_names": list(MODERNBERT_ROLE_NAMES),
                    "mark_names": list(MODERNBERT_MARK_NAMES),
                    "peak_vram_mb": 1234.5,
                    "load_s": 0.1,
                    "infer_s": 0.2,
                }
                return per_key, hw_meta

            # Mock BGE-M3 embedder: formal aligns with formal centroid, casual is far
            def fake_bge_embed(texts: list[str]) -> list[list[float]]:
                vecs: list[list[float]] = []
                for txt in texts:
                    if "FORMAL_TAG" in txt:
                        vecs.append([0.70, 0.70, 0.10, 0.10])
                    elif "CASUAL_TAG" in txt:
                        vecs.append([0.05, 0.05, 0.70, 0.70])
                    else:
                        vecs.append([0.55, 0.55, 0.45, 0.45])
                return vecs

            extracted = pilot.run_extract_modernbert(
                rewrites=rewrites_path,
                distill_dir=distill_dir,
                public_jsonl=public_path,
                hf_model_dir=hf_dir,
                device="cpu",
                out_dir=mb_out,
                modernbert_scorer=fake_mb_scorer,
                bge_embed_fn=fake_bge_embed,
            )

            features_path = mb_out / "ablation_features.json"
            self.assertTrue(features_path.is_file())
            self.assertEqual(stat.S_IMODE(features_path.stat().st_mode), 0o600)

            # Zero raw sentence text leaked into ablation_features.json
            feat_raw = features_path.read_text(encoding="utf-8")
            self.assertNotIn("FORMAL_TAG", feat_raw)
            self.assertNotIn("CASUAL_TAG", feat_raw)
            self.assertNotIn("proposed estimator", feat_raw)

            # Deterministic 17-dim role + mark ordering
            self.assertEqual(extracted["role_names"], list(MODERNBERT_ROLE_NAMES))
            self.assertEqual(extracted["mark_names"], list(MODERNBERT_MARK_NAMES))
            self.assertEqual(extracted["epistemic_dim"], 17)
            self.assertEqual(extracted["counts"]["train_documents"], 6)
            self.assertEqual(extracted["counts"]["train_sentences"], 24)
            self.assertEqual(extracted["counts"]["held_out_pairs"], 6)
            self.assertEqual(extracted["counts"]["held_out_sentences"], 18)

            # Verify exact ordering of 17-dim vector: index 5 is report_finding_or_observation,
            # index 8 is other, indices 9..16 are marks.
            ho0 = extracted["held_out"][0]
            formal_epi = ho0["epistemic"]["formal"]
            casual_epi = ho0["epistemic"]["casual"]
            self.assertEqual(len(formal_epi), 17)
            self.assertEqual(len(casual_epi), 17)
            report_idx = MODERNBERT_ROLE_NAMES.index("report_finding_or_observation")
            other_idx = MODERNBERT_ROLE_NAMES.index("other")
            self.assertAlmostEqual(formal_epi[report_idx], 0.60)
            self.assertAlmostEqual(casual_epi[other_idx], 0.60)
            self.assertAlmostEqual(formal_epi[9], 0.85)
            self.assertAlmostEqual(casual_epi[9], 0.10)

            # Run CPU ablation across all baselines + alpha sweeps
            ablation = pilot.run_ablate_register_features(
                rewrites=rewrites_path,
                distill_dir=distill_dir,
                public_jsonl=public_path,
                features=features_path,
                out_dir=mb_out,
            )

            summary_path = mb_out / "ablation_summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(summary_path.stat().st_mode), 0o600)

            summary_raw = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("FORMAL_TAG", summary_raw)
            self.assertNotIn("CASUAL_TAG", summary_raw)
            self.assertNotIn("proposed estimator", summary_raw)

            self.assertEqual(ablation["expert_count"], 0)
            self.assertEqual(ablation["cost_usd"], 0.0)
            self.assertFalse(ablation["g06_gate_passed"])
            self.assertTrue(ablation["offline"])
            self.assertFalse(ablation["private_corpus_touched"])
            self.assertFalse(ablation["test_half_touched"])
            self.assertTrue(ablation["split"]["zero_doc_leakage"])
            self.assertEqual(ablation["split"]["scaler_fit_split"], "train_only")
            self.assertEqual(ablation["style_feature_names"], list(STYLE_FEATURE_NAMES))

            # Verify all 4 baseline arms exist with expected dimensions
            expected_baselines = {
                "bge_m3_only": 4,
                "style_features_only": 10,
                "modernbert_epistemic_only": 17,
                "style_plus_modernbert_epistemic": 27,
            }
            for arm_name, expected_dim in expected_baselines.items():
                self.assertIn(arm_name, ablation["baselines"])
                arm = ablation["baselines"][arm_name]
                self.assertEqual(arm["dimension"], expected_dim)
                self.assertEqual(arm["evaluated_pairs"], 6)
                self.assertEqual(arm["vf09_rerank"]["ordering_kind"], "default")
                # Exact VF-04 / VF-09 parity
                self.assertEqual(
                    arm["paired_formal_closer_count"],
                    arm["vf09_rerank"]["formal_ranked_first_count"],
                )
                self.assertTrue(arm["invariants"]["i2_cross_level_error_verified"])
                self.assertTrue(arm["invariants"]["i6_g06_default_off_verified"])
                self.assertEqual(arm["invariants"]["i6_active_fit_entries_when_gated"], 0)

            # Verify both alpha sweeps across (0.10, 0.25, 0.50)
            for sweep_name, expected_dim in (
                ("bge_m3_plus_style_block_l2", 4 + 10),
                ("bge_m3_plus_style_and_modernbert_block_l2", 4 + 27),
            ):
                self.assertIn(sweep_name, ablation["alpha_sweeps"])
                sweep = ablation["alpha_sweeps"][sweep_name]
                for akey in ("0.1", "0.25", "0.5"):
                    self.assertIn(akey, sweep)
                    arm = sweep[akey]
                    self.assertEqual(arm["dimension"], expected_dim)
                    self.assertAlmostEqual(arm["paired_formal_win_rate"], 1.0)
                    self.assertAlmostEqual(arm["formal_vs_casual_auroc"], 1.0)
                    self.assertAlmostEqual(
                        arm["vf09_rerank"]["formal_ranked_first_rate"], 1.0
                    )
                    self.assertEqual(
                        arm["paired_formal_closer_count"],
                        arm["vf09_rerank"]["formal_ranked_first_count"],
                    )

            # Top-level invariants
            inv = ablation["invariants"]
            self.assertTrue(inv["i2_cross_level_error_verified"])
            self.assertTrue(inv["i4_signal_contracts_preserved"])
            self.assertTrue(inv["i5_reporting_only_ordering_default"])
            self.assertTrue(inv["i6_g06_default_off_verified"])
            self.assertEqual(inv["i6_active_fit_entries_when_gated"], 0)
            self.assertTrue(inv["i8_d197_no_aggregate_metric"])
            self.assertTrue(inv["i9_local_only"])

            # Zero BANNED_WORDS in any key
            self._assert_no_banned_keys(extracted)
            self._assert_no_banned_keys(ablation)

    def test_extract_modernbert_path_guards_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, distill_dir, rewrites_path, hf_dir, _mb_out = (
                self._make_rewrites_and_hf_fixture(root)
            )
            # Refuses overwriting rewrites_path.parent
            with self.assertRaises(ValueError):
                pilot.run_extract_modernbert(
                    rewrites=rewrites_path,
                    distill_dir=distill_dir,
                    public_jsonl=public_path,
                    hf_model_dir=hf_dir,
                    device="cpu",
                    out_dir=rewrites_path.parent,
                )
            # Refuses private token in out_dir
            with self.assertRaises(ValueError):
                pilot.run_extract_modernbert(
                    rewrites=rewrites_path,
                    distill_dir=distill_dir,
                    public_jsonl=public_path,
                    hf_model_dir=hf_dir,
                    device="cpu",
                    out_dir=root / "output" / "private_leak",
                )

    def test_cli_parser_supports_all_four_subcommands(self) -> None:
        parser = pilot._build_parser()
        a_gen = parser.parse_args(["generate", "--model", "m"])
        self.assertEqual(a_gen.command, "generate")
        a_sc = parser.parse_args(["score"])
        self.assertEqual(a_sc.command, "score")
        a_ext = parser.parse_args(["extract-modernbert", "--device", "cuda"])
        self.assertEqual(a_ext.command, "extract-modernbert")
        a_abl = parser.parse_args(["ablate-register-features"])
        self.assertEqual(a_abl.command, "ablate-register-features")

    def _assert_no_banned_keys(self, obj: object) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                low = str(key).lower()
                for tok in BANNED_WORDS:
                    self.assertNotIn(tok, low, f"banned token {tok!r} in key {key!r}")
                self._assert_no_banned_keys(val)
        elif isinstance(obj, list):
            for item in obj:
                self._assert_no_banned_keys(item)


if __name__ == "__main__":
    unittest.main()
