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
import tempfile
import unittest
import urllib.request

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


if __name__ == "__main__":
    unittest.main()
