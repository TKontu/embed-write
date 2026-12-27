"""TDD unit tests for service/live_draft_pilot.py (R313/A778).

Covers:
- I9: zero top-level torch, transformers, or numpy imports.
- Public-only input guard, safe output path guard, read-only distill-r313 guard.
- Local-only gateway URL guard (refuses remote hosts, credentials, query/fragment).
- Deterministic train/held-out document split with zero document leakage.
- End-to-end Step A (`generate`) with fake LLMClient transport verifying AD-01..AD-08:
  - status == "draft", every block provenance == "machine" (I5, never mark_reviewed),
  - EX-02 zero self-doc exemplar leaks,
  - AD-04 unlinked sentence flagged,
  - AD-05 unmatched quantity flagged,
  - AD-08 overlays.enabled == True and severity-sorted open issues.
- End-to-end Step B (`verify`) with fake embedder and NLI verifying D-192 P3
  source_coverage counts and counts-only draft_pilot_summary.json (zero raw text,
  zero I8 banned keys/aggregate scores).
"""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from analysis.entailment import (
    EntailmentResult,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from service import live_draft_pilot as pilot

_BANNED_AGGREGATE_RE = re.compile(
    r"(aggregate|overall|combined|composite|total)_?score"
    r"|score_?(sum|total|mean|avg)|weighted_(sum|score)",
    re.I,
)


def _make_synthetic_dataset(root: Path, *, n_docs: int = 12) -> tuple[Path, Path]:
    """Create a small synthetic public-OOD dataset in a temp dir (zero private text)."""
    public_path = root / "public.jsonl"
    distill_dir = root / "distill-synth"
    distill_dir.mkdir(parents=True, exist_ok=True)

    moves = (
        "provide_background_or_context",
        "describe_method_or_procedure",
        "report_finding_or_observation",
        "explain_mechanism_or_cause",
    )
    sections = (
        ("sec-1", "Introduction"),
        ("sec-2", "Results"),
    )

    pub_lines: list[str] = []
    doc_lines: list[str] = []
    lab_lines: list[str] = []
    vec_lines: list[str] = []

    for d_idx in range(n_docs):
        doc_id = f"arxiv_cs__synth_{d_idx:03d}"
        for s_idx, (sec_id, heading) in enumerate(sections):
            frames: list[str] = []
            for m_idx, move in enumerate(moves):
                val = 10 + d_idx * 2 + s_idx + m_idx
                sent = (
                    f"Synthetic system {d_idx} in {heading.lower()} recorded "
                    f"{val} ms latency and {val + 5} % efficiency for {move.replace('_', ' ')}."
                )
                frames.append(sent)
                node_id = f"{doc_id}__{sec_id}__p0000__s{m_idx:04d}"
                doc_lines.append(json.dumps({"node_id": node_id, "document_id": doc_id}))
                lab_lines.append(
                    json.dumps(
                        {
                            "node_id": node_id,
                            "label": move,
                            "source": "llm_consensus",
                            "model_version": "synth-test",
                            "timestamp": 1700000000.0 + m_idx,
                        }
                    )
                )
                # 8-dim deterministic non-zero vector varying by doc and move
                vec = [0.1] * 8
                vec[m_idx % 8] = 1.0 + 0.05 * (d_idx + 1)
                vec[(m_idx + s_idx + 1) % 8] = 0.5 + 0.02 * (d_idx + 1)
                vec_lines.append(json.dumps({"node_id": node_id, "vector": vec}))

            pub_lines.append(
                json.dumps(
                    {
                        "doc": doc_id,
                        "section": sec_id,
                        "area": "arxiv_cs",
                        "use": "main",
                        "heading": heading,
                        "paragraphs": [{"text": " ".join(frames), "frame": frames}],
                        "stretch": [0, len(frames)],
                        "source": "arxiv",
                    }
                )
            )

    public_path.write_text("\n".join(pub_lines) + "\n", encoding="utf-8")
    (distill_dir / "documents.jsonl").write_text("\n".join(doc_lines) + "\n", encoding="utf-8")
    (distill_dir / "labels.jsonl").write_text("\n".join(lab_lines) + "\n", encoding="utf-8")
    (distill_dir / "vectors.jsonl").write_text("\n".join(vec_lines) + "\n", encoding="utf-8")
    return public_path, distill_dir


def _collect_all_keys(obj: object) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_collect_all_keys(item))
    return keys


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class LiveDraftPilotGuardTests(unittest.TestCase):
    def test_zero_top_level_ml_or_numpy_imports(self):
        src = Path(pilot.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"torch", "transformers", "numpy"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden, f"forbidden top-level import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, forbidden, f"forbidden top-level import: {node.module}")

    def test_public_input_path_guard(self):
        for bad in (
            "/work/embed-write/output/private/docs.jsonl",
            "/work/embed-write/output/test_half/public.jsonl",
            "/work/embed-write/corpus/raw.jsonl",
            "/work/embed-write/.env",
        ):
            with self.assertRaises(ValueError):
                pilot.validate_public_input_path(bad)
        ok = pilot.validate_public_input_path("/tmp/public_ood/public.jsonl")
        self.assertIsInstance(ok, Path)

    def test_safe_output_path_and_readonly_distill_guard(self):
        repo_root = Path(pilot.__file__).resolve().parent.parent
        with self.assertRaises(ValueError):
            pilot.validate_safe_output_path(repo_root / "docs" / "bad.json")
        with self.assertRaises(ValueError):
            pilot.validate_safe_output_path("/work/embed-write/output/distill-r313/drafts.jsonl")
        with self.assertRaises(ValueError):
            pilot.validate_safe_output_path("/work/embed-write/output/distill-r313")
        with self.assertRaises(ValueError):
            pilot.validate_safe_output_path("/tmp/private/out.json")
        # Output under repo output/ (not distill-r313) or temp dir is allowed
        ok_out = pilot.validate_safe_output_path(repo_root / "output" / "ad03-test-pilot")
        self.assertIsInstance(ok_out, Path)

    def test_local_gateway_url_guard(self):
        for ok in (
            "http://127.0.0.1:9292/v1",
            "http://localhost:9292/v1",
            "http://192.168.0.94:9292/v1",
        ):
            self.assertTrue(pilot.validate_gateway_url(ok).startswith("http://"))
        for bad in (
            "https://api.openai.com/v1",
            "https://8.8.8.8:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?foo=bar",
            "http://127.0.0.1:9292/v1#frag",
            "ftp://127.0.0.1:9292/v1",
            "http://[::ffff:127.0.0.1]:9292/v1",
        ):
            with self.assertRaises(ValueError):
                pilot.validate_gateway_url(bad)

    def test_deterministic_split_zero_leakage(self):
        docs = [f"doc_{i:02d}" for i in range(40)]
        tr1, ho1 = pilot.split_document_ids(docs, train_count=31, seed=0)
        tr2, ho2 = pilot.split_document_ids(list(reversed(docs)), train_count=31, seed=0)
        self.assertEqual(tr1, tr2)
        self.assertEqual(ho1, ho2)
        self.assertEqual(len(tr1), 31)
        self.assertEqual(len(ho1), 9)
        self.assertEqual(set(tr1) & set(ho1), set())
        self.assertEqual(set(tr1) | set(ho1), set(docs))


class LiveDraftPilotEndToEndTests(unittest.TestCase):
    def test_generate_and_verify_end_to_end_with_fakes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, distill_dir = _make_synthetic_dataset(root, n_docs=12)
            out_dir = root / "pilot_out"

            # Fake LLM transport: returns a sentence containing an unmatched quantity
            # (9999 ms) so AD-05 unmatched quantity flagging is exercised, while also
            # echoing a matched sentence.
            call_count = 0

            def fake_transport(request):
                nonlocal call_count
                call_count += 1
                body = json.loads(request.data.decode("utf-8"))
                user_msg = body["messages"][-1]["content"]
                # Extract first source item line content to ground the first sentence
                first_src = "Synthetic baseline recorded 10 ms latency."
                for line in user_msg.splitlines():
                    if line.startswith("- ["):
                        _, _, rest = line.partition("): ")
                        if rest:
                            first_src = rest
                            break
                content = (
                    f"{first_src} Additionally, an unverified spike of 9999 ms was noted."
                )
                payload = {"choices": [{"message": {"content": content}}]}
                return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

            gen_result = pilot.run_generate(
                public_path=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                model="fake-local-model",
                gateway_url="http://127.0.0.1:9292/v1",
                train_count=7,
                target_docs=3,
                min_support=5,
                pca_dims=4,
                seed=0,
                max_moves=2,
                transport=fake_transport,
            )

            self.assertGreater(call_count, 0)
            self.assertTrue(gen_result["all_drafts_status_draft"])
            self.assertTrue(gen_result["all_blocks_machine_provenance"])
            self.assertTrue(gen_result["zero_doc_leakage"])
            self.assertEqual(gen_result["exemplar_self_doc_leaks"], 0)
            self.assertEqual(gen_result["draft_count"], 3)

            drafts_path = out_dir / "drafts.jsonl"
            self.assertTrue(drafts_path.is_file())
            self.assertEqual(os.stat(drafts_path).st_mode & 0o777, 0o600)

            records = [
                json.loads(line)
                for line in drafts_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(records), 3)
            for rec in records:
                self.assertEqual(rec["status"], "draft")
                self.assertTrue(rec["all_blocks_machine_provenance"])
                self.assertEqual(rec["exemplar_self_doc_leaks"], 0)
                self.assertTrue(rec["editor_payload_checks"]["overlays_enabled"])
                self.assertTrue(rec["editor_payload_checks"]["issues_severity_sorted"])
                # AD-05 unmatched quantity (9999 ms) must be flagged
                self.assertGreater(rec["ad05_quantities"]["unmatched_count"], 0)
                self.assertGreater(rec["ad08_open_issues"]["by_severity"]["high"], 0)

            # Also verify AD-04 flags unlinked sentences when min_source_score excludes all items
            out_dir_unlinked = root / "pilot_out_unlinked"
            gen_unlinked = pilot.run_generate(
                public_path=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir_unlinked,
                model="fake-local-model",
                gateway_url="http://127.0.0.1:9292/v1",
                train_count=7,
                target_docs=1,
                min_support=5,
                pca_dims=4,
                seed=0,
                max_moves=1,
                min_source_score=2.0,  # lexical_score <= 1.0 -> 0 selected sources -> AD-04 unlinked
                transport=fake_transport,
            )
            self.assertGreater(gen_unlinked["aggregate"]["ad04_grounding"]["unlinked_count"], 0)

            # Now test Step B (`verify`) with fake embedder and fake NLI
            def fake_embed_texts(texts):
                vecs = []
                for t in texts:
                    low = t.lower()
                    # Simple deterministic 4-d embedding
                    v = [
                        1.0 if "latency" in low else 0.1,
                        1.0 if "efficiency" in low else 0.1,
                        1.0 if "9999" in low else 0.2,
                        0.3,
                    ]
                    vecs.append(v)
                return vecs

            def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
                if hypothesis in premise:
                    return EntailmentResult(
                        label=LABEL_ENTAILS,
                        entailment_prob=0.92,
                        neutral_prob=0.06,
                        contradiction_prob=0.02,
                    )
                return EntailmentResult(
                    label=LABEL_NEUTRAL,
                    entailment_prob=0.10,
                    neutral_prob=0.80,
                    contradiction_prob=0.10,
                )

            summary = pilot.run_verify(
                out_dir=out_dir,
                embed_texts_fn=fake_embed_texts,
                entailment_fn=fake_nli,
            )

            summary_path = out_dir / "draft_pilot_summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(os.stat(summary_path).st_mode & 0o777, 0o600)

            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(
                loaded["basis"],
                "LLM-built / public-OOD provisional (no expert judgment, not a G-02 or G-05 gate verdict)",
            )
            self.assertEqual(loaded["expert_count"], 0)
            self.assertEqual(loaded["cost_usd"], 0.0)
            self.assertFalse(loaded["g02_gate_passed"])
            self.assertFalse(loaded["g05_gate_passed"])
            self.assertTrue(loaded["all_drafts_status_draft"])
            self.assertTrue(loaded["all_blocks_machine_provenance"])
            self.assertTrue(loaded["zero_doc_leakage"])
            self.assertEqual(loaded["exemplar_self_doc_leaks"], 0)

            # D-192 P3 source coverage counts must be populated
            sc_agg = loaded["source_coverage_aggregate"]
            self.assertGreater(sc_agg["total_facts"], 0)
            self.assertEqual(
                sc_agg["addressed_count"] + sc_agg["partial_count"] + sc_agg["unaddressed_count"],
                sc_agg["total_facts"],
            )
            self.assertGreater(sc_agg["addressed_count"], 0)

            # Counts-only check: zero raw draft or source text in summary JSON
            raw_json = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("Synthetic system", raw_json)
            self.assertNotIn("9999 ms", raw_json)
            self.assertNotIn("unverified spike", raw_json)

            # I8 check: zero banned aggregate score keys
            for key in _collect_all_keys(loaded):
                self.assertIsNone(
                    _BANNED_AGGREGATE_RE.search(key),
                    f"banned aggregate key found in summary: {key!r}",
                )

    def test_cli_source_scorer_default_and_embedding_mode(self):
        parser = pilot._build_arg_parser()
        default_args = parser.parse_args(["generate", "--model", "fake-model"])
        self.assertEqual(default_args.source_scorer, "lexical")
        emb_args = parser.parse_args(
            ["generate", "--model", "fake-model", "--source-scorer", "embedding"]
        )
        self.assertEqual(emb_args.source_scorer, "embedding")
        with self.assertRaises(SystemExit):
            parser.parse_args(
                ["generate", "--model", "fake-model", "--source-scorer", "invalid"]
            )

    def test_embedding_source_scorer_end_to_end_with_preembedded_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, distill_dir = _make_synthetic_dataset(root, n_docs=12)
            out_dir = root / "pilot_out_emb"

            def fake_embed_texts(texts):
                vecs = []
                for t in texts:
                    low = t.lower()
                    vecs.append(
                        [
                            1.0 if ("background" in low or "introduction" in low) else 0.1,
                            1.0 if ("method" in low or "procedure" in low) else 0.1,
                            1.0 if ("finding" in low or "results" in low) else 0.1,
                            1.0 if ("mechanism" in low or "latency" in low) else 0.2,
                        ]
                    )
                return vecs

            embed_summary = pilot.run_embed_sources(
                public_path=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                train_count=7,
                target_docs=2,
                min_support=5,
                pca_dims=4,
                seed=0,
                max_moves=2,
                embed_texts_fn=fake_embed_texts,
            )
            vec_path = out_dir / "source_vectors.json"
            self.assertTrue(vec_path.is_file())
            self.assertEqual(os.stat(vec_path).st_mode & 0o777, 0o600)
            self.assertGreater(embed_summary["query_count"], 0)
            self.assertGreater(embed_summary["item_count"], 0)
            self.assertEqual(embed_summary["vector_dim"], 4)
            # Zero raw text in source_vectors.json
            self.assertNotIn("Synthetic system", vec_path.read_text(encoding="utf-8"))

            def fake_transport(request):
                body = json.loads(request.data.decode("utf-8"))
                user_msg = body["messages"][-1]["content"]
                first_src = "Synthetic baseline recorded 10 ms latency."
                for line in user_msg.splitlines():
                    if line.startswith("- ["):
                        _, _, rest = line.partition("): ")
                        if rest:
                            first_src = rest
                            break
                payload = {"choices": [{"message": {"content": first_src}}]}
                return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

            # Auto-loads source_vectors.json from out_dir when source_scorer="embedding"
            manifest = pilot.run_generate(
                public_path=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                model="fake-local-model",
                gateway_url="http://127.0.0.1:9292/v1",
                train_count=7,
                target_docs=2,
                min_support=5,
                pca_dims=4,
                seed=0,
                max_moves=2,
                source_scorer="embedding",
                transport=fake_transport,
            )
            self.assertEqual(manifest["source_scorer"], "embedding")
            self.assertTrue(manifest["all_drafts_status_draft"])
            self.assertTrue(manifest["all_blocks_machine_provenance"])
            self.assertTrue(manifest["zero_doc_leakage"])
            self.assertEqual(manifest["exemplar_self_doc_leaks"], 0)

            def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
                if hypothesis in premise:
                    return EntailmentResult(
                        label=LABEL_ENTAILS,
                        entailment_prob=0.95,
                        neutral_prob=0.04,
                        contradiction_prob=0.01,
                    )
                return EntailmentResult(
                    label=LABEL_NEUTRAL,
                    entailment_prob=0.10,
                    neutral_prob=0.80,
                    contradiction_prob=0.10,
                )

            summary = pilot.run_verify(
                out_dir=out_dir,
                embed_texts_fn=fake_embed_texts,
                entailment_fn=fake_nli,
            )
            self.assertEqual(summary["source_scorer"], "embedding")
            self.assertFalse(summary["stage2_wired_in_ui"])
            self.assertTrue(summary["all_drafts_status_draft"])
            self.assertTrue(summary["all_blocks_machine_provenance"])
            raw_summary = (out_dir / "draft_pilot_summary.json").read_text(encoding="utf-8")
            self.assertNotIn("Synthetic system", raw_summary)
            for key in _collect_all_keys(summary):
                self.assertIsNone(
                    _BANNED_AGGREGATE_RE.search(key),
                    f"banned aggregate key found in summary: {key!r}",
                )

    def test_cli_coverage_penalty_default_and_override(self):
        parser = pilot._build_arg_parser()
        default_args = parser.parse_args(["generate", "--model", "fake-model"])
        self.assertEqual(default_args.coverage_penalty, 0.0)
        cov_args = parser.parse_args(
            [
                "generate",
                "--model",
                "fake-model",
                "--source-scorer",
                "embedding",
                "--coverage-penalty",
                "0.35",
            ]
        )
        self.assertAlmostEqual(cov_args.coverage_penalty, 0.35)

    def test_coverage_penalty_threaded_in_generate_and_recorded_in_manifest_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_path, distill_dir = _make_synthetic_dataset(root, n_docs=12)
            out_dir = root / "pilot_out_cov"

            def fake_transport(request):
                body = json.loads(request.data.decode("utf-8"))
                user_msg = body["messages"][-1]["content"]
                first_src = "Synthetic baseline recorded 10 ms latency."
                for line in user_msg.splitlines():
                    if line.startswith("- ["):
                        _, _, rest = line.partition("): ")
                        if rest:
                            first_src = rest
                            break
                payload = {"choices": [{"message": {"content": first_src}}]}
                return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

            manifest = pilot.run_generate(
                public_path=public_path,
                distill_dir=distill_dir,
                out_dir=out_dir,
                model="fake-local-model",
                gateway_url="http://127.0.0.1:9292/v1",
                train_count=7,
                target_docs=2,
                min_support=5,
                pca_dims=4,
                seed=0,
                max_moves=2,
                k_sources=2,
                coverage_penalty=0.35,
                transport=fake_transport,
            )
            self.assertAlmostEqual(manifest["coverage_penalty"], 0.35)
            self.assertTrue(manifest["all_drafts_status_draft"])
            self.assertTrue(manifest["all_blocks_machine_provenance"])
            self.assertIn("ad02_source_selection", manifest["aggregate"])
            self.assertGreater(
                manifest["aggregate"]["ad02_source_selection"]["unique_selected_count"], 0
            )

            def fake_embed_texts(texts):
                return [[1.0, 0.1, 0.2, 0.3] for _ in texts]

            def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
                return EntailmentResult(
                    label=LABEL_ENTAILS if hypothesis in premise else LABEL_NEUTRAL,
                    entailment_prob=0.9 if hypothesis in premise else 0.1,
                    neutral_prob=0.05 if hypothesis in premise else 0.8,
                    contradiction_prob=0.05 if hypothesis in premise else 0.1,
                )

            summary = pilot.run_verify(
                out_dir=out_dir,
                embed_texts_fn=fake_embed_texts,
                entailment_fn=fake_nli,
            )
            self.assertAlmostEqual(summary["coverage_penalty"], 0.35)
            self.assertFalse(summary["stage2_wired_in_ui"])
            self.assertTrue(summary["all_drafts_status_draft"])
            self.assertTrue(summary["all_blocks_machine_provenance"])
            raw_summary = (out_dir / "draft_pilot_summary.json").read_text(encoding="utf-8")
            self.assertNotIn("Synthetic system", raw_summary)
            for key in _collect_all_keys(summary):
                self.assertIsNone(
                    _BANNED_AGGREGATE_RE.search(key),
                    f"banned aggregate key found in summary: {key!r}",
                )


class ModernBertMoveFidelityTests(unittest.TestCase):
    def test_runtime_i9_sys_modules_isolation(self):
        code = (
            "import sys, service.live_draft_pilot; "
            "bad = [m for m in ('torch', 'transformers', 'numpy') if m in sys.modules]; "
            "assert not bad, f'I9 violation: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"I9 subprocess check failed: stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )

    def test_cli_score_modernbert_moves_defaults_and_arms_parsing(self):
        parser = pilot._build_arg_parser()
        args = parser.parse_args(["score-modernbert-moves"])
        self.assertEqual(args.command, "score-modernbert-moves")
        self.assertAlmostEqual(args.cautious_tau, 0.7302)
        self.assertEqual(args.device, "cuda")
        self.assertTrue(args.hf_model_dir.endswith("hf-rhetorical-moves-v1"))
        self.assertTrue(args.out.endswith("ad03-draft-pilot-r313-modernbert"))
        self.assertEqual(len(args.arms), 3)

        parsed = pilot.parse_arm_specs(
            ["lexical=/tmp/arm_lex", "embedding=/tmp/arm_emb", "coverage=/tmp/arm_cov"]
        )
        self.assertEqual([name for name, _ in parsed], ["lexical", "embedding", "coverage"])
        with self.assertRaises(ValueError):
            pilot.parse_arm_specs(["no_equals_sign"])
        with self.assertRaises(ValueError):
            pilot.parse_arm_specs(["dup=/tmp/a", "dup=/tmp/b"])
        with self.assertRaises(ValueError):
            pilot.parse_arm_specs(["=/tmp/a"])

    def test_score_modernbert_moves_fail_closed_path_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok_arm = root / "arm_ok"
            ok_arm.mkdir()
            (ok_arm / "drafts.jsonl").write_text("", encoding="utf-8")
            repo_root = Path(pilot.__file__).resolve().parent.parent

            # Private / test_half arm input path refused
            with self.assertRaises(ValueError):
                pilot.run_score_modernbert_moves(
                    arms=[("lexical", Path("/tmp/test_half/arm"))],
                    out_dir=root / "out",
                    scorer_fn=lambda sec, sents: {},
                )
            # Private hf_model_dir refused
            with self.assertRaises(ValueError):
                pilot.run_score_modernbert_moves(
                    arms=[("lexical", ok_arm)],
                    hf_model_dir=Path("/tmp/private/hf-model"),
                    out_dir=root / "out",
                    scorer_fn=lambda sec, sents: {},
                )
            # Tracked repo output path refused
            with self.assertRaises(ValueError):
                pilot.run_score_modernbert_moves(
                    arms=[("lexical", ok_arm)],
                    out_dir=repo_root / "docs" / "bad_out",
                    scorer_fn=lambda sec, sents: {},
                )
            # Read-only distill-r313 output path refused
            with self.assertRaises(ValueError):
                pilot.run_score_modernbert_moves(
                    arms=[("lexical", ok_arm)],
                    out_dir=Path("/work/embed-write/output/distill-r313/sub"),
                    scorer_fn=lambda sec, sents: {},
                )

    def test_score_modernbert_moves_end_to_end_with_stub_scorer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "mb_out"

            def _write_arm(arm_name: str, sentences: list[dict[str, str]]) -> Path:
                arm_dir = root / f"arm_{arm_name}"
                arm_dir.mkdir(parents=True, exist_ok=True)
                rec = {
                    "document_id": "arxiv_stat__synth_001",
                    "status": "draft",
                    "all_blocks_machine_provenance": True,
                    "planned_moves": 4,
                    "generated_moves": 4,
                    "generated_sentence_count": len(sentences),
                    "draft_sentences": sentences,
                }
                (arm_dir / "drafts.jsonl").write_text(
                    json.dumps(rec) + "\n", encoding="utf-8"
                )
                return arm_dir

            lex_dir = _write_arm(
                "lexical",
                [
                    {
                        "node_id": "lex_s0",
                        "section_id": "Introduction",
                        "move": "provide_background_or_context",
                        "text": "UNIQUE_PROSE_LEX_0 prior studies established the baseline.",
                    },
                    {
                        "node_id": "lex_s1",
                        "section_id": "Results",
                        "move": "report_finding_or_observation",
                        "text": "UNIQUE_PROSE_LEX_1 latency decreased by 12 ms.",
                    },
                ],
            )
            emb_dir = _write_arm(
                "embedding",
                [
                    {
                        "node_id": "emb_s0",
                        "section_id": "Introduction",
                        "move": "provide_background_or_context",
                        "text": "UNIQUE_PROSE_EMB_0 prior studies established the baseline.",
                    },
                    {
                        "node_id": "emb_s1",
                        "section_id": "Results",
                        "move": "report_finding_or_observation",
                        "text": "UNIQUE_PROSE_EMB_1 latency decreased by 15 ms.",
                    },
                ],
            )
            cov_dir = _write_arm(
                "coverage",
                [
                    {
                        "node_id": "cov_s0",
                        "section_id": "Introduction",
                        "move": "provide_background_or_context",
                        "text": "UNIQUE_PROSE_COV_0 prior studies established the baseline.",
                    },
                    {
                        "node_id": "cov_s1",
                        "section_id": "Results",
                        "move": "report_finding_or_observation",
                        "text": "UNIQUE_PROSE_COV_1 latency decreased by 18 ms.",
                    },
                ],
            )

            # Deterministic stub predictions by node_id:
            # lexical: 1/2 matched (lex_s0 wrong conf=0.60 < tau, lex_s1 right conf=0.80 >= tau)
            #   -> unfiltered 0.50, cautious cov 0.50 (1/2), accepted match 1.00 (1/1)
            # embedding: 2/2 matched (emb_s0 conf=0.85 >= tau, emb_s1 conf=0.70 < tau)
            #   -> unfiltered 1.00, cautious cov 0.50 (1/2), accepted match 1.00 (1/1)
            # coverage: 1/2 matched (cov_s0 right conf=0.90 >= tau, cov_s1 wrong conf=0.75 >= tau)
            #   -> unfiltered 0.50, cautious cov 1.00 (2/2), accepted match 0.50 (1/2)
            def _marks(cites: bool, quant: bool, concl: bool) -> dict[str, dict[str, object]]:
                base = {
                    m: {"p": 0.1, "positive": False, "threshold": 0.5}
                    for m in pilot.D194_KEPT_MARKS
                }
                base["cites_source"] = {"p": 0.9 if cites else 0.1, "positive": cites, "threshold": 0.425}
                base["quantified"] = {"p": 0.85 if quant else 0.1, "positive": quant, "threshold": 0.4}
                base["states_own_conclusion"] = {"p": 0.7 if concl else 0.1, "positive": concl, "threshold": 0.5}
                return base

            pred_table = {
                "lex_s0": {
                    "role_label": "describe_method_or_procedure",
                    "role_confidence": 0.60,
                    "role_probs": {
                        "describe_method_or_procedure": 0.60,
                        "provide_background_or_context": 0.30,
                    },
                    "marks": _marks(True, False, False),
                },
                "lex_s1": {
                    "role_label": "report_finding_or_observation",
                    "role_confidence": 0.80,
                    "role_probs": {"report_finding_or_observation": 0.80},
                    "marks": _marks(False, True, True),
                },
                "emb_s0": {
                    "role_label": "provide_background_or_context",
                    "role_confidence": 0.85,
                    "role_probs": {"provide_background_or_context": 0.85},
                    "marks": _marks(True, False, False),
                },
                "emb_s1": {
                    "role_label": "report_finding_or_observation",
                    "role_confidence": 0.70,
                    "role_probs": {"report_finding_or_observation": 0.70},
                    "marks": _marks(False, True, False),
                },
                "cov_s0": {
                    "role_label": "provide_background_or_context",
                    "role_confidence": 0.90,
                    "role_probs": {"provide_background_or_context": 0.90},
                    "marks": _marks(True, False, False),
                },
                "cov_s1": {
                    "role_label": "explain_mechanism_or_cause",
                    "role_confidence": 0.75,
                    "role_probs": {
                        "explain_mechanism_or_cause": 0.75,
                        "report_finding_or_observation": 0.20,
                    },
                    "marks": _marks(True, True, True),
                },
            }

            grouped_calls: list[tuple[str, list[str]]] = []

            def stub_scorer(section_id, sentences):
                grouped_calls.append((section_id, [s["node_id"] for s in sentences]))
                return {s["node_id"]: pred_table[s["node_id"]] for s in sentences}

            summary = pilot.run_score_modernbert_moves(
                arms=[("lexical", lex_dir), ("embedding", emb_dir), ("coverage", cov_dir)],
                out_dir=out_dir,
                cautious_tau=0.7302,
                lease_id="test-lease-123",
                scorer_fn=stub_scorer,
            )

            # Verify section_id grouping (2 sections * 3 arms = 6 grouped calls)
            self.assertEqual(len(grouped_calls), 6)
            self.assertEqual(grouped_calls[0], ("Introduction", ["lex_s0"]))
            self.assertEqual(grouped_calls[1], ("Results", ["lex_s1"]))

            # Verify lexical metrics
            lex = summary["arms"]["lexical"]
            self.assertEqual(lex["unfiltered"]["sentence_count"], 2)
            self.assertEqual(lex["unfiltered"]["matched_count"], 1)
            self.assertAlmostEqual(lex["unfiltered"]["match_rate"], 0.5)
            self.assertAlmostEqual(lex["unfiltered"]["mean_planned_move_prob"], 0.55)
            self.assertEqual(lex["cautious"]["confident_count"], 1)
            self.assertAlmostEqual(lex["cautious"]["coverage_rate"], 0.5)
            self.assertEqual(lex["cautious"]["confident_matched_count"], 1)
            self.assertAlmostEqual(lex["cautious"]["accepted_match_rate"], 1.0)
            self.assertEqual(
                lex["confusion_matrix"]["provide_background_or_context"]["describe_method_or_procedure"],
                1,
            )
            self.assertEqual(lex["epistemic_marks"]["cites_source"]["active_count"], 1)
            self.assertEqual(lex["epistemic_marks"]["quantified"]["active_count"], 1)
            self.assertEqual(lex["epistemic_marks"]["states_own_conclusion"]["active_count"], 1)

            # Verify embedding metrics
            emb = summary["arms"]["embedding"]
            self.assertEqual(emb["unfiltered"]["matched_count"], 2)
            self.assertAlmostEqual(emb["unfiltered"]["match_rate"], 1.0)
            self.assertEqual(emb["cautious"]["confident_count"], 1)
            self.assertAlmostEqual(emb["cautious"]["accepted_match_rate"], 1.0)

            # Verify coverage metrics
            cov = summary["arms"]["coverage"]
            self.assertEqual(cov["unfiltered"]["matched_count"], 1)
            self.assertEqual(cov["cautious"]["confident_count"], 2)
            self.assertAlmostEqual(cov["cautious"]["coverage_rate"], 1.0)
            self.assertEqual(cov["cautious"]["confident_matched_count"], 1)
            self.assertAlmostEqual(cov["cautious"]["accepted_match_rate"], 0.5)
            self.assertEqual(cov["epistemic_marks"]["cites_source"]["active_count"], 2)

            # Verify cross-arm deltas
            deltas = summary["cross_arm_deltas"]
            self.assertAlmostEqual(deltas["embedding_minus_lexical"]["match_rate_delta"], 0.5)
            self.assertAlmostEqual(deltas["coverage_minus_embedding"]["match_rate_delta"], -0.5)
            self.assertAlmostEqual(deltas["coverage_minus_lexical"]["coverage_rate_delta"], 0.5)
            self.assertAlmostEqual(deltas["coverage_minus_lexical"]["accepted_match_rate_delta"], -0.5)

            # Verify invariants I5 / I6 / I8 / D-197
            self.assertTrue(summary["all_drafts_status_draft"])
            self.assertTrue(summary["all_blocks_machine_provenance"])
            self.assertFalse(summary["stage2_wired_in_ui"])
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertEqual(summary["gq_lease_id"], "test-lease-123")
            self.assertTrue(summary["invariants"]["I5_all_drafts_status_draft"])
            self.assertTrue(summary["invariants"]["I5_all_blocks_machine_provenance"])
            self.assertFalse(summary["invariants"]["I6_stage2_wired_in_ui"])

            # Verify atomic 0o600 zero-prose output and zero banned aggregate/directive terms
            out_file = out_dir / "move_fidelity_summary.json"
            self.assertTrue(out_file.is_file())
            self.assertEqual(os.stat(out_file).st_mode & 0o777, 0o600)
            raw = out_file.read_text(encoding="utf-8")
            self.assertNotIn("UNIQUE_PROSE_", raw)
            for banned_term in ("filler", "fluff", "cuttable", "rewrite"):
                self.assertNotIn(banned_term, raw.lower())
            for key in _collect_all_keys(json.loads(raw)):
                self.assertIsNone(
                    _BANNED_AGGREGATE_RE.search(key),
                    f"banned aggregate key found in move_fidelity_summary: {key!r}",
                )


if __name__ == "__main__":
    unittest.main()
