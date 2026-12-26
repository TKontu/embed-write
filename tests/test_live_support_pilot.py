"""Tests for analysis.live_support_pilot (R313/A775, G-07 / SP-01..SP-05)."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from analysis.numbers import check_consistency
from analysis.signal_gates import default_flags
from scripts import lint_levels, lint_no_aggregate


def _make_unit_vector(dim: int, hot_index: int, secondary_index: int | None = None) -> list[float]:
    vec = [0.01] * dim
    vec[hot_index % dim] = 1.0
    if secondary_index is not None:
        vec[secondary_index % dim] = 0.5
    norm = sum(x * x for x in vec) ** 0.5
    return [round(x / norm, 6) for x in vec]


def _write_synthetic_distill_fixture(
    root: Path,
    *,
    num_docs: int = 12,
    dim: int = 16,
) -> tuple[Path, Path, list[str]]:
    """Create a synthetic public-OOD fixture under an output/ directory."""
    distill_dir = root / "output" / "distill-synth"
    distill_dir.mkdir(parents=True, exist_ok=True)
    public_jsonl = root / "output" / "public-synth.jsonl"

    docs_rows: list[dict] = []
    labels_rows: list[dict] = []
    vectors_rows: list[dict] = []
    public_rows: list[dict] = []
    all_raw_texts: list[str] = []

    areas = ("arxiv_cs", "arxiv_physics", "gutenberg_essays_humanities", "gutenberg_social_treatises")
    for d in range(num_docs):
        area = areas[d % len(areas)]
        doc_id = f"{area}__doc{d:03d}"
        section_id = "sec-1"
        sents = [
            f"Doc{d:03d} background context introduces baseline protocol ALPHA_{d}.",
            f"Doc{d:03d} measured throughput reached {10 + d * 3}.5% across {20 + d} trials.",
            f"Doc{d:03d} mechanism explains why thermal resistance rose by {4 + d} km.",
            f"Doc{d:03d} recommends adopting calibration interval {5 + d} days for sensor array.",
            f"Doc{d:03d} observation records stable voltage at {12 + d} EUR equivalent unit.",
            f"Doc{d:03d} caveat notes sample size remained {30 + d} units for group.",
        ]
        roles = [
            "provide_background_or_context",
            "report_finding_or_observation",
            "explain_mechanism_or_cause",
            "propose_or_recommend",
            "describe_method_or_procedure",
            "state_limitation_or_caveat",
        ]
        all_raw_texts.extend(sents)
        public_rows.append(
            {
                "doc": doc_id,
                "section": section_id,
                "area": area,
                "use": "main",
                "source": "arxiv" if area.startswith("arxiv") else "gutenberg",
                "paragraphs": [{"frame": sents}],
            }
        )
        for s_idx, (text, role) in enumerate(zip(sents, roles)):
            node_id = f"{doc_id}__{section_id}__p0000__s{s_idx:04d}"
            docs_rows.append({"node_id": node_id, "document_id": doc_id})
            labels_rows.append(
                {
                    "node_id": node_id,
                    "label": role,
                    "source": "llm_consensus",
                    "model_version": "synth-test-bundle:0000",
                    "timestamp": 1798190430.0,
                }
            )
            hot = (d + 7) % dim if s_idx == 5 else d % dim
            sec = None if s_idx == 5 else (d + s_idx) % dim
            vectors_rows.append(
                {
                    "node_id": node_id,
                    "vector": _make_unit_vector(dim, hot, sec),
                }
            )

    with (distill_dir / "documents.jsonl").open("w", encoding="utf-8") as fh:
        for row in docs_rows:
            fh.write(json.dumps(row) + "\n")
    with (distill_dir / "labels.jsonl").open("w", encoding="utf-8") as fh:
        for row in labels_rows:
            fh.write(json.dumps(row) + "\n")
    with (distill_dir / "vectors.jsonl").open("w", encoding="utf-8") as fh:
        for row in vectors_rows:
            fh.write(json.dumps(row) + "\n")
    with public_jsonl.open("w", encoding="utf-8") as fh:
        for row in public_rows:
            fh.write(json.dumps(row) + "\n")

    return distill_dir, public_jsonl, all_raw_texts


class _FakeHTTPResponse:
    def __init__(self, body: bytes):
        self._buf = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._buf.close()
        return False


def _make_mock_transport(*, malformed_every: int = 0):
    call_count = {"n": 0}

    def _transport(request):
        call_count["n"] += 1
        payload = json.loads(request.data.decode("utf-8"))
        prompt = payload["messages"][0]["content"]

        # Paraphrase generation request vs entailment request
        if "Rewrite the following sentence" in prompt:
            marker = "Sentence:\n"
            sent = prompt.split(marker, 1)[1].strip()
            content = f"According to the reported evidence, {sent}"
        elif malformed_every and (call_count["n"] % malformed_every == 0):
            content = "NOT VALID JSON AT ALL"
        else:
            ev_part = prompt.split("Evidence:\n", 1)[1].split("\n\nClaim:\n", 1)[0].strip()
            cl_part = prompt.split("\n\nClaim:\n", 1)[1].strip()
            if cl_part.startswith("According to the reported evidence,"):
                verdict = {
                    "label": "entails",
                    "entailment_prob": 0.92,
                    "neutral_prob": 0.06,
                    "contradiction_prob": 0.02,
                    "rationale": "Claim faithfully restates evidence.",
                }
            elif not check_consistency(cl_part, (ev_part,)).ok and ev_part[:20] == cl_part[:20]:
                verdict = {
                    "label": "contradicts",
                    "entailment_prob": 0.04,
                    "neutral_prob": 0.06,
                    "contradiction_prob": 0.90,
                    "rationale": "Numeric value conflicts with evidence.",
                }
            else:
                verdict = {
                    "label": "neutral",
                    "entailment_prob": 0.08,
                    "neutral_prob": 0.87,
                    "contradiction_prob": 0.05,
                    "rationale": "Evidence is from an unrelated topic.",
                }
            content = json.dumps(verdict)

        body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
        return _FakeHTTPResponse(body)

    return _transport


class TestLiveSupportPilotGuards(unittest.TestCase):
    def test_zero_top_level_ml_imports_invariant_i9(self):
        from analysis import live_support_pilot

        src_path = Path(live_support_pilot.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        forbidden = {"torch", "transformers", "numpy", "onnxruntime", "scipy", "sklearn", "lmdb"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_lint_levels_and_lint_no_aggregate_clean(self):
        from analysis import live_support_pilot

        src_path = Path(live_support_pilot.__file__).resolve()
        source = src_path.read_text(encoding="utf-8")
        self.assertEqual(list(lint_levels.findings(source, str(src_path))), [])
        self.assertEqual(lint_no_aggregate.findings(source, str(src_path)), [])

    def test_validate_gateway_url_local_only(self):
        from analysis.live_support_pilot import validate_gateway_url

        self.assertEqual(validate_gateway_url("http://127.0.0.1:9292/v1/"), "http://127.0.0.1:9292/v1")
        self.assertEqual(validate_gateway_url("http://localhost:9292/v1"), "http://localhost:9292/v1")
        self.assertEqual(validate_gateway_url("http://192.168.0.94:9292/v1"), "http://192.168.0.94:9292/v1")
        self.assertEqual(validate_gateway_url("http://10.0.0.12:8000/v1"), "http://10.0.0.12:8000/v1")
        self.assertEqual(validate_gateway_url("http://[::1]:9292/v1"), "http://[::1]:9292/v1")

        for bad in (
            "",
            "https://api.openai.com/v1",
            "http://8.8.8.8:9292/v1",
            "http://user:pass@127.0.0.1:9292/v1",
            "http://127.0.0.1:9292/v1?foo=bar",
            "http://127.0.0.1:9292/v1#frag",
            "file:///etc/passwd",
            "http://[::ffff:127.0.0.1]:9292/v1",
        ):
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad!r}"):
                validate_gateway_url(bad)

    def test_safe_path_guards_and_atomic_0600_write(self):
        from analysis.live_support_pilot import (
            validate_distill_dir,
            validate_safe_out_dir,
            write_json_atomic,
        )

        repo_root = Path(__file__).resolve().parent.parent
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "docs" / "should-not-write")
        with self.assertRaises(ValueError):
            validate_safe_out_dir(repo_root / "experiments" / "results")
        with self.assertRaises(ValueError):
            validate_safe_out_dir("/tmp/private_corpus_out")
        with self.assertRaises(ValueError):
            validate_distill_dir(repo_root / "analysis")

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "summary.json"
            digest = write_json_atomic(out_file, {"ok": True, "count": 3})
            self.assertEqual(len(digest), 64)
            mode = stat.S_IMODE(os.stat(out_file).st_mode)
            self.assertEqual(mode, 0o600)
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8")), {"count": 3, "ok": True})


class TestDeterministicPerturbationAndMetrics(unittest.TestCase):
    def test_perturb_quantity_deterministic_breaks_sp04_consistency(self):
        from analysis.live_support_pilot import perturb_quantity_deterministic

        samples = (
            "The system achieved 84.5% accuracy over 120 runs.",
            "Budget increased by $2.5 million in 2024.",
            "Thermal drift remained below 0.14 mm across 4 cycles.",
            "Latency was measured at 0% error.",
        )
        for text in samples:
            p1 = perturb_quantity_deterministic(text)
            p2 = perturb_quantity_deterministic(text)
            self.assertIsNotNone(p1)
            self.assertEqual(p1, p2)
            self.assertNotEqual(p1, text)
            report = check_consistency(p1, (text,))
            self.assertFalse(report.ok, msg=f"SP-04 should flag mismatch for {p1!r} vs {text!r}")

        self.assertIsNone(perturb_quantity_deterministic("No numeric quantities appear here."))

    def test_auroc_and_f1_metrics(self):
        from analysis.live_support_pilot import compute_auroc, compute_binary_f1

        self.assertAlmostEqual(compute_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(compute_auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)
        self.assertAlmostEqual(compute_auroc([1, 0], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(compute_binary_f1([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)
        self.assertAlmostEqual(compute_binary_f1([1, 1, 0, 0], [0, 0, 1, 1]), 0.0)


class TestEndToEndPilotSynthetic(unittest.TestCase):
    def test_retrieve_and_run_llm_end_to_end_with_mock_transport(self):
        from analysis.live_support_pilot import run_full_pilot

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, all_raw_texts = _write_synthetic_distill_fixture(
                tmp_path, num_docs=12, dim=16
            )
            out_dir = tmp_path / "output" / "g07-pilot-synth"

            summary = run_full_pilot(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                model="synth-gemma-26b",
                base_url="http://127.0.0.1:9292/v1",
                max_claims=12,
                top_k=5,
                pairs_per_condition=4,
                seed=42,
                transport=_make_mock_transport(),
            )

            # Basis & non-gate metadata
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])
            self.assertIn("LLM-built", summary["basis"])

            # Fast-layer retrieval metrics
            ret = summary["retrieval"]
            self.assertEqual(ret["sampled_claims"], 12)
            self.assertEqual(ret["sampled_claims_with_quantities"], 12)
            self.assertEqual(ret["top_k"], 5)
            self.assertEqual(ret["total_candidates"], 60)
            self.assertEqual(ret["level"], "sentence")
            self.assertEqual(ret["i6_default_flag_emitted_signals"], 0)
            self.assertGreater(ret["i4_opt_in_signal_count"], 0)
            self.assertTrue(ret["i4_opt_in_provenance_valid"])
            self.assertGreaterEqual(ret["latency_ms"]["median"], 0.0)
            self.assertGreaterEqual(ret["cosine_scores"]["max"], ret["cosine_scores"]["min"])

            # Slow-layer LLM entailment + SP-04 + SP-05 metrics
            ent = summary["entailment"]
            self.assertEqual(ent["total_pairs"], 12)
            self.assertEqual(ent["parse_errors"], 0)
            self.assertEqual(ent["parse_error_rate"], 0.0)
            self.assertEqual(ent["by_condition"]["entailed_paraphrase"]["entails"], 4)
            self.assertEqual(ent["by_condition"]["numeric_conflict"]["contradicts"], 4)
            self.assertEqual(ent["by_condition"]["unrelated_cross_doc"]["neutral"], 4)
            self.assertAlmostEqual(ent["auroc_entailed_vs_non_entailed"], 1.0)
            self.assertAlmostEqual(ent["f1_entailed_vs_non_entailed"], 1.0)
            self.assertAlmostEqual(ent["sp04_numeric_mismatch_rate_on_numeric_conflict"], 1.0)
            self.assertEqual(ent["i6_default_flag_emitted_confirmed_signals"], 0)
            self.assertTrue(ent["i4_opt_in_confirmed_provenance_valid"])
            self.assertFalse(default_flags()["support"].enabled)

            # Counts-only output on disk: 0o600 and zero raw sentence text
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            serialized = summary_path.read_text(encoding="utf-8")
            for snippet in ("ALPHA_0", "sensor array", "Doc000", "background context"):
                self.assertNotIn(snippet, serialized)

    def test_parse_errors_are_counted_without_crashing(self):
        from analysis.live_support_pilot import run_llm_entailment

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, _ = _write_synthetic_distill_fixture(
                tmp_path, num_docs=10, dim=16
            )
            out_dir = tmp_path / "output" / "g07-pilot-parse-err"

            ent = run_llm_entailment(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                model="synth-gemma-26b",
                base_url="http://127.0.0.1:9292/v1",
                pairs_per_condition=3,
                seed=7,
                transport=_make_mock_transport(malformed_every=4),
            )
            self.assertEqual(ent["total_pairs"], 9)
            self.assertGreater(ent["parse_errors"], 0)
            self.assertGreater(ent["parse_error_rate"], 0.0)


class TestBenchRetrievalSynthetic(unittest.TestCase):
    def test_bench_retrieval_parity_fidelity_and_atomic_counts_only(self):
        from analysis.live_support_pilot import run_bench_retrieval

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            distill_dir, public_jsonl, _ = _write_synthetic_distill_fixture(
                tmp_path, num_docs=10, dim=16
            )
            out_dir = tmp_path / "output" / "g07-bench-synth"

            # Load cached vectors to return exact-match synthetic live embeddings
            cached_by_nid: dict[str, list[float]] = {}
            with (distill_dir / "vectors.jsonl").open("r", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    cached_by_nid[row["node_id"]] = row["vector"]

            def _fake_embed(texts, node_ids):
                vecs = [cached_by_nid[nid] for nid in node_ids]
                return vecs, {
                    "model_id": "BAAI/bge-m3",
                    "device_name": "SYNTH-GPU",
                    "precision": "bf16",
                    "local_files_only": True,
                    "batch_size": 32,
                    "sample_count": len(texts),
                    "vector_dim": 16,
                    "load_s": 0.01,
                    "infer_s": 0.02,
                    "peak_vram_mb": 128.0,
                }

            summary = run_bench_retrieval(
                distill_dir=distill_dir,
                public_jsonl=public_jsonl,
                out_dir=out_dir,
                max_claims=10,
                top_k=5,
                seed=42,
                embed_fn=_fake_embed,
            )

            self.assertEqual(summary["schema"], "g07-support-retrieval-bench/1")
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])
            self.assertFalse(default_flags()["support"].enabled)
            self.assertTrue(summary["invariants"]["I2_same_level_sentence_only"])
            self.assertTrue(summary["invariants"]["I6_zero_default_emitted_signals"])
            self.assertTrue(summary["invariants"]["I8_axes_kept_separate"])
            self.assertTrue(summary["invariants"]["BM02_bge_m3_cosine_retrieval_only"])

            # Live embedding fidelity vs cached distill vectors
            emb = summary["live_embedding"]
            self.assertEqual(emb["sample_count"], 10)
            self.assertTrue(emb["local_files_only"])
            self.assertAlmostEqual(emb["cosine_fidelity"]["min"], 1.0, places=6)
            self.assertAlmostEqual(emb["cosine_fidelity"]["median"], 1.0, places=6)

            # SP-02 stdlib vs numpy parity and latency
            bench = summary["retrieval_benchmark"]
            self.assertEqual(bench["total_documents"], 10)
            self.assertEqual(bench["total_sentences"], 60)
            self.assertEqual(bench["benchmarked_claims"], 10)
            self.assertEqual(bench["top_k"], 5)
            self.assertEqual(bench["top_k_id_parity_rate"], 1.0)
            self.assertEqual(bench["top_k_id_mismatches"], 0)
            self.assertLessEqual(bench["max_score_diff"], 1e-12)
            self.assertGreater(bench["speedup_median"], 0.0)
            self.assertGreater(bench["speedup_total"], 0.0)
            self.assertEqual(bench["i6_default_flag_emitted_signals"], 0)

            # Counts-only atomic 0o600 summary.json with zero raw text
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            self.assertEqual(len(summary["summary_sha256"]), 64)
            serialized = summary_path.read_text(encoding="utf-8")
            for snippet in ("ALPHA_0", "sensor array", "Doc000", "background context"):
                self.assertNotIn(snippet, serialized)

    def test_cli_parser_accepts_bench_retrieval(self):
        from analysis.live_support_pilot import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["bench-retrieval", "--out", "/tmp/bench-out"])
        self.assertEqual(args.command, "bench-retrieval")
        self.assertEqual(args.out, Path("/tmp/bench-out"))


if __name__ == "__main__":
    unittest.main()
