"""Unit tests for analysis/live_support_subtle_pilot.py (R313 / A807)."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from typing import Any

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    EntailmentResult,
)
from analysis.signal_gates import default_flags
from scripts.lint_no_aggregate import NAME_RE as AGGREGATE_NAME_RE

MODULE_PATH = Path(__file__).resolve().parents[1] / "analysis" / "live_support_subtle_pilot.py"

FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset(
    {"torch", "transformers", "numpy", "scipy", "sklearn", "lmdb"}
)


def _walk_keys(obj: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                keys.append(k)
            keys.extend(_walk_keys(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            keys.extend(_walk_keys(item))
    return keys


def _make_fake_distill_dir(root: Path, *, num_docs: int = 24) -> Path:
    distill = root / "output" / "distill-test"
    distill.mkdir(parents=True, exist_ok=True)
    doc_rows = []
    lbl_rows = []
    for i in range(num_docs):
        doc_id = f"arxiv_cs__doc_{i:02d}"
        nid = f"sent_{i:02d}_00"
        text = (
            f"Experiment {i + 1} showed that method Alpha increased throughput by "
            f"{12 + i}% under standard batch conditions on dataset D{i + 1}."
        )
        doc_rows.append({"document_id": doc_id, "node_id": nid, "text": text})
        lbl_rows.append({"node_id": nid, "label": "report_finding_or_observation"})
    (distill / "documents.jsonl").write_text(
        "\n".join(json.dumps(r) for r in doc_rows) + "\n", encoding="utf-8"
    )
    (distill / "labels.jsonl").write_text(
        "\n".join(json.dumps(r) for r in lbl_rows) + "\n", encoding="utf-8"
    )
    return distill


def _stub_llm_transport():
    """Offline urllib transport stub for both pair generation and SP-03 entailment."""
    state = {"gen_calls": 0, "score_calls": 0}

    def _transport(request):
        payload = json.loads(request.data.decode("utf-8"))
        prompt = payload["messages"][0]["content"]
        if "entailed_paraphrase" in prompt and "negation_contradiction" in prompt:
            state["gen_calls"] += 1
            idx = state["gen_calls"]
            content = json.dumps(
                {
                    "entailed_paraphrase": (
                        f"In trial {idx}, method Alpha raised throughput by {11 + idx}% "
                        f"under standard batching on benchmark D{idx}."
                    ),
                    "negation_contradiction": (
                        f"In trial {idx}, method Alpha did not increase throughput "
                        f"under standard batching on benchmark D{idx}."
                    ),
                    "entity_or_qualifier_swap": (
                        f"In trial {idx}, baseline method Beta rather than Alpha increased "
                        f"throughput under standard batching on benchmark D{idx}."
                    ),
                    "scope_shift": (
                        f"Method Alpha always increases throughput across every possible "
                        f"hardware and dataset without exception in trial {idx}."
                    ),
                }
            )
        else:
            state["score_calls"] += 1
            claim_section = prompt.split("Claim:\n", 1)[-1].lower()
            if "did not" in claim_section or "rather than" in claim_section or "always" in claim_section:
                verdict = {
                    "label": LABEL_CONTRADICTS,
                    "entailment_prob": 0.05,
                    "neutral_prob": 0.05,
                    "contradiction_prob": 0.90,
                    "rationale": "stub contradiction",
                }
            else:
                verdict = {
                    "label": LABEL_ENTAILS,
                    "entailment_prob": 0.92,
                    "neutral_prob": 0.05,
                    "contradiction_prob": 0.03,
                    "rationale": "stub entailment",
                }
            content = json.dumps(verdict)
        body = json.dumps(
            {"choices": [{"message": {"content": content}}]}
        ).encode("utf-8")
        return io.BytesIO(body)

    return _transport, state


class TestSubtlePilotInvariants(unittest.TestCase):
    def test_i9_no_top_level_ml_imports(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(MODULE_PATH))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    self.assertNotIn(root, FORBIDDEN_TOP_LEVEL_IMPORTS)
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".", 1)[0]
                self.assertNotIn(root, FORBIDDEN_TOP_LEVEL_IMPORTS)

    def test_i9_gateway_and_safe_path_guards(self) -> None:
        from analysis import live_support_subtle_pilot as mod

        with self.assertRaises(ValueError):
            mod.validate_gateway_url("https://api.openai.com/v1")
        self.assertEqual(
            mod.validate_gateway_url("http://192.168.0.94:9292/v1/"),
            "http://192.168.0.94:9292/v1",
        )
        with self.assertRaises(ValueError):
            mod.validate_safe_out_dir("/work/embed-write/analysis/bad_out")
        with self.assertRaises(ValueError):
            mod.validate_safe_out_dir("/tmp/private_corpus/out")
        with self.assertRaises(ValueError):
            mod.validate_subtle_distill_dir("/tmp/test_half/output/distill")

    def test_i6_support_flag_default_off(self) -> None:
        self.assertFalse(default_flags()["support"].enabled)


class TestSubtlePilotEndToEnd(unittest.TestCase):
    def test_generate_score_llm_score_nli_and_compare(self) -> None:
        from analysis import live_support_subtle_pilot as mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill = _make_fake_distill_dir(root, num_docs=24)
            out_dir = root / "output" / "subtle-pilot"
            transport, state = _stub_llm_transport()

            # 1. Generate 80 balanced non-verbatim pairs (20 x 4 categories)
            gen_meta = mod.run_generate(
                distill_dir=distill,
                out_dir=out_dir,
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                num_claims=20,
                seed=42,
                transport=transport,
            )
            self.assertEqual(gen_meta["total_pairs"], 80)
            self.assertEqual(gen_meta["num_claims"], 20)
            self.assertEqual(state["gen_calls"], 20)
            for cat in mod.SUBTLE_CATEGORIES:
                self.assertEqual(gen_meta["counts_by_category"][cat], 20)

            pairs_path = out_dir / "pairs.jsonl"
            self.assertTrue(pairs_path.is_file())
            mode = stat.S_IMODE(os.stat(pairs_path).st_mode)
            self.assertEqual(mode, 0o600)

            rows = [
                json.loads(line)
                for line in pairs_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 80)
            for row in rows:
                self.assertNotEqual(
                    mod.normalize_for_verbatim_check(row["claim_text"]),
                    mod.normalize_for_verbatim_check(row["evidence_text"]),
                )

            # 2. Score with SP-03 slow-layer LLM
            llm_res = mod.run_score_llm(
                out_dir=out_dir,
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                transport=transport,
            )
            self.assertEqual(state["score_calls"], 80)
            self.assertEqual(llm_res["total_pairs"], 80)
            self.assertEqual(llm_res["parse_errors"], 0)
            self.assertEqual(llm_res["i6_default_flag_emitted_confirmed_signals"], 0)
            self.assertTrue(llm_res["i4_opt_in_confirmed_provenance_valid"])
            self.assertAlmostEqual(llm_res["overall_contradiction_recall"], 1.0)
            self.assertAlmostEqual(llm_res["entailed_false_contradiction_rate"], 0.0)
            self.assertAlmostEqual(llm_res["auroc_contradiction_vs_entailed"], 1.0)
            self.assertAlmostEqual(llm_res["f1_contradiction_vs_entailed"], 1.0)

            # 3. Score with batched NLI stub (mimicking DeBERTa-v3-large)
            def _stub_batch_nli(pairs):
                out = []
                for _ev, cl in pairs:
                    low = cl.lower()
                    if "did not" in low or "rather than" in low:
                        out.append(
                            EntailmentResult(
                                label=LABEL_CONTRADICTS,
                                entailment_prob=0.04,
                                neutral_prob=0.06,
                                contradiction_prob=0.90,
                            )
                        )
                    elif "always" in low:
                        out.append(
                            EntailmentResult(
                                label=LABEL_NEUTRAL,
                                entailment_prob=0.15,
                                neutral_prob=0.55,
                                contradiction_prob=0.30,
                            )
                        )
                    else:
                        out.append(
                            EntailmentResult(
                                label=LABEL_ENTAILS,
                                entailment_prob=0.91,
                                neutral_prob=0.06,
                                contradiction_prob=0.03,
                            )
                        )
                return out

            nli_meta_stub = {
                "model_id": mod.DEFAULT_NLI_MODEL_ID,
                "device": "cuda",
                "device_name": "Stub RTX 3090",
                "precision": "fp16",
                "local_files_only": True,
                "batch_size": 32,
                "load_s": 0.5,
                "peak_vram_mb": 1024.0,
            }
            nli_res = mod.run_score_nli(
                out_dir=out_dir,
                batch_scorer=_stub_batch_nli,
                scorer_meta=nli_meta_stub,
            )
            self.assertEqual(nli_res["total_pairs"], 80)
            self.assertEqual(nli_res["i6_default_flag_emitted_confirmed_signals"], 0)
            self.assertTrue(nli_res["i4_opt_in_confirmed_provenance_valid"])
            self.assertAlmostEqual(
                nli_res["per_category_contradiction_recall"]["negation_contradiction"], 1.0
            )
            self.assertAlmostEqual(
                nli_res["per_category_contradiction_recall"]["entity_or_qualifier_swap"], 1.0
            )
            self.assertAlmostEqual(
                nli_res["per_category_contradiction_recall"]["scope_shift"], 0.0
            )
            self.assertAlmostEqual(nli_res["overall_contradiction_recall"], 40 / 60, places=5)

            # 4. Unified summary.json exists, 0o600, zero raw text, zero I8 aggregate keys
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_path).st_mode), 0o600)
            raw_summary = summary_path.read_text(encoding="utf-8")
            self.assertNotIn("method Alpha", raw_summary)
            self.assertNotIn("baseline method Beta", raw_summary)

            summary = json.loads(raw_summary)
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertFalse(summary["is_gate_verdict"])
            self.assertFalse(summary["invariants"]["I6_default_flags_support_enabled"])
            self.assertTrue(summary["invariants"]["I6_zero_default_emitted_signals"])
            self.assertTrue(summary["invariants"]["I8_axes_kept_separate"])
            for key in _walk_keys(summary):
                self.assertIsNone(
                    AGGREGATE_NAME_RE.search(key),
                    f"Forbidden I8 aggregate score key found: {key}",
                )

    def test_verbatim_and_malformed_generation_falls_back(self) -> None:
        from analysis import live_support_subtle_pilot as mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill = _make_fake_distill_dir(root, num_docs=4)
            out_dir = root / "output" / "subtle-fallback"

            def _bad_transport(_request):
                body = json.dumps(
                    {"choices": [{"message": {"content": "not valid json"}}]}
                ).encode("utf-8")
                return io.BytesIO(body)

            meta = mod.run_generate(
                distill_dir=distill,
                out_dir=out_dir,
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                num_claims=4,
                seed=42,
                transport=_bad_transport,
            )
            self.assertEqual(meta["total_pairs"], 16)
            for cat in mod.SUBTLE_CATEGORIES:
                self.assertEqual(meta["generation_source_by_category"][cat]["fallback"], 4)
                self.assertEqual(meta["generation_source_by_category"][cat]["llm"], 0)

    def test_run_llm_pipeline_helper(self) -> None:
        from analysis import live_support_subtle_pilot as mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            distill = _make_fake_distill_dir(root, num_docs=4)
            out_dir = root / "output" / "subtle-pipe"
            transport, state = _stub_llm_transport()
            res = mod.run_llm_pipeline(
                distill_dir=distill,
                out_dir=out_dir,
                model="gemma-26b-gguf",
                base_url="http://127.0.0.1:9292/v1",
                num_claims=4,
                seed=42,
                transport=transport,
            )
            self.assertEqual(res["generation"]["total_pairs"], 16)
            self.assertEqual(res["llm"]["total_pairs"], 16)
            self.assertEqual(state["gen_calls"], 4)
            self.assertEqual(state["score_calls"], 16)
            self.assertTrue((out_dir / "llm_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
