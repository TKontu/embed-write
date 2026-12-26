"""Unit tests for analysis.live_meaning_pilot (R313/A774, G-08 live meaning pilot)."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

import scripts.lint_no_aggregate as lint_no_aggregate
from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from service.support_check import support_diff

import analysis.live_meaning_pilot as lmp


class _MockHTTPResponse:
    def __init__(self, body: dict):
        self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> "_MockHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _make_fake_public_jsonl(path: Path, *, num_docs: int = 12) -> None:
    rows = []
    for doc_idx in range(num_docs):
        doc_id = f"doc_{doc_idx:03d}"
        rows.append(
            {
                "doc": doc_id,
                "section": f"{doc_id}#sec0",
                "area": "cs",
                "use": "public",
                "heading": "Results",
                "paragraphs": [
                    {
                        "text": (
                            f"The experiment measured {10 + doc_idx}% accuracy across {50 + doc_idx} samples in benchmark {doc_idx}. "
                            f"A baseline model reached {3.5 + doc_idx * 0.2:.1f} ms latency under standard load conditions."
                        ),
                        "frame": [
                            f"The experiment measured {10 + doc_idx}% accuracy across {50 + doc_idx} samples in benchmark {doc_idx}.",
                            f"A baseline model reached {3.5 + doc_idx * 0.2:.1f} ms latency under standard load conditions.",
                        ],
                    }
                ],
                "stretch": [0, 1],
                "source": "public_ood",
            }
        )
        rows.append(
            {
                "doc": doc_id,
                "section": f"{doc_id}#sec1",
                "area": "cs",
                "use": "public",
                "heading": "Discussion",
                "paragraphs": [
                    {
                        "text": (
                            f"Qualitative observations indicate that modular pipelines remain interpretable for domain experts in study {doc_idx}. "
                            f"Further work should evaluate robustness across heterogeneous scholarly domains without altering existing conventions."
                        ),
                        "frame": [
                            f"Qualitative observations indicate that modular pipelines remain interpretable for domain experts in study {doc_idx}.",
                            f"Further work should evaluate robustness across heterogeneous scholarly domains without altering existing conventions.",
                        ],
                    }
                ],
                "stretch": [0, 1],
                "source": "public_ood",
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestSafetyAndInvariants(unittest.TestCase):
    def test_zero_top_level_ml_imports_i9(self) -> None:
        source_path = Path(lmp.__file__).resolve()
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        forbidden = {"torch", "transformers", "numpy", "scipy", "sklearn"}
        found: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        found.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".")[0]
                if top in forbidden:
                    found.append(node.module or "")
        self.assertEqual(found, [], f"Forbidden top-level ML imports: {found}")

    def test_no_aggregate_score_i8(self) -> None:
        source_path = Path(lmp.__file__).resolve()
        findings = lint_no_aggregate.findings(
            source_path.read_text(encoding="utf-8"), str(source_path)
        )
        self.assertEqual(findings, [], f"Aggregate score lint violations: {findings}")

    def test_validate_input_path_rejects_private_and_test_half(self) -> None:
        with self.assertRaises(ValueError):
            lmp.validate_input_path("/work/embed-write/output/test_half/public.jsonl")
        with self.assertRaises(ValueError):
            lmp.validate_input_path("/work/embed-write/private/docs.jsonl")
        valid = lmp.validate_input_path("/tmp/public_ood.jsonl")
        self.assertTrue(str(valid).endswith("public_ood.jsonl"))

    def test_validate_output_path_rejects_tracked_repo_paths(self) -> None:
        repo_root = Path(lmp.__file__).resolve().parent.parent
        with self.assertRaises(ValueError):
            lmp.validate_output_path(repo_root / "docs" / "leaked.json")
        with self.assertRaises(ValueError):
            lmp.validate_output_path(repo_root / "experiments" / "results" / "G-08.md")
        allowed = lmp.validate_output_path(repo_root / "output" / "g08-test" / "summary.json")
        self.assertIn("output", allowed.parts)

    def test_validate_gateway_url_local_only_i9(self) -> None:
        self.assertEqual(
            lmp.validate_gateway_url("http://192.168.0.94:9292/v1/"),
            "http://192.168.0.94:9292/v1",
        )
        self.assertEqual(
            lmp.validate_gateway_url("http://127.0.0.1:8000/v1"),
            "http://127.0.0.1:8000/v1",
        )
        with self.assertRaises(ValueError):
            lmp.validate_gateway_url("https://api.openai.com/v1")
        with self.assertRaises(ValueError):
            lmp.validate_gateway_url("http://user:pass@127.0.0.1:9292/v1")


class TestSamplingAndNumberPerturbation(unittest.TestCase):
    def test_deterministic_sampling_prioritizes_numeric_sentences(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "public.jsonl"
            _make_fake_public_jsonl(inp, num_docs=10)
            docs, sha = lmp.load_public_documents(inp)
            self.assertEqual(len(docs), 10)
            self.assertEqual(len(sha), 64)

            sample_a = lmp.sample_source_sentences(docs, num_docs=6, per_doc=2, seed=42)
            sample_b = lmp.sample_source_sentences(docs, num_docs=6, per_doc=2, seed=42)
            self.assertEqual(sample_a, sample_b)
            self.assertEqual(len(sample_a), 12)
            self.assertEqual(len({s.doc_id for s in sample_a}), 6)
            numeric_count = sum(1 for s in sample_a if s.has_numeric_support)
            self.assertGreaterEqual(numeric_count, 6)

    def test_load_public_documents_refuses_test_half_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "public.jsonl"
            inp.write_text(
                json.dumps(
                    {
                        "doc": "d1",
                        "section": "s1",
                        "use": "test_half",
                        "paragraphs": [{"text": "Some sentence with 10% value."}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                lmp.load_public_documents(inp)

    def test_perturb_first_number_breaks_vf03_support(self) -> None:
        cases = [
            "The model achieved 82.5% accuracy on 400 test items.",
            "Latency decreased from 12 ms to 4 ms after optimization.",
            "In 2021 the cohort included 1,250 participants.",
            "The cost was $15 per run.",
        ]
        for orig in cases:
            perturbed = lmp.perturb_first_number(orig)
            self.assertIsNotNone(perturbed, f"Expected perturbation for: {orig}")
            self.assertNotEqual(perturbed, orig)
            diff = support_diff(orig, perturbed)
            self.assertFalse(
                diff.preserved,
                f"Expected VF-03 support_diff mismatch for {orig!r} -> {perturbed!r}",
            )

        self.assertIsNone(
            lmp.perturb_first_number("Qualitative analysis reveals strong thematic consistency.")
        )


class TestEndToEndPilotPipeline(unittest.TestCase):
    def _mock_generate_transport(self, request):
        payload = json.loads(request.data.decode("utf-8"))
        user_msg = payload["messages"][-1]["content"]
        if "meaning-altering" in user_msg.lower() or "alter the meaning" in user_msg.lower():
            text = "The experiment actually failed to improve accuracy and doubled system latency."
        else:
            text = "In this evaluation, the system recorded the same reported accuracy and latency."
        return _MockHTTPResponse({"choices": [{"message": {"content": text}}]})

    def _mock_entailment_fn(self, premise: str, hypothesis: str) -> EntailmentResult:
        # High bidirectional entailment for preserved paraphrase, low for negatives.
        if "same reported accuracy" in premise or "same reported accuracy" in hypothesis:
            return EntailmentResult(LABEL_ENTAILS, 0.92, 0.06, 0.02, "paraphrase")
        if "failed to improve" in premise or "failed to improve" in hypothesis:
            return EntailmentResult(LABEL_CONTRADICTS, 0.04, 0.11, 0.85, "altered")
        return EntailmentResult(LABEL_NEUTRAL, 0.15, 0.70, 0.15, "unrelated_or_perturbed")

    def _mock_llm_entailment_transport(self, request):
        payload = json.loads(request.data.decode("utf-8"))
        prompt = payload["messages"][-1]["content"]
        if "same reported accuracy" in prompt:
            body = {
                "label": "entails",
                "entailment_prob": 0.90,
                "neutral_prob": 0.08,
                "contradiction_prob": 0.02,
                "rationale": "equivalent meaning",
            }
        elif "failed to improve" in prompt:
            body = {
                "label": "contradicts",
                "entailment_prob": 0.05,
                "neutral_prob": 0.10,
                "contradiction_prob": 0.85,
                "rationale": "polarity reversed",
            }
        else:
            body = {
                "label": "neutral",
                "entailment_prob": 0.12,
                "neutral_prob": 0.78,
                "contradiction_prob": 0.10,
                "rationale": "different topic",
            }
        return _MockHTTPResponse({"choices": [{"message": {"content": json.dumps(body)}}]})

    def test_generate_score_nli_and_score_llm_full_flow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            inp = td_path / "public.jsonl"
            out_dir = td_path / "pilot_out"
            _make_fake_public_jsonl(inp, num_docs=10)

            gen_summary = lmp.generate_pairs(
                input_path=inp,
                out_dir=out_dir,
                model="gemma-26b-gguf",
                gateway_url="http://127.0.0.1:9292/v1",
                num_docs=10,
                per_doc=2,
                seed=313774,
                transport=self._mock_generate_transport,
            )
            pairs_path = out_dir / "pairs.jsonl"
            self.assertTrue(pairs_path.is_file())
            mode = stat.S_IMODE(os.stat(pairs_path).st_mode)
            self.assertEqual(mode, 0o600)
            self.assertEqual(gen_summary["source_sentence_count"], 20)
            self.assertEqual(gen_summary["counts_by_condition"]["preserved_paraphrase"], 20)
            self.assertEqual(gen_summary["counts_by_condition"]["altered_meaning"], 20)
            self.assertEqual(gen_summary["counts_by_condition"]["unrelated_same_doc"], 20)
            self.assertGreater(gen_summary["counts_by_condition"]["number_perturbed"], 0)

            # Verify score_nli enforces I6 default-OFF and runs VF-02/VF-03/VF-07/VF-08
            nli_summary = lmp.score_nli(
                out_dir=out_dir,
                entailment_fn=self._mock_entailment_fn,
            )
            self.assertTrue(nli_summary["i6_default_off_check"]["verified"])
            self.assertEqual(
                nli_summary["i6_default_off_check"]["meaning_axis_status"], "not_available"
            )
            self.assertEqual(nli_summary["i6_default_off_check"]["entailment_fn_calls"], 0)
            self.assertFalse(nli_summary["i6_default_off_check"]["filter_gate_active"])
            self.assertEqual(nli_summary["i6_default_off_check"]["filter_hidden_count"], 0)
            self.assertEqual(nli_summary["expert_count"], 0)
            self.assertEqual(nli_summary["cost_usd"], 0.0)
            self.assertIn("provisional", nli_summary["basis"].lower())
            self.assertEqual(nli_summary["auroc"]["preserved_vs_all_negatives"], 1.0)
            self.assertEqual(
                [row["threshold"] for row in nli_summary["threshold_sweep"]],
                [0.35, 0.50, 0.60, 0.70, 0.80, 0.90],
            )
            self.assertEqual(nli_summary["vf03_summary"]["number_perturbed_mismatch_rate"], 1.0)
            # Ensure G-08.md was never created
            g08_path = Path(lmp.__file__).resolve().parent.parent / "experiments" / "results" / "G-08.md"
            self.assertFalse(g08_path.exists())

            # Verify score_llm runs SP-03 llm_entailment_checker on 30-pair stratified subset
            llm_summary = lmp.score_llm(
                out_dir=out_dir,
                model="gemma-26b-gguf",
                gateway_url="http://127.0.0.1:9292/v1",
                per_condition=10,
                seed=313774,
                transport=self._mock_llm_entailment_transport,
            )
            self.assertEqual(llm_summary["subset_size"], 30)
            self.assertEqual(llm_summary["parse_errors"], 0)
            self.assertEqual(llm_summary["auroc"]["preserved_vs_all_negatives"], 1.0)
            self.assertEqual(llm_summary["agreement_vs_nli"]["preserved_agreement_rate"], 1.0)

            # Verify summary.json is counts-only with zero raw sentence text
            summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
            self.assertNotIn("The experiment measured", summary_text)
            self.assertNotIn("Qualitative observations", summary_text)
            self.assertNotIn("same reported accuracy", summary_text)
            self.assertNotIn("failed to improve", summary_text)


if __name__ == "__main__":
    unittest.main()
