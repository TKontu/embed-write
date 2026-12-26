"""TDD unit tests for D-192 Priority 2 live cross-section consistency & NLI pilot."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from analysis.cross_section_consistency import (
    SectionSentence,
    check_cross_section_consistency,
)
from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.live_consistency_pilot import (
    DEFAULT_BGE_M3_MODEL_ID,
    DEFAULT_PREFILTER,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_SIMILARITY_THRESHOLDS,
    DEFAULT_THRESHOLDS,
    load_public_documents,
    main,
    mann_whitney_auroc,
    perturb_date_sentence,
    perturb_negation_sentence,
    perturb_quantity_sentence,
    run_pilot,
    validate_input_path,
    validate_output_path,
)
from analysis.signals import BANNED_WORDS, lint_non_directive_label


def _make_synthetic_public_jsonl(path: Path, n_docs: int = 8) -> None:
    """Create a small synthetic public-OOD-shaped JSONL for offline unit tests."""
    records = []
    for i in range(n_docs):
        doc_id = f"synth_pub_doc_{i:02d}"
        records.append(
            {
                "doc": doc_id,
                "section": "sec-1",
                "heading": "Abstract",
                "area": "synth_cs",
                "source": "synth",
                "use": "main",
                "paragraphs": [
                    {
                        "frame": [
                            f"The calibration error rate was {12.5 + i:.1f}% across benchmark runs.",
                            f"Field deployment began in {2018 + (i % 6)} for the prototype.",
                            f"The adaptive cache is effective under sustained thermal load in trial {i + 1}.",
                            f"Memory bandwidth remained stable at {40 + i} GB across all nodes.",
                        ]
                    }
                ],
            }
        )
        records.append(
            {
                "doc": doc_id,
                "section": "sec-2",
                "heading": "Results",
                "area": "synth_cs",
                "source": "synth",
                "use": "main",
                "paragraphs": [
                    {
                        "frame": [
                            f"Observed latency reached {120 + i * 5} ms during peak throughput.",
                            f"System verification completed on {2019 + (i % 5)}-06-15 without faults.",
                            f"The adaptive cache can reduce paging overhead under sustained thermal load in trial {i + 1}.",
                            f"Thermal drift stayed below {2.0 + 0.1 * i:.1f}% across repeated cycles.",
                        ]
                    }
                ],
            }
        )
        records.append(
            {
                "doc": doc_id,
                "section": "sec-3",
                "heading": "Conclusion",
                "area": "synth_cs",
                "source": "synth",
                "use": "main",
                "paragraphs": [
                    {
                        "frame": [
                            f"The prototype will operate reliably over {24 + i} hours of continuous use.",
                            f"Hardware revisions from {2020 + (i % 4)} improved acoustic isolation.",
                            f"The adaptive cache has consistent behavior under sustained thermal load in trial {i + 1}.",
                            f"Power consumption averaged {55 + i} W across the evaluation window.",
                        ]
                    }
                ],
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


class _FakeBatchedNLI:
    """Deterministic injectable batched NLI scorer for offline tests."""

    def __init__(self) -> None:
        self.batch_calls: list[int] = []
        self.single_calls: int = 0
        self.model_id = "fake-deberta-nli"
        self.device_name = "cpu-fake"
        self.load_s = 0.01

    def _score_one(self, premise: str, hypothesis: str) -> EntailmentResult:
        p_low = premise.lower()
        h_low = hypothesis.lower()
        neg_tokens = (" not ", "cannot ", "can not ")
        p_neg = any(tok in f" {p_low} " for tok in neg_tokens)
        h_neg = any(tok in f" {h_low} " for tok in neg_tokens)
        antonym_flip = (
            ("improved" in p_low and "degraded" in h_low)
            or ("degraded" in p_low and "improved" in h_low)
        )
        if p_neg != h_neg or antonym_flip:
            return EntailmentResult(
                label=LABEL_CONTRADICTS,
                entailment_prob=0.04,
                neutral_prob=0.08,
                contradiction_prob=0.88,
                rationale="",
            )
        return EntailmentResult(
            label=LABEL_NEUTRAL,
            entailment_prob=0.20,
            neutral_prob=0.72,
            contradiction_prob=0.08,
            rationale="",
        )

    def __call__(self, premise: str, hypothesis: str) -> EntailmentResult:
        self.single_calls += 1
        return self._score_one(premise, hypothesis)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[EntailmentResult]:
        self.batch_calls.append(len(pairs))
        return [self._score_one(a, b) for a, b in pairs]


class TestPathGuardsAndOfflineImports(unittest.TestCase):
    def test_zero_top_level_ml_imports(self) -> None:
        mod_path = Path(__file__).resolve().parent.parent / "analysis" / "live_consistency_pilot.py"
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        forbidden = {"numpy", "torch", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    self.assertNotIn(root, forbidden, f"Forbidden top-level import: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                self.assertNotIn(root, forbidden, f"Forbidden top-level from-import: {node.module}")

    def test_validate_input_path_refuses_private_paths(self) -> None:
        for bad in (
            "/work/embed-write/corpus/paper.md",
            "/work/embed-write/output/test_half/docs.jsonl",
            "/work/embed-write/private/annotations.jsonl",
            "/work/embed-write/.env",
            "/tmp/edit_log_dump.jsonl",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_input_path(bad)

        ok = validate_input_path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
        self.assertTrue(str(ok).endswith("public.jsonl"))

    def test_validate_output_path_refuses_tracked_repo_paths(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        for bad in (
            repo_root / "analysis" / "summary.json",
            repo_root / "docs" / "summary.json",
            repo_root / "summary.json",
            repo_root / "corpus" / "summary.json",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_output_path(bad, repo_root=repo_root)

        ok_out = validate_output_path(
            repo_root / "output" / "d192-consistency-pilot-r313" / "summary.json",
            repo_root=repo_root,
        )
        self.assertTrue(str(ok_out).endswith("summary.json"))

        with tempfile.TemporaryDirectory() as td:
            ok_tmp = validate_output_path(Path(td) / "summary.json", repo_root=repo_root)
            self.assertTrue(str(ok_tmp).endswith("summary.json"))

    def test_load_public_documents_refuses_private_record_use(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_use.jsonl"
            p.write_text(
                json.dumps(
                    {
                        "doc": "d1",
                        "section": "sec-1",
                        "heading": "Intro",
                        "use": "test_half",
                        "paragraphs": [{"frame": ["Sample sentence."]}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_public_documents(p)


class TestDeterministicPerturbations(unittest.TestCase):
    def test_quantity_perturbation_triggers_quantity_conflict_without_mutation(self) -> None:
        orig = "The calibration error rate was 12.4% across benchmark runs."
        res = perturb_quantity_sentence(orig)
        self.assertIsNotNone(res)
        assert res is not None
        perturbed, mention = res
        self.assertNotEqual(perturbed, orig)
        self.assertEqual(orig, "The calibration error rate was 12.4% across benchmark runs.")
        self.assertAlmostEqual(mention.value, 12.4)

        sents = [
            SectionSentence("n_a", "sec_a", "summary", orig, role="report_finding"),
            SectionSentence("n_b", "sec_b", "results", perturbed, role="report_finding"),
        ]
        report = check_cross_section_consistency(sents, nli_fn=None)
        self.assertGreaterEqual(len(report.numerical_conflicts), 1)
        self.assertTrue(any(c.kind == "quantity_conflict" for c in report.numerical_conflicts))

    def test_date_perturbation_triggers_date_conflict_without_mutation(self) -> None:
        orig = "System verification completed on 2021-06-15 without faults."
        res = perturb_date_sentence(orig)
        self.assertIsNotNone(res)
        assert res is not None
        perturbed, mention = res
        self.assertNotEqual(perturbed, orig)
        self.assertEqual(mention.year, 2021)
        self.assertIn("2026", perturbed)

        sents = [
            SectionSentence("n_a", "sec_a", "summary", orig, role="report_finding"),
            SectionSentence("n_b", "sec_b", "results", perturbed, role="report_finding"),
        ]
        report = check_cross_section_consistency(sents, nli_fn=None)
        self.assertGreaterEqual(len(report.numerical_conflicts), 1)
        self.assertTrue(any(c.kind == "date_conflict" for c in report.numerical_conflicts))

    def test_negation_perturbation_flips_polarity_deterministically(self) -> None:
        orig = "The adaptive cache is effective under sustained thermal load."
        res1 = perturb_negation_sentence(orig)
        res2 = perturb_negation_sentence(orig)
        self.assertIsNotNone(res1)
        self.assertEqual(res1, res2)
        assert res1 is not None
        perturbed, rule = res1
        self.assertNotEqual(perturbed, orig)
        self.assertIn("is not", perturbed)
        self.assertTrue(bool(rule))

        # Already negated sentence flips back to affirmative.
        neg_orig = "The adaptive cache is not effective under sustained thermal load."
        res_flip = perturb_negation_sentence(neg_orig)
        self.assertIsNotNone(res_flip)
        assert res_flip is not None
        self.assertNotIn("is not", res_flip[0])


class TestOfflineRunPilotAndInvariants(unittest.TestCase):
    def test_mann_whitney_auroc_exact(self) -> None:
        self.assertEqual(mann_whitney_auroc([0.9, 0.8], [0.2, 0.1]), 1.0)
        self.assertEqual(mann_whitney_auroc([0.1, 0.2], [0.8, 0.9]), 0.0)
        self.assertEqual(mann_whitney_auroc([0.5, 0.5], [0.5, 0.5]), 0.5)
        self.assertIsNone(mann_whitney_auroc([], [0.5]))

    def test_run_pilot_offline_metrics_counts_only_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            input_jsonl = td_path / "public.jsonl"
            _make_synthetic_public_jsonl(input_jsonl, n_docs=8)
            out_dir = td_path / "pilot-out"
            fake_nli = _FakeBatchedNLI()

            summary = run_pilot(
                input_path=input_jsonl,
                out_path=out_dir,
                n_excerpts=8,
                n_quantity=8,
                n_date=8,
                n_negation=8,
                seed=42,
                nli_scorer=fake_nli,
                distill_dir=None,
            )

            # Verify batched NLI was used (score_batch called, single __call__ not used).
            self.assertGreater(len(fake_nli.batch_calls), 0)
            self.assertEqual(fake_nli.single_calls, 0)

            # Verify atomic 0o600 summary.json written.
            summary_file = out_dir / "summary.json"
            self.assertTrue(summary_file.is_file())
            mode = stat.S_IMODE(os.stat(summary_file).st_mode)
            self.assertEqual(mode, 0o600)

            raw_json = summary_file.read_text(encoding="utf-8")
            parsed = json.loads(raw_json)
            self.assertEqual(parsed["summary_sha256_verified"], True)

            # Zero raw text in summary.json.
            for snippet in (
                "calibration error rate",
                "adaptive cache",
                "sustained thermal load",
                "Field deployment",
            ):
                self.assertNotIn(snippet, raw_json)

            # Provenance & spend checks.
            self.assertEqual(parsed["expert_count"], 0)
            self.assertEqual(parsed["spend_usd"], 0.0)
            self.assertIs(parsed["is_gate_verdict"], False)
            self.assertIn("provisional", parsed["basis"].lower())

            # Condition metrics checks.
            self.assertEqual(parsed["conditions"]["unperturbed_baseline"]["excerpts_evaluated"], 8)
            self.assertEqual(parsed["conditions"]["quantity_perturbed"]["total_pairs"], 8)
            self.assertEqual(parsed["conditions"]["quantity_perturbed"]["recall"], 1.0)
            self.assertEqual(parsed["conditions"]["quantity_perturbed"]["control_false_positives"], 0)

            self.assertEqual(parsed["conditions"]["date_perturbed"]["total_pairs"], 8)
            self.assertEqual(parsed["conditions"]["date_perturbed"]["recall"], 1.0)
            self.assertEqual(parsed["conditions"]["date_perturbed"]["control_false_positives"], 0)

            neg = parsed["conditions"]["semantic_negation_perturbed"]
            self.assertEqual(neg["positive_pairs"], 8)
            self.assertEqual(neg["control_pairs"], 8)
            self.assertEqual(neg["auroc"], 1.0)
            self.assertEqual(neg["default_threshold_0_70"]["f1"], 1.0)
            self.assertEqual(len(neg["threshold_sweep"]), len(DEFAULT_THRESHOLDS))

            # Invariant checks: D-197, D-198, I6, I8, I9.
            inv = parsed["invariants"]
            self.assertEqual(inv["d197_violations"], 0)
            self.assertEqual(inv["d198_violations"], 0)
            self.assertTrue(inv["i6_default_off_verified"])
            self.assertTrue(inv["i8_clean"])
            self.assertTrue(inv["i9_offline_local_only"])

            # Verify no BANNED_WORDS in top-level keys or invariant/method labels.
            for k in parsed.keys():
                for banned in BANNED_WORDS:
                    self.assertNotIn(banned, k.lower())
            lint_non_directive_label(parsed["schema"])

    def test_cli_refuses_bad_paths_cleanly(self) -> None:
        rc = main(["run", "--input", "/work/embed-write/corpus/secret.jsonl", "--out", "/tmp/x"])
        self.assertNotEqual(rc, 0)


def _make_paraphrased_public_jsonl(path: Path, n_docs: int = 4) -> None:
    """Create a synthetic public JSONL where cross-section claims share zero lexical tokens."""
    records = []
    for i in range(n_docs):
        doc_id = f"synth_para_doc_{i:02d}"
        records.append(
            {
                "doc": doc_id,
                "section": "sec-1",
                "heading": "Abstract",
                "area": "synth_cs",
                "source": "synth",
                "use": "main",
                "paragraphs": [
                    {
                        "frame": [
                            f"Solar panels generate {18.0 + i:.1f}% output during winter daylight.",
                            f"Turbine assembly started in {2017 + i} at the northern facility.",
                            f"The cooling loop is active under peak summer demand in run {i + 1}.",
                        ]
                    }
                ],
            }
        )
        records.append(
            {
                "doc": doc_id,
                "section": "sec-2",
                "heading": "Conclusion",
                "area": "synth_cs",
                "source": "synth",
                "use": "main",
                "paragraphs": [
                    {
                        "frame": [
                            f"Photovoltaic arrays yield minimal energy under cold cloudy skies.",
                            f"Rotor fabrication finished by {2017 + i} near coastal harbors.",
                            f"Thermal circulation stays halted whenever ambient heat rises.",
                        ]
                    }
                ],
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


class _FakeSentenceEmbedder:
    """Deterministic offline fake sentence embedder for dense prefilter TDD."""

    def __init__(self) -> None:
        self.calls: list[int] = []
        self.model_id = "fake-bge-m3"
        self.device_name = "cpu-fake"
        self.load_s = 0.01

    def _vec(self, text: str) -> tuple[float, float, float, float]:
        low = text.lower()
        # Paraphrased pair with zero lexical overlap maps to nearly identical unit vectors (~0.98).
        if "solar panels" in low:
            return (1.0, 0.0, 0.0, 0.0)
        if "photovoltaic arrays" in low:
            return (0.98, 0.198997, 0.0, 0.0)
        # Second paraphrased pair maps to ~0.72 cosine similarity (passes 0.60, fails 0.75).
        if "cooling loop" in low:
            return (0.0, 1.0, 0.0, 0.0)
        if "thermal circulation" in low:
            return (0.0, 0.72, 0.693974, 0.0)
        # Turbine / rotor pair orthogonal to others.
        if "turbine" in low:
            return (0.0, 0.0, 1.0, 0.0)
        if "rotor" in low:
            return (0.0, 0.0, 0.40, 0.916515)
        return (0.0, 0.0, 0.0, 1.0)

    def __call__(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.calls.append(len(texts))
        return [self._vec(t) for t in texts]


class TestDensePrefilterAndSweep(unittest.TestCase):
    def test_defaults_and_validation(self) -> None:
        self.assertEqual(DEFAULT_PREFILTER, "lexical")
        self.assertEqual(DEFAULT_BGE_M3_MODEL_ID, "BAAI/bge-m3")
        self.assertEqual(DEFAULT_SIMILARITY_THRESHOLD, 0.60)
        self.assertEqual(DEFAULT_SIMILARITY_THRESHOLDS, (0.55, 0.60, 0.65, 0.70, 0.75))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            input_jsonl = td_path / "public.jsonl"
            _make_synthetic_public_jsonl(input_jsonl, n_docs=4)
            fake_nli = _FakeBatchedNLI()

            with self.assertRaises(ValueError):
                run_pilot(
                    input_path=input_jsonl,
                    out_path=td_path / "bad-prefilter",
                    prefilter="hybrid",
                    n_excerpts=2,
                    n_quantity=2,
                    n_date=2,
                    n_negation=2,
                    nli_scorer=fake_nli,
                    distill_dir=None,
                )

            for bad_thr in (-0.01, 1.01, float("nan"), float("inf"), True, False, "0.60"):
                with self.subTest(bad_thr=bad_thr), self.assertRaises(ValueError):
                    run_pilot(
                        input_path=input_jsonl,
                        out_path=td_path / "bad-thr",
                        prefilter="dense",
                        similarity_threshold=bad_thr,  # type: ignore[arg-type]
                        n_excerpts=2,
                        n_quantity=2,
                        n_date=2,
                        n_negation=2,
                        nli_scorer=fake_nli,
                        sentence_embedder=_FakeSentenceEmbedder(),
                        distill_dir=None,
                    )

        # CLI rejects invalid prefilter or out-of-range similarity threshold.
        self.assertNotEqual(main(["run", "--prefilter", "bogus"]), 0)
        self.assertNotEqual(
            main(["run", "--prefilter", "dense", "--similarity-threshold", "1.5"]), 0
        )

    def test_dense_prefilter_passes_paraphrased_pairs_and_records_threshold_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            input_jsonl = td_path / "public.jsonl"
            _make_paraphrased_public_jsonl(input_jsonl, n_docs=4)

            # Lexical mode misses zero-overlap paraphrased pairs and never calls embedder.
            lex_nli = _FakeBatchedNLI()
            lex_emb = _FakeSentenceEmbedder()
            lex_summary = run_pilot(
                input_path=input_jsonl,
                out_path=td_path / "lex-out",
                prefilter="lexical",
                n_excerpts=4,
                n_quantity=4,
                n_date=4,
                n_negation=4,
                seed=7,
                nli_scorer=lex_nli,
                sentence_embedder=lex_emb,
                distill_dir=None,
            )
            self.assertEqual(lex_emb.calls, [])
            self.assertEqual(
                lex_summary["conditions"]["unperturbed_baseline"]["with_nli"][
                    "pairs_checked_factual"
                ],
                0,
            )

            # Dense mode populates embeddings, passes paraphrased pairs, and records sweep.
            dense_nli = _FakeBatchedNLI()
            dense_emb = _FakeSentenceEmbedder()
            dense_summary = run_pilot(
                input_path=input_jsonl,
                out_path=td_path / "dense-out",
                prefilter="dense",
                similarity_threshold=0.60,
                bge_model_id=DEFAULT_BGE_M3_MODEL_ID,
                n_excerpts=4,
                n_quantity=4,
                n_date=4,
                n_negation=4,
                seed=7,
                nli_scorer=dense_nli,
                sentence_embedder=dense_emb,
                distill_dir=None,
            )
            self.assertEqual(len(dense_emb.calls), 1)
            self.assertGreater(dense_emb.calls[0], 0)

            summary_file = td_path / "dense-out" / "summary.json"
            self.assertTrue(summary_file.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(summary_file).st_mode), 0o600)

            raw_json = summary_file.read_text(encoding="utf-8")
            parsed = json.loads(raw_json)

            # Zero raw prose in summary.json (I8).
            for snippet in (
                "Solar panels",
                "Photovoltaic arrays",
                "cooling loop",
                "Thermal circulation",
            ):
                self.assertNotIn(snippet, raw_json)

            # Dense prefilter passed paraphrased pairs that lexical missed.
            dense_pairs = parsed["conditions"]["unperturbed_baseline"]["with_nli"][
                "pairs_checked_factual"
            ]
            self.assertGreater(dense_pairs, 0)

            # Prefilter metadata and similarity threshold sweep recorded.
            pf = parsed["prefilter"]
            self.assertEqual(pf["mode"], "dense")
            self.assertEqual(pf["similarity_threshold"], 0.60)
            self.assertEqual(pf["bge_model_id"], DEFAULT_BGE_M3_MODEL_ID)

            sweep = parsed["similarity_threshold_sweep"]
            self.assertEqual(
                [row["similarity_threshold"] for row in sweep],
                list(DEFAULT_SIMILARITY_THRESHOLDS),
            )
            # At 0.60 both (~0.98 and ~0.72) pass; at 0.75 only ~0.98 passes -> monotonic drop.
            row_060 = next(r for r in sweep if r["similarity_threshold"] == 0.60)
            row_075 = next(r for r in sweep if r["similarity_threshold"] == 0.75)
            self.assertGreater(
                row_060["baseline_pairs_checked_factual"],
                row_075["baseline_pairs_checked_factual"],
            )
            for row in sweep:
                self.assertIn("baseline_pairs_checked_factual", row)
                self.assertIn("baseline_total_factual_contradictions", row)
                self.assertIn("baseline_nli_firing_rate", row)
                self.assertIn("cond4_pos_prefilter_pass_rate", row)
                self.assertIn("cond4_ctrl_prefilter_pass_rate", row)
                self.assertIn("cond4_e2e_auroc", row)
                self.assertIn("cond4_e2e_at_0_70", row)
                self.assertIn("recall", row["cond4_e2e_at_0_70"])
                self.assertIn("f1", row["cond4_e2e_at_0_70"])

            # Invariants I2, I6, I8, I9, D-197, D-198 verified.
            inv = parsed["invariants"]
            self.assertEqual(inv["d197_violations"], 0)
            self.assertEqual(inv["d198_violations"], 0)
            self.assertTrue(inv["i6_default_off_verified"])
            self.assertTrue(inv["i8_clean"])
            self.assertTrue(inv["i9_offline_local_only"])


if __name__ == "__main__":
    unittest.main()
