"""Tests for analysis/live_meaning_calibration_pilot.py (R313/A801, VF-02/VF-08/G-08).

Verifies:
- Zero top-level heavy ML imports (torch, transformers, numpy, scipy, sklearn).
- Streaming pairs.jsonl loader and safe-path guards (refuses corpus/, test_half,
  private annotations, and tracked repo output paths outside output/).
- Deterministic hard-negative perturbation generator (polarity flip, quantifier
  flip, comparator/scope reversal) without mutating inputs.
- All 3 bidirectional NLI scoring arms (arm_a_min_entail, arm_b_contra_penalized,
  arm_c_contra_veto across veto_tau in {0.30, 0.50, 0.70}).
- Exact tie-aware Mann-Whitney AUROC and per-category false-accept / false-hide
  rates across VF-08 filter_candidates thresholds (0.35..0.90).
- Invariant I6 default-OFF verification (meaning_axis_entry require_gate=True ->
  not_available with 0 calls; filter_candidates -> gate_active=False, hidden_count=0).
- Atomic 0o600 counts-only summary.json with zero raw passage text and explicit
  provisional framing (expert_count=0, cost_usd=0.0, not a G-08 gate verdict).
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
import analysis.live_meaning_calibration_pilot as cal


class TestTopLevelImports(unittest.TestCase):
    """Invariant I9: zero top-level heavy ML imports."""

    def test_no_top_level_heavy_ml_imports(self) -> None:
        src_path = Path(cal.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        forbidden = {"torch", "transformers", "numpy", "scipy", "sklearn"}
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertEqual(top_imports & forbidden, set())


class TestSafePathGuardsAndStreamingLoader(unittest.TestCase):
    def test_validate_input_path_refuses_private_and_corpus_paths(self) -> None:
        for bad in (
            "/work/embed-write/corpus/doc1.jsonl",
            "/work/embed-write/output/test_half/pairs.jsonl",
            "/work/embed-write/output/private_eval/pairs.jsonl",
            "/work/embed-write/annotations/expert.jsonl",
            "/work/embed-write/.env",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cal.validate_input_path(bad)

    def test_validate_input_path_allows_public_ood_pairs(self) -> None:
        p = cal.validate_input_path(
            "/work/embed-write/output/g08-meaning-pilot-r313/pairs.jsonl"
        )
        self.assertTrue(str(p).endswith("pairs.jsonl"))

    def test_validate_output_path_refuses_tracked_repo_paths(self) -> None:
        repo_root = Path(cal.__file__).resolve().parent.parent
        with self.assertRaises(ValueError):
            cal.validate_output_path(repo_root / "docs" / "summary.json")
        with self.assertRaises(ValueError):
            cal.validate_output_path(repo_root / "analysis" / "summary.json")
        # output/ inside repo is allowed (gitignored)
        allowed = cal.validate_output_path(
            repo_root / "output" / "g08-meaning-calibration-r313"
        )
        self.assertTrue(str(allowed).endswith("g08-meaning-calibration-r313"))

    def test_stream_pairs_jsonl_yields_records_and_rejects_forbidden_use(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "pairs.jsonl"
            records = [
                {
                    "pair_id": "d1::s0::preserved_paraphrase",
                    "source_id": "d1::s0",
                    "doc_id": "d1",
                    "section_id": "sec1",
                    "condition": "preserved_paraphrase",
                    "meaning_preserved_expected": True,
                    "original": "The treatment always increases yield significantly.",
                    "candidate": "The therapy consistently raises yield substantially.",
                },
                {
                    "pair_id": "d1::s0::altered_meaning",
                    "source_id": "d1::s0",
                    "doc_id": "d1",
                    "section_id": "sec1",
                    "condition": "altered_meaning",
                    "meaning_preserved_expected": False,
                    "original": "The treatment always increases yield significantly.",
                    "candidate": "The treatment reduces yield slightly.",
                },
            ]
            ok_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
            streamed = list(cal.stream_pairs_jsonl(ok_path))
            self.assertEqual(len(streamed), 2)
            self.assertEqual(streamed[0]["pair_id"], "d1::s0::preserved_paraphrase")

            bad_path = Path(tmp) / "bad_use.jsonl"
            bad_rec = dict(records[0], use="test_half")
            bad_path.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                list(cal.stream_pairs_jsonl(bad_path))


class TestHardNegativeGenerator(unittest.TestCase):
    def test_deterministic_hard_negatives_cover_all_three_subtypes_without_mutation(
        self,
    ) -> None:
        sources = [
            {
                "source_id": "doc1::s0",
                "doc_id": "doc1",
                "section_id": "sec1",
                "original": "All participants were significantly more likely to improve after treatment.",
            },
            {
                "source_id": "doc2::s0",
                "doc_id": "doc2",
                "section_id": "sec1",
                "original": "The catalyst is not active when most samples show higher temperatures.",
            },
        ]
        snapshot = json.dumps(sources, sort_keys=True)

        run1 = cal.generate_hard_negatives(sources)
        run2 = cal.generate_hard_negatives(sources)

        self.assertEqual(run1, run2)
        self.assertEqual(json.dumps(sources, sort_keys=True), snapshot)

        subtypes = {item["perturbation_type"] for item in run1}
        self.assertEqual(
            subtypes,
            {"polarity_flip", "quantifier_flip", "comparator_scope_reversal"},
        )
        for item in run1:
            self.assertEqual(item["condition"], cal.COND_HARD_NEGATIVE)
            self.assertFalse(item["meaning_preserved_expected"])
            self.assertNotEqual(item["original"], item["candidate"])


class TestScoringArmsAndAuroc(unittest.TestCase):
    def test_arm_formulas(self) -> None:
        fwd = EntailmentResult(LABEL_ENTAILS, 0.80, 0.05, 0.15, "")
        bwd = EntailmentResult(LABEL_CONTRADICTS, 0.40, 0.10, 0.50, "")

        # min_entail = 0.40, max_contra = 0.50
        self.assertAlmostEqual(cal.score_arm_a(0.80, 0.40, 0.15, 0.50), 0.40, places=6)
        self.assertAlmostEqual(
            cal.score_arm_b(0.80, 0.40, 0.15, 0.50), 0.40 * (1.0 - 0.50), places=6
        )
        self.assertAlmostEqual(
            cal.score_arm_c(0.80, 0.40, 0.15, 0.50, veto_tau=0.30), 0.0, places=6
        )
        self.assertAlmostEqual(
            cal.score_arm_c(0.80, 0.40, 0.15, 0.50, veto_tau=0.50), 0.0, places=6
        )
        self.assertAlmostEqual(
            cal.score_arm_c(0.80, 0.40, 0.15, 0.50, veto_tau=0.70), 0.40, places=6
        )

        arms = cal.compute_arm_scores(fwd, bwd)
        self.assertEqual(
            set(arms.keys()),
            {
                "arm_a_min_entail",
                "arm_b_contra_penalized",
                "arm_c_contra_veto_0.30",
                "arm_c_contra_veto_0.50",
                "arm_c_contra_veto_0.70",
            },
        )
        self.assertAlmostEqual(arms["arm_a_min_entail"], 0.40, places=6)
        self.assertAlmostEqual(arms["arm_b_contra_penalized"], 0.20, places=6)
        self.assertAlmostEqual(arms["arm_c_contra_veto_0.50"], 0.0, places=6)
        self.assertAlmostEqual(arms["arm_c_contra_veto_0.70"], 0.40, places=6)

    def test_mann_whitney_auroc_exact_with_ties(self) -> None:
        self.assertEqual(cal.mann_whitney_auroc([0.9, 0.8], [0.2, 0.1]), 1.0)
        self.assertEqual(cal.mann_whitney_auroc([0.1, 0.2], [0.8, 0.9]), 0.0)
        self.assertEqual(cal.mann_whitney_auroc([0.5, 0.5], [0.5, 0.5]), 0.5)
        self.assertIsNone(cal.mann_whitney_auroc([], [0.5]))


class TestEndToEndCalibrationPilot(unittest.TestCase):
    def test_run_calibration_pilot_end_to_end_with_injected_scorer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pairs_path = tmp_path / "pairs.jsonl"
            out_dir = tmp_path / "out"

            sentinel_orig = "SENTINEL_UNIQUE_ORIGINAL_PASSAGE_TEXT_DO_NOT_LEAK"
            sentinel_cand = "SENTINEL_UNIQUE_CANDIDATE_PASSAGE_TEXT_DO_NOT_LEAK"
            sample_pairs = [
                {
                    "pair_id": "d1::s0::preserved_paraphrase",
                    "source_id": "d1::s0",
                    "doc_id": "d1",
                    "section_id": "s1",
                    "condition": "preserved_paraphrase",
                    "meaning_preserved_expected": True,
                    "original": f"{sentinel_orig} always increases yield significantly.",
                    "candidate": f"{sentinel_cand} consistently raises yield substantially.",
                },
                {
                    "pair_id": "d1::s0::altered_meaning",
                    "source_id": "d1::s0",
                    "doc_id": "d1",
                    "section_id": "s1",
                    "condition": "altered_meaning",
                    "meaning_preserved_expected": False,
                    "original": f"{sentinel_orig} always increases yield significantly.",
                    "candidate": "The treatment reverses yield and is not effective.",
                },
                {
                    "pair_id": "d1::s0::unrelated_same_doc",
                    "source_id": "d1::s0",
                    "doc_id": "d1",
                    "section_id": "s1",
                    "condition": "unrelated_same_doc",
                    "meaning_preserved_expected": False,
                    "original": f"{sentinel_orig} always increases yield significantly.",
                    "candidate": "A completely unrelated sentence about telescope optics.",
                },
                {
                    "pair_id": "d1::s0::number_perturbed",
                    "source_id": "d1::s0",
                    "doc_id": "d1",
                    "section_id": "s1",
                    "condition": "number_perturbed",
                    "meaning_preserved_expected": False,
                    "original": f"{sentinel_orig} always increases yield significantly.",
                    "candidate": f"{sentinel_orig} always increases yield by 999%.",
                },
            ]
            pairs_path.write_text(
                "\n".join(json.dumps(r) for r in sample_pairs) + "\n", encoding="utf-8"
            )

            # Injected batch scorer:
            # - preserved_paraphrase: high entailment (0.95), tiny contradiction (0.01)
            # - altered_meaning: entailment=0.50 AND contradiction=0.50 (sums to 1.0)
            #   -> arm_a (0.50) false-accepts at 0.50, while arm_b (0.25) and arm_c_0.50 (0.0) catch it!
            # - hard_negative / unrelated / number_perturbed: low entailment (0.10), high contra (0.80)
            def _fake_batch_scorer(
                text_pairs: list[tuple[str, str]],
            ) -> list[EntailmentResult]:
                out: list[EntailmentResult] = []
                for prem, hyp in text_pairs:
                    both = f"{prem} || {hyp}"
                    if "consistently raises" in both:
                        out.append(EntailmentResult(LABEL_ENTAILS, 0.95, 0.04, 0.01, ""))
                    elif "reverses yield" in both:
                        out.append(EntailmentResult(LABEL_CONTRADICTS, 0.50, 0.00, 0.50, ""))
                    else:
                        out.append(EntailmentResult(LABEL_CONTRADICTS, 0.10, 0.10, 0.80, ""))
                return out

            summary = cal.run_calibration_pilot(
                pairs_path=pairs_path,
                out_dir=out_dir,
                batch_scorer=_fake_batch_scorer,
            )

            # 1. Provisional framing & I6 default-OFF verified
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["cost_usd"], 0.0)
            self.assertEqual(summary["g08_verdict"], "not_a_gate_verdict")
            self.assertTrue(summary["i6_default_off_check"]["verified"])
            self.assertEqual(
                summary["i6_default_off_check"]["meaning_axis_status"], "not_available"
            )
            self.assertEqual(summary["i6_default_off_check"]["entailment_fn_calls"], 0)
            self.assertFalse(summary["i6_default_off_check"]["filter_gate_active"])
            self.assertEqual(summary["i6_default_off_check"]["filter_hidden_count"], 0)

            # 2. All 5 arm keys present and arm_b/arm_c improve altered_meaning false-accept at 0.50
            arms = summary["arms"]
            self.assertIn("arm_a_min_entail", arms)
            self.assertIn("arm_b_contra_penalized", arms)
            self.assertIn("arm_c_contra_veto_0.50", arms)

            def _sweep_at(arm_name: str, thr: float) -> dict[str, object]:
                for row in arms[arm_name]["threshold_sweep"]:
                    if abs(row["threshold"] - thr) < 1e-9:
                        return row
                raise AssertionError(f"threshold {thr} not found")

            self.assertEqual(_sweep_at("arm_a_min_entail", 0.50)["altered_meaning_false_accept_rate"], 1.0)
            self.assertEqual(_sweep_at("arm_b_contra_penalized", 0.50)["altered_meaning_false_accept_rate"], 0.0)
            self.assertEqual(_sweep_at("arm_c_contra_veto_0.50", 0.50)["altered_meaning_false_accept_rate"], 0.0)
            self.assertEqual(_sweep_at("arm_b_contra_penalized", 0.50)["paraphrase_false_hide_rate"], 0.0)

            # 3. summary.json exists, 0o600, counts-only (zero raw passage text)
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            mode = stat.S_IMODE(os.stat(summary_path).st_mode)
            self.assertEqual(mode, 0o600)
            raw_text = summary_path.read_text(encoding="utf-8")
            self.assertNotIn(sentinel_orig, raw_text)
            self.assertNotIn(sentinel_cand, raw_text)


if __name__ == "__main__":
    unittest.main()
