"""Unit tests for D-211 M4b cross-family G-02/G-08 blind eval & 20-pair touchpoint.

Strictly offline, stdlib-only deterministic tests covering:
- Condition A vs Condition C proposal pairing & randomized blind A/B judge assignment
- VF-03 number & citation preservation via service.verify_panel.build_panel
- VF-02 contra_veto altered-meaning veto recall & contra_veto=None ablation via
  service.meaning_check.meaning_axis_entry and service.proposal_filter.filter_candidates
- VF-01 move-preservation lift (C vs A percentage points) & 0.990 dedup filtering
- D-199 20-pair touchpoint schema validation (zero I8 aggregate scores, honest
  provenance, public open-license arXiv text only)
- Cross-family model family verification & I9 stdlib-only import hygiene
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from analysis.entailment import (
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    EntailmentResult,
)
from experiments import d211_m4_g02_g08_eval as mod
from service.move_check import LAYER_PROVISIONAL, MovePrediction
from service.vectors import Level, LevelVector


class TestCrossFamilyAndBlindAssignment(unittest.TestCase):
    def test_cross_family_verification(self) -> None:
        self.assertTrue(mod.is_cross_family("c0.gemma-26b-gguf", "c2.qwen3.8-27b-hq"))
        self.assertTrue(mod.is_cross_family("gemma-26b-gguf", "qwen3.8-27b-hq"))
        self.assertFalse(mod.is_cross_family("c0.gemma-26b-gguf", "c2.gemma-26b"))
        self.assertFalse(mod.is_cross_family("qwen3.8-27b-hq", "c0.qwen3.5-4b-gguf"))

    def test_blind_ab_assignment_is_deterministic_and_balanced(self) -> None:
        items = [
            {"id": f"p{i}", "original": f"Orig {i}.", "candidate_a": f"A {i}.", "candidate_c": f"C {i}."}
            for i in range(30)
        ]
        assigned_1 = mod.assign_blind_positions(items, seed=42)
        assigned_2 = mod.assign_blind_positions(items, seed=42)
        self.assertEqual(assigned_1, assigned_2)
        self.assertEqual(len(assigned_1), 30)

        c_first = sum(1 for row in assigned_1 if row["option_1_source"] == "C")
        a_first = sum(1 for row in assigned_1 if row["option_1_source"] == "A")
        self.assertEqual(c_first, 15)
        self.assertEqual(a_first, 15)

        for row in assigned_1:
            if row["option_1_source"] == "C":
                self.assertEqual(row["option_1_text"], row["candidate_c"])
                self.assertEqual(row["option_2_text"], row["candidate_a"])
                self.assertEqual(mod.resolve_blind_verdict("1", row["option_1_source"]), "C")
                self.assertEqual(mod.resolve_blind_verdict("2", row["option_1_source"]), "A")
            else:
                self.assertEqual(row["option_1_text"], row["candidate_a"])
                self.assertEqual(row["option_2_text"], row["candidate_c"])
                self.assertEqual(mod.resolve_blind_verdict("1", row["option_1_source"]), "A")
                self.assertEqual(mod.resolve_blind_verdict("2", row["option_1_source"]), "C")
            self.assertEqual(mod.resolve_blind_verdict("tie", row["option_1_source"]), "tie")

    def test_blind_prompt_does_not_leak_condition_labels(self) -> None:
        prompt = mod.build_blind_judge_prompt(
            original="Accuracy reached 92.4% on ImageNet [12].",
            intended_move="report_finding_or_observation",
            option_1="ImageNet accuracy reached 92.4% [12].",
            option_2="The model performed well on the benchmark.",
        )
        self.assertNotIn("Condition A", prompt)
        self.assertNotIn("Condition C", prompt)
        self.assertNotIn("baseline", prompt.lower())
        self.assertNotIn("exemplar", prompt.lower())
        self.assertIn("Option 1", prompt)
        self.assertIn("Option 2", prompt)


class TestVerificationMetrics(unittest.TestCase):
    def test_vf03_number_citation_preservation(self) -> None:
        pairs = [
            (
                "Our method achieves 94.2% accuracy with 12.5 ms latency [14].",
                "The proposed approach reaches 94.2% accuracy at 12.5 ms latency [14].",
            ),
            (
                "Error dropped by 18.0% across 4 benchmarks [7].",
                "Error dropped substantially across all benchmarks.",
            ),
        ]
        summary = mod.compute_vf03_preservation(pairs)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["preserved_count"], 1)
        self.assertAlmostEqual(summary["preservation_rate"], 0.5, places=4)
        self.assertTrue(summary["per_pair"][0]["preserved"])
        self.assertFalse(summary["per_pair"][1]["preserved"])
        self.assertIn("num:18.0%", summary["per_pair"][1]["missing"])

    def test_vf02_contra_veto_recall_and_ablation_and_filter_candidates(self) -> None:
        def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
            # Subtle polarity/scope shift: high entailment (0.55) so without contra_veto
            # it slips past a 0.50 threshold, but contradiction_prob=0.40 triggers contra_veto=0.35
            if "never" in hypothesis or "decreases" in hypothesis:
                return EntailmentResult(
                    label=LABEL_ENTAILS,
                    entailment_prob=0.55,
                    neutral_prob=0.05,
                    contradiction_prob=0.40,
                    rationale="subtle contradiction signal",
                )
            if "opposite" in hypothesis:
                return EntailmentResult(
                    label=LABEL_CONTRADICTS,
                    entailment_prob=0.05,
                    neutral_prob=0.10,
                    contradiction_prob=0.85,
                    rationale="explicit contradiction",
                )
            return EntailmentResult(
                label=LABEL_ENTAILS,
                entailment_prob=0.91,
                neutral_prob=0.07,
                contradiction_prob=0.02,
                rationale="entails",
            )

        altered_pairs = [
            ("Training increases convergence speed.", "Training decreases convergence speed."),
            ("The method always converges.", "The method never converges."),
            ("Results are positive.", "Results are the opposite."),
        ]
        paraphrase_pairs = [
            ("Training increases convergence speed.", "Convergence speed rises during training."),
            ("The method always converges.", "The procedure reliably converges."),
        ]

        res_veto = mod.evaluate_vf02_contra_veto(
            altered_pairs=altered_pairs,
            paraphrase_pairs=paraphrase_pairs,
            entailment_fn=fake_nli,
            contra_veto=0.35,
            meaning_threshold=0.50,
        )
        res_none = mod.evaluate_vf02_contra_veto(
            altered_pairs=altered_pairs,
            paraphrase_pairs=paraphrase_pairs,
            entailment_fn=fake_nli,
            contra_veto=None,
            meaning_threshold=0.50,
        )

        # With contra_veto=0.35, all 3 altered pairs are vetoed (recall=1.0), 0 false vetoes
        self.assertAlmostEqual(res_veto["altered_meaning_veto_recall"], 1.0, places=4)
        self.assertAlmostEqual(res_veto["paraphrase_false_veto_rate"], 0.0, places=4)
        self.assertEqual(res_veto["filter_hidden_on_altered_when_g08_active"], 3)

        # Without contra_veto (None), only the explicit contradiction is caught (1/3)
        self.assertAlmostEqual(res_none["altered_meaning_veto_recall"], 1.0 / 3.0, places=4)
        self.assertGreater(
            res_veto["altered_meaning_veto_recall"],
            res_none["altered_meaning_veto_recall"],
        )

    def test_vf01_move_preservation_lift_and_0990_dedup(self) -> None:
        def fake_classifier(text: str) -> MovePrediction:
            if "conclude" in text.lower() or "demonstrate" in text.lower():
                return MovePrediction(
                    move="states_own_conclusion",
                    confidence=0.92,
                    layer=LAYER_PROVISIONAL,
                    source="fake-modernbert",
                )
            return MovePrediction(
                move="context_background",
                confidence=0.80,
                layer=LAYER_PROVISIONAL,
                source="fake-modernbert",
            )

        items = [
            {
                "intended_move": "states_own_conclusion",
                "candidate_a": "Here is some general text about the topic.",
                "candidate_c": "We conclude that the proposed method scales cleanly.",
            },
            {
                "intended_move": "states_own_conclusion",
                "candidate_a": "We demonstrate strong accuracy.",
                "candidate_c": "We demonstrate strong accuracy on all splits.",
            },
        ]
        vf01 = mod.compute_vf01_move_preservation(items, classifier_fn=fake_classifier)
        self.assertAlmostEqual(vf01["move_preservation_a"], 0.5, places=4)
        self.assertAlmostEqual(vf01["move_preservation_c"], 1.0, places=4)
        self.assertAlmostEqual(vf01["move_preservation_lift_pp"], 50.0, places=2)

        # 0.990 dedup check
        vecs = [
            LevelVector(Level.BLOCK, (1.0, 0.0, 0.0)),
            LevelVector(Level.BLOCK, (0.999, 0.0447, 0.0)),  # cos ~ 0.999 > 0.990 -> dropped
            LevelVector(Level.BLOCK, (0.90, 0.4359, 0.0)),   # cos ~ 0.90 < 0.990 -> kept
        ]
        kept, dropped = mod.dedup_candidates_at_cutoff(
            ["cand 1", "cand 1 dup", "cand 2 distinct"],
            vecs,
            cutoff=0.990,
        )
        self.assertEqual(kept, ("cand 1", "cand 2 distinct"))
        self.assertEqual(dropped, 1)


class TestTouchpointSchemaAndI8I9(unittest.TestCase):
    def _make_valid_touchpoint(self, count: int = 20) -> dict:
        pairs = []
        for i in range(count):
            orig = f"Our experiment yields {10 + i}.5% improvement over baseline [1]."
            cand_a = f"The experiment gives an improvement over the baseline."
            cand_c = f"Our experiment achieves a {10 + i}.5% gain over the baseline [1]."
            panel_c = mod.build_eval_panel(
                original=orig,
                candidate=cand_c,
                intended_move="report_finding_or_observation",
                classifier_fn=lambda _t: MovePrediction(
                    move="report_finding_or_observation",
                    confidence=0.9,
                    layer=LAYER_PROVISIONAL,
                    source="test",
                ),
                entailment_fn=lambda _a, _b: EntailmentResult(
                    label=LABEL_ENTAILS,
                    entailment_prob=0.9,
                    neutral_prob=0.08,
                    contradiction_prob=0.02,
                    rationale="ok",
                ),
                contra_veto=0.35,
            )
            pairs.append(
                mod.build_touchpoint_pair_record(
                    pair_id=f"pair-{i + 1:02d}",
                    doc_id=f"arxiv_cs__2612.{25000 + i}",
                    section="sec-1",
                    heading="Results",
                    intended_move="report_finding_or_observation",
                    original=orig,
                    candidate_a=cand_a,
                    candidate_c=cand_c,
                    panel_c=panel_c,
                    blind_verdict="C",
                    blind_option_1_source="C" if i % 2 == 0 else "A",
                )
            )
        return mod.build_touchpoint_payload(
            pairs=pairs,
            generator_model="c0.gemma-26b-gguf",
            verifier_model="c2.qwen3.8-27b-hq",
        )

    def test_touchpoint_schema_valid_and_zero_i8_aggregates(self) -> None:
        payload = self._make_valid_touchpoint(20)
        errors = mod.validate_touchpoint_payload(payload)
        self.assertEqual(errors, [])
        self.assertEqual(payload["expert_count"], 0)
        self.assertIn("provisional", payload["basis"].lower())
        self.assertEqual(len(payload["pairs"]), 20)

    def test_touchpoint_validator_rejects_i8_aggregate_and_private_doc(self) -> None:
        payload = self._make_valid_touchpoint(20)
        payload["pairs"][0]["overall_score"] = 0.99
        payload["pairs"][1]["doc_id"] = "private_manuscript_01"
        payload["pairs"][2]["grade"] = "A"
        payload["pairs"][3]["letter_grade"] = "A+"
        errors = mod.validate_touchpoint_payload(payload)
        self.assertTrue(any("overall_score" in e for e in errors))
        self.assertTrue(any("grade" in e for e in errors))
        self.assertTrue(any("letter_grade" in e for e in errors))
        self.assertTrue(any("arxiv" in e.lower() for e in errors))

    def test_fair_condition_a_prompt_and_candidate_selection_and_empty_guard(self) -> None:
        orig = "Our method reaches 94.2% accuracy [14]."
        prompt_a = mod.build_condition_a_prompt(orig)
        self.assertIn("for clarity while preserving its meaning, numbers, and citations", prompt_a)
        self.assertNotIn("simpler and more general in tone", prompt_a.lower())
        self.assertIn(orig, prompt_a)

        chosen = mod.select_preferred_candidate(
            [
                "Our method reaches high accuracy.",
                "The proposed method achieves 94.2% accuracy [14].",
            ],
            orig,
        )
        self.assertEqual(chosen, "The proposed method achieves 94.2% accuracy [14].")

        with self.assertRaises(ValueError):
            mod.select_preferred_candidate([], orig)

    def test_touchpoint_index_striding_evenly_spaced(self) -> None:
        indices = mod.select_touchpoint_indices(36, 20)
        self.assertEqual(len(indices), 20)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 35)
        self.assertEqual(indices, sorted(set(indices)))
        # Verify matches round(i * (36 - 1) / (20 - 1))
        expected = [round(i * 35 / 19) for i in range(20)]
        self.assertEqual(indices, expected)

    def test_vf02_meaning_threshold_sweep(self) -> None:
        def fake_nli(premise: str, hypothesis: str) -> EntailmentResult:
            if "altered" in premise.lower() or "altered" in hypothesis.lower():
                return EntailmentResult(LABEL_CONTRADICTS, 0.10, 0.10, 0.80, "altered")
            return EntailmentResult(LABEL_ENTAILS, 0.72, 0.25, 0.03, "paraphrase")

        sweep = mod.evaluate_vf02_meaning_threshold_sweep(
            altered_pairs=[("Original text.", "Altered text.")],
            paraphrase_pairs=[("Original text.", "Paraphrased text.")],
            entailment_fn=fake_nli,
            contra_veto=0.35,
        )
        self.assertEqual(sorted(sweep.keys()), ["0.60", "0.70", "0.80"])
        # At 0.60 and 0.70, entailment=0.72 is NOT falsely vetoed; at 0.80 it IS falsely vetoed
        self.assertAlmostEqual(sweep["0.60"]["paraphrase_false_veto_rate"], 0.0, places=4)
        self.assertAlmostEqual(sweep["0.70"]["paraphrase_false_veto_rate"], 0.0, places=4)
        self.assertAlmostEqual(sweep["0.80"]["paraphrase_false_veto_rate"], 1.0, places=4)
        for k in ("0.60", "0.70", "0.80"):
            self.assertAlmostEqual(sweep[k]["altered_meaning_veto_recall"], 1.0, places=4)

    def test_i9_stdlib_only_import_hygiene(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, experiments.d211_m4_g02_g08_eval; "
                    "bad = {'torch', 'transformers', 'numpy', 'onnxruntime'} & set(sys.modules); "
                    "assert not bad, f'forbidden imports: {bad}'; "
                    "print('I9_OK')"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("I9_OK", proc.stdout)

    def test_stage1_condition_c_requests_structured_text_and_records_prompt_format(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            work_dir = Path(tmpdir)
            ex_path = work_dir / "exemplars_000.jsonl"
            ex_path.write_text("", encoding="utf-8")
            passage = {
                "id": "arxiv_cs__2612.25001::sec-1:s0",
                "doc_id": "arxiv_cs__2612.25001",
                "section": "sec-1",
                "heading": "Results",
                "text": "Our model reaches 94.2% accuracy [14].",
                "move": "report_finding_or_observation",
                "move_confidence": 0.91,
                "move_accepted": True,
                "has_support": True,
                "support_tokens": ["cite:14", "num:94.2%"],
                "neighbours_before": ["Earlier baseline reached 88.0% [10]."],
                "neighbours_after": ["Future work extends this to larger benchmarks."],
                "section_sents": ["Our model reaches 94.2% accuracy [14]."],
                "sent_index": 0,
                "exemplars_path": str(ex_path),
            }
            (work_dir / "stage0_passages.jsonl").write_text(
                json.dumps(passage) + "\n", encoding="utf-8"
            )

            seen_kwargs: list[dict] = []

            class FakeBaselineClient:
                def __init__(self, *args, **kwargs):
                    pass

                def complete(self, prompt, sampling):
                    return "Our model achieves 94.2% accuracy [14]."

            def fake_generate_proposal(**kwargs):
                seen_kwargs.append(dict(kwargs))
                return {
                    "candidates": [{"text": "Our approach reaches 94.2% accuracy [14]."}],
                    "exemplar_ids": ["ex-1"],
                    "generation_run_id": "a" * 64,
                }

            with (
                mock.patch.object(mod, "_LocalProposalLLMClient", FakeBaselineClient),
                mock.patch.object(mod, "generate_proposal", side_effect=fake_generate_proposal),
            ):
                meta = mod.run_stage1_propose(
                    work_dir=work_dir,
                    gateway_url="http://127.0.0.1:9292/v1",
                    model="gemma-26b-gguf",
                    gq_lease_id="test-lease",
                )

            self.assertEqual(len(seen_kwargs), 1)
            self.assertEqual(seen_kwargs[0].get("prompt_format"), "structured_text")
            self.assertEqual(meta.get("prompt_format"), "structured_text")
            saved_meta = json.loads((work_dir / "stage1_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_meta.get("prompt_format"), "structured_text")


if __name__ == "__main__":
    unittest.main()
