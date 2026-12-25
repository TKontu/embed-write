"""TDD unit tests for analysis.validate_source_coverage (D-192 Priority 3)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from analysis.entailment import (
    EntailmentResult,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.validate_source_coverage import (
    DEFAULT_SWEEP_THRESHOLDS,
    mann_whitney_auroc,
    run_validation,
    threshold_sweep,
    validate_input_path,
    validate_output_path,
)


def _write_synthetic_jsonl(path: Path) -> None:
    """Create 3 synthetic multi-section public docs with unique sentinel tokens."""
    records = [
        # Doc A: 3 sections
        {
            "doc": "doc_alpha",
            "section": "sec_a1",
            "use": "public",
            "paragraphs": [
                {
                    "text": "SENTINEL_ALPHA_S1_A. SENTINEL_ALPHA_S1_B.",
                    "frame": [
                        "SENTINEL_ALPHA_S1_A alpha topic one.",
                        "SENTINEL_ALPHA_S1_B alpha topic two.",
                        "SENTINEL_ALPHA_S1_C alpha topic three.",
                    ],
                }
            ],
        },
        {
            "doc": "doc_alpha",
            "section": "sec_a2",
            "use": "public",
            "paragraphs": [
                {
                    "text": "SENTINEL_ALPHA_S2_A. SENTINEL_ALPHA_S2_B.",
                    "frame": [
                        "SENTINEL_ALPHA_S2_A alpha second section one.",
                        "SENTINEL_ALPHA_S2_B alpha second section two.",
                        "SENTINEL_ALPHA_S2_C alpha second section three.",
                    ],
                }
            ],
        },
        # Doc B: 2 sections
        {
            "doc": "doc_beta",
            "section": "sec_b1",
            "use": "public",
            "paragraphs": [
                {
                    "text": "SENTINEL_BETA_S1_A. SENTINEL_BETA_S1_B.",
                    "frame": [
                        "SENTINEL_BETA_S1_A beta topic one.",
                        "SENTINEL_BETA_S1_B beta topic two.",
                        "SENTINEL_BETA_S1_C beta topic three.",
                    ],
                }
            ],
        },
        {
            "doc": "doc_beta",
            "section": "sec_b2",
            "use": "public",
            "paragraphs": [
                {
                    "text": "SENTINEL_BETA_S2_A. SENTINEL_BETA_S2_B.",
                    "frame": [
                        "SENTINEL_BETA_S2_A beta second section one.",
                        "SENTINEL_BETA_S2_B beta second section two.",
                        "SENTINEL_BETA_S2_C beta second section three.",
                    ],
                }
            ],
        },
        # Doc C: 2 sections
        {
            "doc": "doc_gamma",
            "section": "sec_c1",
            "use": "public",
            "paragraphs": [
                {
                    "text": "SENTINEL_GAMMA_S1_A. SENTINEL_GAMMA_S1_B.",
                    "frame": [
                        "SENTINEL_GAMMA_S1_A gamma topic one.",
                        "SENTINEL_GAMMA_S1_B gamma topic two.",
                        "SENTINEL_GAMMA_S1_C gamma topic three.",
                    ],
                }
            ],
        },
        {
            "doc": "doc_gamma",
            "section": "sec_c2",
            "use": "public",
            "paragraphs": [
                {
                    "text": "SENTINEL_GAMMA_S2_A. SENTINEL_GAMMA_S2_B.",
                    "frame": [
                        "SENTINEL_GAMMA_S2_A gamma second section one.",
                        "SENTINEL_GAMMA_S2_B gamma second section two.",
                        "SENTINEL_GAMMA_S2_C gamma second section three.",
                    ],
                }
            ],
        },
    ]
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


def _orthogonal_fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic embedder giving each section an orthogonal subspace."""
    # Map each section tag to a dedicated axis so same-section sentences have high cosine
    # and different-section / different-doc sentences have 0.0 cosine.
    axes = [
        "ALPHA_S1",
        "ALPHA_S2",
        "BETA_S1",
        "BETA_S2",
        "GAMMA_S1",
        "GAMMA_S2",
    ]
    out: list[list[float]] = []
    for text in texts:
        vec = [0.0] * len(axes)
        matched = False
        for i, tag in enumerate(axes):
            if tag in text:
                vec[i] = 1.0
                matched = True
                break
        if not matched:
            vec[0] = 1.0
        out.append(vec)
    return out


def _fake_directional_nli(premise: str, hypothesis: str) -> EntailmentResult:
    """Exact match entails strongly; otherwise neutral with low entailment."""
    if premise == hypothesis:
        return EntailmentResult(
            label=LABEL_ENTAILS,
            entailment_prob=0.96,
            neutral_prob=0.03,
            contradiction_prob=0.01,
            rationale="",
        )
    return EntailmentResult(
        label=LABEL_NEUTRAL,
        entailment_prob=0.04,
        neutral_prob=0.92,
        contradiction_prob=0.04,
        rationale="",
    )


class TestValidateSourceCoverage(unittest.TestCase):
    def test_end_to_end_offline_validation_and_zero_text_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_path = tmp_dir / "public_synthetic.jsonl"
            out_path = tmp_dir / "summary.json"
            _write_synthetic_jsonl(jsonl_path)

            summary = run_validation(
                input_path=jsonl_path,
                out_path=out_path,
                seed=192301,
                facts_per_doc=2,
                top_k=3,
                embed_fn=_orthogonal_fake_embed,
                nli_fn=_fake_directional_nli,
            )

            self.assertTrue(out_path.is_file())
            mode = os.stat(out_path).st_mode & 0o777
            self.assertEqual(mode, 0o600)

            raw_json = out_path.read_text(encoding="utf-8")
            # Zero raw text leakage: none of the sentinel strings may appear anywhere.
            self.assertNotIn("SENTINEL_", raw_json)
            self.assertNotIn("alpha topic", raw_json)
            self.assertNotIn("beta topic", raw_json)
            self.assertNotIn("gamma topic", raw_json)
            # Zero aggregate quality / coherence keys (I8 + D-197).
            lower_json = raw_json.lower()
            for banned in ("quality", "coherence"):
                self.assertNotIn(banned, lower_json)

            self.assertEqual(summary["runtime"]["docs_evaluated"], 3)
            self.assertEqual(summary["runtime"]["total_facts_per_condition"], 6)
            self.assertEqual(summary["expert_count"], 0)
            self.assertEqual(summary["flag_name"], "source_coverage")
            self.assertIs(summary["flag_default_enabled"], False)

            # Layer checks: retrieval_only is provisional, retrieval_plus_nli is confirmed.
            for cond in ("present_intact", "omitted_section_drop", "omitted_cross_doc"):
                self.assertEqual(
                    summary["conditions"]["retrieval_only"][cond]["layer"],
                    "provisional",
                )
                self.assertEqual(
                    summary["conditions"]["retrieval_plus_nli"][cond]["layer"],
                    "confirmed",
                )

            # Clean separation: AUROC == 1.0 for both modes and both omission controls.
            for mode_name in ("retrieval_only", "retrieval_plus_nli"):
                for pair_name in ("present_vs_cross_doc", "present_vs_section_drop"):
                    sep = summary["separation"][mode_name][pair_name]
                    self.assertEqual(sep["auroc_similarity"], 1.0)
                    self.assertEqual(sep["strict_unaddressed"]["recall"], 1.0)
                    self.assertEqual(sep["strict_unaddressed"]["precision"], 1.0)
                    self.assertEqual(sep["strict_unaddressed"]["f1"], 1.0)
                    if mode_name == "retrieval_plus_nli":
                        self.assertEqual(sep["auroc_entailment"], 1.0)
                    else:
                        self.assertIsNone(sep["auroc_entailment"])

            # Present intact facts should all be addressed; omitted controls unaddressed.
            self.assertEqual(
                summary["conditions"]["retrieval_plus_nli"]["present_intact"]["addressed_count"],
                6,
            )
            self.assertEqual(
                summary["conditions"]["retrieval_plus_nli"]["omitted_cross_doc"]["unaddressed_count"],
                6,
            )
            self.assertEqual(
                summary["conditions"]["retrieval_plus_nli"]["omitted_section_drop"]["unaddressed_count"],
                6,
            )

    def test_mann_whitney_auroc_exact(self) -> None:
        self.assertEqual(mann_whitney_auroc([0.9, 0.8, 0.7], [0.3, 0.2, 0.1]), 1.0)
        self.assertEqual(mann_whitney_auroc([0.1, 0.2, 0.3], [0.7, 0.8, 0.9]), 0.0)
        self.assertEqual(mann_whitney_auroc([0.5, 0.5], [0.5, 0.5]), 0.5)
        # Mixed ties: pos=[0.5, 0.8], neg=[0.5, 0.2] -> pairs: (0.5,0.5)=0.5, (0.5,0.2)=1, (0.8,0.5)=1, (0.8,0.2)=1 => 3.5/4 = 0.875
        self.assertAlmostEqual(
            mann_whitney_auroc([0.5, 0.8], [0.5, 0.2]) or 0.0,
            0.875,
            places=12,
        )
        self.assertIsNone(mann_whitney_auroc([], [0.5]))
        self.assertIsNone(mann_whitney_auroc([0.5], []))

    def test_threshold_sensitivity_sweep_monotonicity(self) -> None:
        present = [0.92, 0.82, 0.72, 0.62]
        omitted = [0.20, 0.40, 0.50, 0.70]
        rows = threshold_sweep(present, omitted, DEFAULT_SWEEP_THRESHOLDS)
        self.assertEqual(len(rows), len(DEFAULT_SWEEP_THRESHOLDS))
        recalls = [r["recall"] for r in rows]
        specificities = [r["specificity"] for r in rows]
        # As threshold rises, recall of omitted facts is non-decreasing and specificity is non-increasing.
        for a, b in zip(recalls, recalls[1:]):
            self.assertLessEqual(a, b)
        for a, b in zip(specificities, specificities[1:]):
            self.assertGreaterEqual(a, b)
        # At threshold 0.35: omitted<0.35 is [0.20] -> recall=0.25, present<0.35 is [] -> precision=1.0
        self.assertAlmostEqual(rows[0]["recall"], 0.25)
        self.assertAlmostEqual(rows[0]["precision"], 1.0)
        # At threshold 0.85: omitted<0.85 is all 4 -> recall=1.0, present<0.85 is 3 -> precision=4/7
        self.assertAlmostEqual(rows[-1]["recall"], 1.0)
        self.assertAlmostEqual(rows[-1]["precision"], 4.0 / 7.0, places=6)

    def test_path_guards_refuse_private_test_half_and_tracked_repo_outputs(self) -> None:
        with self.assertRaises(ValueError):
            validate_input_path("/work/embed-write/output/moves/test_half.jsonl")
        with self.assertRaises(ValueError):
            validate_input_path("/tmp/private_corpus.jsonl")
        with self.assertRaises(ValueError):
            validate_input_path("/tmp/PRIVATE/docs.jsonl")

        repo_root = Path(__file__).resolve().parent.parent
        with self.assertRaises(ValueError):
            validate_output_path(repo_root / "docs" / "leak.json")
        with self.assertRaises(ValueError):
            validate_output_path(repo_root / "analysis" / "summary.json")
        with self.assertRaises(ValueError):
            validate_output_path(repo_root / "summary.json")

        # Allowed paths: temp dir and repo output/ dir
        with tempfile.TemporaryDirectory() as tmp:
            ok_tmp = validate_output_path(Path(tmp) / "summary.json")
            self.assertTrue(str(ok_tmp).endswith("summary.json"))
        ok_out = validate_output_path(
            Path("/work/embed-write/output/d192-source-coverage-r313/validation_summary.json")
        )
        self.assertTrue(str(ok_out).endswith("validation_summary.json"))

    def test_refuses_test_half_record_inside_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bad_jsonl = tmp_dir / "sneaky.jsonl"
            bad_jsonl.write_text(
                json.dumps(
                    {
                        "doc": "d1",
                        "section": "s1",
                        "use": "test_half",
                        "paragraphs": [{"frame": ["One.", "Two."]}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                run_validation(
                    input_path=bad_jsonl,
                    embed_fn=_orthogonal_fake_embed,
                    nli_fn=_fake_directional_nli,
                )

    def test_zero_top_level_ml_imports(self) -> None:
        code = (
            "import sys; "
            "import analysis.validate_source_coverage; "
            "bad = [m for m in ('torch', 'transformers') if m in sys.modules]; "
            "assert not bad, f'unexpected ML imports: {bad}'"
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
            f"subprocess failed: stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )


if __name__ == "__main__":
    unittest.main()
