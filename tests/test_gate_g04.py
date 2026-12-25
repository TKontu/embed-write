"""Tests for G-04 formal gate runner (experiments/gates/g04.py) and preregistration."""

from __future__ import annotations

import copy
import json
import random
import tempfile
import unittest
from pathlib import Path

from analysis.visibility import load_visibility_policy
from experiments.gates import g04
from experiments.preregistration import PreregistrationError, load as load_prereg
from experiments.runner import run_gate, serialize
from scripts.lint_result import lint as lint_result_md

PASSING_MARKS = (
    "hedged",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "causal_or_explanatory",
    "signposting_or_metadiscourse",
)


def _synthetic_mv123(
    *,
    role_error: float = 0.21,
    role_error_accepted: float = 0.064,
    role_coverage: float = 0.54,
    soc_error_050: float = 0.0988,
    soc_error_threshold: float = 0.1005,
    mark_error_050: float = 0.04,
    mark_error_threshold: float = 0.045,
    i9_violations: int = 0,
    read_sentences_score_higher: object = False,
) -> dict:
    marks = {}
    mark_kappas = {}
    for m in PASSING_MARKS:
        marks[m] = {
            "n_agreed": 1800,
            "n_positive": 250,
            "threshold": 0.45,
            "kappa_050": 0.85,
            "kappa_050_ci": {"lo": 0.80, "hi": 0.90, "n_valid_draws": 2000},
            "error_050": mark_error_050,
            "error_050_ci": {
                "lo": max(0.0, mark_error_050 - 0.01),
                "hi": min(1.0, mark_error_050 + 0.01),
                "n_valid_draws": 2000,
            },
            "error_050_within_mv90_bar": mark_error_050 <= 0.10,
            "kappa_threshold": 0.86,
            "kappa_threshold_ci": {"lo": 0.81, "hi": 0.91, "n_valid_draws": 2000},
            "error_threshold": mark_error_threshold,
            "error_threshold_ci": {
                "lo": max(0.0, mark_error_threshold - 0.01),
                "hi": min(1.0, mark_error_threshold + 0.01),
                "n_valid_draws": 2000,
            },
            "error_threshold_within_mv90_bar": mark_error_threshold <= 0.10,
        }
        mark_kappas[m] = 0.85
    marks["states_own_conclusion"] = {
        "n_agreed": 1700,
        "n_positive": 680,
        "threshold": 0.45,
        "kappa_050": 0.7953,
        "kappa_050_ci": {"lo": 0.7523, "hi": 0.8304, "n_valid_draws": 2000},
        "error_050": soc_error_050,
        "error_050_ci": {
            "lo": max(0.0, soc_error_050 - 0.02),
            "hi": min(1.0, soc_error_050 + 0.02),
            "n_valid_draws": 2000,
        },
        "error_050_within_mv90_bar": soc_error_050 <= 0.10,
        "kappa_threshold": 0.7924,
        "kappa_threshold_ci": {"lo": 0.7453, "hi": 0.8326, "n_valid_draws": 2000},
        "error_threshold": soc_error_threshold,
        "error_threshold_ci": {
            "lo": max(0.0, soc_error_threshold - 0.02),
            "hi": min(1.0, soc_error_threshold + 0.02),
            "n_valid_draws": 2000,
        },
        "error_threshold_within_mv90_bar": soc_error_threshold <= 0.10,
    }
    mark_kappas["states_own_conclusion"] = 0.7953

    return {
        "row": "MV-123",
        "freeze_sha256": "a" * 64,
        "bundle_sha256": "b" * 64,
        "counts": {
            "documents": 29,
            "sections": 603,
            "sections_left_out": 0,
            "planned_sentences": 2074,
            "read_by_mv42_sentences": 1397,
            "unread_by_mv42_sentences": 677,
        },
        "cautions": {"read_sentences_score_higher": read_sentences_score_higher},
        "verdicts": {
            "reader_agreement_verdict": "ood_teachers_reliable",
            "role_verdict": "strong_ood_generalization",
            "marks_verdict": "all_7_passing_marks_generalize",
            "read_sentences_score_higher": read_sentences_score_higher,
        },
        "verdict_metrics": {
            "document_overlap": 0,
            "section_overlap": 0,
            "unit_overlap": 0,
            "training_units": 353,
            "test_half_documents": 29,
            "i9_violations": i9_violations,
            "reader_coverage": 0.9735,
            "n_agreed_roles": 1348,
            "reader_role_kappa": 0.6082,
            "reader_role_kappa_ci_lo": 0.5615,
            "outside_rate": 0.0359,
            "role_kappa": 0.7460,
            "role_kappa_ci_lo": 0.7008,
            "mark_kappas_050": mark_kappas,
        },
        "unread_verdicts": {
            "reader_agreement_verdict": "ood_teachers_reliable",
            "role_verdict": "strong_ood_generalization",
            "marks_verdict": "all_7_passing_marks_generalize",
            "read_sentences_score_higher": read_sentences_score_higher,
        },
        "unread_verdict_metrics": {
            "i9_violations": i9_violations,
            "n_agreed_roles": 451,
            "role_kappa": 0.7908,
        },
        "contrast": {
            "role_kappa": {
                "read": 0.7218,
                "unread": 0.7908,
                "difference": -0.0690,
                "ci": {"lo": -0.1321, "hi": 0.00001, "n_valid_draws": 2000},
            },
            "reader_role_kappa": {
                "read": 0.6090,
                "unread": 0.6024,
                "difference": 0.0066,
                "ci": {"lo": -0.0738, "hi": 0.0974, "n_valid_draws": 2000},
            },
        },
        "readings": {
            "primary": {
                "n_sentences": 2074,
                "n_documents": 29,
                "readers": {
                    "coverage": 0.9735,
                    "role_kappa": 0.6082,
                    "role_kappa_ci": {"lo": 0.5615, "hi": 0.6534, "n_valid_draws": 2000},
                    "outside_rate": 0.0359,
                },
                "role": {
                    "n_agreed": 1348,
                    "kappa": 0.7460,
                    "kappa_ci": {"lo": 0.7008, "hi": 0.7888, "n_valid_draws": 2000},
                    "error": role_error,
                    "error_ci": {
                        "lo": max(0.0, role_error - 0.03),
                        "hi": min(1.0, role_error + 0.03),
                        "n_valid_draws": 2000,
                    },
                    "beside": {
                        "mv135_role_accept_tau": 0.7301686230853879,
                        "mv135_role_temperature": 1.7187544612595582,
                    },
                },
                "role_cutoff": {
                    "tau": 0.7301686230853879,
                    "basis": "sentences with an agreed role",
                    "coverage": role_coverage,
                    "coverage_ci": {"lo": 0.4970, "hi": 0.5869, "n_valid_draws": 2000},
                    "error_accepted": role_error_accepted,
                    "error_accepted_ci": {"lo": 0.0434, "hi": 0.0900, "n_valid_draws": 2000},
                    "coverage_of_all_sentences": 0.4402,
                },
                "calibration": {
                    "role": {
                        "raw": {"ece": 0.0621, "nll": 0.6740},
                        "with_temperature": {"ece": 0.0573, "nll": 0.6318},
                    }
                },
                "marks": marks,
            },
            "unread_by_mv42": {
                "n_sentences": 677,
                "n_documents": 14,
                "role": {
                    "n_agreed": 451,
                    "kappa": 0.7908,
                    "kappa_ci": {"lo": 0.7239, "hi": 0.8419, "n_valid_draws": 2000},
                    "error": 0.1685,
                    "error_ci": {"lo": 0.1300, "hi": 0.2100, "n_valid_draws": 2000},
                },
                "role_cutoff": {
                    "tau": 0.7301686230853879,
                    "coverage": 0.5787,
                    "error_accepted": 0.0575,
                },
            },
        },
    }


def _synthetic_ood06() -> dict:
    return {
        "row": "OOD-06",
        "freeze_sha256": "c" * 64,
        "llm_built": True,
        "provisional": True,
        "cutoffs": {"deberta_nli_bidir_min": {"cutoff": 5.5625}},
        "verdicts": {
            "ood06_cutoff_transfer_verdict": "cutoff_transfers",
            "primary_arm": "deberta_nli_bidir_min",
            "recap_in_prose": "unmeasured",
        },
        "arms": {
            "deberta_nli_bidir_min": {
                "all": {
                    "recall_paraphrase": {
                        "point": 0.95625, "ci_lo": 0.9333, "ci_hi": 0.9750,
                        "n_correct": 459, "n_pairs": 480, "status": "measured",
                    },
                    "recap_specificity": {
                        "point": 0.925926, "ci_lo": 0.8241, "ci_hi": 0.9917,
                        "n_correct": 100, "n_pairs": 108, "status": "measured",
                    },
                    "topical_overlap_specificity": {
                        "point": 0.970833, "ci_lo": 0.9458, "ci_hi": 0.9917,
                        "n_correct": 233, "n_pairs": 240, "status": "measured",
                    },
                },
                "gutenberg_prose": {
                    "recap_specificity": {
                        "point": 0.583333, "ci_lo": 0.1667, "ci_hi": 1.0,
                        "n_correct": 7, "n_pairs": 12, "status": "unmeasured",
                    },
                },
            }
        },
    }


def _synthetic_ood07() -> dict:
    return {
        "row": "OOD-07",
        "freeze_sha256": "d" * 64,
        "cutoff": 5.5625,
        "reading": "the cut-off holds",
        "llm_built": True,
        "provisional": True,
        "families": {
            "gemma": {
                "figures": {
                    "all": {
                        "recall": {
                            "point": 0.9375, "ci_lo": 0.9000, "ci_hi": 0.9708,
                            "numerator": 225, "denominator": 240,
                        },
                        "difference": {
                            "point": -0.01875, "ci_lo": -0.0500, "ci_hi": 0.0125,
                        },
                    }
                }
            },
            "granite": {
                "figures": {
                    "all": {
                        "recall": {
                            "point": 0.90795, "ci_lo": 0.8708, "ci_hi": 0.9414,
                            "numerator": 217, "denominator": 239,
                        },
                        "difference": {
                            "point": -0.048117, "ci_lo": -0.0816, "ci_hi": -0.0126,
                        },
                    }
                }
            },
        },
    }


def _synthetic_ood08(*, turned_planted: int = 10, turned_topical: int = 7) -> dict:
    return {
        "row": "OOD-08",
        "freeze_sha256": "e" * 64,
        "reading": "no gain shown",
        "llm_built": True,
        "provisional": True,
        "figures": {
            "all": {
                "F": {
                    "balanced_accuracy": {"point": 0.963542, "ci_lo": 0.9500, "ci_hi": 0.9760},
                    "recall": {"point": 0.95625, "ci_lo": 0.9333, "ci_hi": 0.9750, "numerator": 459, "denominator": 480},
                    "topical_specificity": {"point": 0.970833, "ci_lo": 0.9458, "ci_hi": 0.9917, "numerator": 233, "denominator": 240},
                },
                "B": {
                    "balanced_accuracy": {"point": 0.961458, "ci_lo": 0.9479, "ci_hi": 0.9750},
                    "recall": {"point": 0.964583, "ci_lo": 0.9437, "ci_hi": 0.9833, "numerator": 463, "denominator": 480},
                    "topical_specificity": {"point": 0.958333, "ci_lo": 0.9333, "ci_hi": 0.9792, "numerator": 230, "denominator": 240},
                },
                "difference": {
                    "balanced_accuracy": {"point": -0.002083, "ci_lo": -0.0146, "ci_hi": 0.0115},
                },
            }
        },
        "turned": {
            "all": {
                "planted_repetition": {"band": 46, "right": turned_planted - 3, "wrong": 3},
                "topical_overlap": {"band": 9, "right": 2, "wrong": turned_topical - 2},
            }
        },
    }


def _base_config(**mv_kwargs) -> dict:
    return {
        "mv123": _synthetic_mv123(**mv_kwargs),
        "ood06": _synthetic_ood06(),
        "ood07": _synthetic_ood07(),
        "ood08": _synthetic_ood08(),
    }


class G04PreregistrationTest(unittest.TestCase):
    def test_preregistration_g04_is_valid_confirmed_record(self):
        rec = load_prereg("g04")
        self.assertEqual(rec["gate"], "g04")
        self.assertIn("D-191", rec["confirmed_by"])
        policy = rec["policy"]
        self.assertEqual(policy["show_provisional_max"], 0.1)
        self.assertEqual(policy["cautious_max"], 0.3)
        self.assertEqual(policy["states_own_conclusion_threshold"], 0.5)
        self.assertEqual(policy["g04_5_requirement"]["status_when_absent"], "pending_g04_5_operator_audit")
        self.assertIn("D-100", policy["g04_3_framing"])


class G04RunnerCoreTest(unittest.TestCase):
    def test_run_gate_compatible_and_deterministic(self):
        cfg = _base_config()
        a = run_gate(g04.run, seed=42, config=cfg)
        b = run_gate(g04.run, seed=42, config=cfg)
        self.assertEqual(a["manifest"]["gate"], "g04")
        self.assertEqual(a["manifest"]["preregistration"]["gate"], "g04")
        self.assertEqual(serialize(a["result"]), serialize(b["result"]))

    def test_run_accepts_single_config_arg_or_rng_and_config(self):
        cfg = _base_config()
        one_arg = g04.run(cfg)
        two_arg = g04.run(random.Random(0), cfg)
        self.assertEqual(serialize(one_arg), serialize(two_arg))

    def test_run_gate_refuses_without_preregistration(self):
        with tempfile.TemporaryDirectory() as root, self.assertRaises(PreregistrationError):
            run_gate(g04.run, seed=0, config=_base_config(), preregistration_root=root)

    def test_all_three_visibility_bands_and_boundaries(self):
        # <= 0.10 -> show_provisional; 0.10 < r <= 0.30 -> cautious; > 0.30 -> hide_provisional
        self.assertEqual(g04.visibility_mode(0.0), "show_provisional")
        self.assertEqual(g04.visibility_mode(0.10), "show_provisional")
        self.assertEqual(g04.visibility_mode(0.1001), "cautious")
        self.assertEqual(g04.visibility_mode(0.30), "cautious")
        self.assertEqual(g04.visibility_mode(0.3001), "hide_provisional")
        self.assertEqual(g04.visibility_mode(1.0), "hide_provisional")

        # Test all three bands flowing through g04.run
        out_show = g04.run(_base_config(role_error=0.08))
        self.assertEqual(out_show["visibility"]["move"]["mode"], "show_provisional")

        out_cautious = g04.run(_base_config(role_error=0.21))
        self.assertEqual(out_cautious["visibility"]["move"]["mode"], "cautious")

        out_hide = g04.run(_base_config(role_error=0.35))
        self.assertEqual(out_hide["visibility"]["move"]["mode"], "hide_provisional")

    def test_states_own_conclusion_evaluated_at_050_per_d191_option_a(self):
        # Even though bundle error_threshold is 0.1005 (> 0.10), D-191 Option A evaluates at 0.50 (0.0988 <= 0.10)
        out = g04.run(_base_config(soc_error_050=0.0988, soc_error_threshold=0.1005))
        soc = out["heads"]["marks"]["states_own_conclusion"]
        self.assertEqual(soc["evaluated_threshold"], 0.5)
        self.assertAlmostEqual(soc["disagreement_rate"], 0.0988, places=6)
        self.assertAlmostEqual(soc["bundle_error"], 0.1005, places=6)
        self.assertEqual(soc["visibility_mode"], "show_provisional")
        self.assertEqual(out["visibility"]["states_own_conclusion"]["mode"], "show_provisional")

    def test_pending_g04_5_when_answers_absent_and_provenance(self):
        out = g04.run(_base_config())
        self.assertEqual(out["verdict_hint"], "pending_g04_5_operator_audit")
        self.assertFalse(out["g04_5_supplied"])
        self.assertEqual(
            out["provenance"]["mv123"],
            "LLM-built, provisional, no expert judgment",
        )
        self.assertEqual(
            out["provenance"]["redundancy_ood"],
            "LLM-built, provisional, no expert judgment",
        )
        self.assertEqual(out["provenance"]["g04_5"], "not_supplied")
        self.assertIn("D-100", out["g04_3_note"])
        self.assertIs(out["mv123"]["verdicts"]["read_sentences_score_higher"], False)

    def test_g04_5_operator_audit_supplied(self):
        cfg = _base_config()
        cfg["g04_5_answers"] = {
            "n_audited": 50,
            "n_true_positive": 47,
            "auditor": "operator",
        }
        out = g04.run(cfg)
        self.assertTrue(out["g04_5_supplied"])
        self.assertEqual(out["verdict_hint"], "ready_for_operator_verdict")
        self.assertEqual(out["provenance"]["g04_5"], "operator_audit")
        self.assertAlmostEqual(out["g04_5"]["precision"], 0.94, places=6)
        self.assertAlmostEqual(out["g04_5"]["false_flag_rate"], 0.06, places=6)
        self.assertEqual(out["visibility"]["redundancy"]["mode"], "show_provisional")

        # High false-flag rate in operator audit pushes redundancy to hide_provisional
        cfg_bad = _base_config()
        cfg_bad["g04_5_answers"] = {
            "n_audited": 50,
            "n_true_positive": 30,
            "auditor": "operator",
        }
        out_bad = g04.run(cfg_bad)
        self.assertAlmostEqual(out_bad["g04_5"]["false_flag_rate"], 0.40, places=6)
        self.assertEqual(out_bad["visibility"]["redundancy"]["mode"], "hide_provisional")

    def test_g04_5_operator_touchpoint_dict_and_cli(self):
        touchpoint = {
            "mode": "operator_touchpoint",
            "decision_ref": "D-194",
            "observed_at": "2026-12-25T05:46:00Z",
            "page": "g04-5-redundancy-r313-v2",
            "observation": "it recognizes repetition quite well",
            "satisfied": True,
            "auditor": "operator",
        }
        cfg = _base_config()
        cfg["g04_5_touchpoint"] = touchpoint
        out = g04.run(cfg)
        self.assertTrue(out["g04_5_supplied"])
        self.assertEqual(out["verdict_hint"], "ready_for_operator_verdict")
        self.assertEqual(out["provenance"]["g04_5"], "operator_touchpoint")
        self.assertAlmostEqual(out["visibility"]["redundancy"]["disagreement_rate"], 17 / 720, places=4)
        self.assertEqual(out["visibility"]["redundancy"]["mode"], "show_provisional")
        self.assertIn("D-194", out["visibility"]["redundancy"]["basis"])
        self.assertIn("operator touchpoint", out["visibility"]["redundancy"]["basis"].lower())

        md = g04.render_markdown(out)
        self.assertEqual(lint_result_md(md), [])
        self.assertIn("D-194", md)
        self.assertIn("operator_touchpoint", md)
        self.assertIn("it recognizes repetition quite well", md)

        # CLI --g04-5-touchpoint path
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mv_p = tmp_path / "mv123.json"
            o6_p = tmp_path / "ood06.json"
            o7_p = tmp_path / "ood07.json"
            o8_p = tmp_path / "ood08.json"
            tp_p = tmp_path / "touchpoint.json"
            out_dir = tmp_path / "draft_out"
            mv_p.write_text(json.dumps(_synthetic_mv123()), encoding="utf-8")
            o6_p.write_text(json.dumps(_synthetic_ood06()), encoding="utf-8")
            o7_p.write_text(json.dumps(_synthetic_ood07()), encoding="utf-8")
            o8_p.write_text(json.dumps(_synthetic_ood08()), encoding="utf-8")
            tp_p.write_text(json.dumps(touchpoint), encoding="utf-8")

            rc = g04.main([
                "--mv123", str(mv_p),
                "--ood06", str(o6_p),
                "--ood07", str(o7_p),
                "--ood08", str(o8_p),
                "--g04-5-touchpoint", str(tp_p),
                "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0)
            saved = json.loads((out_dir / "g04_draft.json").read_text(encoding="utf-8"))
            self.assertTrue(saved["g04_5_supplied"])
            self.assertEqual(saved["verdict_hint"], "ready_for_operator_verdict")
            self.assertEqual(saved["provenance"]["g04_5"], "operator_touchpoint")

    def test_pr1793_nits_threshold_none_guards_and_dynamic_doc_count(self):
        # 1. evaluated_threshold equals bundle_threshold when error_threshold > error_050
        cfg = _base_config(mark_error_050=0.04, mark_error_threshold=0.06)
        out = g04.run(cfg)
        self.assertAlmostEqual(out["heads"]["marks"]["hedged"]["evaluated_threshold"], 0.45, places=6)

        cfg_050 = _base_config(mark_error_050=0.06, mark_error_threshold=0.04)
        out_050 = g04.run(cfg_050)
        self.assertAlmostEqual(out_050["heads"]["marks"]["hedged"]["evaluated_threshold"], 0.50, places=6)

        # 2. render_markdown handles optional None floats without crashing
        cfg_nones = _base_config()
        cfg_nones["mv123"]["contrast"]["reader_role_kappa"] = {}
        cfg_nones["mv123"]["readings"]["unread_by_mv42"]["role_cutoff"] = {}
        cfg_nones["ood07"]["families"]["gemma"]["figures"]["all"]["difference"] = {}
        cfg_nones["ood07"]["families"]["granite"]["figures"]["all"]["difference"] = {}
        # 3. Basis uses mv["counts"]["documents"] dynamically
        cfg_nones["mv123"]["counts"]["documents"] = 42
        out_nones = g04.run(cfg_nones)
        md_nones = g04.render_markdown(out_nones)
        self.assertEqual(lint_result_md(md_nones), [])
        self.assertIn("population: 42 private test_half docs", md_nones)
        self.assertNotIn("population: 29 private test_half docs", md_nones)


class G04FailClosedTest(unittest.TestCase):
    def test_refuses_nonzero_or_invalid_i9_violations(self):
        with self.assertRaisesRegex(ValueError, "i9_violations"):
            g04.run(_base_config(i9_violations=1))
        cfg = _base_config()
        del cfg["mv123"]["verdict_metrics"]["i9_violations"]
        with self.assertRaisesRegex(ValueError, "i9_violations"):
            g04.run(cfg)
        cfg_bool = _base_config()
        cfg_bool["mv123"]["verdict_metrics"]["i9_violations"] = False
        with self.assertRaisesRegex(ValueError, "i9_violations"):
            g04.run(cfg_bool)

    def test_refuses_missing_or_non_bool_read_sentences_score_higher(self):
        for bad in ("false", 0, 1, None):
            with self.assertRaisesRegex(ValueError, "read_sentences_score_higher"):
                g04.run(_base_config(read_sentences_score_higher=bad))
        cfg = _base_config()
        del cfg["mv123"]["verdicts"]["read_sentences_score_higher"]
        with self.assertRaisesRegex(ValueError, "read_sentences_score_higher"):
            g04.run(cfg)

    def test_cli_refuses_writing_to_experiments_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mv_p = tmp_path / "mv123.json"
            o6_p = tmp_path / "ood06.json"
            o7_p = tmp_path / "ood07.json"
            o8_p = tmp_path / "ood08.json"
            mv_p.write_text(json.dumps(_synthetic_mv123()), encoding="utf-8")
            o6_p.write_text(json.dumps(_synthetic_ood06()), encoding="utf-8")
            o7_p.write_text(json.dumps(_synthetic_ood07()), encoding="utf-8")
            o8_p.write_text(json.dumps(_synthetic_ood08()), encoding="utf-8")

            # Refuse real repo experiments/results
            repo_results = Path(__file__).resolve().parent.parent / "experiments" / "results"
            g04_before = (
                (repo_results / "G-04.md").read_text(encoding="utf-8")
                if (repo_results / "G-04.md").exists()
                else None
            )
            rc = g04.main([
                "--mv123", str(mv_p),
                "--ood06", str(o6_p),
                "--ood07", str(o7_p),
                "--ood08", str(o8_p),
                "--out", str(repo_results),
            ])
            self.assertNotEqual(rc, 0)
            g04_after = (
                (repo_results / "G-04.md").read_text(encoding="utf-8")
                if (repo_results / "G-04.md").exists()
                else None
            )
            self.assertEqual(g04_before, g04_after)
            self.assertFalse((repo_results / "g04_draft.md").exists())
            self.assertFalse((repo_results / "g04_draft.json").exists())

            # Also refuse any path ending in experiments/results
            fake_results = tmp_path / "experiments" / "results"
            rc2 = g04.main([
                "--mv123", str(mv_p),
                "--ood06", str(o6_p),
                "--ood07", str(o7_p),
                "--ood08", str(o8_p),
                "--out", str(fake_results),
            ])
            self.assertNotEqual(rc2, 0)
            self.assertFalse(fake_results.exists())

    def test_refuses_invalid_g04_5_touchpoint_and_conflicting_inputs(self):
        base_tp = {
            "mode": "operator_touchpoint",
            "decision_ref": "D-194",
            "observed_at": "2026-12-25T05:46:00Z",
            "page": "g04-5-redundancy-r313-v2",
            "observation": "it recognizes repetition quite well",
            "satisfied": True,
            "auditor": "operator",
        }
        # satisfied != True or non-bool
        for bad_sat in (False, 1, "true", None):
            cfg = _base_config()
            tp = dict(base_tp, satisfied=bad_sat)
            cfg["g04_5_touchpoint"] = tp
            with self.assertRaisesRegex(ValueError, "satisfied"):
                g04.run(cfg)

        # missing or blank decision_ref
        for bad_ref in (None, "", "   "):
            cfg = _base_config()
            tp = dict(base_tp, decision_ref=bad_ref)
            cfg["g04_5_touchpoint"] = tp
            with self.assertRaisesRegex(ValueError, "decision_ref"):
                g04.run(cfg)

        # missing or blank observation
        for bad_obs in (None, "", "   "):
            cfg = _base_config()
            tp = dict(base_tp, observation=bad_obs)
            cfg["g04_5_touchpoint"] = tp
            with self.assertRaisesRegex(ValueError, "observation"):
                g04.run(cfg)

        # both g04_5_answers and g04_5_touchpoint in run()
        cfg_both = _base_config()
        cfg_both["g04_5_answers"] = {"n_audited": 50, "n_true_positive": 47}
        cfg_both["g04_5_touchpoint"] = base_tp
        with self.assertRaisesRegex(ValueError, "g04_5"):
            g04.run(cfg_both)

        # both --g04-5-answers and --g04-5-touchpoint in CLI
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mv_p = tmp_path / "mv123.json"
            o6_p = tmp_path / "ood06.json"
            o7_p = tmp_path / "ood07.json"
            o8_p = tmp_path / "ood08.json"
            ans_p = tmp_path / "answers.json"
            tp_p = tmp_path / "touchpoint.json"
            out_dir = tmp_path / "out"
            mv_p.write_text(json.dumps(_synthetic_mv123()), encoding="utf-8")
            o6_p.write_text(json.dumps(_synthetic_ood06()), encoding="utf-8")
            o7_p.write_text(json.dumps(_synthetic_ood07()), encoding="utf-8")
            o8_p.write_text(json.dumps(_synthetic_ood08()), encoding="utf-8")
            ans_p.write_text(json.dumps({"n_audited": 50, "n_true_positive": 47}), encoding="utf-8")
            tp_p.write_text(json.dumps(base_tp), encoding="utf-8")
            rc = g04.main([
                "--mv123", str(mv_p),
                "--ood06", str(o6_p),
                "--ood07", str(o7_p),
                "--ood08", str(o8_p),
                "--g04-5-answers", str(ans_p),
                "--g04-5-touchpoint", str(tp_p),
                "--out", str(out_dir),
            ])
            self.assertNotEqual(rc, 0)


class G04MarkdownAndVisibilityRoundTripTest(unittest.TestCase):
    def test_draft_markdown_lints_and_round_trips_with_analysis_visibility(self):
        out = g04.run(_base_config())
        md = g04.render_markdown(out)

        # Must pass scripts/lint_result.py with 0 problems
        problems = lint_result_md(md)
        self.assertEqual(problems, [], f"lint_result problems: {problems}")

        # Must always quote read_sentences_score_higher beside MV-123 verdicts
        self.assertIn("read_sentences_score_higher = false", md)
        self.assertIn("pending_g04_5_operator_audit", md)
        self.assertIn("LLM-built, provisional, no expert judgment", md)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            # As emitted (draft), verdict is NOT passed -> load_visibility_policy fails closed
            (p / "G-04.md").write_text(md, encoding="utf-8")
            draft_policy = load_visibility_policy(p)
            self.assertFalse(draft_policy.gate_passed)
            self.assertEqual(draft_policy.mode_for("move"), "hide_provisional")

            # With synthetic ## Verdict passed header, visibility table parses cleanly
            passed_md = md.replace(
                "## Verdict\npending_g04_5_operator_audit",
                "## Verdict\npassed — operator (synthetic test)",
            )
            (p / "G-04.md").write_text(passed_md, encoding="utf-8")
            policy = load_visibility_policy(p)
            self.assertTrue(policy.gate_passed)
            self.assertEqual(policy.mode_for("move"), "cautious")
            self.assertAlmostEqual(policy.disagreement_rates["move"], 0.21, places=4)
            self.assertEqual(policy.mode_for("redundancy"), "show_provisional")
            self.assertEqual(policy.mode_for("states_own_conclusion"), "show_provisional")
            self.assertAlmostEqual(policy.disagreement_rates["states_own_conclusion"], 0.0988, places=4)
            for mark in PASSING_MARKS:
                self.assertEqual(policy.mode_for(mark), "show_provisional")

    def test_cli_writes_draft_json_and_md_into_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mv_p = tmp_path / "mv123.json"
            o6_dir = tmp_path / "ood06"
            o7_dir = tmp_path / "ood07"
            o8_dir = tmp_path / "ood08"
            out_dir = tmp_path / "draft_out"
            o6_dir.mkdir()
            o7_dir.mkdir()
            o8_dir.mkdir()
            mv_p.write_text(json.dumps(_synthetic_mv123()), encoding="utf-8")
            (o6_dir / "results.json").write_text(json.dumps(_synthetic_ood06()), encoding="utf-8")
            (o7_dir / "results.json").write_text(json.dumps(_synthetic_ood07()), encoding="utf-8")
            (o8_dir / "results.json").write_text(json.dumps(_synthetic_ood08()), encoding="utf-8")

            rc = g04.main([
                "--mv123", str(mv_p),
                "--ood06", str(o6_dir),
                "--ood07", str(o7_dir),
                "--ood08", str(o8_dir),
                "--out", str(out_dir),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "g04_draft.json").is_file())
            self.assertTrue((out_dir / "g04_draft.md").is_file())
            saved = json.loads((out_dir / "g04_draft.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["verdict_hint"], "pending_g04_5_operator_audit")

    def test_repo_g04_result_lints_and_loads_visibility_policy(self):
        repo_results = Path(__file__).resolve().parent.parent / "experiments" / "results"
        g04_md = repo_results / "G-04.md"
        self.assertTrue(g04_md.is_file(), "experiments/results/G-04.md must exist")
        text = g04_md.read_text(encoding="utf-8")
        self.assertEqual(lint_result_md(text), [])
        policy = load_visibility_policy(repo_results)
        self.assertTrue(policy.gate_passed)
        self.assertEqual(policy.mode_for("move"), "cautious")
        self.assertEqual(policy.mode_for("redundancy"), "show_provisional")
        self.assertEqual(policy.mode_for("states_own_conclusion"), "show_provisional")
        for mark in PASSING_MARKS:
            self.assertEqual(policy.mode_for(mark), "show_provisional")


if __name__ == "__main__":
    unittest.main()
