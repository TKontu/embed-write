"""Offline TDD unit tests for D-201 / D-206 Hugging Face package builder.

Runs under `/work/embed-write/.venv/bin/python` with zero GPU / PyTorch required.
Covers I9 lazy imports, D-197/I8 non-directive labels, structured tokenization &
paragraph-boundary chunking, sanitization, license & unbiased model card
generation, self-contained module AST/import hygiene, recursive zero-private
audit, calibration/prediction formatting, and INT8 quantization gating.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from analysis.signals import lint_non_directive_label


SAMPLE_CALIBRATION = {
    "schema_version": "d206-calibration/1",
    "temperatures": {
        "role": 1.1250,
        "hedged": 1.0500,
        "cites_source": 0.9800,
        "quantified": 1.0100,
        "evaluative": 1.0800,
        "comparative_or_contrastive": 1.0300,
        "causal_or_explanatory": 1.0400,
        "signposting_or_metadiscourse": 0.9900,
        "states_own_conclusion": 1.1500,
    },
    "operating_points": {
        "strict_5pct": {
            "role_accept_tau": 0.8400,
            "target_error_ucb90": 0.0500,
            "oof_error": 0.0390,
            "oof_coverage": 0.7120,
        },
        "balanced_10pct": {
            "role_accept_tau": 0.6900,
            "target_error_ucb90": 0.1000,
            "oof_error": 0.0810,
            "oof_coverage": 0.8640,
        },
    },
    "role_accept_tau": 0.8400,
    "mark_thresholds": {
        "hedged": 0.4750,
        "cites_source": 0.5000,
        "quantified": 0.5250,
        "evaluative": 0.4500,
        "comparative_or_contrastive": 0.5000,
        "causal_or_explanatory": 0.4750,
        "signposting_or_metadiscourse": 0.5000,
        "states_own_conclusion": 0.4250,
    },
}

SAMPLE_EVAL_SUMMARY = {
    "schema_version": "d206-eval-summary/1",
    "expert_count": 0,
    "train_docs": 80,
    "eval_docs": 40,
    "eval_sentences": 3360,
    "teachers": ["gemma-26b", "qwen3.8-27b-hq"],
    "license_mode": "gemma_fallback",
    "overall": {
        "role_kappa": {"value": 0.7842, "ci_low": 0.7510, "ci_high": 0.8155},
        "role_macro_f1": {"value": 0.7615, "ci_low": 0.7280, "ci_high": 0.7931},
        "ece": {"value": 0.0241, "ci_low": 0.0170, "ci_high": 0.0325},
        "nll": {"value": 0.5123, "ci_low": 0.4610, "ci_high": 0.5680},
        "brier": {"value": 0.2410, "ci_low": 0.2190, "ci_high": 0.2650},
        "strict_5pct": {
            "tau": 0.8400,
            "selective_error": {"value": 0.0412, "ci_low": 0.0290, "ci_high": 0.0545},
            "coverage": {"value": 0.7015, "ci_low": 0.6580, "ci_high": 0.7420},
        },
        "balanced_10pct": {
            "tau": 0.6900,
            "selective_error": {"value": 0.0835, "ci_low": 0.0680, "ci_high": 0.1010},
            "coverage": {"value": 0.8580, "ci_low": 0.8240, "ci_high": 0.8890},
        },
    },
    "domains": {
        "arxiv": {
            "docs": 30,
            "role_kappa": {"value": 0.8010, "ci_low": 0.7650, "ci_high": 0.8340},
            "role_macro_f1": {"value": 0.7790, "ci_low": 0.7410, "ci_high": 0.8120},
            "strict_5pct_error": {"value": 0.0385, "ci_low": 0.0250, "ci_high": 0.0520},
            "strict_5pct_coverage": {"value": 0.7280, "ci_low": 0.6810, "ci_high": 0.7710},
        },
        "gutenberg": {
            "docs": 10,
            "role_kappa": {"value": 0.7240, "ci_low": 0.6610, "ci_high": 0.7820},
            "role_macro_f1": {"value": 0.6980, "ci_low": 0.6350, "ci_high": 0.7560},
            "strict_5pct_error": {"value": 0.0490, "ci_low": 0.0280, "ci_high": 0.0710},
            "strict_5pct_coverage": {"value": 0.6190, "ci_low": 0.5410, "ci_high": 0.6920},
        },
    },
    "marks": {
        "hedged": {"kappa": {"value": 0.7420, "ci_low": 0.7010, "ci_high": 0.7810}, "f1": {"value": 0.7890, "ci_low": 0.7520, "ci_high": 0.8230}},
        "cites_source": {"kappa": {"value": 0.8810, "ci_low": 0.8490, "ci_high": 0.9100}, "f1": {"value": 0.9040, "ci_low": 0.8780, "ci_high": 0.9280}},
        "quantified": {"kappa": {"value": 0.8350, "ci_low": 0.7990, "ci_high": 0.8680}, "f1": {"value": 0.8710, "ci_low": 0.8400, "ci_high": 0.8990}},
        "evaluative": {"kappa": {"value": 0.7120, "ci_low": 0.6690, "ci_high": 0.7520}, "f1": {"value": 0.7560, "ci_low": 0.7180, "ci_high": 0.7910}},
        "comparative_or_contrastive": {"kappa": {"value": 0.7610, "ci_low": 0.7210, "ci_high": 0.7990}, "f1": {"value": 0.7980, "ci_low": 0.7620, "ci_high": 0.8310}},
        "causal_or_explanatory": {"kappa": {"value": 0.7340, "ci_low": 0.6910, "ci_high": 0.7740}, "f1": {"value": 0.7750, "ci_low": 0.7360, "ci_high": 0.8110}},
        "signposting_or_metadiscourse": {"kappa": {"value": 0.8190, "ci_low": 0.7800, "ci_high": 0.8550}, "f1": {"value": 0.8420, "ci_low": 0.8070, "ci_high": 0.8740}},
        "states_own_conclusion": {"kappa": {"value": 0.6950, "ci_low": 0.6420, "ci_high": 0.7440}, "f1": {"value": 0.7210, "ci_low": 0.6720, "ci_high": 0.7680}},
    },
    "doc_ids": ["should_be_stripped_doc_1"],
    "checkpoint_path": "/work/embed-write/output/d206-public-modernbert-r313/best_model",
}

A824_CALIBRATION_V1 = {
    "schema_version": "d206-calibration-v1",
    "created_utc": "2026-12-26T12:00:00Z",
    "basis": "LLM-built / public-only provisional",
    "expert_count": 0,
    "arm": "A3_section_span_soft_split",
    "seeds": [20260417, 20260418],
    "t_role": 1.3750,
    "t_marks": {
        "hedged": 1.2100,
        "cites_source": 0.8800,
        "quantified": 1.1400,
        "evaluative": 1.3200,
        "comparative_or_contrastive": 0.9300,
        "causal_or_explanatory": 1.1800,
        "signposting_or_metadiscourse": 0.9100,
        "states_own_conclusion": 1.2900,
    },
    "role_accept_tau": 0.8725,
    "tau_5pct": {
        "feasible": True,
        "tau": 0.8725,
        "coverage": 0.6840,
        "err_hat": 0.0365,
        "ucb90": 0.0485,
        "n_eff": 1120.0,
    },
    "tau_10pct": {
        "feasible": True,
        "tau": 0.7150,
        "coverage": 0.8490,
        "err_hat": 0.0790,
        "ucb90": 0.0960,
        "n_eff": 1390.0,
    },
    "mark_taus": {
        "hedged": 0.4200,
        "cites_source": 0.5600,
        "quantified": 0.5350,
        "evaluative": 0.4100,
        "comparative_or_contrastive": 0.4850,
        "causal_or_explanatory": 0.4400,
        "signposting_or_metadiscourse": 0.5450,
        "states_own_conclusion": 0.3950,
    },
}

A824_EVAL_SUMMARY_V1 = {
    "schema_version": "d206-eval-summary-v1",
    "created_utc": "2026-12-26T12:30:00Z",
    "basis": "LLM-built / public-only provisional",
    "expert_count": 0,
    "cloud_spend_usd": 0.0,
    "public_only_verified": True,
    "isolation": {
        "n_train_docs": 80,
        "n_ood_docs": 40,
        "doc_overlap": 0,
        "disallowed_marker_hits": 0,
        "all_licenses_allowed": True,
        "ood_license_counts": {
            "CC BY 4.0": 24,
            "CC BY-SA 4.0": 6,
            "Public Domain (Project Gutenberg)": 10,
        },
    },
    "arm": "A3_section_span_soft_split",
    "ood_n_docs": 40,
    "ood_n_sections": 182,
    "ood_n_sentences": 3412,
    "single_model_ood": {
        "n_total_labelled": 3412,
        "n_role_agreed": 2980,
        "role_kappa": 0.7931,
        "role_macro_f1": 0.7704,
        "role_accuracy": 0.8312,
        "ece": 0.0218,
        "nll": 0.4987,
        "brier": 0.2345,
        "selective_5pct": {"tau": 0.8725, "coverage": 0.6912, "error": 0.0394, "n_accepted": 2060},
        "selective_10pct": {"tau": 0.7150, "coverage": 0.8534, "error": 0.0812, "n_accepted": 2543},
        "marks": {
            "hedged": {"kappa": 0.7511, "f1_pos": 0.7923, "support": 3100, "n_pos": 620, "temperature": 1.21, "tau": 0.42},
            "cites_source": {"kappa": 0.8842, "f1_pos": 0.9071, "support": 3250, "n_pos": 890, "temperature": 0.88, "tau": 0.56},
            "quantified": {"kappa": 0.8415, "f1_pos": 0.8752, "support": 3180, "n_pos": 710, "temperature": 1.14, "tau": 0.535},
            "evaluative": {"kappa": 0.7204, "f1_pos": 0.7618, "support": 3020, "n_pos": 540, "temperature": 1.32, "tau": 0.41},
            "comparative_or_contrastive": {"kappa": 0.7689, "f1_pos": 0.8012, "support": 3110, "n_pos": 480, "temperature": 0.93, "tau": 0.485},
            "causal_or_explanatory": {"kappa": 0.7402, "f1_pos": 0.7814, "support": 3090, "n_pos": 610, "temperature": 1.18, "tau": 0.44},
            "signposting_or_metadiscourse": {"kappa": 0.8235, "f1_pos": 0.8491, "support": 3210, "n_pos": 350, "temperature": 0.91, "tau": 0.545},
            "states_own_conclusion": {"kappa": 0.7018, "f1_pos": 0.7305, "support": 3050, "n_pos": 410, "temperature": 1.29, "tau": 0.395},
        },
        "by_source": {
            "arxiv": {
                "n_agreed": 2260,
                "role_kappa": 0.8123,
                "role_macro_f1": 0.7885,
                "ece": 0.0195,
                "cov_5pct": 0.7210,
                "err_5pct": 0.0361,
            },
            "gutenberg": {
                "n_agreed": 720,
                "role_kappa": 0.7312,
                "role_macro_f1": 0.7044,
                "ece": 0.0288,
                "cov_5pct": 0.5980,
                "err_5pct": 0.0488,
            },
        },
    },
    "single_model_ood_bootstrap": {
        "n_draws": 2000,
        "seed": 20260419,
        "n_docs": 40,
        "ci95": {
            "role_kappa": [0.7610, 0.8240],
            "role_macro_f1": [0.7350, 0.8045],
            "ece": [0.0155, 0.0295],
            "cov_5pct": [0.6480, 0.7340],
            "err_5pct": [0.0275, 0.0520],
            "cov_10pct": [0.8190, 0.8860],
            "err_10pct": [0.0660, 0.0975],
            "arxiv_role_kappa": [0.7780, 0.8450],
            "gutenberg_role_kappa": [0.6720, 0.7890],
            "mark_hedged_kappa": [0.7110, 0.7890],
            "mark_cites_source_kappa": [0.8540, 0.9120],
            "mark_quantified_kappa": [0.8080, 0.8730],
            "mark_evaluative_kappa": [0.6790, 0.7600],
            "mark_comparative_or_contrastive_kappa": [0.7310, 0.8060],
            "mark_causal_or_explanatory_kappa": [0.6990, 0.7790],
            "mark_signposting_or_metadiscourse_kappa": [0.7860, 0.8590],
            "mark_states_own_conclusion_kappa": [0.6520, 0.7490],
        },
    },
}


class TestD206PackageHfRelease(unittest.TestCase):
    def test_lazy_imports_i9(self) -> None:
        """Importing the CLI module must not eagerly import heavy ML deps (I9)."""
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys, experiments.d206_package_hf_release as mod; "
            "assert hasattr(mod, 'package_hf_release'); "
            "heavy = ('torch', 'transformers', 'onnx', 'onnxruntime', 'safetensors', 'tokenizers', 'numpy'); "
            "bad = [dep for dep in heavy if dep in sys.modules]; "
            "assert not bad, f'Heavy ML deps imported eagerly at module load: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}")

    def test_non_directive_labels_d197_i8(self) -> None:
        from experiments import d206_package_hf_release as pkg

        self.assertEqual(len(pkg.ROLE_LABELS), 9)
        self.assertEqual(pkg.ROLE_LABELS[8], "other")
        self.assertEqual(len(pkg.MARK_LABELS), 8)
        self.assertNotIn("epistemic_certainty", pkg.MARK_LABELS)
        self.assertNotIn("states_a_limitation", pkg.MARK_LABELS)
        self.assertIn("states_own_conclusion", pkg.MARK_LABELS)

        for label in (*pkg.ROLE_LABELS, *pkg.MARK_LABELS):
            self.assertEqual(lint_non_directive_label(label), label)
        for key in ("sentence_index", "paragraph_index", "role", "label", "confidence", "accepted", "probabilities", "marks", "probability", "active", "threshold"):
            self.assertEqual(lint_non_directive_label(key), key)

    def test_input_splitting_and_chunking(self) -> None:
        from experiments import d206_package_hf_release as pkg

        # str -> paragraphs & sentences
        paras_from_str = pkg.split_inputs_to_paragraphs(
            "We introduce a new method. It runs on CPU.\n\nResults improve by 4%."
        )
        self.assertEqual(len(paras_from_str), 2)
        self.assertEqual(len(paras_from_str[0]), 2)
        self.assertEqual(len(paras_from_str[1]), 1)

        # list[str] -> single paragraph
        paras_from_list = pkg.split_inputs_to_paragraphs(["First sentence.", "Second sentence."])
        self.assertEqual(paras_from_list, [["First sentence.", "Second sentence."]])

        # list[list[str]] -> preserved
        paras_nested = [["A.", "B."], ["C."]]
        self.assertEqual(pkg.split_inputs_to_paragraphs(paras_nested), paras_nested)

        # Chunking with tiny max_tokens splits on paragraph boundaries and preserves indices
        def fake_encode(text: str) -> list[int]:
            return [100 + i for i, _ in enumerate(text.split())]

        chunks = pkg.build_section_chunks(
            paragraphs=[["one two three", "four five"], ["six seven eight", "nine ten"]],
            encode_fn=fake_encode,
            cls_token_id=1,
            sep_token_id=2,
            heading="Intro",
            max_tokens=16,
        )
        self.assertGreaterEqual(len(chunks), 2)
        seen_pairs = []
        for ch in chunks:
            self.assertLessEqual(len(ch["input_ids"]), 16)
            self.assertEqual(ch["input_ids"][0], 1)
            for s, e, p_idx, s_idx in zip(
                ch["span_starts"], ch["span_ends"], ch["paragraph_indices"], ch["sentence_indices"]
            ):
                self.assertGreaterEqual(s, 1)
                self.assertLess(s, e)
                self.assertEqual(ch["input_ids"][e], 2)
                seen_pairs.append((p_idx, s_idx))
        self.assertEqual(seen_pairs, [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_sanitization_strips_private_paths_and_doc_ids(self) -> None:
        from experiments import d206_package_hf_release as pkg

        raw_tok_cfg = {
            "_name_or_path": "/work/embed-write-train/ModernBERT-large/45bb4654",
            "name_or_path": "/home/dev/local-model",
            "model_max_length": 8192,
            "cls_token": "[CLS]",
            "sep_token": "[SEP]",
        }
        clean_tok = pkg.sanitize_tokenizer_config(raw_tok_cfg)
        self.assertEqual(clean_tok["_name_or_path"], "answerdotai/ModernBERT-large")
        self.assertNotIn("name_or_path", clean_tok)
        self.assertNotIn("/work/", json.dumps(clean_tok))
        self.assertNotIn("/home/", json.dumps(clean_tok))

        clean_eval = pkg.sanitize_eval_summary(SAMPLE_EVAL_SUMMARY)
        self.assertNotIn("doc_ids", clean_eval)
        self.assertNotIn("checkpoint_path", clean_eval)
        self.assertEqual(clean_eval["expert_count"], 0)
        self.assertEqual(clean_eval["train_docs"], 80)
        self.assertEqual(clean_eval["eval_docs"], 40)
        self.assertNotIn("/work/", json.dumps(clean_eval))

    def test_generated_modules_are_self_contained_valid_python(self) -> None:
        from experiments import d206_package_hf_release as pkg

        cfg_src = pkg.render_configuration_module()
        mod_src = pkg.render_modeling_module()
        onnx_src = pkg.render_onnx_inference_module()

        forbidden_repo_imports = {"analysis", "service", "editor", "experiments", "scripts"}
        for name, src in (
            ("configuration_rhetorical_moves.py", cfg_src),
            ("modeling_rhetorical_moves.py", mod_src),
            ("onnx_inference.py", onnx_src),
        ):
            tree = ast.parse(src, filename=name)
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertEqual(imported & forbidden_repo_imports, set(), f"{name} imports repo modules")
            self.assertNotIn("push_to_hub", src)
            self.assertNotIn("HfApi", src)
            self.assertNotIn("upload_folder", src)

        # ONNX inference module must NOT import torch or transformers
        onnx_tree = ast.parse(onnx_src, filename="onnx_inference.py")
        onnx_imports = set()
        for node in ast.walk(onnx_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    onnx_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                onnx_imports.add(node.module.split(".")[0])
        self.assertNotIn("torch", onnx_imports)
        self.assertNotIn("transformers", onnx_imports)
        self.assertIn("tokenizers", onnx_imports)
        self.assertIn("onnxruntime", onnx_imports)
        self.assertIn("numpy", onnx_imports)

    def test_license_files_model_card_and_recursive_privacy_audit(self) -> None:
        from experiments import d206_package_hf_release as pkg

        clean_eval = pkg.sanitize_eval_summary(SAMPLE_EVAL_SUMMARY)
        readme = pkg.render_model_card(clean_eval, SAMPLE_CALIBRATION)

        # YAML frontmatter checks
        self.assertTrue(readme.startswith("---\n"))
        self.assertIn("license: other", readme)
        self.assertIn("license_name: gemma-terms-and-apache-2.0", readme)
        self.assertIn("license_link: NOTICE", readme)
        self.assertIn("base_model: answerdotai/ModernBERT-large", readme)

        # Honest disclosures & 4-decimal metrics
        self.assertIn("expert_count = 0", readme)
        self.assertIn("gemma-26b", readme)
        self.assertIn("qwen3.8-27b-hq", readme)
        self.assertIn("epistemic_certainty", readme)
        self.assertIn("states_a_limitation", readme)
        self.assertIn("0.7842", readme)
        self.assertIn("0.7510", readme)
        self.assertIn("0.8155", readme)
        self.assertIn("AutoModel.from_pretrained", readme)
        self.assertIn("RhetoricalMovesOnnx", readme)
        self.assertNotIn("from onnx.onnx_inference import", readme)
        self.assertIn("spec_from_file_location", readme)

        with tempfile.TemporaryDirectory() as td:
            pkg_dir = Path(td)
            (pkg_dir / "README.md").write_text(readme, encoding="utf-8")
            (pkg_dir / "LICENSE").write_text(pkg.render_license_apache2(), encoding="utf-8")
            (pkg_dir / "NOTICE").write_text(pkg.render_notice(), encoding="utf-8")
            (pkg_dir / "GEMMA_TERMS_OF_USE.md").write_text(pkg.render_gemma_terms(), encoding="utf-8")
            (pkg_dir / "configuration_rhetorical_moves.py").write_text(pkg.render_configuration_module(), encoding="utf-8")
            (pkg_dir / "modeling_rhetorical_moves.py").write_text(pkg.render_modeling_module(), encoding="utf-8")
            (pkg_dir / "calibration.json").write_text(json.dumps(SAMPLE_CALIBRATION, indent=2), encoding="utf-8")
            (pkg_dir / "eval_summary.json").write_text(json.dumps(clean_eval, indent=2), encoding="utf-8")
            onnx_dir = pkg_dir / "onnx"
            onnx_dir.mkdir(parents=True, exist_ok=True)
            (onnx_dir / "onnx_inference.py").write_text(pkg.render_onnx_inference_module(), encoding="utf-8")

            (pkg_dir / "tokenizer.json").write_text(
                json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"discovery": 1234}, "merges": []}}),
                encoding="utf-8",
            )
            report = pkg.audit_hf_package(pkg_dir)
            self.assertTrue(report["passed"], f"Clean package failed audit: {report['findings']}")
            self.assertEqual(report["finding_count"], 0)

            # Inject forbidden tokens one by one and confirm detection
            for token in (
                "/work/embed-write",
                "/home/dev/secret",
                "192.168.0.94",
                "tuomovendelin",
                "mv33",
                "mv-33",
                "mv122",
                "mv-122",
                "mv135",
                "mv-135",
                "test_half",
                "discovery",
                "sk-1234567890",
                "hf_abcdefghij",
                "ghp_secret123",
                "push_to_hub",
                "HfApi",
                "upload_folder",
            ):
                bad_file = onnx_dir / "probe_leak.txt"
                bad_file.write_text(f"leaked {token} here\n", encoding="utf-8")
                bad_report = pkg.audit_hf_package(pkg_dir)
                self.assertFalse(bad_report["passed"], f"Audit missed forbidden token: {token}")
                self.assertGreaterEqual(bad_report["finding_count"], 1)
                bad_file.unlink()

    def test_prediction_formatting_and_int8_gate(self) -> None:
        from experiments import d206_package_hf_release as pkg

        role_logits = [
            [0.1, 0.2, 0.0, 0.0, 4.5, 0.1, 0.0, 0.0, -0.5],
            [0.2, 0.3, 0.2, 0.1, 0.4, 0.5, 0.2, 0.1, 0.0],
        ]
        mark_logits = [
            [-2.0, 3.0, 2.5, -1.5, -2.0, -1.0, -3.0, -2.5],
            [2.0, -3.0, -2.0, 1.5, 0.0, 0.5, -1.0, 2.5],
        ]
        preds = pkg.format_sentence_predictions(
            role_logits=role_logits,
            mark_logits=mark_logits,
            paragraph_indices=[0, 1],
            sentence_indices=[0, 0],
            calibration=SAMPLE_CALIBRATION,
            operating_point="strict_5pct",
        )
        self.assertEqual(len(preds), 2)
        self.assertEqual(preds[0]["role"]["label"], "describe_method_or_procedure")
        self.assertTrue(preds[0]["role"]["accepted"])
        self.assertFalse(preds[1]["role"]["accepted"])
        self.assertTrue(preds[0]["marks"]["cites_source"]["active"])
        self.assertTrue(preds[0]["marks"]["quantified"]["active"])
        self.assertFalse(preds[0]["marks"]["hedged"]["active"])
        self.assertTrue(preds[1]["marks"]["hedged"]["active"])
        self.assertTrue(preds[1]["marks"]["states_own_conclusion"]["active"])

        # INT8 gate accepts near-identical logits, rejects degraded logits
        fp32 = [[5.0 if j == (i % 9) else 0.0 for j in range(9)] for i in range(100)]
        int8_ok = [[4.9 if j == (i % 9) else 0.05 for j in range(9)] for i in range(100)]
        int8_bad = [[5.0 if j == ((i + (1 if i < 10 else 0)) % 9) else 0.0 for j in range(9)] for i in range(100)]
        ok_res = pkg.evaluate_int8_gate(fp32, int8_ok)
        self.assertTrue(ok_res["passed"])
        self.assertGreaterEqual(ok_res["top1_parity"], 0.985)
        self.assertLessEqual(ok_res["delta_kappa"], 0.005)

        bad_res = pkg.evaluate_int8_gate(fp32, int8_bad)
        self.assertFalse(bad_res["passed"])

    def test_normalize_calibration_a824_v1_schema_and_backward_compat(self) -> None:
        from experiments import d206_package_hf_release as pkg

        norm = pkg.normalize_calibration(A824_CALIBRATION_V1)
        self.assertAlmostEqual(norm["temperatures"]["role"], 1.3750, places=6)
        self.assertAlmostEqual(norm["temperatures"]["hedged"], 1.2100, places=6)
        self.assertAlmostEqual(norm["temperatures"]["cites_source"], 0.8800, places=6)
        self.assertAlmostEqual(norm["temperatures"]["states_own_conclusion"], 1.2900, places=6)
        self.assertAlmostEqual(norm["role_accept_tau"], 0.8725, places=6)
        self.assertAlmostEqual(norm["operating_points"]["strict_5pct"]["role_accept_tau"], 0.8725, places=6)
        self.assertAlmostEqual(norm["operating_points"]["strict_5pct"]["oof_error"], 0.0365, places=6)
        self.assertAlmostEqual(norm["operating_points"]["strict_5pct"]["oof_coverage"], 0.6840, places=6)
        self.assertAlmostEqual(norm["operating_points"]["strict_5pct"]["target_error_ucb90"], 0.0485, places=6)
        self.assertAlmostEqual(norm["operating_points"]["balanced_10pct"]["role_accept_tau"], 0.7150, places=6)
        self.assertAlmostEqual(norm["operating_points"]["balanced_10pct"]["oof_error"], 0.0790, places=6)
        self.assertAlmostEqual(norm["operating_points"]["balanced_10pct"]["oof_coverage"], 0.8490, places=6)
        self.assertAlmostEqual(norm["mark_thresholds"]["hedged"], 0.4200, places=6)
        self.assertAlmostEqual(norm["mark_thresholds"]["cites_source"], 0.5600, places=6)
        self.assertAlmostEqual(norm["mark_thresholds"]["states_own_conclusion"], 0.3950, places=6)

        # resolve_operating_tau and format_sentence_predictions must accept raw A824 payload directly
        self.assertAlmostEqual(pkg.resolve_operating_tau(A824_CALIBRATION_V1, "strict_5pct"), 0.8725, places=6)
        self.assertAlmostEqual(pkg.resolve_operating_tau(A824_CALIBRATION_V1, "balanced_10pct"), 0.7150, places=6)

        # Logit giving softmax conf ~0.82 at T=1.375 (accepted at balanced 0.7150, rejected at strict 0.8725)
        role_logits = [[0.0, 0.0, 0.0, 0.0, 4.9, 0.0, 0.0, 0.0, 0.0]]
        # Mark logit 0.0 -> sigmoid=0.5: active for hedged (thr 0.42), inactive for cites_source (thr 0.56)
        mark_logits = [[0.0] * len(pkg.MARK_LABELS)]
        pred_strict = pkg.format_sentence_predictions(
            role_logits, mark_logits, [0], [0], A824_CALIBRATION_V1, operating_point="strict_5pct"
        )[0]
        pred_bal = pkg.format_sentence_predictions(
            role_logits, mark_logits, [0], [0], A824_CALIBRATION_V1, operating_point="balanced_10pct"
        )[0]
        self.assertFalse(pred_strict["role"]["accepted"])
        self.assertTrue(pred_bal["role"]["accepted"])
        self.assertTrue(pred_strict["marks"]["hedged"]["active"])
        self.assertFalse(pred_strict["marks"]["cites_source"]["active"])
        self.assertAlmostEqual(pred_strict["marks"]["hedged"]["threshold"], 0.4200, places=6)
        self.assertAlmostEqual(pred_strict["marks"]["cites_source"]["threshold"], 0.5600, places=6)

        # Backward compatibility with canonical schema
        norm_canon = pkg.normalize_calibration(SAMPLE_CALIBRATION)
        self.assertAlmostEqual(norm_canon["temperatures"]["role"], 1.1250, places=6)
        self.assertAlmostEqual(norm_canon["operating_points"]["strict_5pct"]["role_accept_tau"], 0.8400, places=6)
        self.assertAlmostEqual(norm_canon["operating_points"]["balanced_10pct"]["role_accept_tau"], 0.6900, places=6)
        self.assertAlmostEqual(norm_canon["mark_thresholds"]["hedged"], 0.4750, places=6)

    def test_normalize_eval_summary_a824_v1_model_card_zero_na(self) -> None:
        from experiments import d206_package_hf_release as pkg

        clean_eval = pkg.sanitize_eval_summary(A824_EVAL_SUMMARY_V1)
        clean_cal = pkg.normalize_calibration(A824_CALIBRATION_V1)
        readme = pkg.render_model_card(clean_eval, clean_cal)

        # Zero n/a regressions on populated fields
        self.assertNotIn("n/a", readme)
        # Overall metrics & CIs
        self.assertIn("0.7931 [0.7610, 0.8240]", readme)
        self.assertIn("0.7704 [0.7350, 0.8045]", readme)
        self.assertIn("0.0218 [0.0155, 0.0295]", readme)
        self.assertIn("0.4987", readme)
        self.assertIn("0.2345", readme)
        self.assertIn("1.3750", readme)
        self.assertIn("0.8725", readme)
        self.assertIn("0.0394 [0.0275, 0.0520]", readme)
        self.assertIn("0.6912 [0.6480, 0.7340]", readme)
        self.assertIn("0.7150", readme)
        self.assertIn("0.0812 [0.0660, 0.0975]", readme)
        self.assertIn("0.8534 [0.8190, 0.8860]", readme)
        # Domain breakdown & doc counts from isolation.ood_license_counts
        self.assertIn("| arXiv (CC BY 4.0 / CC BY-SA 4.0) | 30 | 0.8123 [0.7780, 0.8450] | 0.7885 | 0.0361 | 0.7210 |", readme)
        self.assertIn("| Project Gutenberg (Public Domain) | 10 | 0.7312 [0.6720, 0.7890] | 0.7044 | 0.0488 | 0.5980 |", readme)
        # Marks table (f1_pos mapped to F1, mark kappa CIs, non-default temps & thresholds)
        self.assertIn("| `hedged` | 0.7511 [0.7110, 0.7890] | 0.7923 | 1.2100 | 0.4200 |", readme)
        self.assertIn("| `cites_source` | 0.8842 [0.8540, 0.9120] | 0.9071 | 0.8800 | 0.5600 |", readme)
        self.assertIn("| `states_own_conclusion` | 0.7018 [0.6520, 0.7490] | 0.7305 | 1.2900 | 0.3950 |", readme)
        self.assertIn("3412", readme)

    def test_generated_modeling_fp32_softmax_and_conditional_local_files_only(self) -> None:
        from experiments import d206_package_hf_release as pkg

        mod_src = pkg.render_modeling_module()
        self.assertIn("attn_logits.float()", mod_src)
        self.assertIn(".to(hidden_states.dtype)", mod_src)
        self.assertIn('os.environ.get("HF_HUB_OFFLINE") == "1"', mod_src)
        self.assertIn("Path(str(source)).exists()", mod_src)
        self.assertNotIn("AutoTokenizer.from_pretrained(source, local_files_only=True)", mod_src)

    def test_onnx_parity_helper_and_thread_cap_d081(self) -> None:
        import os
        from unittest import mock
        from experiments import d206_package_hf_release as pkg

        # 28-layer FP32 accumulation noise: logit diff ~1.05e-4, prob diff < 1e-4 -> PASS
        pt_role = [[2.0, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5]]
        ort_role = [[2.000105, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5]]
        pt_mark = [[1.5, -2.0, 0.2, -0.3, 0.0, 0.1, -0.5, 0.8]]
        ort_mark = [[1.500105, -2.0, 0.2, -0.3, 0.0, 0.1, -0.5, 0.8]]
        res = pkg.evaluate_onnx_parity(pt_role, pt_mark, ort_role, ort_mark)
        self.assertTrue(res["passed"])
        self.assertLessEqual(res["max_logit_abs_diff"], 5e-4)
        self.assertLessEqual(res["max_prob_abs_diff"], 1e-4)

        # Large logit drift (> 5e-4) -> FAIL even if prob diff is small
        ort_role_bad = [[2.001, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5]]
        res_bad = pkg.evaluate_onnx_parity(pt_role, pt_mark, ort_role_bad, ort_mark)
        self.assertFalse(res_bad["passed"])

        # D-081 thread cap parsing from OMP_NUM_THREADS
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "4"}, clear=False):
            self.assertEqual(pkg._resolve_ort_thread_cap(), 4)
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": ""}, clear=False):
            self.assertIsNone(pkg._resolve_ort_thread_cap())


if __name__ == "__main__":
    unittest.main()
