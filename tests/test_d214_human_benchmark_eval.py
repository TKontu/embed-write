"""Offline unit tests for experiments/d214_human_benchmark_eval.py.

100% offline: zero network calls, zero GPU required, no torch/sklearn dependency.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments import d214_human_benchmark_eval as d214


class _MockPredictor:
    """Deterministic offline predictor returning calibrated-shape outputs."""

    def __init__(self, role_by_substr: dict[str, str] | None = None) -> None:
        self.role_by_substr = role_by_substr or {}

    def predict(
        self,
        inputs: list[str] | list[list[str]],
        heading: str | None = None,
        operating_point: str = "strict_5pct",
    ) -> list[dict]:
        paragraphs = inputs if inputs and isinstance(inputs[0], list) else [inputs]
        out: list[dict] = []
        for p_idx, para in enumerate(paragraphs):
            for s_idx, sent in enumerate(para):
                low = sent.lower()
                chosen = "provide_background_or_context"
                conf = 0.92
                for key, role in self.role_by_substr.items():
                    if key in low:
                        chosen = role
                        break
                if "uncertain_conf" in low:
                    conf = 0.55
                rem = (1.0 - conf) / (len(d214.ROLE_LABELS) - 1)
                probs = {lbl: (conf if lbl == chosen else rem) for lbl in d214.ROLE_LABELS}
                marks = {}
                for m in d214.MARK_LABELS:
                    p = 0.1
                    if m == "hedged" and ("may" in low or "might" in low):
                        p = 0.85
                    elif m == "quantified" and ("42%" in low or "10 mg" in low):
                        p = 0.88
                    elif m == "comparative_or_contrastive" and ("however" in low or "unlike" in low):
                        p = 0.82
                    elif m == "causal_or_explanatory" and ("causes" in low or "because" in low):
                        p = 0.84
                    elif m == "cites_source" and ("et al." in low or "(2020)" in low):
                        p = 0.91
                    elif m == "states_own_conclusion" and ("conclude" in low):
                        p = 0.86
                    thr = d214.DEFAULT_MARK_THRESHOLDS[m]
                    marks[m] = {"probability": p, "active": p >= thr, "threshold": thr}
                out.append(
                    {
                        "sentence_index": s_idx,
                        "paragraph_index": p_idx,
                        "role": {
                            "label": chosen,
                            "confidence": conf,
                            "accepted": conf >= 0.8871,
                            "probabilities": probs,
                        },
                        "marks": marks,
                    }
                )
        return out


class TestMappings(unittest.TestCase):
    def test_mulms_az_mapping_and_hierarchy(self) -> None:
        self.assertEqual(
            d214.map_mulms_labels({"Background", "Background_PriorWork"}),
            "provide_background_or_context",
        )
        self.assertEqual(
            d214.map_mulms_labels({"Experiment", "Exp_Preparation", "MEASUREMENT"}),
            "describe_method_or_procedure",
        )
        self.assertEqual(
            d214.map_mulms_labels({"Results", "QUAL_MEASUREMENT"}),
            "report_finding_or_observation",
        )
        self.assertEqual(
            d214.map_mulms_labels({"Explanation", "Explanation_Hypothesis"}),
            "explain_mechanism_or_cause",
        )
        self.assertEqual(d214.map_mulms_labels({"Motivation"}), "propose_or_recommend")
        # Multi-zone ambiguous sentence returns None (excluded from single-role eval)
        self.assertIsNone(d214.map_mulms_labels({"Background", "Results"}))
        # Conclusion is not mapped to a role (evaluated as states_own_conclusion mark)
        self.assertIsNone(d214.map_mulms_labels({"Conclusion"}))

    def test_csabstruct_mapping(self) -> None:
        self.assertEqual(d214.map_csabstruct_label("background"), "provide_background_or_context")
        self.assertEqual(d214.map_csabstruct_label("OBJECTIVE"), "propose_or_recommend")
        self.assertEqual(d214.map_csabstruct_label("method"), "describe_method_or_procedure")
        self.assertEqual(d214.map_csabstruct_label("result"), "report_finding_or_observation")
        self.assertEqual(d214.map_csabstruct_label("other"), "other")
        self.assertIsNone(d214.map_csabstruct_label("unknown_tag"))

    def test_art_coresc_mapping(self) -> None:
        self.assertEqual(d214.map_coresc_label("Bac"), "provide_background_or_context")
        for lbl in ("Mot", "Goa", "Hyp", "Obj"):
            self.assertEqual(d214.map_coresc_label(lbl), "propose_or_recommend")
        for lbl in ("Met", "Exp", "Mod"):
            self.assertEqual(d214.map_coresc_label(lbl), "describe_method_or_procedure")
        for lbl in ("Obs", "Res"):
            self.assertEqual(d214.map_coresc_label(lbl), "report_finding_or_observation")
        self.assertIsNone(d214.map_coresc_label("Con"))

    def test_yu_2019_mapping_policies(self) -> None:
        self.assertEqual(d214.map_yu_2019_label("1", exclude_correlational=False), 1)
        self.assertEqual(d214.map_yu_2019_label("2", exclude_correlational=False), 1)
        self.assertEqual(d214.map_yu_2019_label("0", exclude_correlational=False), 0)
        self.assertEqual(d214.map_yu_2019_label("3", exclude_correlational=False), 0)
        self.assertIsNone(d214.map_yu_2019_label("3", exclude_correlational=True))

    def test_not_evaluable_reporting(self) -> None:
        self.assertEqual(
            d214.NOT_EVALUABLE_MARKS,
            ("evaluative", "signposting_or_metadiscourse"),
        )
        unmapped_cs = d214.not_evaluable_roles(set(d214.CSABSTRUCT_ROLE_MAP.values()))
        self.assertEqual(
            unmapped_cs,
            [
                "state_limitation_or_caveat",
                "compare_or_contrast",
                "define_or_classify",
                "explain_mechanism_or_cause",
            ],
        )


class TestMetricsAndBootstrap(unittest.TestCase):
    def test_multiclass_strict_vs_collapsed(self) -> None:
        y_true = [
            "provide_background_or_context",
            "describe_method_or_procedure",
            "report_finding_or_observation",
            "propose_or_recommend",
        ]
        # Prediction 2 uses an unmapped D-161 role ("explain_mechanism_or_cause")
        # whose second-highest probability is the true mapped role.
        raw_preds = [
            "provide_background_or_context",
            "describe_method_or_procedure",
            "explain_mechanism_or_cause",
            "propose_or_recommend",
        ]
        probs = [
            {"provide_background_or_context": 0.9, "other": 0.1},
            {"describe_method_or_procedure": 0.9, "other": 0.1},
            {"explain_mechanism_or_cause": 0.55, "report_finding_or_observation": 0.40, "other": 0.05},
            {"propose_or_recommend": 0.9, "other": 0.1},
        ]
        mapped_labels = sorted(set(y_true))
        collapsed_preds = [d214.argmax_restricted(p, mapped_labels) for p in probs]

        strict = d214.compute_multiclass_metrics(y_true, raw_preds, mapped_labels)
        collapsed = d214.compute_multiclass_metrics(y_true, collapsed_preds, mapped_labels)
        self.assertAlmostEqual(strict["accuracy"], 0.75, places=6)
        self.assertAlmostEqual(collapsed["accuracy"], 1.0, places=6)
        self.assertAlmostEqual(collapsed["macro_f1"], 1.0, places=6)
        self.assertAlmostEqual(collapsed["cohen_kappa"], 1.0, places=6)

    def test_binary_metrics_and_auroc_auprc(self) -> None:
        y_true = [1, 1, 0, 0, 1, 0]
        y_prob = [0.9, 0.8, 0.2, 0.1, 0.7, 0.3]
        res = d214.compute_binary_metrics(y_true, y_prob, threshold=0.5)
        self.assertAlmostEqual(res["f1"], 1.0, places=6)
        self.assertAlmostEqual(res["precision"], 1.0, places=6)
        self.assertAlmostEqual(res["recall"], 1.0, places=6)
        self.assertAlmostEqual(res["auroc"], 1.0, places=6)
        self.assertAlmostEqual(res["auprc"], 1.0, places=6)
        self.assertAlmostEqual(res["cohen_kappa"], 1.0, places=6)

    def test_bootstrap_ci_determinism_and_cluster_mode(self) -> None:
        y_true = [1, 0, 1, 0, 1, 0, 1, 0]
        y_prob = [0.9, 0.2, 0.8, 0.6, 0.7, 0.1, 0.85, 0.3]
        clusters = ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]

        def _acc(idxs: list[int]) -> float:
            hits = sum(1 for i in idxs if (y_prob[i] >= 0.5) == bool(y_true[i]))
            return hits / len(idxs)

        ci1 = d214.bootstrap_ci(len(y_true), _acc, n_draws=200, seed=202601, cluster_ids=clusters)
        ci2 = d214.bootstrap_ci(len(y_true), _acc, n_draws=200, seed=202601, cluster_ids=clusters)
        self.assertEqual(ci1, ci2)
        self.assertLessEqual(ci1[0], ci1[1])
        self.assertGreaterEqual(ci1[0], 0.0)
        self.assertLessEqual(ci1[1], 1.0)

    def test_selective_metrics(self) -> None:
        y_true = ["a", "b", "a", "b"]
        y_pred = ["a", "b", "b", "b"]
        confs = [0.95, 0.92, 0.50, 0.90]
        sel = d214.compute_selective_metrics(y_true, y_pred, confs, tau=0.8871, labels=["a", "b"])
        self.assertEqual(sel["n_accepted"], 3)
        self.assertAlmostEqual(sel["coverage"], 0.75, places=6)
        self.assertAlmostEqual(sel["selective_accuracy"], 1.0, places=6)
        self.assertAlmostEqual(sel["selective_error"], 0.0, places=6)


class TestSchemaAndEndToEndMock(unittest.TestCase):
    def test_validate_no_raw_text_rejects_leaks(self) -> None:
        clean = {
            "schema_version": "d214-v1-human-benchmark-eval",
            "corpora": {"csabstruct": {"status": "evaluated", "n_sentences": 10}},
        }
        d214.validate_no_raw_text(clean)

        leaked_key = {"corpora": {"csabstruct": {"sentence": "raw text"}}}
        with self.assertRaises(ValueError):
            d214.validate_no_raw_text(leaked_key)

    def test_mocked_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create minimal synthetic CSAbstruct test.jsonl
            cs_dir = root / "csabstruct" / "data" / "CSAbstruct"
            cs_dir.mkdir(parents=True)
            cs_rows = [
                {
                    "abstract_id": "doc1",
                    "sentences": [
                        "Background context on transformers.",
                        "We propose a new span pooler.",
                        "We train on 10 mg synthetic data.",
                        "Accuracy improves by 42%.",
                    ],
                    "labels": ["background", "objective", "method", "result"],
                },
                {
                    "abstract_id": "doc2",
                    "sentences": [
                        "Prior work studied this problem.",
                        "We apply our method to test.",
                        "The result is uncertain_conf.",
                    ],
                    "labels": ["background", "method", "result"],
                },
            ]
            (cs_dir / "test.jsonl").write_text(
                "\n".join(json.dumps(r) for r in cs_rows) + "\n", encoding="utf-8"
            )

            # Create minimal synthetic Pei & Jurgens
            pj_dir = root / "pei_jurgens" / "data" / "annotated_data"
            pj_dir.mkdir(parents=True)
            pj_s = [
                {"id": 1, "finding": "This may indicate a link.", "sentence-level-certainty": 3.0, "split": "test"},
                {"id": 2, "finding": "This confirms the link.", "sentence-level-certainty": 5.5, "split": "test"},
                {"id": 3, "finding": "It might vary.", "sentence-level-certainty": 3.5, "split": "val"},
                {"id": 4, "finding": "It is constant.", "sentence-level-certainty": 5.8, "split": "val"},
            ]
            (pj_dir / "sentence-level-certainty.jsonl").write_text(
                "\n".join(json.dumps(r) for r in pj_s) + "\n", encoding="utf-8"
            )
            pj_a = [
                {"id": 1, "finding": "Gain of 42%.", "split": "test", "aspect-level-certainty": {"Number": "Certain"}},
                {"id": 2, "finding": "No quantity here.", "split": "test", "aspect-level-certainty": {"Number": "NotPresent"}},
            ]
            (pj_dir / "aspect-level-certainty.jsonl").write_text(
                "\n".join(json.dumps(r) for r in pj_a) + "\n", encoding="utf-8"
            )

            # Create minimal synthetic Yu 2019
            yu_dir = root / "yu_2019" / "data"
            yu_dir.mkdir(parents=True)
            (yu_dir / "pubmed_causal_language_use.csv").write_text(
                "sentence,label\n"
                "Drug A causes recovery.,1\n"
                "Drug B may help because of X.,2\n"
                "Drug C is associated with Y.,3\n"
                "No link was seen.,0\n",
                encoding="utf-8",
            )

            predictor = _MockPredictor(
                role_by_substr={
                    "propose": "propose_or_recommend",
                    "train": "describe_method_or_procedure",
                    "apply": "describe_method_or_procedure",
                    "accuracy": "report_finding_or_observation",
                    "result": "report_finding_or_observation",
                }
            )
            report = d214.run_evaluation(
                data_dir=root,
                predictor=predictor,
                corpora=["csabstruct", "pei_jurgens", "yu_2019", "bioscope"],
                n_bootstrap=50,
                seed=202601,
            )
            d214.validate_no_raw_text(report)
            self.assertEqual(report["corpora"]["csabstruct"]["status"], "evaluated")
            self.assertEqual(report["corpora"]["pei_jurgens"]["status"], "evaluated")
            self.assertEqual(report["corpora"]["yu_2019"]["status"], "evaluated")
            self.assertEqual(report["corpora"]["bioscope"]["status"], "unavailable")
            self.assertEqual(
                report["not_evaluable_marks"],
                ["evaluative", "signposting_or_metadiscourse"],
            )
            self.assertGreaterEqual(
                report["corpora"]["csabstruct"]["test"]["strict_uncollapsed"]["accuracy"], 0.99
            )


if __name__ == "__main__":
    unittest.main()
