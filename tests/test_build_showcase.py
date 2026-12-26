"""Offline unit tests for scripts/build_showcase.py (D-203, D-197, I8, I9)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

from analysis.signals import NON_DIRECTIVE_BANNED_TERMS, lint_non_directive_label

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_showcase.py"


def _make_synthetic_fixture(root: Path) -> dict[str, Path]:
    """Create a minimal public CC BY 4.0 fixture with manifest, sections, table, and npz."""
    import numpy as np

    ood_dir = root / "public-ood-eval"
    ood_dir.mkdir(parents=True, exist_ok=True)
    mv134_dir = root / "mv134"
    mv134_dir.mkdir(parents=True, exist_ok=True)
    mv141_dir = root / "mv141"
    mv141_dir.mkdir(parents=True, exist_ok=True)

    doc_id = "arxiv_cs__2612.99999"
    manifest = {
        "row": "OOD-01",
        "documents": [
            {
                "doc_id": doc_id,
                "domain": "arxiv_cs",
                "super_domain": "stem_arxiv",
                "source": "arxiv",
                "source_id": "2612.99999v1",
                "arxiv_category": "cs.CL",
                "title": "Sample Public Study on Discourse Structure",
                "url": "https://arxiv.org/html/2612.99999v1",
                "abs_url": "https://arxiv.org/abs/2612.99999v1",
                "license": "CC BY 4.0",
                "license_url": "http://creativecommons.org/licenses/by/4.0/",
                "n_sections": 3,
                "n_sentences": 6,
            }
        ],
    }
    manifest_path = ood_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    sections = [
        {
            "doc": doc_id,
            "section": "sec-1",
            "heading": "Background",
            "paragraphs": [
                {
                    "paragraph": 0,
                    "text": "Prior systems process sentences independently [1]. Our model uses section context.",
                    "frame": [
                        "Prior systems process sentences independently [1].",
                        "Our model uses section context.",
                    ],
                }
            ],
            "domain": "arxiv_cs",
            "super_domain": "stem_arxiv",
            "source": "arxiv",
        },
        {
            "doc": doc_id,
            "section": "sec-2",
            "heading": "Method",
            "paragraphs": [
                {
                    "paragraph": 0,
                    "text": "We train a nine-head encoder on 40 public documents. This step may reduce variance.",
                    "frame": [
                        "We train a nine-head encoder on 40 public documents.",
                        "This step may reduce variance.",
                    ],
                }
            ],
            "domain": "arxiv_cs",
            "super_domain": "stem_arxiv",
            "source": "arxiv",
        },
        {
            "doc": doc_id,
            "section": "sec-3",
            "heading": "Observations",
            "paragraphs": [
                {
                    "paragraph": 0,
                    "text": "In contrast, baseline predictions diverge on long sections. An unscored trailing note.",
                    "frame": [
                        "In contrast, baseline predictions diverge on long sections.",
                        "An unscored trailing note.",
                    ],
                }
            ],
            "domain": "arxiv_cs",
            "super_domain": "stem_arxiv",
            "source": "arxiv",
        },
    ]
    sections_path = ood_dir / "sections.jsonl"
    sections_path.write_text(
        "\n".join(json.dumps(s) for s in sections) + "\n", encoding="utf-8"
    )

    # 5 scored sentences (leaving sec-3 sentence 1 intentionally unscored)
    table_rows = [
        {"doc": doc_id, "section": "sec-1", "sentence": 0},
        {"doc": doc_id, "section": "sec-1", "sentence": 1},
        {"doc": doc_id, "section": "sec-2", "sentence": 0},
        {"doc": doc_id, "section": "sec-2", "sentence": 1},
        {"doc": doc_id, "section": "sec-3", "sentence": 0},
    ]
    table_path = mv134_dir / "table-public.jsonl"
    table_path.write_text(
        "\n".join(json.dumps(r) for r in table_rows) + "\n", encoding="utf-8"
    )

    # 9 role classes:
    # 0 propose_or_recommend, 1 state_limitation_or_caveat, 2 compare_or_contrast,
    # 3 define_or_classify, 4 describe_method_or_procedure,
    # 5 report_finding_or_observation, 6 explain_mechanism_or_cause,
    # 7 provide_background_or_context, 8 other
    role_probs = np.array(
        [
            [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.992, 0.001],  # high conf -> accepted
            [0.10, 0.05, 0.05, 0.05, 0.55, 0.05, 0.05, 0.05, 0.05],          # medium -> below tau after T=1.7188
            [0.001, 0.001, 0.001, 0.001, 0.992, 0.001, 0.001, 0.001, 0.001],  # high conf -> accepted
            [0.01, 0.45, 0.02, 0.01, 0.01, 0.05, 0.43, 0.01, 0.01],          # ambiguous -> below tau
            [0.001, 0.001, 0.992, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],  # high conf -> accepted
        ],
        dtype=np.float32,
    )

    marks = {
        "hedged": np.array([[0.95, 0.05], [0.90, 0.10], [0.92, 0.08], [0.10, 0.90], [0.85, 0.15]], dtype=np.float32),
        "cites_source": np.array([[0.05, 0.95], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05]], dtype=np.float32),
        "quantified": np.array([[0.95, 0.05], [0.95, 0.05], [0.08, 0.92], [0.95, 0.05], [0.95, 0.05]], dtype=np.float32),
        "evaluative": np.array([[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05]], dtype=np.float32),
        "comparative_or_contrastive": np.array([[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.06, 0.94]], dtype=np.float32),
        "causal_or_explanatory": np.array([[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.20, 0.80], [0.95, 0.05]], dtype=np.float32),
        "signposting_or_metadiscourse": np.array([[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05]], dtype=np.float32),
        "states_own_conclusion": np.array([[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.15, 0.85]], dtype=np.float32),
    }

    npz_path = mv141_dir / "predictions.npz"
    np.savez(npz_path, role=role_probs, **marks)

    return {
        "manifest": manifest_path,
        "sections": sections_path,
        "table": table_path,
        "predictions": npz_path,
        "doc_id": doc_id,
    }


class TestBuildShowcase(unittest.TestCase):
    def test_no_top_level_numpy_or_torch_import(self) -> None:
        """I9: scripts/build_showcase.py must not import numpy or torch at top level."""
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
        forbidden = {"numpy", "torch", "transformers", "scipy"}
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertEqual(top_imports & forbidden, set())

    def test_apply_temperature_row_matches_softmax_scaling(self) -> None:
        from scripts import build_showcase as bs

        raw = [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.992, 0.001]
        cal = bs.apply_temperature_row(raw, 1.7187544612595582)
        self.assertAlmostEqual(sum(cal), 1.0, places=9)
        # Temperature > 1 softens peak probability
        self.assertLess(max(cal), max(raw))
        self.assertGreater(max(cal), bs.DEFAULT_ROLE_TAU)

        # Moderate peak (0.55) softens below tau=0.7302
        mid = [0.10, 0.05, 0.05, 0.05, 0.55, 0.05, 0.05, 0.05, 0.05]
        cal_mid = bs.apply_temperature_row(mid, 1.7187544612595582)
        self.assertLess(max(cal_mid), bs.DEFAULT_ROLE_TAU)

    def test_synthetic_build_structure_calibration_and_determinism(self) -> None:
        from scripts import build_showcase as bs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_synthetic_fixture(root)
            out1 = root / "out1"
            out2 = root / "out2"

            data1 = bs.build_showcase(
                manifest_path=fx["manifest"],
                sections_path=fx["sections"],
                table_path=fx["table"],
                predictions_path=fx["predictions"],
                output_dir=out1,
                doc_id=fx["doc_id"],
                section_ids=("sec-1", "sec-2", "sec-3"),
            )
            bs.build_showcase(
                manifest_path=fx["manifest"],
                sections_path=fx["sections"],
                table_path=fx["table"],
                predictions_path=fx["predictions"],
                output_dir=out2,
                doc_id=fx["doc_id"],
                section_ids=("sec-1", "sec-2", "sec-3"),
            )

            # Byte-identical determinism
            self.assertEqual(
                (out1 / "showcase-data.json").read_bytes(),
                (out2 / "showcase-data.json").read_bytes(),
            )
            self.assertEqual(
                (out1 / "index.html").read_bytes(),
                (out2 / "index.html").read_bytes(),
            )

            # Summary & calibration counts
            summary = data1["summary"]
            self.assertEqual(summary["section_count"], 3)
            self.assertEqual(summary["total_sentences"], 6)
            self.assertEqual(summary["scored_sentences"], 5)
            self.assertEqual(summary["unscored_sentences"], 1)
            self.assertEqual(summary["accepted_role_sentences"], 3)
            self.assertEqual(summary["below_cutoff_sentences"], 2)

            # Check specific sentence predictions
            sec1_sents = data1["sections"][0]["paragraphs"][0]["sentences"]
            self.assertTrue(sec1_sents[0]["role_accepted"])
            self.assertEqual(sec1_sents[0]["role_key"], "provide_background_or_context")
            self.assertEqual([m["key"] for m in sec1_sents[0]["marks"]], ["cites_source"])
            self.assertFalse(sec1_sents[1]["role_accepted"])

            sec3_sents = data1["sections"][2]["paragraphs"][0]["sentences"]
            self.assertTrue(sec3_sents[0]["scored"])
            self.assertFalse(sec3_sents[1]["scored"])

            # HTML structure & inline JSON fallback
            html_text = (out1 / "index.html").read_text(encoding="utf-8")
            self.assertIn('id="showcase-data"', html_text)
            self.assertIn("Fold on scroll", html_text)
            self.assertIn("Expand all", html_text)
            self.assertIn("Clean text", html_text)
            self.assertIn("CC BY 4.0", html_text)
            self.assertIn("expert_count = 0", html_text)
            self.assertIn("0.7302", html_text)
            self.assertIn("1.7188", html_text)

    def test_non_directive_ui_copy_and_labels(self) -> None:
        from scripts import build_showcase as bs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_synthetic_fixture(root)
            out_dir = root / "out"
            data = bs.build_showcase(
                manifest_path=fx["manifest"],
                sections_path=fx["sections"],
                table_path=fx["table"],
                predictions_path=fx["predictions"],
                output_dir=out_dir,
                doc_id=fx["doc_id"],
                section_ids=("sec-1", "sec-2", "sec-3"),
            )

            # Validate every UI label, description, subtitle, meta entry, and static UI chrome copy
            ui_strings = bs.collect_ui_copy(data)
            self.assertGreater(len(ui_strings), 15)
            for s in ui_strings:
                lint_non_directive_label(s)
                lowered = s.lower()
                for banned in NON_DIRECTIVE_BANNED_TERMS:
                    if len(banned) >= 5:  # substring check on multi-char terms
                        self.assertNotIn(banned, lowered, f"banned term {banned!r} in {s!r}")

    def test_private_data_guard_rejects_private_doc_and_license(self) -> None:
        from scripts import build_showcase as bs

        with self.assertRaises(ValueError):
            bs.assert_public_document(
                {
                    "doc_id": "discovery_doc_01",
                    "source": "private",
                    "license": "Proprietary",
                    "url": "https://example.com/private",
                }
            )
        with self.assertRaises(ValueError):
            bs.assert_public_document(
                {
                    "doc_id": "test_half_01",
                    "source": "arxiv",
                    "license": "CC BY 4.0",
                    "url": "https://arxiv.org/abs/2612.00001",
                }
            )
        with self.assertRaises(ValueError):
            bs.assert_public_document(
                {
                    "doc_id": "arxiv_cs__2612.00001",
                    "source": "arxiv",
                    "license": "arXiv.org perpetual, non-exclusive license",
                    "url": "https://arxiv.org/abs/2612.00001",
                }
            )


if __name__ == "__main__":
    unittest.main()
