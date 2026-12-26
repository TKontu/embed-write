"""Offline unit tests for scripts/build_showcase.py (D-205, D-207, D-197, I8, I9)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import tempfile
import unittest

from analysis.signals import NON_DIRECTIVE_BANNED_TERMS, lint_non_directive_label

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_showcase.py"


def _make_two_col_body_page_words() -> list[dict]:
    """Synthetic 4-page two-column paper: pages 1-3 body prose, page 4 references.

    Includes running headers, left-edge arXiv stamp, front-matter author/date,
    full-width abstract, two-column body prose, display equation, figure caption,
    and a bibliography page so full-paper body extraction is thoroughly exercised.
    """
    # Page 1 (612 x 792 pt): running header, arXiv stamp, title/author, full-width abstract,
    # left-column intro, right-column intro + display equation.
    p1_words = [
        # Running header (y < 40) -> skipped
        (54.0, 28.0, 120.0, 38.0, "Running", 0, 0, 0),
        (124.0, 28.0, 175.0, 38.0, "Header", 0, 0, 1),
        # Rotated left-edge arXiv stamp (x1 < 45) -> skipped
        (24.0, 180.0, 42.0, 400.0, "arXiv:2612.99999v1", 1, 0, 0),
        # Title & author front-matter -> skipped
        (54.0, 52.0, 280.0, 68.0, "Sample Public Study Title", 2, 0, 0),
        (90.0, 86.0, 150.0, 96.0, "A. Author", 3, 0, 0),
        (90.0, 102.0, 240.0, 112.0, "(Dated: 16 December 2026)", 4, 0, 0),
        # Full-width abstract (x0=90, x1=560 -> anchor_x < 0.50 -> left margin)
        (90.0, 136.0, 124.0, 146.0, "Prior", 5, 0, 0),
        (128.0, 136.0, 174.0, 146.0, "systems", 5, 0, 1),
        (178.0, 136.0, 224.0, 146.0, "process", 5, 0, 2),
        (228.0, 136.0, 286.0, 146.0, "sentences", 5, 0, 3),
        (290.0, 136.0, 360.0, 146.0, "independently", 5, 0, 4),
        (364.0, 136.0, 404.0, 146.0, "across", 5, 0, 5),
        (408.0, 136.0, 480.0, 146.0, "documents", 5, 0, 6),
        (484.0, 136.0, 558.0, 146.0, "[1].", 5, 0, 7),
        # Section heading -> skipped
        (54.0, 270.0, 140.0, 280.0, "I. INTRODUCTION", 6, 0, 0),
        # Left column body sentence (x0=54..290 -> left margin)
        (54.0, 300.0, 78.0, 310.0, "Our", 7, 0, 0),
        (82.0, 300.0, 118.0, 310.0, "model", 7, 0, 1),
        (122.0, 300.0, 152.0, 310.0, "uses", 7, 0, 2),
        (156.0, 300.0, 198.0, 310.0, "section", 7, 0, 3),
        (202.0, 300.0, 248.0, 310.0, "context", 7, 0, 4),
        (252.0, 300.0, 286.0, 310.0, "during", 7, 0, 5),
        (54.0, 314.0, 112.0, 324.0, "encoding.", 7, 1, 0),
        # Right column body sentence (x0=318..558 -> right margin)
        (318.0, 300.0, 338.0, 310.0, "We", 8, 0, 0),
        (342.0, 300.0, 370.0, 310.0, "train", 8, 0, 1),
        (374.0, 300.0, 382.0, 310.0, "a", 8, 0, 2),
        (386.0, 300.0, 440.0, 310.0, "nine-head", 8, 0, 3),
        (444.0, 300.0, 492.0, 310.0, "encoder", 8, 0, 4),
        (496.0, 300.0, 512.0, 310.0, "on", 8, 0, 5),
        (516.0, 300.0, 534.0, 310.0, "40", 8, 0, 6),
        (318.0, 314.0, 356.0, 324.0, "public", 8, 1, 0),
        (360.0, 314.0, 424.0, 324.0, "documents.", 8, 1, 1),
        # Standalone display equation -> skipped
        (366.0, 350.0, 420.0, 362.0, "E(Oij)", 9, 0, 0),
        (424.0, 350.0, 434.0, 362.0, "=", 9, 0, 1),
        (438.0, 350.0, 490.0, 362.0, "1/(1+e^-x).", 9, 0, 2),
        (540.0, 350.0, 560.0, 362.0, "(1)", 9, 0, 3),
    ]

    # Page 2 (612 x 792 pt): left-column and right-column prose
    p2_words = [
        (54.0, 28.0, 180.0, 38.0, "Running Header 2", 0, 0, 0),
        # Left column sentence
        (54.0, 90.0, 82.0, 100.0, "This", 1, 0, 0),
        (86.0, 90.0, 114.0, 100.0, "step", 1, 0, 1),
        (118.0, 90.0, 146.0, 100.0, "may", 1, 0, 2),
        (150.0, 90.0, 192.0, 100.0, "reduce", 1, 0, 3),
        (196.0, 90.0, 250.0, 100.0, "variance", 1, 0, 4),
        (54.0, 104.0, 120.0, 114.0, "significantly.", 1, 1, 0),
        # Right column sentence
        (318.0, 90.0, 334.0, 100.0, "In", 2, 0, 0),
        (338.0, 90.0, 390.0, 100.0, "contrast,", 2, 0, 1),
        (394.0, 90.0, 444.0, 100.0, "baseline", 2, 0, 2),
        (448.0, 90.0, 514.0, 100.0, "predictions", 2, 0, 3),
        (318.0, 104.0, 366.0, 114.0, "diverge", 2, 1, 0),
        (370.0, 104.0, 388.0, 114.0, "on", 2, 1, 1),
        (392.0, 104.0, 420.0, 114.0, "long", 2, 1, 2),
        (424.0, 104.0, 480.0, 114.0, "sections.", 2, 1, 3),
    ]

    # Page 3 (612 x 792 pt): body prose + figure caption (must NOT be blank!)
    p3_words = [
        (54.0, 28.0, 180.0, 38.0, "Running Header 3", 0, 0, 0),
        # Figure caption -> skipped
        (54.0, 70.0, 82.0, 80.0, "FIG.", 1, 0, 0),
        (86.0, 70.0, 96.0, 80.0, "1.", 1, 0, 1),
        (100.0, 70.0, 160.0, 80.0, "Observed", 1, 0, 2),
        (164.0, 70.0, 240.0, 80.0, "frequencies.", 1, 0, 3),
        # Left column body prose on Page 3
        (54.0, 160.0, 100.0, 170.0, "Under", 2, 0, 0),
        (104.0, 160.0, 160.0, 170.0, "extreme", 2, 0, 1),
        (164.0, 160.0, 198.0, 170.0, "skill", 2, 0, 2),
        (202.0, 160.0, 268.0, 170.0, "mismatch,", 2, 0, 3),
        (54.0, 174.0, 94.0, 184.0, "draws", 2, 1, 0),
        (98.0, 174.0, 148.0, 184.0, "vanish", 2, 1, 1),
        (152.0, 174.0, 224.0, 184.0, "smoothly.", 2, 1, 2),
        # Right column body prose on Page 3
        (318.0, 160.0, 370.0, 170.0, "Empirical", 3, 0, 0),
        (374.0, 160.0, 424.0, 170.0, "records", 3, 0, 1),
        (428.0, 160.0, 474.0, 170.0, "confirm", 3, 0, 2),
        (478.0, 160.0, 502.0, 170.0, "the", 3, 0, 3),
        (506.0, 160.0, 554.0, 170.0, "predicted", 3, 0, 4),
        (318.0, 174.0, 392.0, 184.0, "trajectory.", 3, 1, 0),
    ]

    # Page 4 (612 x 792 pt): References page -> skipped
    p4_words = [
        (54.0, 28.0, 180.0, 38.0, "Running Header 4", 0, 0, 0),
        (54.0, 60.0, 140.0, 70.0, "REFERENCES", 1, 0, 0),
        (54.0, 90.0, 90.0, 100.0, "1A.", 2, 0, 0),
        (94.0, 90.0, 110.0, 100.0, "E.", 2, 0, 1),
        (114.0, 90.0, 140.0, 100.0, "Elo,", 2, 0, 2),
        (144.0, 90.0, 260.0, 100.0, "Rating of Chessplayers (1978).", 2, 0, 3),
    ]

    return [
        {
            "page": 1,
            "width_pt": 612.0,
            "height_pt": 792.0,
            "pixel_width": 1360,
            "pixel_height": 1760,
            "image": "pages/page-01.png",
            "words": p1_words,
        },
        {
            "page": 2,
            "width_pt": 612.0,
            "height_pt": 792.0,
            "pixel_width": 1360,
            "pixel_height": 1760,
            "image": "pages/page-02.png",
            "words": p2_words,
        },
        {
            "page": 3,
            "width_pt": 612.0,
            "height_pt": 792.0,
            "pixel_width": 1360,
            "pixel_height": 1760,
            "image": "pages/page-03.png",
            "words": p3_words,
        },
        {
            "page": 4,
            "width_pt": 612.0,
            "height_pt": 792.0,
            "pixel_width": 1360,
            "pixel_height": 1760,
            "image": "pages/page-04.png",
            "words": p4_words,
        },
    ]


def _make_d207_fixture(root: Path) -> dict[str, object]:
    """Create a synthetic D-207 public CC BY 4.0 fixture with precomputed predictions JSON."""
    ood_dir = root / "public-ood-eval"
    ood_dir.mkdir(parents=True, exist_ok=True)

    doc_id = "arxiv_physics__2612.99999"
    manifest = {
        "row": "OOD-01",
        "documents": [
            {
                "doc_id": doc_id,
                "domain": "arxiv_physics",
                "super_domain": "stem_arxiv",
                "source": "arxiv",
                "source_id": "2612.99999v2",
                "arxiv_category": "physics.soc-ph",
                "title": "Sample Public Study on Discourse Structure",
                "url": "https://arxiv.org/html/2612.99999v2",
                "abs_url": "https://arxiv.org/abs/2612.99999v2",
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "n_sections": 3,
                "n_sentences": 7,
            }
        ],
    }
    manifest_path = ood_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # 7 body prose sentences across pages 1 (3), 2 (2), 3 (2).
    # Mix of high-confidence (>= tau=0.7302), demo-confidence (0.35 <= p < tau),
    # and low-confidence (< 0.35), plus marks across demo (>=0.45) and strict (>=0.50).
    predictions = {
        "calibration": {
            "role_tau": 0.7301686230853879,
            "role_temperature": 1.7187544612595582,
            "mark_threshold": 0.50,
            "demo_role_cutoff": 0.35,
            "demo_mark_cutoff": 0.45,
        },
        "predictions": [
            # p1 abstract (left): high confidence role + strict mark
            {
                "role_probs": {
                    "propose_or_recommend": 0.01,
                    "state_limitation_or_caveat": 0.01,
                    "compare_or_contrast": 0.01,
                    "define_or_classify": 0.01,
                    "describe_method_or_procedure": 0.02,
                    "report_finding_or_observation": 0.01,
                    "explain_mechanism_or_cause": 0.01,
                    "provide_background_or_context": 0.91,
                    "other": 0.01,
                },
                "all_marks": {
                    "hedged": 0.05,
                    "cites_source": 0.88,
                    "quantified": 0.04,
                    "evaluative": 0.06,
                    "comparative_or_contrastive": 0.05,
                    "causal_or_explanatory": 0.05,
                    "signposting_or_metadiscourse": 0.04,
                    "states_own_conclusion": 0.06,
                },
            },
            # p1 left col: soft demo-only confidence (0.35 <= 0.54 < tau) + demo-only mark (0.47)
            {
                "role_probs": {
                    "propose_or_recommend": 0.54,
                    "state_limitation_or_caveat": 0.05,
                    "compare_or_contrast": 0.05,
                    "define_or_classify": 0.05,
                    "describe_method_or_procedure": 0.15,
                    "report_finding_or_observation": 0.04,
                    "explain_mechanism_or_cause": 0.04,
                    "provide_background_or_context": 0.04,
                    "other": 0.04,
                },
                "all_marks": {
                    "hedged": 0.08,
                    "cites_source": 0.04,
                    "quantified": 0.05,
                    "evaluative": 0.47,
                    "comparative_or_contrastive": 0.04,
                    "causal_or_explanatory": 0.04,
                    "signposting_or_metadiscourse": 0.04,
                    "states_own_conclusion": 0.05,
                },
            },
            # p1 right col: high confidence role + quantified mark
            {
                "role_probs": {
                    "propose_or_recommend": 0.02,
                    "state_limitation_or_caveat": 0.01,
                    "compare_or_contrast": 0.01,
                    "define_or_classify": 0.01,
                    "describe_method_or_procedure": 0.89,
                    "report_finding_or_observation": 0.02,
                    "explain_mechanism_or_cause": 0.01,
                    "provide_background_or_context": 0.02,
                    "other": 0.01,
                },
                "all_marks": {
                    "hedged": 0.05,
                    "cites_source": 0.04,
                    "quantified": 0.86,
                    "evaluative": 0.05,
                    "comparative_or_contrastive": 0.04,
                    "causal_or_explanatory": 0.04,
                    "signposting_or_metadiscourse": 0.04,
                    "states_own_conclusion": 0.05,
                },
            },
            # p2 left col: demo-only confidence (0.48) + hedged mark
            {
                "role_probs": {
                    "propose_or_recommend": 0.05,
                    "state_limitation_or_caveat": 0.48,
                    "compare_or_contrast": 0.05,
                    "define_or_classify": 0.05,
                    "describe_method_or_procedure": 0.05,
                    "report_finding_or_observation": 0.05,
                    "explain_mechanism_or_cause": 0.17,
                    "provide_background_or_context": 0.05,
                    "other": 0.05,
                },
                "all_marks": {
                    "hedged": 0.81,
                    "cites_source": 0.04,
                    "quantified": 0.05,
                    "evaluative": 0.05,
                    "comparative_or_contrastive": 0.04,
                    "causal_or_explanatory": 0.62,
                    "signposting_or_metadiscourse": 0.04,
                    "states_own_conclusion": 0.05,
                },
            },
            # p2 right col: high confidence compare + comparative mark
            {
                "role_probs": {
                    "propose_or_recommend": 0.01,
                    "state_limitation_or_caveat": 0.01,
                    "compare_or_contrast": 0.88,
                    "define_or_classify": 0.01,
                    "describe_method_or_procedure": 0.02,
                    "report_finding_or_observation": 0.03,
                    "explain_mechanism_or_cause": 0.01,
                    "provide_background_or_context": 0.02,
                    "other": 0.01,
                },
                "all_marks": {
                    "hedged": 0.06,
                    "cites_source": 0.04,
                    "quantified": 0.05,
                    "evaluative": 0.05,
                    "comparative_or_contrastive": 0.89,
                    "causal_or_explanatory": 0.05,
                    "signposting_or_metadiscourse": 0.04,
                    "states_own_conclusion": 0.72,
                },
            },
            # p3 left col: demo confidence (0.58)
            {
                "role_probs": {
                    "propose_or_recommend": 0.04,
                    "state_limitation_or_caveat": 0.04,
                    "compare_or_contrast": 0.04,
                    "define_or_classify": 0.04,
                    "describe_method_or_procedure": 0.04,
                    "report_finding_or_observation": 0.14,
                    "explain_mechanism_or_cause": 0.58,
                    "provide_background_or_context": 0.04,
                    "other": 0.04,
                },
                "all_marks": {
                    "hedged": 0.06,
                    "cites_source": 0.04,
                    "quantified": 0.05,
                    "evaluative": 0.05,
                    "comparative_or_contrastive": 0.05,
                    "causal_or_explanatory": 0.55,
                    "signposting_or_metadiscourse": 0.04,
                    "states_own_conclusion": 0.08,
                },
            },
            # p3 right col: high confidence finding
            {
                "role_probs": {
                    "propose_or_recommend": 0.01,
                    "state_limitation_or_caveat": 0.01,
                    "compare_or_contrast": 0.02,
                    "define_or_classify": 0.01,
                    "describe_method_or_procedure": 0.02,
                    "report_finding_or_observation": 0.87,
                    "explain_mechanism_or_cause": 0.03,
                    "provide_background_or_context": 0.02,
                    "other": 0.01,
                },
                "all_marks": {
                    "hedged": 0.05,
                    "cites_source": 0.04,
                    "quantified": 0.05,
                    "evaluative": 0.06,
                    "comparative_or_contrastive": 0.05,
                    "causal_or_explanatory": 0.05,
                    "signposting_or_metadiscourse": 0.04,
                    "states_own_conclusion": 0.66,
                },
            },
        ],
    }
    pred_json_path = root / "predictions.json"
    pred_json_path.write_text(json.dumps(predictions), encoding="utf-8")

    return {
        "manifest": manifest_path,
        "predictions_json": pred_json_path,
        "doc_id": doc_id,
        "page_words": _make_two_col_body_page_words(),
        "sent_texts": [
            "Prior systems process sentences independently across documents [1].",
            "Our model uses section context during encoding.",
            "We train a nine-head encoder on 40 public documents.",
            "This step may reduce variance significantly.",
            "In contrast, baseline predictions diverge on long sections.",
            "Under extreme skill mismatch, draws vanish smoothly.",
            "Empirical records confirm the predicted trajectory.",
        ],
    }


class TestBuildShowcase(unittest.TestCase):
    def test_no_top_level_heavy_or_pdf_imports(self) -> None:
        """I9 & D-205/D-207: build_showcase.py must import heavy/PDF libs lazily only."""
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
        forbidden = {
            "numpy",
            "torch",
            "transformers",
            "safetensors",
            "tokenizers",
            "scipy",
            "pymupdf",
            "fitz",
            "PIL",
        }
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
        self.assertLess(max(cal), max(raw))
        self.assertGreater(max(cal), bs.DEFAULT_ROLE_TAU)

    def test_extract_body_sentences_covers_all_body_pages_and_skips_refs_eqs_figs(self) -> None:
        """D-207 #2: every body page (1..3) has > 0 sentences; refs/eqs/figs/headers skipped."""
        from scripts import build_showcase as bs

        page_words = _make_two_col_body_page_words()
        extracted = bs.extract_body_sentences_from_page_words(page_words)
        self.assertEqual(len(extracted), 7)

        by_page: dict[int, list[dict]] = {}
        for item in extracted:
            by_page.setdefault(item["page"], []).append(item)

        # Every body page (1, 2, 3) has > 0 sentences; references page 4 has 0
        self.assertGreater(len(by_page.get(1, [])), 0)
        self.assertGreater(len(by_page.get(2, [])), 0)
        self.assertGreater(len(by_page.get(3, [])), 0)
        self.assertEqual(len(by_page.get(4, [])), 0)

        # Verify column_side assignment: abstract & left col -> "left", right col -> "right"
        p1_sides = [it["column_side"] for it in by_page[1]]
        self.assertEqual(p1_sides, ["left", "left", "right"])
        p3_sides = [it["column_side"] for it in by_page[3]]
        self.assertEqual(p3_sides, ["left", "right"])

        # Normalized bounding boxes valid
        for it in extracted:
            self.assertTrue(it["spans"])
            for sp in it["spans"]:
                for rect in sp["rects"]:
                    x0, y0, x1, y1 = rect
                    self.assertTrue(0.0 <= x0 < x1 <= 1.0)
                    self.assertTrue(0.0 <= y0 < y1 <= 1.0)

    def test_layout_margin_labels_guarantees_zero_vertical_overlap(self) -> None:
        from scripts import build_showcase as bs

        items = [
            {"id": f"m{i}", "target_y": 0.15 + i * 0.002, "height": 0.032}
            for i in range(6)
        ] + [
            {"id": "bottom_a", "target_y": 0.97, "height": 0.032},
            {"id": "bottom_b", "target_y": 0.98, "height": 0.032},
        ]
        placed = bs.layout_margin_labels(items, min_gap=0.006)
        self.assertEqual(len(placed), len(items))
        placed_sorted = sorted(placed, key=lambda r: r["y"])
        for a, b in zip(placed_sorted, placed_sorted[1:]):
            self.assertGreaterEqual(b["y"] + 1e-9, a["bottom"] + 0.006)
        self.assertEqual(placed, bs.layout_margin_labels(items, min_gap=0.006))

    def test_d207_compact_header_full_coverage_permissive_cutoff_and_column_margins(self) -> None:
        """D-207 #1-#4: compact header (no internal IDs, collapsed details), full body coverage,
        permissive default cutoff + tau toggle, column-side margins, zero copied prose."""
        from scripts import build_showcase as bs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_d207_fixture(root)
            out1 = root / "out1"
            out2 = root / "out2"

            data1 = bs.build_showcase(
                manifest_path=fx["manifest"],
                predictions_json_path=fx["predictions_json"],
                output_dir=out1,
                doc_id=fx["doc_id"],
                page_words_override=fx["page_words"],
            )
            bs.build_showcase(
                manifest_path=fx["manifest"],
                predictions_json_path=fx["predictions_json"],
                output_dir=out2,
                doc_id=fx["doc_id"],
                page_words_override=fx["page_words"],
            )

            json1 = (out1 / "showcase-data.json").read_text(encoding="utf-8")
            html1 = (out1 / "index.html").read_text(encoding="utf-8")

            # Byte-identical determinism
            self.assertEqual(json1, (out2 / "showcase-data.json").read_text(encoding="utf-8"))
            self.assertEqual(html1, (out2 / "index.html").read_text(encoding="utf-8"))

            # Strict zero-prose invariant (D-205/D-207): zero copied sentence text
            for sent_text in fx["sent_texts"]:
                self.assertNotIn(sent_text, json1)
                self.assertNotIn(sent_text, html1)
            for ann in data1["annotations"]:
                self.assertNotIn("text", ann)
                self.assertNotIn("sentence_text", ann)
                self.assertNotIn("excerpt", ann)

            # D-207 #1: Compact header with zero internal decision/gate/invariant IDs in chrome
            forbidden_ids = (
                "D-201",
                "D-205",
                "D-206",
                "D-207",
                "D-208",
                "G-04",
                "D-197",
                "I8",
                "I9",
                "expert_count",
            )
            # Check visible text / JSON metadata (strip <script> blocks for HTML chrome check)
            html_no_scripts = re.sub(
                r"<script\b[^>]*>.*?</script>", "", html1, flags=re.DOTALL | re.IGNORECASE
            )
            for fid in forbidden_ids:
                self.assertNotIn(fid, html_no_scripts, f"internal ID {fid!r} leaked in HTML chrome")
                self.assertNotIn(fid, str(data1.get("subtitle", "")))
                for v in (data1.get("meta") or {}).values():
                    self.assertNotIn(fid, str(v), f"internal ID {fid!r} leaked in meta")

            # Collapsed <details> toggle exists and is closed by default
            self.assertIn("<details", html_no_scripts)
            self.assertNotIn("<details open", html_no_scripts)
            self.assertIn("<summary>Details</summary>", html_no_scripts)
            self.assertIn("CC BY 4.0", html1)

            # D-207 #2: Every body page (1, 2, 3) has > 0 annotations (Page 3 fixed!)
            per_page = data1["summary"]["per_page_annotations"]
            self.assertGreater(per_page.get("1", 0), 0)
            self.assertGreater(per_page.get("2", 0), 0)
            self.assertGreater(per_page.get("3", 0), 0)
            self.assertEqual(per_page.get("4", 0), 0)

            # D-207 #3: Permissive default demo cutoff + quiet High-confidence (tau) toggle
            cal = data1["calibration"]
            self.assertAlmostEqual(cal["demo_role_cutoff"], 0.35, places=4)
            self.assertAlmostEqual(cal["demo_mark_cutoff"], 0.45, places=4)
            self.assertAlmostEqual(cal["role_tau"], 0.730169, places=4)
            self.assertAlmostEqual(cal["mark_threshold"], 0.50, places=4)
            self.assertIn("Demo overlay", html_no_scripts)
            self.assertIn("High-confidence (tau)", html_no_scripts)
            # All 7 synthetic sentences pass demo cutoff (p >= 0.35), only 4 pass strict tau
            demo_active = [a for a in data1["annotations"] if a["role_prob"] >= 0.35]
            strict_active = [a for a in data1["annotations"] if a["role_accepted"]]
            self.assertEqual(len(demo_active), 7)
            self.assertEqual(len(strict_active), 4)

            # D-207 #4: Column-side margins ("left" vs "right") with both role & marks
            left_anns = [a for a in data1["annotations"] if a["column_side"] == "left"]
            right_anns = [a for a in data1["annotations"] if a["column_side"] == "right"]
            self.assertGreater(len(left_anns), 0)
            self.assertGreater(len(right_anns), 0)
            for ann in data1["annotations"]:
                self.assertIn(ann["column_side"], ("left", "right"))
                self.assertIn("layout_y", ann)
                self.assertIsNotNone(ann["layout_y"])
                if ann["anchor_x_left"] < 0.50:
                    self.assertEqual(ann["column_side"], "left")
                else:
                    self.assertEqual(ann["column_side"], "right")

            # Zero external CDN links (I9)
            self.assertNotIn("cdn.jsdelivr.net", html1)
            self.assertNotIn("fonts.googleapis.com", html1)

    def test_non_directive_ui_copy_and_labels(self) -> None:
        from scripts import build_showcase as bs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_d207_fixture(root)
            out_dir = root / "out"
            data = bs.build_showcase(
                manifest_path=fx["manifest"],
                predictions_json_path=fx["predictions_json"],
                output_dir=out_dir,
                doc_id=fx["doc_id"],
                page_words_override=fx["page_words"],
            )

            ui_strings = bs.collect_ui_copy(data)
            self.assertGreater(len(ui_strings), 15)
            for s in ui_strings:
                lint_non_directive_label(s)
                lowered = s.lower()
                for banned in NON_DIRECTIVE_BANNED_TERMS:
                    if len(banned) >= 5:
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

    def test_d208_legend_toggle_structure_and_non_directive_descriptions(self) -> None:
        """D-208: collapsible Legend toggle in top bar, collapsed by default, zero reflow,
        plain-English non-directive descriptions for all roles, confidence key, and 8 marks."""
        from scripts import build_showcase as bs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_d207_fixture(root)
            out_dir = root / "out"
            data = bs.build_showcase(
                manifest_path=fx["manifest"],
                predictions_json_path=fx["predictions_json"],
                output_dir=out_dir,
                doc_id=fx["doc_id"],
                page_words_override=fx["page_words"],
            )
            html_text = (out_dir / "index.html").read_text(encoding="utf-8")
            html_no_scripts = re.sub(
                r"<script\b[^>]*>.*?</script>", "", html_text, flags=re.DOTALL | re.IGNORECASE
            )

            # Top-bar Legend toggle button collapsed by default
            self.assertIn('id="legend-toggle"', html_no_scripts)
            self.assertIn('aria-controls="legend-panel"', html_no_scripts)
            self.assertRegex(
                html_no_scripts,
                r'<button[^>]*id="legend-toggle"[^>]*aria-expanded="false"[^>]*>\s*Legend\s*</button>',
            )
            # Floating legend panel hidden by default (0 px PDF reflow)
            self.assertRegex(html_no_scripts, r'<aside[^>]*id="legend-panel"[^>]*\bhidden\b')
            self.assertIn("Rhetorical Roles", html_no_scripts)
            self.assertIn("Discourse Marks", html_no_scripts)
            # Legend CSS uses fixed positioning so opening/closing causes 0 px PDF reflow
            self.assertRegex(html_text, r"#legend-panel\{[^}]*position:fixed")

            # Every role and all 8 discourse marks have non-directive descriptions
            self.assertEqual(len(data["roles"]), 9)
            self.assertEqual(len(data["marks"]), 8)
            expected_mark_labels = {
                "hedged",
                "cites source",
                "quantified",
                "evaluative",
                "comparative",
                "causal",
                "signposting",
                "own conclusion",
            }
            self.assertEqual({m["label"] for m in data["marks"]}, expected_mark_labels)
            for item in list(data["roles"]) + list(data["marks"]):
                desc = str(item["description"]).strip()
                self.assertGreater(len(desc), 10)
                lint_non_directive_label(desc)

            # Legend-related static UI copy is non-directive and contains no internal IDs
            ui_copy = bs.collect_ui_copy(data)
            self.assertIn("Legend", ui_copy)
            self.assertIn("Rhetorical Roles", ui_copy)
            self.assertIn("Discourse Marks", ui_copy)
            for s in ui_copy:
                lint_non_directive_label(s)
                for fid in ("D-201", "D-206", "D-207", "D-208", "G-04", "I8", "expert_count"):
                    self.assertNotIn(fid, s)

    def test_load_d206_calibration_and_per_mark_thresholds(self) -> None:
        """D-208 / D-206: calibration.json loader reads T_role, tau_5pct, t_marks, mark_taus
        and build_showcase_data applies per-mark thresholds cleanly."""
        from scripts import build_showcase as bs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal_path = root / "calibration.json"
            cal_payload = {
                "schema_version": "d206-calibration-v1",
                "t_role": 0.8872477425740446,
                "role_accept_tau": 0.8870816826820374,
                "tau_5pct": {"feasible": True, "tau": 0.8870816826820374},
                "t_marks": {k: 0.85 for k in bs.MARK_KEYS},
                "mark_taus": {
                    "hedged": 0.45,
                    "cites_source": 0.425,
                    "quantified": 0.40,
                    "evaluative": 0.55,
                    "comparative_or_contrastive": 0.425,
                    "causal_or_explanatory": 0.50,
                    "signposting_or_metadiscourse": 0.425,
                    "states_own_conclusion": 0.475,
                },
            }
            cal_path.write_text(json.dumps(cal_payload), encoding="utf-8")

            loaded = bs.load_d206_calibration(cal_path)
            self.assertAlmostEqual(loaded["role_temperature"], 0.887248, places=5)
            self.assertAlmostEqual(loaded["role_tau"], 0.887082, places=5)
            self.assertAlmostEqual(loaded["mark_thresholds"]["quantified"], 0.40, places=4)
            self.assertAlmostEqual(loaded["mark_thresholds"]["evaluative"], 0.55, places=4)
            self.assertAlmostEqual(loaded["mark_temperatures"]["hedged"], 0.85, places=4)

            # Verify per-mark thresholds flow through build_showcase_data
            fx = _make_d207_fixture(root)
            preds = json.loads(fx["predictions_json"].read_text(encoding="utf-8"))
            preds["calibration"]["role_tau"] = loaded["role_tau"]
            preds["calibration"]["role_temperature"] = loaded["role_temperature"]
            preds["calibration"]["mark_thresholds"] = loaded["mark_thresholds"]
            preds["calibration"]["mark_temperatures"] = loaded["mark_temperatures"]
            # Sentence 1 has evaluative=0.47 (< 0.55 strict, >= 0.45 demo);
            # set quantified=0.42 on sentence 1 (>= 0.40 strict and >= min(0.45, 0.40) demo).
            preds["predictions"][1]["all_marks"]["quantified"] = 0.42
            fx["predictions_json"].write_text(json.dumps(preds), encoding="utf-8")

            data = bs.build_showcase_data(
                manifest_path=fx["manifest"],
                predictions_json_path=fx["predictions_json"],
                doc_id=fx["doc_id"],
                page_words_override=fx["page_words"],
            )
            self.assertAlmostEqual(data["calibration"]["role_tau"], 0.887082, places=5)
            self.assertAlmostEqual(data["calibration"]["mark_thresholds"]["quantified"], 0.40, places=4)
            ann1 = data["annotations"][1]
            strict_keys = {m["key"] for m in ann1["strict_marks"]}
            demo_keys = {m["key"] for m in ann1["marks"]}
            self.assertIn("quantified", strict_keys)
            self.assertNotIn("evaluative", strict_keys)
            self.assertIn("quantified", demo_keys)
            self.assertIn("evaluative", demo_keys)
            # Monotonicity: strict_marks is always a subset of demo marks
            for ann in data["annotations"]:
                self.assertTrue(
                    {m["key"] for m in ann["strict_marks"]}.issubset({m["key"] for m in ann["marks"]})
                )

    def test_resolve_default_model_source_prefers_d206_checkpoint(self) -> None:
        """D-208: prefer d206-public-modernbert-r313/best_model + calibration.json when present."""
        from scripts import build_showcase as bs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_dir = root / "d206" / "best_model"
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "model.safetensors").write_bytes(b"stub")
            (ckpt_dir / "architecture_config.json").write_text("{}", encoding="utf-8")
            cal_path = root / "d206" / "calibration.json"
            cal_path.write_text("{}", encoding="utf-8")
            bundle_dir = root / "bundle"
            bundle_dir.mkdir(parents=True)
            (bundle_dir / "bundle_manifest.json").write_text("{}", encoding="utf-8")

            kind, path = bs.resolve_default_model_source(
                checkpoint_dir=ckpt_dir,
                calibration_path=cal_path,
                bundle_dir=bundle_dir,
            )
            self.assertEqual(kind, "d206_checkpoint")
            self.assertEqual(path, ckpt_dir)

            # Without checkpoint, falls back to bundle
            (ckpt_dir / "model.safetensors").unlink()
            kind2, path2 = bs.resolve_default_model_source(
                checkpoint_dir=ckpt_dir,
                calibration_path=cal_path,
                bundle_dir=bundle_dir,
            )
            self.assertEqual(kind2, "bundle")
            self.assertEqual(path2, bundle_dir)


if __name__ == "__main__":
    unittest.main()
