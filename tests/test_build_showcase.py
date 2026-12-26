"""Offline unit tests for scripts/build_showcase.py (D-205, D-197, I8, I9)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

from analysis.signals import NON_DIRECTIVE_BANNED_TERMS, lint_non_directive_label

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_showcase.py"

# Minimal 1x1 valid PNG bytes for synthetic page-image fixtures (zero PyMuPDF/PIL needed).
_MINIMAL_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?"
    b"\x00\x05\xfe\x02\xfe\xdc\xccY\xe7\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_synthetic_page_words() -> list[dict]:
    """Build synthetic PyMuPDF-like word tuples spanning 2 pages, multi-line & hyphenated."""
    # Page 1 (612 x 792 pt): 4 sentences across 2 columns, including a hyphenated line break.
    p1_words = [
        # Sentence 0: "Prior systems process sentences independently [1]." (2 lines, left col)
        (54.0, 100.0, 82.0, 110.0, "Prior", 1, 0, 0),
        (86.0, 100.0, 128.0, 110.0, "systems", 1, 0, 1),
        (132.0, 100.0, 174.0, 110.0, "process", 1, 0, 2),
        (178.0, 100.0, 232.0, 110.0, "sentences", 1, 0, 3),
        (236.0, 100.0, 290.0, 110.0, "indepen-", 1, 0, 4),
        (54.0, 114.0, 92.0, 124.0, "dently", 1, 1, 0),
        (96.0, 114.0, 114.0, 124.0, "[1].", 1, 1, 1),
        # Sentence 1: "Our model uses section context." (same line + next line)
        (120.0, 114.0, 142.0, 124.0, "Our", 1, 1, 2),
        (146.0, 114.0, 180.0, 124.0, "model", 1, 1, 3),
        (184.0, 114.0, 210.0, 124.0, "uses", 1, 1, 4),
        (214.0, 114.0, 254.0, 124.0, "section", 1, 1, 5),
        (54.0, 128.0, 96.0, 138.0, "context.", 1, 2, 0),
        # Sentence 2: "We train a nine-head encoder on 40 public documents." (right col)
        (318.0, 100.0, 338.0, 110.0, "We", 2, 0, 0),
        (342.0, 100.0, 368.0, 110.0, "train", 2, 0, 1),
        (372.0, 100.0, 380.0, 110.0, "a", 2, 0, 2),
        (384.0, 100.0, 438.0, 110.0, "nine-head", 2, 0, 3),
        (442.0, 100.0, 488.0, 110.0, "encoder", 2, 0, 4),
        (492.0, 100.0, 508.0, 110.0, "on", 2, 0, 5),
        (512.0, 100.0, 528.0, 110.0, "40", 2, 0, 6),
        (318.0, 114.0, 354.0, 124.0, "public", 2, 1, 0),
        (358.0, 114.0, 420.0, 124.0, "documents.", 2, 1, 1),
        # Sentence 3: "This step may reduce variance."
        (318.0, 140.0, 344.0, 150.0, "This", 2, 2, 0),
        (348.0, 140.0, 374.0, 150.0, "step", 2, 2, 1),
        (378.0, 140.0, 404.0, 150.0, "may", 2, 2, 2),
        (408.0, 140.0, 448.0, 150.0, "reduce", 2, 2, 3),
        (452.0, 140.0, 504.0, 150.0, "variance.", 2, 2, 4),
    ]
    # Page 2 (612 x 792 pt): 1 matched sentence; trailing unscored sentence intentionally absent.
    p2_words = [
        (54.0, 100.0, 68.0, 110.0, "In", 1, 0, 0),
        (72.0, 100.0, 124.0, 110.0, "contrast,", 1, 0, 1),
        (128.0, 100.0, 174.0, 110.0, "baseline", 1, 0, 2),
        (178.0, 100.0, 240.0, 110.0, "predictions", 1, 0, 3),
        (54.0, 114.0, 98.0, 124.0, "diverge", 1, 1, 0),
        (102.0, 114.0, 118.0, 124.0, "on", 1, 1, 1),
        (122.0, 114.0, 148.0, 124.0, "long", 1, 1, 2),
        (152.0, 114.0, 204.0, 124.0, "sections.", 1, 1, 3),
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
    ]


def _make_synthetic_fixture(root: Path) -> dict[str, object]:
    """Create a minimal public CC BY 4.0 fixture with manifest, sections, table, npz, and page words."""
    import numpy as np

    ood_dir = root / "public-ood-eval"
    ood_dir.mkdir(parents=True, exist_ok=True)
    mv134_dir = root / "mv134"
    mv134_dir.mkdir(parents=True, exist_ok=True)
    mv141_dir = root / "mv141"
    mv141_dir.mkdir(parents=True, exist_ok=True)

    doc_id = "arxiv_physics__2612.99999"
    manifest = {
        "row": "OOD-01",
        "documents": [
            {
                "doc_id": doc_id,
                "domain": "arxiv_physics",
                "super_domain": "stem_arxiv",
                "source": "arxiv",
                "source_id": "2612.99999v1",
                "arxiv_category": "physics.soc-ph",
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
            "domain": "arxiv_physics",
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
            "domain": "arxiv_physics",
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
                    "text": "In contrast, baseline predictions diverge on long sections. An unmatched trailing sentence.",
                    "frame": [
                        "In contrast, baseline predictions diverge on long sections.",
                        "An unmatched trailing sentence.",
                    ],
                }
            ],
            "domain": "arxiv_physics",
            "super_domain": "stem_arxiv",
            "source": "arxiv",
        },
    ]
    sections_path = ood_dir / "sections.jsonl"
    sections_path.write_text(
        "\n".join(json.dumps(s) for s in sections) + "\n", encoding="utf-8"
    )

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

    role_probs = np.array(
        [
            [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.992, 0.001],
            [0.10, 0.05, 0.05, 0.05, 0.55, 0.05, 0.05, 0.05, 0.05],
            [0.001, 0.001, 0.001, 0.001, 0.992, 0.001, 0.001, 0.001, 0.001],
            [0.01, 0.45, 0.02, 0.01, 0.01, 0.05, 0.43, 0.01, 0.01],
            [0.001, 0.001, 0.992, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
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
        "page_words": _make_synthetic_page_words(),
        "sent_texts": [
            "Prior systems process sentences independently [1].",
            "Our model uses section context.",
            "We train a nine-head encoder on 40 public documents.",
            "This step may reduce variance.",
            "In contrast, baseline predictions diverge on long sections.",
            "An unmatched trailing sentence.",
        ],
    }


class TestBuildShowcase(unittest.TestCase):
    def test_no_top_level_heavy_or_pdf_imports(self) -> None:
        """I9 & D-205: build_showcase.py must import numpy/pymupdf/torch lazily only."""
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
        forbidden = {"numpy", "torch", "transformers", "scipy", "pymupdf", "fitz", "PIL"}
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

        mid = [0.10, 0.05, 0.05, 0.05, 0.55, 0.05, 0.05, 0.05, 0.05]
        cal_mid = bs.apply_temperature_row(mid, 1.7187544612595582)
        self.assertLess(max(cal_mid), bs.DEFAULT_ROLE_TAU)

    def test_match_sentences_to_page_words_multiline_hyphenated_and_unmatched(self) -> None:
        from scripts import build_showcase as bs

        page_words = _make_synthetic_page_words()
        sentences = [
            {"id": "s0", "text": "Prior systems process sentences independently [1]."},
            {"id": "s1", "text": "Our model uses section context."},
            {"id": "s2", "text": "We train a nine-head encoder on 40 public documents."},
            {"id": "s3", "text": "This step may reduce variance."},
            {"id": "s4", "text": "In contrast, baseline predictions diverge on long sections."},
            {"id": "s5", "text": "Completely absent sentence that never appears in PDF."},
        ]
        matches = bs.match_sentences_to_page_words(sentences, page_words)

        # First 5 sentences matched, 6th unmatched
        for sid in ("s0", "s1", "s2", "s3", "s4"):
            self.assertIn(sid, matches, f"expected {sid} to match")
        self.assertNotIn("s5", matches)

        # s0 has a hyphenated line break -> 2 merged line rects on page 1
        m0 = matches["s0"]
        self.assertEqual(m0["page"], 1)
        self.assertEqual(len(m0["spans"]), 1)
        self.assertEqual(len(m0["spans"][0]["rects"]), 2)
        for rect in m0["spans"][0]["rects"]:
            self.assertEqual(len(rect), 4)
            x0, y0, x1, y1 = rect
            self.assertTrue(0.0 <= x0 < x1 <= 1.0)
            self.assertTrue(0.0 <= y0 < y1 <= 1.0)

        # s2 is in right column -> x0 > 0.50
        m2 = matches["s2"]
        self.assertEqual(m2["page"], 1)
        self.assertTrue(all(r[0] > 0.50 for r in m2["spans"][0]["rects"]))

        # s4 is on page 2
        self.assertEqual(matches["s4"]["page"], 2)

    def test_layout_margin_labels_guarantees_zero_vertical_overlap(self) -> None:
        from scripts import build_showcase as bs

        # Dense cluster of 6 labels all targeting nearly identical y positions
        items = [
            {"id": f"m{i}", "target_y": 0.15 + i * 0.002, "height": 0.032}
            for i in range(6)
        ] + [
            {"id": "bottom_a", "target_y": 0.97, "height": 0.032},
            {"id": "bottom_b", "target_y": 0.98, "height": 0.032},
        ]
        placed = bs.layout_margin_labels(items, min_gap=0.006)
        self.assertEqual(len(placed), len(items))

        # Verify strictly non-overlapping sorted intervals
        placed_sorted = sorted(placed, key=lambda r: r["y"])
        for a, b in zip(placed_sorted, placed_sorted[1:]):
            self.assertGreaterEqual(
                b["y"] + 1e-9,
                a["bottom"] + 0.006,
                f"overlap between {a['id']} (bottom={a['bottom']}) and {b['id']} (y={b['y']})",
            )

        # Deterministic across repeated calls
        self.assertEqual(placed, bs.layout_margin_labels(items, min_gap=0.006))

    def test_synthetic_build_zero_prose_schema_v2_and_determinism(self) -> None:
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
                page_words_override=fx["page_words"],
            )
            bs.build_showcase(
                manifest_path=fx["manifest"],
                sections_path=fx["sections"],
                table_path=fx["table"],
                predictions_path=fx["predictions"],
                output_dir=out2,
                doc_id=fx["doc_id"],
                page_words_override=fx["page_words"],
            )

            # Schema version v2
            self.assertEqual(data1["schema"], "embed-write-showcase/2")

            # Byte-identical determinism
            json1 = (out1 / "showcase-data.json").read_text(encoding="utf-8")
            html1 = (out1 / "index.html").read_text(encoding="utf-8")
            self.assertEqual(json1, (out2 / "showcase-data.json").read_text(encoding="utf-8"))
            self.assertEqual(html1, (out2 / "index.html").read_text(encoding="utf-8"))

            # Strict zero-prose invariant (D-205 item 1): no copied sentence text in JSON or HTML
            for sent_text in fx["sent_texts"]:
                self.assertNotIn(sent_text, json1)
                self.assertNotIn(sent_text, html1)
            for ann in data1["annotations"]:
                self.assertNotIn("text", ann)
                self.assertNotIn("sentence_text", ann)
                self.assertNotIn("excerpt", ann)

            # Zero external CDN links (100% offline)
            self.assertNotIn("cdn.jsdelivr.net", html1)
            self.assertNotIn("fonts.googleapis.com", html1)

            # Summary & match coverage counts
            summary = data1["summary"]
            self.assertEqual(summary["page_count"], 2)
            self.assertEqual(summary["total_sentences"], 6)
            self.assertEqual(summary["scored_sentences"], 5)
            self.assertEqual(summary["matched_scored_sentences"], 5)
            self.assertEqual(summary["accepted_role_sentences"], 3)
            self.assertEqual(summary["below_cutoff_sentences"], 2)

            # HTML structure checks
            self.assertIn('id="showcase-data"', html1)
            self.assertIn("Highlight on scroll", html1)
            self.assertIn("Show all", html1)
            self.assertIn("Clean paper", html1)
            self.assertIn("CC BY 4.0", html1)
            self.assertIn("expert_count = 0", html1)
            self.assertIn("0.7302", html1)
            self.assertIn("1.7188", html1)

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


if __name__ == "__main__":
    unittest.main()
