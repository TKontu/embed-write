#!/usr/bin/env python3
"""Build the static original-PDF overlay model showcase webpage (D-205, D-207, D-197, I8, I9).

Caller: standalone CLI, unwired by design in product code::

    /opt/venv/bin/python3 scripts/build_showcase.py --output-dir /work/embed-write/output/showcase

Renders an open-license (CC BY 4.0) public arXiv paper PDF as high-DPI page
images via PyMuPDF (``pymupdf``), extracts all body prose sentences with exact
normalized PDF bounding boxes across every body page (skipping references,
standalone display equations, and figure/table-only blocks), runs CPU inference
with our ModernBERT-large 9-head serve bundle (or reads ``--predictions-json``
for fast deterministic tests), and writes a 100% offline, zero-CDN static site
(``index.html``, ``showcase-data.json``, ``pages/page-01.png`` .. ``page-NN.png``).

Strict invariants:
- Original PDF rendered as-is (zero copied paper prose in JSON or HTML).
- Zero text reflow (0 px PDF page shift across all display modes & toggles).
- Column-side margins: left-column sentences render role + discourse marks on
  the left margin; right-column sentences render role + discourse marks on the
  right margin, with deterministic non-overlapping vertical layout.
- Permissive demo cutoff by default (role p >= 0.35 with softer visual tint
  below tau; marks p >= 0.45) plus quiet client-side toggle to high-confidence
  cutoff (role p >= tau; marks p >= 0.50).
- Zero GPU, zero network/CDN calls, lazy heavy/PDF imports (I9), zero private
  data, and strictly descriptive non-directive UI copy (D-197, I8).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence
import unicodedata

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.signals import lint_non_directive_label

DEFAULT_MAIN_ROOT = Path("/work/embed-write")

DEFAULT_MANIFEST_PATH = DEFAULT_MAIN_ROOT / "output/public-ood-eval/manifest.json"
DEFAULT_PDF_PATH = DEFAULT_MAIN_ROOT / "output/public-ood-eval/raw/arxiv_physics__2612.21702.pdf"
DEFAULT_OUTPUT_DIR = DEFAULT_MAIN_ROOT / "output/showcase"
DEFAULT_D206_CHECKPOINT_DIR = DEFAULT_MAIN_ROOT / "output/d206-public-modernbert-r313/best_model"
DEFAULT_D206_CALIBRATION_PATH = DEFAULT_MAIN_ROOT / "output/d206-public-modernbert-r313/calibration.json"
DEFAULT_BACKBONE_DIR = Path(
    "/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13"
)
DEFAULT_D206_BUNDLE_DIR = DEFAULT_MAIN_ROOT / "output/d206-public-modernbert-r313/bundle"
DEFAULT_MV135_BUNDLE_DIR = DEFAULT_MAIN_ROOT / "output/moves/mv135p-r313/bundle"

# Default open-license CC BY 4.0 arXiv paper (7 pages; pages 1-6 body prose, page 7 references).
DEFAULT_DOC_ID = "arxiv_physics__2612.21702"
DEFAULT_RENDER_DPI = 160

SCHEMA_VERSION = "embed-write-showcase/3"
PAGE_ID = "pdf-overlay-showcase-v3"

LOG_CLIP_EPS = 1e-12
DEFAULT_ROLE_TAU = 0.7301686230853879
DEFAULT_ROLE_TEMPERATURE = 1.7187544612595582
DEFAULT_MARK_THRESHOLD = 0.50
DEFAULT_DEMO_ROLE_CUTOFF = 0.35
DEFAULT_DEMO_MARK_CUTOFF = 0.45

DEFAULT_MARK_TEMPERATURES: dict[str, float] = {
    "hedged": 1.2365209259631722,
    "cites_source": 1.3185111948921815,
    "quantified": 1.2372543178945061,
    "evaluative": 1.2997562926593416,
    "comparative_or_contrastive": 1.2255785254397102,
    "causal_or_explanatory": 1.3025991163472597,
    "signposting_or_metadiscourse": 1.3883934273741556,
    "states_own_conclusion": 1.422979423915388,
}

# Exact 9-class role order with Paul Tol palette.
ROLE_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "propose_or_recommend",
        "label": "Propose / recommend",
        "short": "Propose",
        "description": "Introduces a proposed approach, framework, or design.",
        "color": "#332288",
    },
    {
        "key": "state_limitation_or_caveat",
        "label": "State limitation / caveat",
        "short": "Limitation",
        "description": "States a boundary, constraint, or caveat of a method or result.",
        "color": "#882255",
    },
    {
        "key": "compare_or_contrast",
        "label": "Compare / contrast",
        "short": "Compare",
        "description": "Contrasts or compares two methods, settings, or outcomes.",
        "color": "#EE7733",
    },
    {
        "key": "define_or_classify",
        "label": "Define / classify",
        "short": "Define",
        "description": "Defines a term, category, or formal notion.",
        "color": "#AA4499",
    },
    {
        "key": "describe_method_or_procedure",
        "label": "Describe method",
        "short": "Method",
        "description": "Describes an experimental setup, algorithm, or procedure.",
        "color": "#0077BB",
    },
    {
        "key": "report_finding_or_observation",
        "label": "Report finding",
        "short": "Finding",
        "description": "Reports an empirical observation or measured outcome.",
        "color": "#117733",
    },
    {
        "key": "explain_mechanism_or_cause",
        "label": "Explain mechanism",
        "short": "Mechanism",
        "description": "Explains why a behavior or outcome occurs.",
        "color": "#44AA99",
    },
    {
        "key": "provide_background_or_context",
        "label": "Provide background",
        "short": "Background",
        "description": "Gives prior context, literature framing, or domain background.",
        "color": "#999933",
    },
    {
        "key": "other",
        "label": "Other",
        "short": "Other",
        "description": "Sentence outside the eight named rhetorical roles.",
        "color": "#777777",
    },
)

ROLE_CLASSES: tuple[str, ...] = tuple(spec["key"] for spec in ROLE_SPECS)
ROLE_BY_KEY: dict[str, dict[str, str]] = {spec["key"]: spec for spec in ROLE_SPECS}

MARK_SPECS: tuple[dict[str, str], ...] = (
    {
        "key": "hedged",
        "label": "hedged",
        "description": "Uses cautious or qualified phrasing.",
    },
    {
        "key": "cites_source",
        "label": "cites source",
        "description": "References external literature or cited work.",
    },
    {
        "key": "quantified",
        "label": "quantified",
        "description": "Includes explicit numbers, counts, or quantitative magnitudes.",
    },
    {
        "key": "evaluative",
        "label": "evaluative",
        "description": "Expresses a descriptive assessment of behavior or trade-offs.",
    },
    {
        "key": "comparative_or_contrastive",
        "label": "comparative",
        "description": "Marks a comparison or contrast between alternatives.",
    },
    {
        "key": "causal_or_explanatory",
        "label": "causal",
        "description": "Expresses a cause, effect, or explanatory link.",
    },
    {
        "key": "signposting_or_metadiscourse",
        "label": "signposting",
        "description": "Guides the reader through structure, sections, or argument flow.",
    },
    {
        "key": "states_own_conclusion",
        "label": "own conclusion",
        "description": "States a claim or takeaway attributed to the paper itself.",
    },
)

MARK_KEYS: tuple[str, ...] = tuple(spec["key"] for spec in MARK_SPECS)

_PRIVATE_MARKER_RE = re.compile(
    r"(?:test_half|mv[-_ ]?33|discovery_doc|private[_/-]?corpus|expert[_/-]?annotations)",
    re.IGNORECASE,
)

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "eq.",
        "eqs.",
        "fig.",
        "figs.",
        "sec.",
        "secs.",
        "ref.",
        "refs.",
        "tab.",
        "tabs.",
        "al.",
        "e.g.",
        "i.e.",
        "vs.",
        "cf.",
        "etc.",
        "dr.",
        "mr.",
        "mrs.",
        "ms.",
        "prof.",
        "no.",
        "vol.",
        "approx.",
        "ca.",
        "ch.",
        "pp.",
        "st.",
    }
)

STATIC_UI_COPY: tuple[str, ...] = (
    "Semantic Text Workbench",
    "Highlight on scroll",
    "Show all",
    "Clean paper",
    "Demo overlay",
    "High-confidence (tau)",
    "Filters",
    "Clear filters",
    "Legend",
    "Rhetorical Roles",
    "Discourse Marks",
    "Confidence key",
    "Solid pill: high confidence at or above tau",
    "Outlined pill: moderate confidence in demo overlay",
    "Close",
    "Theme",
    "Details",
    "Left column",
    "Right column",
    "below cutoff",
    "Calibrated rhetorical role",
    "Top role probabilities",
    "All discourse mark probabilities",
    "Scroll to highlight each sentence's rhetorical role and discourse marks in the side margins.",
    "Click any highlighted sentence or margin card to inspect its calibrated probabilities.",
)


def _find_calibration_for_checkpoint(
    checkpoint_dir: Path,
    calibration_path: Path | None = None,
) -> Path | None:
    if calibration_path is not None:
        return calibration_path if calibration_path.is_file() else None
    for candidate in (checkpoint_dir / "calibration.json", checkpoint_dir.parent / "calibration.json"):
        if candidate.is_file():
            return candidate
    return None


def resolve_default_model_source(
    *,
    checkpoint_dir: Path = DEFAULT_D206_CHECKPOINT_DIR,
    calibration_path: Path | None = None,
    bundle_dir: Path = DEFAULT_D206_BUNDLE_DIR,
    fallback_bundle_dir: Path = DEFAULT_MV135_BUNDLE_DIR,
) -> tuple[str, Path]:
    """Prefer the public-only HF ModernBERT-large checkpoint when present, else serve bundle."""
    cal_file = _find_calibration_for_checkpoint(checkpoint_dir, calibration_path)
    if (
        (checkpoint_dir / "model.safetensors").is_file()
        and (checkpoint_dir / "architecture_config.json").is_file()
        and cal_file is not None
    ):
        return ("d206_checkpoint", checkpoint_dir)
    if (bundle_dir / "bundle_manifest.json").is_file():
        return ("bundle", bundle_dir)
    return ("bundle", fallback_bundle_dir)


def resolve_default_bundle_dir() -> Path:
    """Prefer the public-only HF bundle when present, else fall back to mv135p-r313."""
    if (DEFAULT_D206_BUNDLE_DIR / "bundle_manifest.json").is_file():
        return DEFAULT_D206_BUNDLE_DIR
    return DEFAULT_MV135_BUNDLE_DIR


def load_d206_calibration(calibration_path: Path) -> dict[str, Any]:
    """Load calibrated T_role, tau_5pct, per-mark T_m, and per-mark tau_m from calibration.json."""
    raw = json.loads(calibration_path.read_text(encoding="utf-8"))
    t_role = float(raw.get("t_role", DEFAULT_ROLE_TEMPERATURE))
    tau_5pct = raw.get("tau_5pct") or {}
    role_tau = float(
        raw.get("role_accept_tau")
        if raw.get("role_accept_tau") is not None
        else tau_5pct.get("tau", DEFAULT_ROLE_TAU)
    )
    raw_t_marks = raw.get("t_marks") or {}
    raw_mark_taus = raw.get("mark_taus") or {}
    mark_temperatures = {
        k: round(float(raw_t_marks.get(k, DEFAULT_MARK_TEMPERATURES.get(k, 1.0))), 6)
        for k in MARK_KEYS
    }
    mark_thresholds = {
        k: round(float(raw_mark_taus.get(k, DEFAULT_MARK_THRESHOLD)), 6)
        for k in MARK_KEYS
    }
    return {
        "role_tau": round(role_tau, 6),
        "role_temperature": round(t_role, 6),
        "mark_threshold": DEFAULT_MARK_THRESHOLD,
        "demo_role_cutoff": DEFAULT_DEMO_ROLE_CUTOFF,
        "demo_mark_cutoff": DEFAULT_DEMO_MARK_CUTOFF,
        "mark_temperatures": mark_temperatures,
        "mark_thresholds": mark_thresholds,
        "model_source": "public-modernbert-large",
    }


def apply_temperature_row(
    probs: Sequence[float],
    temperature: float,
    *,
    eps: float = LOG_CLIP_EPS,
) -> list[float]:
    """Pure-Python scalar temperature scaling: softmax(log(clip(p, eps, 1)) / T)."""
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    if not probs:
        raise ValueError("probs must be non-empty")
    scaled = [math.log(min(1.0, max(eps, float(p)))) / float(temperature) for p in probs]
    peak = max(scaled)
    exps = [math.exp(v - peak) for v in scaled]
    total = sum(exps)
    return [v / total for v in exps]


def assert_public_document(meta: Mapping[str, Any]) -> None:
    """Reject any private, non-public, or non-open-license document metadata."""
    doc_id = str(meta.get("doc_id", ""))
    source = str(meta.get("source", "")).lower()
    lic = str(meta.get("license", ""))
    url = str(meta.get("url", ""))

    for field_name, val in (("doc_id", doc_id), ("source", source), ("license", lic), ("url", url)):
        if _PRIVATE_MARKER_RE.search(val):
            raise ValueError(f"private marker detected in {field_name}: {val!r}")

    if source != "arxiv":
        raise ValueError(f"only public arXiv documents are allowed, got source={source!r}")
    if "CC BY 4.0" not in lic:
        raise ValueError(f"only CC BY 4.0 open-license papers are allowed, got license={lic!r}")
    if not url.startswith("https://arxiv.org/"):
        raise ValueError(f"expected public https://arxiv.org/ URL, got {url!r}")


def _render_pdf_pages(
    pdf_path: Path,
    pages_dir: Path,
    *,
    dpi: int = DEFAULT_RENDER_DPI,
) -> list[dict[str, Any]]:
    """Lazy-import pymupdf to render original PDF pages as PNGs and extract word boxes."""
    import pymupdf  # lazy by design so offline tests run without pymupdf

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc):
            page_num = idx + 1
            img_name = f"page-{page_num:02d}.png"
            img_path = pages_dir / img_name
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            pix.save(str(img_path))
            words = page.get_text("words")
            rendered.append(
                {
                    "page": page_num,
                    "image": f"pages/{img_name}",
                    "width_pt": round(float(page.rect.width), 3),
                    "height_pt": round(float(page.rect.height), 3),
                    "pixel_width": int(pix.width),
                    "pixel_height": int(pix.height),
                    "words": words,
                }
            )
    return rendered


def _merge_word_boxes_by_line(
    word_entries: Sequence[tuple[int, Sequence[Any]]],
    page_dims: Mapping[int, tuple[float, float]],
) -> list[dict[str, Any]]:
    """Merge matched word boxes into clean per-line normalized [x0, y0, x1, y1] rectangles."""
    by_page: dict[int, list[tuple[float, float, float, float, int, int]]] = {}
    seen_boxes: set[tuple[int, float, float, float, float]] = set()
    for page_num, w in word_entries:
        x0, y0, x1, y1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
        block_no = int(w[5]) if len(w) > 5 else 0
        line_no = int(w[6]) if len(w) > 6 else 0
        sig = (page_num, round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))
        if sig in seen_boxes:
            continue
        seen_boxes.add(sig)
        by_page.setdefault(page_num, []).append((x0, y0, x1, y1, block_no, line_no))

    spans: list[dict[str, Any]] = []
    for page_num in sorted(by_page):
        w_pt, h_pt = page_dims[page_num]
        if w_pt <= 0 or h_pt <= 0:
            continue
        items = sorted(by_page[page_num], key=lambda t: (t[4], t[5], t[1], t[0]))
        max_h_gap = 0.065 * w_pt
        merged_pt: list[list[float]] = []
        merged_meta: list[tuple[int, int]] = []

        for x0, y0, x1, y1, bno, lno in items:
            placed = False
            for idx in range(len(merged_pt) - 1, -1, -1):
                mx0, my0, mx1, my1 = merged_pt[idx]
                mbno, mlno = merged_meta[idx]
                same_line_key = (bno, lno) == (mbno, mlno)
                min_h = max(1.0, min(y1 - y0, my1 - my0))
                y_mid_diff = abs(((y0 + y1) * 0.5) - ((my0 + my1) * 0.5))
                horizontally_close = (x0 <= mx1 + max_h_gap) and (mx0 <= x1 + max_h_gap)
                if (same_line_key and horizontally_close) or (
                    bno == mbno and y_mid_diff <= 0.55 * min_h and horizontally_close
                ):
                    merged_pt[idx][0] = min(mx0, x0)
                    merged_pt[idx][1] = min(my0, y0)
                    merged_pt[idx][2] = max(mx1, x1)
                    merged_pt[idx][3] = max(my1, y1)
                    placed = True
                    break
            if not placed:
                merged_pt.append([x0, y0, x1, y1])
                merged_meta.append((bno, lno))

        pad_x = 0.0018
        pad_y = 0.0012
        norm_rects: list[list[float]] = []
        for x0, y0, x1, y1 in merged_pt:
            nx0 = max(0.0, min(1.0, (x0 / w_pt) - pad_x))
            ny0 = max(0.0, min(1.0, (y0 / h_pt) - pad_y))
            nx1 = max(0.0, min(1.0, (x1 / w_pt) + pad_x))
            ny1 = max(0.0, min(1.0, (y1 / h_pt) + pad_y))
            if nx1 > nx0 and ny1 > ny0:
                norm_rects.append(
                    [round(nx0, 5), round(ny0, 5), round(nx1, 5), round(ny1, 5)]
                )
        norm_rects.sort(key=lambda r: (r[1], r[0]))
        if norm_rects:
            spans.append({"page": page_num, "rects": norm_rects})

    return spans


def _is_sentence_boundary(token_text: str, next_token_text: str | None) -> bool:
    """Return True if ``token_text`` terminates a prose sentence."""
    cleaned = token_text.strip()
    if not cleaned:
        return False

    # Strip trailing closing quotes/parens/brackets/footnote digits after terminal punctuation.
    stripped = re.sub(r"[\"'”’\)\]\d]+$", "", cleaned)
    if not stripped or stripped[-1] not in ".?!":
        return False

    lower = stripped.lower()
    if lower in _ABBREVIATIONS:
        return False

    # Single capital initial like "A." or "E."
    if re.fullmatch(r"[A-Za-z]\.", stripped):
        return False

    # Roman numeral or list index like "I." or "II." or "1."
    if re.fullmatch(r"(?:[IVXLC]+|\d+)\.", stripped):
        return False

    # Abbreviations with embedded dots like "e.g." / "i.e." / "U.S."
    if re.fullmatch(r"(?:[A-Za-z]\.){2,}", stripped):
        return False

    if next_token_text is None:
        return True

    nxt = next_token_text.lstrip("\"'“‘([")
    if not nxt:
        return True

    # Next token starting with uppercase or digit indicates a new sentence.
    if nxt[0].isupper() or nxt[0].isdigit():
        return True
    return False


def _is_reference_start_block(text: str) -> bool:
    """Detect bibliography/references heading or APS/RevTeX numbered citation list."""
    stripped = text.strip()
    if re.match(
        r"^(?:[IVXLC0-9]+\.?\s+)?(?:REFERENCES|BIBLIOGRAPHY)\b",
        stripped,
        re.IGNORECASE,
    ):
        return True
    # RevTeX / APS style reference block without explicit heading (e.g. "1A. E. Elo, ... (1978)")
    if re.match(r"^(?:\d+[A-Z]\.\s*[A-Z]\.|\[\d+\]\s+[A-Z]\.)", stripped):
        if re.search(r"\b(?:19|20)\d{2}\b", stripped):
            return True
    return False


def _is_section_heading_block(text: str, word_count: int) -> bool:
    """Detect numbered/lettered section or subsection headings."""
    stripped = text.strip()
    if not stripped or word_count > 16:
        return False
    if stripped.endswith("."):
        return False
    if re.match(r"^(?:[IVXLC]+\.|[A-Z]\.|\d+(?:\.\d+)*\.?)\s+[A-Z]", stripped):
        return True
    # Short all-caps heading
    letters = [c for c in stripped if c.isalpha()]
    if letters and word_count <= 10 and all(c.isupper() for c in letters):
        return True
    return False


def _is_figure_or_table_block(text: str) -> bool:
    """Detect figure or table caption blocks."""
    return bool(
        re.match(r"^(?:FIG\.|FIGURE|TABLE|TAB\.)\s*\d+\b", text.strip(), re.IGNORECASE)
    )


def _is_front_matter_block(page_num: int, ny0: float, text: str, word_count: int) -> bool:
    """Detect page-1 title, author, email, and date front-matter blocks."""
    stripped = text.strip()
    if "Electronic mail:" in stripped or stripped.startswith("(Dated:"):
        return True
    if page_num == 1 and ny0 < 0.17:
        if not stripped.endswith(".") or word_count < 14:
            return True
    return False


def _is_display_equation_or_noise_block(text: str) -> bool:
    """Return True if a block is a standalone display equation or non-prose fragment."""
    alpha_words = re.findall(r"[A-Za-z]{2,}", text)
    if len(alpha_words) < 4:
        return True
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return True
    alpha_chars = sum(1 for c in non_ws if c.isalpha())
    if (alpha_chars / len(non_ws)) < 0.48:
        return True
    if re.search(r"\(\d+\)\s*$", text.strip()) and len(alpha_words) < 7:
        return True
    return False


def _build_logical_tokens(
    page_num: int,
    block_words: Sequence[Sequence[Any]],
) -> list[tuple[str, list[tuple[int, Sequence[Any]]]]]:
    """Convert block word tuples into logical tokens, de-hyphenating line breaks."""
    tokens: list[tuple[str, list[tuple[int, Sequence[Any]]]]] = []
    i = 0
    n = len(block_words)
    while i < n:
        w = block_words[i]
        txt = str(w[4])
        if txt.endswith("-") and len(txt) > 1 and i + 1 < n:
            nxt = block_words[i + 1]
            cur_line = (int(w[5]), int(w[6])) if len(w) > 6 else (0, i)
            nxt_line = (int(nxt[5]), int(nxt[6])) if len(nxt) > 6 else (0, i + 1)
            if nxt_line != cur_line:
                joined = txt[:-1] + str(nxt[4])
                tokens.append((joined, [(page_num, w), (page_num, nxt)]))
                i += 2
                continue
        tokens.append((txt, [(page_num, w)]))
        i += 1
    return tokens


def extract_body_sentences_from_page_words(
    page_words: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Extract all body prose sentences and exact normalized bboxes from page words.

    Pure Python (zero pymupdf dependency). Walks pages in two-column reading
    order (full-width blocks -> left column -> right column), skips running
    headers/footers, rotated arXiv stamps, title/author front-matter, section
    headings, figure/table captions, standalone display equations, and the
    references/bibliography section.

    Each returned item carries in-memory ``text`` (for model scoring only; never
    persisted to JSON/HTML), exact normalized ``spans``, ``anchor_y``,
    ``anchor_x_left``, ``anchor_x_right``, and ``column_side`` (``"left"`` if
    ``anchor_x_left < 0.50`` else ``"right"``).
    """
    page_dims: dict[int, tuple[float, float]] = {}
    for pinfo in page_words:
        page_dims[int(pinfo["page"])] = (float(pinfo["width_pt"]), float(pinfo["height_pt"]))

    extracted: list[dict[str, Any]] = []
    in_references = False
    section_number = 0
    sec_sent_idx = 0
    global_idx = 0
    para_counter = 0

    for pinfo in page_words:
        if in_references:
            break
        page_num = int(pinfo["page"])
        w_pt = float(pinfo["width_pt"])
        h_pt = float(pinfo["height_pt"])
        if w_pt <= 0.0 or h_pt <= 0.0:
            continue

        raw_words = list(pinfo.get("words") or ())
        if not raw_words:
            continue

        # Group words by block_no
        blocks_map: dict[int, list[Sequence[Any]]] = {}
        for w in raw_words:
            bno = int(w[5]) if len(w) > 5 else 0
            blocks_map.setdefault(bno, []).append(w)

        full_blocks: list[tuple[float, float, list[Sequence[Any]]]] = []
        left_blocks: list[tuple[float, float, list[Sequence[Any]]]] = []
        right_blocks: list[tuple[float, float, list[Sequence[Any]]]] = []

        for bwords in blocks_map.values():
            bwords.sort(
                key=lambda w: (
                    int(w[6]) if len(w) > 6 else 0,
                    int(w[7]) if len(w) > 7 else 0,
                    float(w[1]),
                    float(w[0]),
                )
            )
            bx0 = min(float(w[0]) for w in bwords)
            by0 = min(float(w[1]) for w in bwords)
            bx1 = max(float(w[2]) for w in bwords)
            by1 = max(float(w[3]) for w in bwords)
            nx0, ny0, nx1, ny1 = bx0 / w_pt, by0 / h_pt, bx1 / w_pt, by1 / h_pt

            # Skip running headers, running footers, and rotated left-edge arXiv stamps
            if ny1 < 0.055 or ny0 > 0.945 or nx1 < 0.075:
                continue

            if nx0 < 0.45 and nx1 > 0.55:
                full_blocks.append((by0, bx0, bwords))
            elif ((nx0 + nx1) * 0.5) < 0.50:
                left_blocks.append((by0, bx0, bwords))
            else:
                right_blocks.append((by0, bx0, bwords))

        full_blocks.sort(key=lambda t: (t[0], t[1]))
        left_blocks.sort(key=lambda t: (t[0], t[1]))
        right_blocks.sort(key=lambda t: (t[0], t[1]))
        ordered_blocks = full_blocks + left_blocks + right_blocks

        for by0, _bx0, bwords in ordered_blocks:
            ny0 = by0 / h_pt
            logical = _build_logical_tokens(page_num, bwords)
            block_text = " ".join(tok for tok, _ in logical).strip()
            if not block_text:
                continue

            if _is_reference_start_block(block_text):
                in_references = True
                break

            if _is_figure_or_table_block(block_text):
                continue

            if _is_front_matter_block(page_num, ny0, block_text, len(logical)):
                continue

            if _is_section_heading_block(block_text, len(logical)):
                if re.match(r"^(?:[IVXLC]+|\d+)\.\s+[A-Z]", block_text):
                    section_number += 1
                    sec_sent_idx = 0
                continue

            if _is_display_equation_or_noise_block(block_text):
                continue

            current_para_id = para_counter
            para_counter += 1

            # Split block into sentences while retaining exact word-box entries
            cur_toks: list[str] = []
            cur_entries: list[tuple[int, Sequence[Any]]] = []

            def _flush_sentence() -> None:
                nonlocal sec_sent_idx, global_idx
                if not cur_toks:
                    return
                sent_text = " ".join(cur_toks).strip()
                alpha_words = re.findall(r"[A-Za-z]{2,}", sent_text)
                if len(alpha_words) < 4:
                    return
                spans = _merge_word_boxes_by_line(cur_entries, page_dims)
                if not spans:
                    return
                primary = spans[0]
                first_rect = primary["rects"][0]
                anchor_y = round((first_rect[1] + first_rect[3]) * 0.5, 5)
                anchor_x_left = round(min(r[0] for r in primary["rects"]), 5)
                anchor_x_right = round(max(r[2] for r in primary["rects"]), 5)
                column_side = "left" if anchor_x_left < 0.50 else "right"

                eff_sec = section_number if section_number > 0 else 0
                extracted.append(
                    {
                        "id": f"p{page_num}-s{global_idx}",
                        "section_id": f"sec-{eff_sec}",
                        "section_number": eff_sec,
                        "section_index": sec_sent_idx,
                        "global_index": global_idx,
                        "page": int(primary["page"]),
                        "spans": spans,
                        "anchor_y": anchor_y,
                        "anchor_x_left": anchor_x_left,
                        "anchor_x_right": anchor_x_right,
                        "column_side": column_side,
                        "para_id": current_para_id,
                        "text": sent_text,
                    }
                )
                sec_sent_idx += 1
                global_idx += 1

            for idx, (tok_text, entries) in enumerate(logical):
                cur_toks.append(tok_text)
                cur_entries.extend(entries)
                next_tok = logical[idx + 1][0] if idx + 1 < len(logical) else None
                if _is_sentence_boundary(tok_text, next_tok):
                    _flush_sentence()
                    cur_toks = []
                    cur_entries = []
            _flush_sentence()

    return extracted


def _score_sentences_with_bundle(
    texts: Sequence[str],
    bundle_dir: Path,
    *,
    chunk_max_tokens: int = 1024,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ModernBERT-large 9-head CPU inference using an mv135-production-bundle/1.

    Lazy-imports torch, transformers, safetensors, tokenizers, and bundle_fast_path
    so offline unit tests stay stdlib-only and fast (invariant I9).
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    from analysis.bundle_fast_path import (
        apply_mark_thresholds,
        calibrate_role_logits,
        load_bundle_metadata,
    )
    import tokenizers
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    metadata = load_bundle_metadata(bundle_dir, apply_d191_overrides=True)
    bdir = metadata.bundle_dir
    weights_path = bdir / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"missing model.safetensors in {bdir}")

    attention = str(metadata.encoder.get("attention", "sdpa"))
    bundle_max_tokens = int(metadata.input_config.get("max_tokens", 2048))
    max_tokens = min(bundle_max_tokens, max(128, int(chunk_max_tokens)))

    config = AutoConfig.from_pretrained(bdir, local_files_only=True)
    encoder = AutoModel.from_config(config, dtype=torch.float32, attn_implementation=attention)
    head_classes: dict[str, int] = {
        "role": len(metadata.role_classes),
        **{m: 2 for m in metadata.marks},
    }

    class _MultiHeadTagger(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.drop = torch.nn.Dropout(metadata.dropout)
            self.heads = torch.nn.ModuleDict(
                {
                    h: torch.nn.Linear(encoder.config.hidden_size, n_cls)
                    for h, n_cls in head_classes.items()
                }
            )

        def forward(self, ids: torch.Tensor, marks: torch.Tensor) -> dict[str, torch.Tensor]:
            states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
            pooled = self.drop(states[marks].float())
            return {h: layer(pooled) for h, layer in self.heads.items()}

    net = _MultiHeadTagger()
    state = load_file(str(weights_path), device="cpu")
    net.load_state_dict(state, strict=True)
    del state
    net.eval()

    tok = tokenizers.Tokenizer.from_file(str(bdir / "tokenizer.json"))
    raw_cls_id = getattr(config, "cls_token_id", None)
    raw_sep_id = getattr(config, "sep_token_id", None)
    cls_id = int(50281 if raw_cls_id is None else raw_cls_id)
    sep_id = int(50282 if raw_sep_id is None else raw_sep_id)

    # Pack sentences into token-bounded chunks
    encoded_sents: list[list[int]] = []
    for text in texts:
        s_ids = tok.encode(text, add_special_tokens=False).ids
        if len(s_ids) > max_tokens - 2:
            s_ids = s_ids[: max_tokens - 2]
        encoded_sents.append(s_ids)

    chunks: list[tuple[list[int], list[int], list[int]]] = []
    cur_ids: list[int] = [cls_id]
    cur_marks: list[int] = []
    cur_sent_indices: list[int] = []

    for idx, s_ids in enumerate(encoded_sents):
        if cur_sent_indices and (len(cur_ids) + len(s_ids) + 1 > max_tokens):
            chunks.append((cur_ids, cur_marks, cur_sent_indices))
            cur_ids = [cls_id]
            cur_marks = []
            cur_sent_indices = []
        cur_ids.extend(s_ids)
        cur_ids.append(sep_id)
        cur_marks.append(len(cur_ids) - 1)
        cur_sent_indices.append(idx)

    if cur_sent_indices:
        chunks.append((cur_ids, cur_marks, cur_sent_indices))

    predictions: list[dict[str, Any]] = [{} for _ in range(len(texts))]
    role_temp = float(metadata.temperatures["role"])
    role_tau = float(metadata.role_accept_tau if metadata.role_accept_tau is not None else DEFAULT_ROLE_TAU)

    with torch.inference_mode():
        for ids_list, marks_list, sent_indices in chunks:
            ids_t = torch.tensor(ids_list, dtype=torch.long)
            marks_t = torch.tensor(marks_list, dtype=torch.long)
            out_map = net(ids_t, marks_t)
            role_logits = out_map["role"].detach().cpu().numpy()
            mark_logits = {m: out_map[m].detach().cpu().numpy() for m in metadata.marks}

            for local_i, global_i in enumerate(sent_indices):
                probs, _best_idx, _conf, _acc = calibrate_role_logits(
                    role_logits[local_i],
                    temperature=role_temp,
                    tau=role_tau,
                )
                role_probs = {
                    cls: round(float(probs[c_i]), 4)
                    for c_i, cls in enumerate(metadata.role_classes)
                }
                row_marks = {m: mark_logits[m][local_i] for m in metadata.marks}
                cal_marks = apply_mark_thresholds(
                    row_marks,
                    temperatures=metadata.temperatures,
                    thresholds=metadata.mark_thresholds,
                    is_logits=True,
                )
                all_marks = {m: round(float(cal_marks[m]["p"]), 4) for m in metadata.marks}
                predictions[global_i] = {
                    "role_probs": role_probs,
                    "all_marks": all_marks,
                }

    cal_info = {
        "role_tau": round(role_tau, 6),
        "role_temperature": round(role_temp, 6),
        "mark_threshold": DEFAULT_MARK_THRESHOLD,
        "demo_role_cutoff": DEFAULT_DEMO_ROLE_CUTOFF,
        "demo_mark_cutoff": DEFAULT_DEMO_MARK_CUTOFF,
        "mark_temperatures": {
            k: round(float(metadata.temperatures[k]), 6) for k in metadata.marks
        },
        "mark_thresholds": {
            k: round(float(metadata.mark_thresholds.get(k, DEFAULT_MARK_THRESHOLD)), 6)
            for k in metadata.marks
        },
        "bundle_sha256": metadata.bundle_sha256,
        "model_source": "modernbert-large-serve-bundle",
    }
    return predictions, cal_info


def _score_sentences_with_d206_checkpoint(
    extracted: Sequence[Mapping[str, Any]],
    checkpoint_dir: Path,
    *,
    calibration_path: Path | None = None,
    backbone_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run CPU inference with the public ModernBERT-large + HybridSpanPool checkpoint.

    Groups sentences by section/page and paragraph within ``max_tokens`` (4096)
    so ``HybridSpanPool`` gets full surrounding paragraph/section context.
    Lazy-imports torch, transformers, and safetensors inside the function (I9).
    """
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import hashlib
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    arch_path = checkpoint_dir / "architecture_config.json"
    weights_path = checkpoint_dir / "model.safetensors"
    if not arch_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"missing architecture_config.json or model.safetensors in {checkpoint_dir}"
        )
    cal_file = _find_calibration_for_checkpoint(checkpoint_dir, calibration_path)
    if cal_file is None:
        raise FileNotFoundError(f"missing calibration.json for checkpoint {checkpoint_dir}")

    arch_cfg = json.loads(arch_path.read_text(encoding="utf-8"))
    cal_info = load_d206_calibration(cal_file)

    bb_candidate = backbone_dir or Path(str(arch_cfg.get("backbone_path") or DEFAULT_BACKBONE_DIR))
    if not bb_candidate.is_dir():
        bb_candidate = DEFAULT_BACKBONE_DIR
    if not bb_candidate.is_dir():
        raise FileNotFoundError(f"local ModernBERT-large backbone not found: {bb_candidate}")

    role_classes = tuple(arch_cfg.get("role_classes") or ROLE_CLASSES)
    marks = tuple(arch_cfg.get("marks") or MARK_KEYS)
    pooling_mode = str(arch_cfg.get("pooling") or "hybrid_span")
    dropout = float(arch_cfg.get("dropout", 0.15))
    max_tokens = int(arch_cfg.get("max_tokens", 4096))

    class _HybridSpanPool(nn.Module):
        def __init__(self, hidden_size: int, use_attn: bool = True) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.use_attn = use_attn
            self.out_dim = hidden_size * (3 if use_attn else 2)
            self.attn_proj = nn.Linear(hidden_size, 1) if use_attn else None

        def forward(
            self,
            hidden: torch.Tensor,
            span_starts: torch.Tensor,
            span_ends: torch.Tensor,
        ) -> torch.Tensor:
            seq_len = hidden.size(0)
            pos = torch.arange(seq_len, device=hidden.device).unsqueeze(0)
            starts = span_starts.unsqueeze(1)
            ends = span_ends.unsqueeze(1)
            mask = (pos >= starts) & (pos < ends)
            has_tokens = mask.any(dim=1, keepdim=True)
            sep_pool = hidden[span_ends]

            mask_f = mask.to(hidden.dtype)
            counts = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_raw = (mask_f @ hidden) / counts
            mean_pool = torch.where(has_tokens, mean_raw, sep_pool)

            if not self.use_attn or self.attn_proj is None:
                return torch.cat([mean_pool, sep_pool], dim=-1)

            attn_logits = self.attn_proj(hidden).squeeze(-1).unsqueeze(0)
            attn_logits = attn_logits.masked_fill(~mask, -1.0e4)
            attn_weights = torch.softmax(attn_logits.float(), dim=-1).to(hidden.dtype)
            attn_raw = attn_weights @ hidden
            attn_pool = torch.where(has_tokens, attn_raw, sep_pool)
            return torch.cat([mean_pool, attn_pool, sep_pool], dim=-1)

    class _ModernBertForRhetoricalMoves(nn.Module):
        def __init__(self, cfg: Any, pool_mode: str, drop: float) -> None:
            super().__init__()
            self.encoder = AutoModel.from_config(
                cfg, dtype=torch.float32, attn_implementation="sdpa"
            )
            hidden_size = int(cfg.hidden_size)
            use_attn = pool_mode == "hybrid_span"
            self.pool = _HybridSpanPool(hidden_size, use_attn=use_attn)
            pool_dim = self.pool.out_dim
            self.role_head = nn.Sequential(
                nn.Linear(pool_dim, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
                nn.Dropout(drop),
                nn.Linear(hidden_size, len(role_classes)),
            )
            self.mark_head = nn.Sequential(
                nn.Linear(pool_dim, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
                nn.Dropout(drop),
                nn.Linear(hidden_size, len(marks)),
            )

        def forward_section(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            span_starts: torch.Tensor,
            span_ends: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state[0]
            pooled = self.pool(hidden, span_starts, span_ends)
            return self.role_head(pooled), self.mark_head(pooled)

    cfg = AutoConfig.from_pretrained(str(bb_candidate), local_files_only=True)
    cfg._attn_implementation = "sdpa"
    model = _ModernBertForRhetoricalMoves(cfg, pooling_mode, dropout)
    state = load_file(str(weights_path), device="cpu")
    model.load_state_dict(state, strict=True)
    del state
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(bb_candidate), local_files_only=True)
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)

    # Group sentences by section (or page for front abstract) and paragraph so HybridSpanPool
    # gets full surrounding paragraph/section context within max_tokens (4096).
    groups: list[list[tuple[int, int, str]]] = []
    group_map: dict[tuple[int, int], int] = {}
    for global_i, item in enumerate(extracted):
        sec_num = int(item.get("section_number", 0))
        page_num = int(item.get("page", 1))
        gkey = (sec_num, page_num if sec_num == 0 else 0)
        if gkey not in group_map:
            group_map[gkey] = len(groups)
            groups.append([])
        para_id = int(item.get("para_id", global_i))
        groups[group_map[gkey]].append((global_i, para_id, str(item["text"])))

    chunks: list[dict[str, list[int]]] = []
    max_single = max(max_tokens - 6, 64)
    for grp in groups:
        para_order: list[int] = []
        by_para: dict[int, list[tuple[int, list[int]]]] = {}
        for global_i, para_id, text in grp:
            s_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(s_ids) > max_single:
                s_ids = s_ids[:max_single]
            if para_id not in by_para:
                para_order.append(para_id)
                by_para[para_id] = []
            by_para[para_id].append((global_i, s_ids))

        encoded_paras = [by_para[pid] for pid in para_order]

        def _para_len(ep: list[tuple[int, list[int]]]) -> int:
            return sum(len(ids) + 1 for _, ids in ep)

        chunk_paras: list[list[list[tuple[int, list[int]]]]] = []
        cur: list[list[tuple[int, list[int]]]] = []
        cur_len = 1  # [CLS]
        for ep in encoded_paras:
            add_len = _para_len(ep) + (1 if cur else 0)
            if cur and cur_len + add_len > max_tokens:
                chunk_paras.append(cur)
                cur = [ep]
                cur_len = 1 + _para_len(ep)
            else:
                cur.append(ep)
                cur_len += add_len
        if cur:
            chunk_paras.append(cur)

        for cp in chunk_paras:
            input_ids = [cls_id]
            span_starts: list[int] = []
            span_ends: list[int] = []
            sent_indices: list[int] = []
            for p_i, ep in enumerate(cp):
                if p_i > 0:
                    input_ids.append(sep_id)
                for global_i, s_ids in ep:
                    start = len(input_ids)
                    input_ids.extend(s_ids)
                    end = len(input_ids)
                    input_ids.append(sep_id)
                    span_starts.append(start)
                    span_ends.append(end)
                    sent_indices.append(global_i)
            chunks.append(
                {
                    "input_ids": input_ids,
                    "span_starts": span_starts,
                    "span_ends": span_ends,
                    "sent_indices": sent_indices,
                }
            )

    predictions: list[dict[str, Any]] = [{} for _ in range(len(extracted))]
    role_temp = float(cal_info["role_temperature"])
    mark_temps = cal_info["mark_temperatures"]

    with torch.inference_mode():
        for ch in chunks:
            ids_t = torch.tensor([ch["input_ids"]], dtype=torch.long)
            attn_t = torch.ones_like(ids_t)
            starts_t = torch.tensor(ch["span_starts"], dtype=torch.long)
            ends_t = torch.tensor(ch["span_ends"], dtype=torch.long)
            role_logits_t, mark_logits_t = model.forward_section(
                ids_t, attn_t, starts_t, ends_t
            )
            role_probs_t = torch.softmax(role_logits_t.float() / max(role_temp, 1e-6), dim=-1)
            role_probs_np = role_probs_t.cpu().tolist()
            mark_logits_np = mark_logits_t.float().cpu().tolist()

            for local_i, global_i in enumerate(ch["sent_indices"]):
                r_row = role_probs_np[local_i]
                role_probs = {
                    cls: round(float(r_row[c_i]), 4) for c_i, cls in enumerate(role_classes)
                }
                m_row = mark_logits_np[local_i]
                all_marks: dict[str, float] = {}
                for m_i, m_key in enumerate(marks):
                    t_m = max(float(mark_temps.get(m_key, 1.0)), 1e-6)
                    z = float(m_row[m_i]) / t_m
                    if z >= 0.0:
                        ez = math.exp(-z)
                        p_pos = 1.0 / (1.0 + ez)
                    else:
                        ez = math.exp(z)
                        p_pos = ez / (1.0 + ez)
                    all_marks[m_key] = round(p_pos, 4)
                predictions[global_i] = {
                    "role_probs": role_probs,
                    "all_marks": all_marks,
                }

    h = hashlib.sha256()
    with weights_path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    cal_info["checkpoint_sha256"] = h.hexdigest()
    return predictions, cal_info


def _load_predictions_json(path: Path, expected_count: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load pre-computed calibrated sentence predictions from JSON for fast deterministic builds."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("predictions", [])
        cal = dict(raw.get("calibration") or {})
    elif isinstance(raw, list):
        items = raw
        cal = {}
    else:
        raise ValueError(f"unsupported predictions JSON structure in {path}")

    if len(items) < expected_count:
        raise ValueError(
            f"predictions JSON has {len(items)} rows, fewer than {expected_count} extracted sentences"
        )
    return list(items[:expected_count]), cal


def layout_margin_labels(
    items: Sequence[Mapping[str, Any]],
    *,
    min_gap: float = 0.006,
    top_bound: float = 0.01,
    bottom_bound: float = 0.99,
) -> list[dict[str, Any]]:
    """Deterministic 1D non-overlapping vertical layout for side-margin labels."""
    if not items:
        return []

    ordered = sorted(
        (
            {
                "id": str(it["id"]),
                "target_y": float(it["target_y"]),
                "height": max(0.001, float(it["height"])),
            }
            for it in items
        ),
        key=lambda r: (r["target_y"], r["id"]),
    )

    n = len(ordered)
    ys: list[float] = []
    for it in ordered:
        desired_top = it["target_y"] - it["height"] * 0.5
        clamped = max(top_bound, min(bottom_bound - it["height"], desired_top))
        ys.append(clamped)

    for i in range(1, n):
        min_top = ys[i - 1] + ordered[i - 1]["height"] + min_gap
        if ys[i] < min_top:
            ys[i] = min_top

    overflow = (ys[-1] + ordered[-1]["height"]) - bottom_bound
    if overflow > 0.0:
        ys[-1] = max(top_bound, ys[-1] - overflow)
        for i in range(n - 2, -1, -1):
            max_top = ys[i + 1] - ordered[i]["height"] - min_gap
            if ys[i] > max_top:
                ys[i] = max_top
        if ys[0] < top_bound:
            ys[0] = top_bound
        for i in range(1, n):
            min_top = ys[i - 1] + ordered[i - 1]["height"] + min_gap
            if ys[i] < min_top:
                ys[i] = min_top

    placed: list[dict[str, Any]] = []
    for it, y_val in zip(ordered, ys):
        y_round = round(y_val, 5)
        h_round = round(it["height"], 5)
        placed.append(
            {
                "id": it["id"],
                "target_y": round(it["target_y"], 5),
                "y": y_round,
                "height": h_round,
                "bottom": round(y_round + h_round, 5),
            }
        )
    return placed


def collect_ui_copy(data: Mapping[str, Any]) -> list[str]:
    """Collect all UI-authored strings for D-197/I8 non-directive lint."""
    items: list[str] = list(STATIC_UI_COPY)
    if data.get("subtitle"):
        items.append(str(data["subtitle"]))
    for k, v in (data.get("meta") or {}).items():
        items.append(str(k))
        items.append(str(v))
    for role in data.get("roles") or ():
        items.append(str(role["label"]))
        items.append(str(role["short"]))
        items.append(str(role["description"]))
    for mark in data.get("marks") or ():
        items.append(str(mark["label"]))
        items.append(str(mark["description"]))
    return items


def validate_ui_copy(data: Mapping[str, Any]) -> None:
    """Enforce D-197 and invariant I8 across every UI string and zero private markers."""
    for text in collect_ui_copy(data):
        lint_non_directive_label(text)
        if _PRIVATE_MARKER_RE.search(text):
            raise ValueError(f"private marker detected in UI copy: {text!r}")


def build_showcase_data(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    pdf_path: Path = DEFAULT_PDF_PATH,
    checkpoint_dir: Path | None = None,
    calibration_path: Path | None = None,
    bundle_dir: Path | None = None,
    predictions_json_path: Path | None = None,
    pages_dir: Path | None = None,
    doc_id: str = DEFAULT_DOC_ID,
    role_tau: float = DEFAULT_ROLE_TAU,
    role_temperature: float = DEFAULT_ROLE_TEMPERATURE,
    mark_temperatures: Mapping[str, float] = DEFAULT_MARK_TEMPERATURES,
    mark_threshold: float = DEFAULT_MARK_THRESHOLD,
    demo_role_cutoff: float = DEFAULT_DEMO_ROLE_CUTOFF,
    demo_mark_cutoff: float = DEFAULT_DEMO_MARK_CUTOFF,
    dpi: int = DEFAULT_RENDER_DPI,
    page_words_override: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble deterministic full-paper PDF-overlay payload (zero copied prose)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs_by_id = {d["doc_id"]: d for d in manifest.get("documents", [])}
    if doc_id not in docs_by_id:
        raise ValueError(f"document {doc_id!r} not found in {manifest_path}")
    doc_meta = docs_by_id[doc_id]
    assert_public_document(doc_meta)

    if page_words_override is not None:
        page_words = list(page_words_override)
    else:
        if pages_dir is None:
            raise ValueError("pages_dir is required when rendering a real PDF")
        page_words = _render_pdf_pages(pdf_path, pages_dir, dpi=dpi)

    # Extract all body prose sentences across every body page (text kept strictly in memory)
    extracted = extract_body_sentences_from_page_words(page_words)
    if not extracted:
        raise ValueError(f"no body prose sentences extracted for {doc_id!r}")

    texts_in_memory = [item["text"] for item in extracted]
    if predictions_json_path is not None:
        pred_rows, pred_cal = _load_predictions_json(predictions_json_path, len(extracted))
    elif checkpoint_dir is not None:
        pred_rows, pred_cal = _score_sentences_with_d206_checkpoint(
            extracted,
            checkpoint_dir,
            calibration_path=calibration_path,
        )
    elif bundle_dir is not None:
        if (bundle_dir / "architecture_config.json").is_file():
            pred_rows, pred_cal = _score_sentences_with_d206_checkpoint(
                extracted,
                bundle_dir,
                calibration_path=calibration_path,
            )
        else:
            pred_rows, pred_cal = _score_sentences_with_bundle(texts_in_memory, bundle_dir)
    else:
        source_kind, source_path = resolve_default_model_source(
            calibration_path=calibration_path,
        )
        if source_kind == "d206_checkpoint":
            pred_rows, pred_cal = _score_sentences_with_d206_checkpoint(
                extracted,
                source_path,
                calibration_path=calibration_path,
            )
        else:
            pred_rows, pred_cal = _score_sentences_with_bundle(texts_in_memory, source_path)

    eff_role_tau = float(pred_cal.get("role_tau", role_tau))
    eff_role_temp = float(pred_cal.get("role_temperature", role_temperature))
    eff_mark_thr = float(pred_cal.get("mark_threshold", mark_threshold))
    eff_demo_role = float(pred_cal.get("demo_role_cutoff", demo_role_cutoff))
    eff_demo_mark = float(pred_cal.get("demo_mark_cutoff", demo_mark_cutoff))
    eff_mark_temps = dict(pred_cal.get("mark_temperatures") or mark_temperatures)
    raw_mark_thrs = pred_cal.get("mark_thresholds") or {}
    eff_mark_thresholds: dict[str, float] = {
        k: float(raw_mark_thrs.get(k, eff_mark_thr)) for k in MARK_KEYS
    }

    role_counts_demo: dict[str, int] = {k: 0 for k in ROLE_CLASSES}
    role_counts_strict: dict[str, int] = {k: 0 for k in ROLE_CLASSES}
    mark_counts_demo: dict[str, int] = {k: 0 for k in MARK_KEYS}
    mark_counts_strict: dict[str, int] = {k: 0 for k in MARK_KEYS}
    per_page_annotations: dict[str, int] = {str(int(p["page"])): 0 for p in page_words}

    demo_role_sentences = 0
    accepted_role_sentences = 0
    below_cutoff_sentences = 0

    annotations: list[dict[str, Any]] = []
    for item, pred in zip(extracted, pred_rows):
        raw_role_probs = pred.get("role_probs") or {}
        role_probs_map: dict[str, float] = {
            cls: round(float(raw_role_probs.get(cls, 0.0)), 4) for cls in ROLE_CLASSES
        }
        best_role_key = max(ROLE_CLASSES, key=lambda k: role_probs_map[k])
        role_prob = role_probs_map[best_role_key]
        role_accepted = role_prob >= eff_role_tau
        role_demo_accepted = role_prob >= eff_demo_role

        if role_demo_accepted:
            demo_role_sentences += 1
            role_counts_demo[best_role_key] += 1
        if role_accepted:
            accepted_role_sentences += 1
            role_counts_strict[best_role_key] += 1
        else:
            below_cutoff_sentences += 1

        raw_marks = pred.get("all_marks") or {}
        all_marks: dict[str, float] = {}
        demo_marks: list[dict[str, Any]] = []
        strict_marks: list[dict[str, Any]] = []
        for m_spec in MARK_SPECS:
            m_key = m_spec["key"]
            p_pos = round(float(raw_marks.get(m_key, 0.0)), 4)
            all_marks[m_key] = p_pos
            strict_thr = eff_mark_thresholds[m_key]
            demo_thr = min(eff_demo_mark, strict_thr)
            if p_pos >= demo_thr:
                mark_counts_demo[m_key] += 1
                demo_marks.append({"key": m_key, "label": m_spec["label"], "prob": p_pos})
            if p_pos >= strict_thr:
                mark_counts_strict[m_key] += 1
                strict_marks.append({"key": m_key, "label": m_spec["label"], "prob": p_pos})

        role_spec = ROLE_BY_KEY[best_role_key]
        page_key = str(int(item["page"]))
        per_page_annotations[page_key] = per_page_annotations.get(page_key, 0) + 1

        annotations.append(
            {
                "id": item["id"],
                "section_id": item["section_id"],
                "section_number": item["section_number"],
                "section_index": item["section_index"],
                "global_index": item["global_index"],
                "page": item["page"],
                "spans": item["spans"],
                "anchor_y": item["anchor_y"],
                "anchor_x_left": item["anchor_x_left"],
                "anchor_x_right": item["anchor_x_right"],
                "column_side": item["column_side"],
                "role_key": best_role_key,
                "role_label": role_spec["label"],
                "role_short": role_spec["short"],
                "role_color": role_spec["color"],
                "role_prob": role_prob,
                "role_accepted": role_accepted,
                "role_demo_accepted": role_demo_accepted,
                "role_probs": role_probs_map,
                "marks": demo_marks,
                "strict_marks": strict_marks,
                "all_marks": all_marks,
            }
        )

    # Precompute deterministic non-overlapping normalized margin positions per page & column side
    ann_by_id = {a["id"]: a for a in annotations}
    pages_grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for ann in annotations:
        pages_grouped.setdefault((int(ann["page"]), str(ann["column_side"])), []).append(ann)

    for (_page_num, _side), side_anns in pages_grouped.items():
        layout_items = [
            {
                "id": a["id"],
                "target_y": a["anchor_y"],
                "height": 0.028 + (0.015 if a["marks"] else 0.0),
            }
            for a in side_anns
        ]
        for placed in layout_margin_labels(layout_items, min_gap=0.005):
            ann_by_id[placed["id"]]["layout_y"] = placed["y"]

    pages_meta = [
        {
            "page": int(p["page"]),
            "image": str(p["image"]),
            "width_pt": float(p["width_pt"]),
            "height_pt": float(p["height_pt"]),
            "pixel_width": int(p["pixel_width"]),
            "pixel_height": int(p["pixel_height"]),
        }
        for p in page_words
    ]

    source_id = str(doc_meta.get("source_id") or doc_id)
    abs_url = str(doc_meta.get("abs_url") or doc_meta["url"])
    license_url = str(doc_meta.get("license_url") or "https://creativecommons.org/licenses/by/4.0/")
    body_pages_covered = sum(1 for v in per_page_annotations.values() if v > 0)

    # Compact, plain-English subtitle (zero internal decision/gate/invariant IDs)
    subtitle = "Scroll to highlight each sentence's rhetorical role and discourse marks in the side margins."

    # Technical provenance & calibration details live inside collapsed <details>
    meta: dict[str, str] = {
        "Model": "ModernBERT-large 9-head (1 rhetorical role + 8 discourse marks, public open-license release, provisional)",
        "Calibration": (
            f"Demo default: role p >= {eff_demo_role:.2f}, marks p >= min({eff_demo_mark:.2f}, per-mark tau); "
            f"high-confidence: role tau = {eff_role_tau:.4f} (T = {eff_role_temp:.4f}), "
            f"per-mark calibrated thresholds"
        ),
        "Coverage": (
            f"{len(annotations)} body sentences across {body_pages_covered} body pages "
            f"({len(pages_meta)} total PDF pages; {demo_role_sentences} shown in demo overlay, "
            f"{accepted_role_sentences} above tau)"
        ),
        "Provenance": "Model-generated descriptive labels (no human annotations); original PDF rendered as-is",
    }
    if pred_cal.get("checkpoint_sha256"):
        meta["Checkpoint"] = (
            f"{pred_cal.get('model_source', 'public-modernbert-large')} "
            f"({str(pred_cal['checkpoint_sha256'])[:12]})"
        )
    elif pred_cal.get("bundle_sha256"):
        meta["Checkpoint"] = (
            f"{pred_cal.get('model_source', 'modernbert-large-serve-bundle')} "
            f"({str(pred_cal['bundle_sha256'])[:12]})"
        )

    roles_list = [
        {
            "key": spec["key"],
            "label": spec["label"],
            "short": spec["short"],
            "description": spec["description"],
            "color": spec["color"],
            "count": role_counts_demo[spec["key"]],
            "strict_count": role_counts_strict[spec["key"]],
        }
        for spec in ROLE_SPECS
    ]

    marks_list = [
        {
            "key": spec["key"],
            "label": spec["label"],
            "description": spec["description"],
            "count": mark_counts_demo[spec["key"]],
            "strict_count": mark_counts_strict[spec["key"]],
        }
        for spec in MARK_SPECS
    ]

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "id": PAGE_ID,
        "doc_id": doc_id,
        "source_id": source_id,
        "title": str(doc_meta["title"]),
        "subtitle": subtitle,
        "source_url": abs_url,
        "license": str(doc_meta["license"]),
        "license_url": license_url,
        "meta": meta,
        "calibration": {
            "role_tau": round(eff_role_tau, 6),
            "role_temperature": round(eff_role_temp, 6),
            "mark_threshold": round(eff_mark_thr, 4),
            "demo_role_cutoff": round(eff_demo_role, 4),
            "demo_mark_cutoff": round(eff_demo_mark, 4),
            "mark_temperatures": {k: round(float(v), 6) for k, v in eff_mark_temps.items()},
            "mark_thresholds": {k: round(float(v), 4) for k, v in eff_mark_thresholds.items()},
        },
        "summary": {
            "page_count": len(pages_meta),
            "body_pages_covered": body_pages_covered,
            "total_sentences": len(annotations),
            "demo_role_sentences": demo_role_sentences,
            "accepted_role_sentences": accepted_role_sentences,
            "below_cutoff_sentences": below_cutoff_sentences,
            "per_page_annotations": per_page_annotations,
        },
        "pages": pages_meta,
        "roles": roles_list,
        "marks": marks_list,
        "annotations": annotations,
    }

    validate_ui_copy(payload)
    return payload


def _safe_inline_json(data: Mapping[str, Any]) -> str:
    """Serialize JSON safely for embedding inside a <script type="application/json"> tag."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/")


def render_showcase_html(data: Mapping[str, Any]) -> str:
    """Render a 100% offline, zero-CDN static HTML PDF-overlay showcase viewer."""
    validate_ui_copy(data)
    page_title = html.escape(str(data["title"]), quote=True)
    source_id = html.escape(str(data.get("source_id") or data["doc_id"]), quote=True)
    source_url = html.escape(str(data["source_url"]), quote=True)
    license_label = html.escape(str(data["license"]), quote=True)
    license_url = html.escape(str(data["license_url"]), quote=True)
    subtitle_text = html.escape(str(data["subtitle"]), quote=False)
    inline_json = _safe_inline_json(data)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>{page_title} — Semantic Text Workbench</title>
<style>
:root{{
  --bg:#eaedf2; --surface:#ffffff; --ink:#1c2026; --ink-2:#4a515c; --ink-3:#69727f; --rule:#d8dde6;
  --chrome:#ffffff; --chrome-line:#dce1e9; --hover:#f1f4f9; --focus:#0b5cad;
  --shadow:0 2px 6px rgba(15,23,42,.08),0 8px 24px rgba(15,23,42,.06);
  --chip-bg:#f4f6fa; --chip-border:#d5dce6; --muted-pill-bg:#f1f3f6; --muted-pill-ink:#5f6773;
  --tick:#b7c0ce; --page-frame:#cfd6e2;
  --sans:'Inter','Segoe UI',system-ui,-apple-system,BlinkMacSystemFont,sans-serif;
  --serif:'Iowan Old Style',Charter,Georgia,serif;
  --mono:ui-monospace,'SF Mono',Menlo,Consolas,'Liberation Mono',monospace;
  color-scheme:light dark;
}}
:root[data-theme=dark]{{
  --bg:#0f1318; --surface:#181d24; --ink:#e7eaf0; --ink-2:#b7c0cc; --ink-3:#8c96a6; --rule:#2b3340;
  --chrome:#14181f; --chrome-line:#262d38; --hover:#1f2530; --focus:#7db8ef;
  --shadow:0 2px 8px rgba(0,0,0,.45),0 10px 28px rgba(0,0,0,.35);
  --chip-bg:#1d232d; --chip-border:#323b49; --muted-pill-bg:#242a34; --muted-pill-ink:#9ea7b5;
  --tick:#4b5566; --page-frame:#2f3745;
  color-scheme:dark;
}}
*{{box-sizing:border-box}}
html{{-webkit-text-size-adjust:100%}}
body{{margin:0;background:var(--bg);color:var(--ink);font:14.5px/1.55 var(--sans);overflow-x:clip}}
button{{font:inherit;color:inherit}}
:focus-visible{{outline:2px solid var(--focus);outline-offset:2px;border-radius:4px}}

/* ---------- sticky top bar ---------- */
#bar{{position:sticky;top:0;z-index:30;background:var(--chrome);border-bottom:1px solid var(--chrome-line)}}
#bar .in{{min-height:48px;padding:6px 14px;display:flex;align-items:center;gap:10px;max-width:100%}}
.ttl{{flex:1 1 auto;min-width:0;display:flex;align-items:baseline;gap:8px}}
#bar h1{{font:650 14.5px/1.3 var(--sans);letter-spacing:-.01em;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.controls{{display:flex;align-items:center;gap:6px;flex:none;flex-wrap:wrap}}
.seg{{display:inline-flex;align-items:center;background:var(--bg);border:1px solid var(--chrome-line);border-radius:7px;padding:2px;gap:2px}}
.seg button{{border:0;background:transparent;border-radius:5px;padding:4px 8px;font-size:12px;line-height:1.25;cursor:pointer;color:var(--ink-2);white-space:nowrap;min-height:26px;transition:background .15s,color .15s}}
.seg button:hover{{color:var(--ink)}}
.seg button[aria-pressed=true]{{background:var(--chrome);color:var(--ink);font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.08)}}
.seg.quiet{{background:transparent;border-color:var(--rule)}}
.seg.quiet button{{font-size:11.5px;color:var(--ink-3)}}
.seg.quiet button[aria-pressed=true]{{background:var(--hover);color:var(--ink);box-shadow:none}}
.ib{{border:1px solid transparent;background:transparent;border-radius:6px;padding:4px 8px;cursor:pointer;font-size:12px;display:inline-flex;align-items:center;gap:5px;color:var(--ink-2);min-height:28px;white-space:nowrap}}
.ib:hover,.ib[aria-expanded=true]{{background:var(--hover);color:var(--ink)}}
.ib .badge{{background:var(--focus);color:#fff;border-radius:999px;padding:0 5px;font-size:11px;font-weight:600;line-height:1.5;min-width:17px;text-align:center}}
.ib .badge[hidden]{{display:none}}

/* ---------- slim sticky filter strip ---------- */
#filterstrip{{display:flex;align-items:center;gap:6px;min-height:36px;padding:4px 12px;border-top:1px solid var(--chrome-line);background:var(--chrome)}}
#filterstrip[hidden]{{display:none}}
#chips{{flex:1 1 auto;min-width:0;display:flex;align-items:center;gap:4px;overflow-x:auto;scrollbar-width:none;padding:2px 4px}}
#chips::-webkit-scrollbar{{display:none}}
.chip-sep{{width:1px;height:18px;background:var(--chrome-line);flex:none;margin:0 4px}}
.fchip{{display:inline-flex;align-items:center;gap:5px;border:1px solid var(--chip-border);background:var(--chip-bg);color:var(--ink-2);border-radius:999px;padding:2px 9px;font-size:12px;line-height:1.4;cursor:pointer;white-space:nowrap;flex:none;min-height:25px;transition:background .15s,border-color .15s,color .15s}}
.fchip:hover{{border-color:var(--ink-3);color:var(--ink)}}
.fchip[aria-pressed=true]{{background:var(--ink);color:var(--surface);border-color:var(--ink)}}
.fchip .sw{{width:8px;height:8px;border-radius:50%;flex:none;background:var(--c)}}
.fchip .n{{opacity:.72;font-variant-numeric:tabular-nums;font-size:11px}}
#clear-filters{{flex:none;border:0;background:transparent;color:var(--focus);cursor:pointer;font-size:12px;padding:4px 7px;border-radius:6px;white-space:nowrap}}
#clear-filters:hover{{background:var(--hover)}}
#clear-filters[hidden]{{display:none}}

/* ---------- compact paper header ---------- */
#stage{{max-width:1300px;margin:14px auto 96px;padding:0 16px}}
#intro-card{{max-width:760px;margin:0 auto 16px;background:var(--surface);border:1px solid var(--chrome-line);border-radius:6px;padding:14px 18px;box-shadow:var(--shadow)}}
#intro-card h2{{font:650 17.5px/1.28 var(--sans);letter-spacing:-.01em;margin:0 0 4px}}
.attrib{{display:flex;flex-wrap:wrap;align-items:center;gap:6px;font-size:12px;color:var(--ink-3);margin:0 0 6px}}
.attrib a{{color:var(--focus);text-decoration:none}}
.attrib a:hover{{text-decoration:underline}}
.hint-row{{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px}}
.hint-line{{font-size:12.5px;color:var(--ink-2);margin:0}}
#details-disclosure{{margin-top:8px;font-size:12px;color:var(--ink-3)}}
#details-disclosure summary{{cursor:pointer;user-select:none;display:inline-block;color:var(--ink-3);font-weight:500}}
#details-disclosure summary:hover{{color:var(--ink)}}
.dmeta{{display:grid;gap:4px;font-size:11.5px;line-height:1.45;color:var(--ink-3);margin:8px 0 0;padding:8px 0 0;border-top:1px solid var(--rule)}}
.dmeta .mi{{display:flex;flex-wrap:wrap;gap:5px}}
.dmeta dt{{font-weight:600;color:var(--ink-2)}}
.dmeta dd{{margin:0;overflow-wrap:anywhere}}

/* ---------- 3-column PDF overlay page rows (0 px reflow) ---------- */
.page-stack{{display:flex;flex-direction:column;gap:22px}}
.page-row{{
  display:grid;
  grid-template-columns:230px minmax(0,760px) 230px;
  justify-content:center;
  align-items:stretch;
  gap:14px;
}}
.margin-col{{position:relative;min-height:100%}}
.margin-head{{
  position:sticky;top:94px;z-index:5;
  font:600 10px/1.2 var(--sans);text-transform:uppercase;letter-spacing:.06em;
  color:var(--ink-3);padding:2px 4px;margin-bottom:4px;pointer-events:none;
}}
.margin-left .margin-head{{text-align:right}}
.margin-right .margin-head{{text-align:left}}

.page-canvas{{
  position:relative;
  background:#ffffff;
  border:1px solid var(--page-frame);
  border-radius:3px;
  box-shadow:var(--shadow);
  overflow:hidden;
}}
.page-img{{
  display:block;
  width:100%;
  height:auto;
  user-select:none;
  -webkit-user-drag:none;
}}
.page-badge{{
  position:absolute;right:8px;bottom:6px;z-index:4;
  font:500 10.5px/1.2 var(--mono);color:#5a6270;
  background:rgba(255,255,255,.86);border:1px solid rgba(0,0,0,.1);
  border-radius:4px;padding:2px 6px;pointer-events:none;
}}

/* ---------- highlight overlay layer directly on PDF ---------- */
.hl-layer{{position:absolute;inset:0;pointer-events:none;z-index:2}}
.hl-rect{{
  position:absolute;
  pointer-events:auto;
  cursor:pointer;
  border-radius:2px;
  background:color-mix(in srgb,var(--rc) 21%,transparent);
  border-bottom:1.5px solid color-mix(in srgb,var(--rc) 58%,transparent);
  opacity:0;
  transition:opacity .26s ease,background-color .2s ease,box-shadow .2s ease;
}}
.hl-rect.soft-confidence{{
  background:color-mix(in srgb,var(--rc) 11%,transparent);
  border-bottom:1.25px dashed color-mix(in srgb,var(--rc) 42%,transparent);
}}
.hl-rect.below-cutoff{{
  background:rgba(107,114,128,.08);
  border-bottom:1px dotted rgba(107,114,128,.45);
}}
body[data-mode="scroll"] .hl-rect.in-band,
body[data-mode="all"] .hl-rect.visible-all,
.hl-rect.pinned,
.hl-rect.filter-hit{{
  opacity:1;
}}
body[data-mode="scroll"] .hl-rect:not(.in-band):not(.pinned):not(.filter-hit){{
  opacity:.07;
}}
.hl-rect.cutoff-hidden{{
  opacity:0!important;
  pointer-events:none!important;
}}
.hl-rect.filter-dim{{
  opacity:.06!important;
}}
.hl-rect:hover{{
  background:color-mix(in srgb,var(--rc) 32%,transparent);
}}
.hl-rect.pinned{{
  box-shadow:0 0 0 1.5px var(--focus);
  background:color-mix(in srgb,var(--rc) 30%,transparent);
}}
body[data-mode="clean"] .hl-rect{{
  opacity:0!important;
  pointer-events:none!important;
}}

/* ---------- column-side margin cards (role pill + discourse micro-tags) ---------- */
.margin-card{{
  position:absolute;
  left:0;right:0;
  display:flex;
  align-items:flex-start;
  opacity:0;
  pointer-events:none;
  transform:translateY(3px);
  transition:opacity .24s ease,transform .24s ease,top .18s ease;
}}
.margin-left .margin-card{{justify-content:flex-end;padding-right:10px}}
.margin-right .margin-card{{justify-content:flex-start;padding-left:10px}}

.margin-left .margin-card::after,
.margin-right .margin-card::before{{
  content:"";
  position:absolute;
  top:11px;
  width:10px;
  height:1px;
  background:var(--tick);
}}
.margin-left .margin-card::after{{right:0}}
.margin-right .margin-card::before{{left:0}}

.margin-card.active{{
  opacity:1;
  pointer-events:auto;
  transform:translateY(0);
}}
.margin-card.filter-dim{{
  opacity:.18;
}}
body[data-mode="clean"] .margin-card{{
  opacity:0!important;
  pointer-events:none!important;
}}

.col-card{{
  border:0;
  background:transparent;
  padding:0;
  margin:0;
  cursor:pointer;
  display:flex;
  flex-direction:column;
  gap:3px;
  max-width:100%;
}}
.margin-left .col-card{{align-items:flex-end}}
.margin-right .col-card{{align-items:flex-start}}

/* Solid role-colored pill with bold label */
.role-pill{{
  background:var(--rc);
  color:#ffffff;
  border:1px solid color-mix(in srgb,var(--rc) 85%,#000000);
  border-radius:999px;
  padding:2px 8px;
  font:700 10.5px/1.3 var(--sans);
  letter-spacing:.01em;
  display:inline-flex;align-items:center;gap:4px;
  max-width:100%;white-space:nowrap;
  box-shadow:0 1px 2px rgba(0,0,0,.08);
}}
.role-pill.soft{{
  background:color-mix(in srgb,var(--rc) 14%,var(--surface));
  color:var(--rc);
  border:1px solid color-mix(in srgb,var(--rc) 48%,transparent);
  font-weight:600;
}}
:root[data-theme=dark] .role-pill.soft{{
  color:color-mix(in srgb,var(--rc) 42%,#ffffff);
  background:color-mix(in srgb,var(--rc) 24%,var(--surface));
}}
.role-pill.muted{{
  color:var(--muted-pill-ink);
  background:var(--muted-pill-bg);
  border-color:var(--rule);
  font-weight:500;
}}
.margin-card.pinned .role-pill{{
  box-shadow:0 0 0 2px var(--focus);
}}

/* Lighter outlined monospace micro-tags for discourse marks */
.mark-tags{{
  display:flex;flex-wrap:wrap;gap:3px;max-width:100%;
}}
.margin-left .mark-tags{{justify-content:flex-end}}
.margin-right .mark-tags{{justify-content:flex-start}}
.mark-tag{{
  display:inline-flex;align-items:center;
  font:500 9.5px/1.2 var(--mono);
  letter-spacing:.02em;
  text-transform:lowercase;
  padding:1px 5px;
  border-radius:3px;
  color:var(--ink-2);
  background:var(--surface);
  border:1px dashed var(--chip-border);
}}

/* ---------- floating collapsible Legend popover (0 px PDF reflow) ---------- */
#legend-panel{{
  position:fixed;top:56px;right:16px;z-index:38;
  width:min(540px,calc(100vw - 24px));max-height:min(78vh,680px);overflow:auto;
  background:var(--surface);border:1px solid var(--chrome-line);border-radius:10px;
  box-shadow:0 12px 36px rgba(0,0,0,.20);padding:14px 16px;font-size:12.5px;line-height:1.45;
}}
#legend-panel[hidden]{{display:none}}
#legend-panel .lh{{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0 0 10px;padding-bottom:8px;border-bottom:1px solid var(--rule)}}
#legend-panel .lh strong{{font-size:13.5px;font-weight:650}}
#legend-panel .lsec{{margin:12px 0 0}}
#legend-panel .lsec:first-of-type{{margin-top:0}}
#legend-panel .lsec h3{{font:650 11px/1.3 var(--sans);text-transform:uppercase;letter-spacing:.06em;color:var(--ink-3);margin:0 0 8px}}
.legend-conf-key{{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;padding:7px 10px;margin:0 0 10px;background:var(--chip-bg);border:1px solid var(--rule);border-radius:7px;font-size:11.5px;color:var(--ink-2)}}
.legend-conf-item{{display:inline-flex;align-items:center;gap:6px}}
.legend-list{{display:grid;gap:6px;margin:0;padding:0;list-style:none}}
.legend-row{{display:grid;grid-template-columns:116px minmax(0,1fr);align-items:baseline;gap:10px}}
.legend-badge-cell{{display:flex;align-items:center;justify-content:flex-start}}
.legend-desc{{color:var(--ink-2);font-size:12px;line-height:1.4}}

/* ---------- compact descriptive detail popover (zero prose) ---------- */
#detail{{
  position:fixed;right:20px;bottom:20px;z-index:40;
  width:min(370px,calc(100vw - 24px));max-height:70vh;overflow:auto;
  background:var(--surface);border:1px solid var(--chrome-line);border-radius:10px;
  box-shadow:0 10px 32px rgba(0,0,0,.22);padding:14px 16px;font-size:12.5px;line-height:1.45;
}}
#detail[hidden]{{display:none}}
#detail .dh{{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0 0 8px;padding-bottom:8px;border-bottom:1px solid var(--rule)}}
#detail .dh strong{{font-size:13px;font-weight:650}}
#detail .close-btn{{border:1px solid var(--chrome-line);background:transparent;border-radius:6px;padding:2px 8px;cursor:pointer;font-size:12px;color:var(--ink-2)}}
#detail .close-btn:hover{{background:var(--hover);color:var(--ink)}}
#detail .dsec{{margin:10px 0 0}}
#detail .dlabel{{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:var(--ink-3);margin:0 0 5px}}
.prob-row{{display:grid;grid-template-columns:minmax(0,1fr) 72px 44px;align-items:center;gap:8px;margin:3px 0;font-size:12px}}
.prob-bar{{height:6px;background:var(--bg);border-radius:999px;overflow:hidden}}
.prob-bar span{{display:block;height:100%;background:var(--focus);border-radius:999px}}
.prob-val{{font-family:var(--mono);font-size:11px;text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums}}

@media (prefers-reduced-motion:reduce){{
  .hl-rect,.margin-card,.seg button,.fchip{{transition:none!important}}
}}

/* ---------- responsive tablet & mobile <= 1040px ---------- */
@media (max-width:1040px){{
  #bar .in{{padding:6px 10px;flex-wrap:wrap;gap:6px}}
  .ttl{{flex:1 1 100%;min-width:0}}
  .controls{{width:100%;justify-content:flex-start;gap:5px}}
  .seg button{{padding:4px 7px;font-size:11.5px}}
  .ib{{padding:4px 7px;font-size:11.5px}}
  #stage{{margin:10px auto 72px;padding:0 8px}}
  #intro-card{{padding:12px 14px;margin-bottom:12px}}
  #intro-card h2{{font-size:16px}}
  .page-row{{grid-template-columns:minmax(0,1fr);gap:0}}
  .margin-col{{display:none}}
  .page-stack{{gap:12px}}
  #detail{{left:0;right:0;bottom:0;width:100%;border-radius:14px 14px 0 0;max-height:60vh}}
  #legend-panel{{left:8px;right:8px;top:auto;bottom:12px;width:auto;max-height:70vh;border-radius:12px}}
  .legend-row{{grid-template-columns:104px minmax(0,1fr);gap:8px}}
}}
</style>
</head>
<body data-mode="scroll" data-cutoff="demo">
<header id="bar">
  <div class="in">
    <div class="ttl">
      <h1 id="bar-title">Semantic Text Workbench</h1>
    </div>
    <div class="controls">
      <div class="seg" role="group" aria-label="Overlay display mode">
        <button type="button" data-mode-btn="scroll" aria-pressed="true">Highlight on scroll</button>
        <button type="button" data-mode-btn="all" aria-pressed="false">Show all</button>
        <button type="button" data-mode-btn="clean" aria-pressed="false">Clean paper</button>
      </div>
      <div class="seg quiet" role="group" aria-label="Calibration cutoff mode">
        <button type="button" data-cutoff-btn="demo" aria-pressed="true">Demo overlay</button>
        <button type="button" data-cutoff-btn="strict" aria-pressed="false">High-confidence (tau)</button>
      </div>
      <button type="button" class="ib" id="filter-toggle" aria-expanded="false" aria-controls="filterstrip">
        Filters <span class="badge" id="filter-count" hidden>0</span>
      </button>
      <button type="button" class="ib" id="legend-toggle" aria-expanded="false" aria-controls="legend-panel">Legend</button>
      <button type="button" class="ib" id="theme-toggle" aria-label="Toggle light or dark theme">Theme</button>
    </div>
  </div>
  <div id="filterstrip" hidden aria-label="Role and discourse mark filters">
    <div id="chips"></div>
    <button type="button" id="clear-filters" hidden>Clear filters</button>
  </div>
</header>

<main id="stage">
  <section id="intro-card" aria-label="Paper attribution">
    <h2 id="doc-title">{page_title}</h2>
    <p class="attrib">
      <a href="{source_url}" target="_blank" rel="noopener noreferrer">arXiv:{source_id}</a>
      <span aria-hidden="true">·</span>
      <a href="{license_url}" target="_blank" rel="noopener noreferrer">{license_label}</a>
    </p>
    <p class="hint-line" id="doc-sub">{subtitle_text}</p>
    <details id="details-disclosure">
      <summary>Details</summary>
      <dl class="dmeta" id="doc-meta"></dl>
    </details>
  </section>
  <div id="pages" class="page-stack"></div>
</main>

<aside id="legend-panel" hidden aria-label="Rhetorical roles and discourse marks legend">
  <div class="lh">
    <strong>Legend</strong>
    <button type="button" class="close-btn" id="legend-close">Close</button>
  </div>
  <section class="lsec" aria-label="Rhetorical Roles">
    <h3>Rhetorical Roles</h3>
    <div class="legend-conf-key" id="legend-conf-key"></div>
    <ul class="legend-list" id="legend-roles"></ul>
  </section>
  <section class="lsec" aria-label="Discourse Marks">
    <h3>Discourse Marks</h3>
    <ul class="legend-list" id="legend-marks"></ul>
  </section>
</aside>

<aside id="detail" hidden aria-live="polite" aria-label="Sentence annotation detail">
  <div class="dh">
    <strong id="detail-title"></strong>
    <button type="button" class="close-btn" id="detail-close">Close</button>
  </div>
  <div id="detail-body"></div>
</aside>

<script type="application/json" id="showcase-data">{inline_json}</script>
<script>
(function(){{
  "use strict";
  const THEME_KEY = "embed-write-showcase:theme";
  const DATA = JSON.parse(document.getElementById("showcase-data").textContent);
  const CAL = DATA.calibration;

  const state = {{
    mode: "scroll",
    cutoff: "demo",
    activeRoles: new Set(),
    activeMarks: new Set(),
    pinnedId: null,
    inBandIds: new Set(),
  }};

  const annById = new Map();
  const rectsById = new Map();
  const cardById = new Map();
  const pageViews = [];
  const markLabelByKey = new Map(DATA.marks.map((m) => [m.key, m.label]));

  function el(tag, cls, text) {{
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }}

  function initTheme() {{
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "dark" || saved === "light") {{
      document.documentElement.dataset.theme = saved;
    }} else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {{
      document.documentElement.dataset.theme = "dark";
    }} else {{
      document.documentElement.dataset.theme = "light";
    }}
    updateThemeLabel();
  }}

  function updateThemeLabel() {{
    const btn = document.getElementById("theme-toggle");
    const dark = document.documentElement.dataset.theme === "dark";
    btn.textContent = dark ? "Light" : "Dark";
  }}

  function toggleTheme() {{
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {{ localStorage.setItem(THEME_KEY, next); }} catch (_) {{}}
    updateThemeLabel();
  }}

  function getRoleThreshold() {{
    return state.cutoff === "strict" ? CAL.role_tau : CAL.demo_role_cutoff;
  }}

  function getMarkThresholdFor(mk) {{
    const strictThr = (CAL.mark_thresholds && CAL.mark_thresholds[mk] != null)
      ? CAL.mark_thresholds[mk]
      : CAL.mark_threshold;
    if (state.cutoff === "strict") return strictThr;
    return Math.min(CAL.demo_mark_cutoff, strictThr);
  }}

  function getActiveMarks(ann) {{
    const out = [];
    for (const [mk, prob] of Object.entries(ann.all_marks || {{}})) {{
      if (prob >= getMarkThresholdFor(mk)) {{
        out.push({{ key: mk, label: markLabelByKey.get(mk) || mk, prob }});
      }}
    }}
    out.sort((a, b) => b.prob - a.prob || a.key.localeCompare(b.key));
    return out;
  }}

  function isRoleShown(ann) {{
    return ann.role_prob >= getRoleThreshold();
  }}

  function isSoftConfidence(ann) {{
    return state.cutoff === "demo" && ann.role_prob >= CAL.demo_role_cutoff && ann.role_prob < CAL.role_tau;
  }}

  function isAnnotationEligible(ann) {{
    return isRoleShown(ann) || getActiveMarks(ann).length > 0;
  }}

  function renderLegend() {{
    const confKey = document.getElementById("legend-conf-key");
    confKey.textContent = "";

    const solidItem = el("span", "legend-conf-item");
    const solidPill = el("span", "role-pill", "Solid pill");
    solidPill.style.setProperty("--rc", "#0077BB");
    solidItem.appendChild(solidPill);
    solidItem.appendChild(
      el("span", "", "High confidence (>= tau " + CAL.role_tau.toFixed(2) + ")")
    );
    confKey.appendChild(solidItem);

    const softItem = el("span", "legend-conf-item");
    const softPill = el("span", "role-pill soft", "Outlined pill");
    softPill.style.setProperty("--rc", "#0077BB");
    softItem.appendChild(softPill);
    softItem.appendChild(
      el("span", "", "Moderate confidence in Demo overlay")
    );
    confKey.appendChild(softItem);

    const rolesList = document.getElementById("legend-roles");
    rolesList.textContent = "";
    for (const role of DATA.roles) {{
      const li = el("li", "legend-row");
      const badgeCell = el("span", "legend-badge-cell");
      const pill = el("span", "role-pill", role.short);
      pill.style.setProperty("--rc", role.color);
      pill.title = role.label;
      badgeCell.appendChild(pill);
      li.appendChild(badgeCell);
      li.appendChild(el("span", "legend-desc", role.description));
      rolesList.appendChild(li);
    }}

    const marksList = document.getElementById("legend-marks");
    marksList.textContent = "";
    for (const mark of DATA.marks) {{
      const li = el("li", "legend-row");
      const badgeCell = el("span", "legend-badge-cell");
      badgeCell.appendChild(el("span", "mark-tag", mark.label));
      li.appendChild(badgeCell);
      li.appendChild(el("span", "legend-desc", mark.description));
      marksList.appendChild(li);
    }}
  }}

  function setLegendOpen(open) {{
    const panel = document.getElementById("legend-panel");
    const toggle = document.getElementById("legend-toggle");
    panel.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
  }}

  function renderDetailsMeta() {{
    const dl = document.getElementById("doc-meta");
    dl.textContent = "";
    for (const [k, v] of Object.entries(DATA.meta || {{}})) {{
      const item = el("div", "mi");
      item.appendChild(el("dt", "", k + ":"));
      item.appendChild(el("dd", "", String(v)));
      dl.appendChild(item);
    }}
  }}

  function renderFilterChips() {{
    const container = document.getElementById("chips");
    container.textContent = "";
    const isStrict = state.cutoff === "strict";

    for (const role of DATA.roles) {{
      const cnt = isStrict ? role.strict_count : role.count;
      if (cnt === 0) continue;
      const btn = el("button", "fchip");
      btn.type = "button";
      btn.dataset.filterType = "role";
      btn.dataset.filterKey = role.key;
      btn.setAttribute("aria-pressed", String(state.activeRoles.has(role.key)));
      btn.title = role.label + ": " + role.description;
      const sw = el("span", "sw");
      sw.style.setProperty("--c", role.color);
      btn.appendChild(sw);
      btn.appendChild(el("span", "", role.short));
      btn.appendChild(el("span", "n", String(cnt)));
      btn.addEventListener("click", () => toggleFilter("role", role.key, btn));
      container.appendChild(btn);
    }}

    container.appendChild(el("span", "chip-sep"));

    for (const mark of DATA.marks) {{
      const cnt = isStrict ? mark.strict_count : mark.count;
      if (cnt === 0) continue;
      const btn = el("button", "fchip");
      btn.type = "button";
      btn.dataset.filterType = "mark";
      btn.dataset.filterKey = mark.key;
      btn.setAttribute("aria-pressed", String(state.activeMarks.has(mark.key)));
      btn.title = mark.label + ": " + mark.description;
      btn.appendChild(el("span", "", mark.label));
      btn.appendChild(el("span", "n", String(cnt)));
      btn.addEventListener("click", () => toggleFilter("mark", mark.key, btn));
      container.appendChild(btn);
    }}
  }}

  function populateMarginCardContent(cardEl, ann) {{
    cardEl.textContent = "";
    const btn = el("button", "col-card");
    btn.type = "button";
    btn.addEventListener("click", () => togglePin(ann.id));

    const shownRole = isRoleShown(ann);
    const soft = isSoftConfidence(ann);
    const activeMarks = getActiveMarks(ann);

    if (shownRole) {{
      const rpill = el("span", "role-pill" + (soft ? " soft" : ""));
      rpill.style.setProperty("--rc", ann.role_color);
      rpill.textContent = ann.role_short;
      rpill.title = ann.role_label + " (p = " + ann.role_prob.toFixed(3) + ")";
      btn.appendChild(rpill);
    }} else if (activeMarks.length > 0) {{
      const rpill = el("span", "role-pill muted");
      rpill.textContent = "below cutoff";
      rpill.title = "below cutoff (top: " + ann.role_label + ", p = " + ann.role_prob.toFixed(3) + ")";
      btn.appendChild(rpill);
    }}

    if (activeMarks.length > 0) {{
      const tags = el("span", "mark-tags");
      for (const m of activeMarks) {{
        tags.appendChild(el("span", "mark-tag", m.label));
      }}
      btn.appendChild(tags);
    }}

    cardEl.appendChild(btn);
  }}

  function resolveVerticalCollisions(entries, pageHeightPx, minGapPx) {{
    if (entries.length === 0) return;
    entries.sort((a, b) => (a.targetY - b.targetY) || a.id.localeCompare(b.id));
    const topBound = 24;
    const bottomBound = Math.max(topBound + 40, pageHeightPx - 8);

    const ys = entries.map((e) => {{
      const desired = e.targetY - e.height * 0.5;
      return Math.max(topBound, Math.min(bottomBound - e.height, desired));
    }});

    for (let i = 1; i < entries.length; i++) {{
      const minTop = ys[i - 1] + entries[i - 1].height + minGapPx;
      if (ys[i] < minTop) ys[i] = minTop;
    }}

    const lastEnd = ys[entries.length - 1] + entries[entries.length - 1].height;
    if (lastEnd > bottomBound) {{
      ys[entries.length - 1] = Math.max(topBound, bottomBound - entries[entries.length - 1].height);
      for (let i = entries.length - 2; i >= 0; i--) {{
        const maxTop = ys[i + 1] - entries[i].height - minGapPx;
        if (ys[i] > maxTop) ys[i] = maxTop;
      }}
      if (ys[0] < topBound) ys[0] = topBound;
      for (let i = 1; i < entries.length; i++) {{
        const minTop = ys[i - 1] + entries[i - 1].height + minGapPx;
        if (ys[i] < minTop) ys[i] = minTop;
      }}
    }}

    for (let i = 0; i < entries.length; i++) {{
      entries[i].el.style.top = Math.round(ys[i]) + "px";
    }}
  }}

  function layoutAllPageMargins() {{
    if (window.innerWidth <= 1040) return;
    for (const pv of pageViews) {{
      const h = pv.canvas.clientHeight || pv.img.clientHeight;
      if (!h) continue;
      const leftEntries = [];
      const rightEntries = [];
      for (const ann of pv.anns) {{
        const card = cardById.get(ann.id);
        if (!card || !card.classList.contains("active")) continue;
        const entry = {{
          id: ann.id,
          el: card,
          targetY: ann.anchor_y * h,
          height: card.offsetHeight || 24,
        }};
        if (ann.column_side === "right") {{
          rightEntries.push(entry);
        }} else {{
          leftEntries.push(entry);
        }}
      }}
      resolveVerticalCollisions(leftEntries, h, 5);
      resolveVerticalCollisions(rightEntries, h, 5);
    }}
  }}

  function renderPages() {{
    const container = document.getElementById("pages");
    container.textContent = "";

    const annsByPage = new Map();
    for (const ann of DATA.annotations) {{
      annById.set(ann.id, ann);
      rectsById.set(ann.id, []);
      if (!annsByPage.has(ann.page)) annsByPage.set(ann.page, []);
      annsByPage.get(ann.page).push(ann);
    }}

    const hlLayerByPage = new Map();

    for (const p of DATA.pages) {{
      const row = el("section", "page-row");
      row.dataset.page = String(p.page);
      row.setAttribute("aria-label", "Page " + p.page);

      const leftCol = el("div", "margin-col margin-left");
      leftCol.appendChild(el("div", "margin-head", "Left column"));

      const canvas = el("div", "page-canvas");
      const img = el("img", "page-img");
      img.src = p.image;
      img.width = p.pixel_width;
      img.height = p.pixel_height;
      img.alt = "Original CC BY 4.0 PDF page " + p.page;
      img.decoding = "async";
      img.addEventListener("load", () => {{
        layoutAllPageMargins();
        computeActiveBand();
      }});
      canvas.appendChild(img);

      const hlLayer = el("div", "hl-layer");
      canvas.appendChild(hlLayer);
      hlLayerByPage.set(p.page, hlLayer);

      canvas.appendChild(el("span", "page-badge", "p. " + p.page + " / " + DATA.pages.length));

      const rightCol = el("div", "margin-col margin-right");
      rightCol.appendChild(el("div", "margin-head", "Right column"));

      const pageAnns = annsByPage.get(p.page) || [];
      for (const ann of pageAnns) {{
        const card = el("div", "margin-card");
        card.dataset.sid = ann.id;
        card.dataset.side = ann.column_side;
        card.style.top = Math.round((ann.layout_y || ann.anchor_y) * 900) + "px";
        populateMarginCardContent(card, ann);
        if (ann.column_side === "right") {{
          rightCol.appendChild(card);
        }} else {{
          leftCol.appendChild(card);
        }}
        cardById.set(ann.id, card);
      }}

      row.appendChild(leftCol);
      row.appendChild(canvas);
      row.appendChild(rightCol);
      container.appendChild(row);
      pageViews.push({{ page: p.page, row, canvas, img, anns: pageAnns }});
    }}

    for (const ann of DATA.annotations) {{
      const list = rectsById.get(ann.id);
      for (const sp of ann.spans) {{
        const layer = hlLayerByPage.get(sp.page);
        if (!layer) continue;
        for (const r of sp.rects) {{
          const box = el("div", "hl-rect");
          box.dataset.sid = ann.id;
          box.dataset.page = String(sp.page);
          box.style.left = (r[0] * 100).toFixed(4) + "%";
          box.style.top = (r[1] * 100).toFixed(4) + "%";
          box.style.width = ((r[2] - r[0]) * 100).toFixed(4) + "%";
          box.style.height = ((r[3] - r[1]) * 100).toFixed(4) + "%";
          box.style.setProperty("--rc", ann.role_color);
          box.setAttribute("role", "button");
          box.tabIndex = 0;
          box.setAttribute(
            "aria-label",
            "Page " + ann.page + " sentence " + (ann.global_index + 1) + ": " + ann.role_label
          );
          box.addEventListener("click", () => togglePin(ann.id));
          box.addEventListener("keydown", (ev) => {{
            if (ev.key === "Enter" || ev.key === " ") {{
              ev.preventDefault();
              togglePin(ann.id);
            }}
          }});
          layer.appendChild(box);
          list.push(box);
        }}
      }}
    }}
  }}

  function hasActiveFilters() {{
    return state.activeRoles.size > 0 || state.activeMarks.size > 0;
  }}

  function matchesFilter(ann) {{
    if (!hasActiveFilters()) return true;
    const roleMatch = state.activeRoles.size > 0 && isRoleShown(ann) && state.activeRoles.has(ann.role_key);
    const activeMarks = getActiveMarks(ann);
    const markMatch = state.activeMarks.size > 0 && activeMarks.some((m) => state.activeMarks.has(m.key));
    return roleMatch || markMatch;
  }}

  function refreshCutoffVisuals() {{
    for (const ann of DATA.annotations) {{
      const card = cardById.get(ann.id);
      if (card) populateMarginCardContent(card, ann);
      const shownRole = isRoleShown(ann);
      const soft = isSoftConfidence(ann);
      const eligible = isAnnotationEligible(ann);
      const rects = rectsById.get(ann.id) || [];
      for (const r of rects) {{
        r.classList.toggle("soft-confidence", soft);
        r.classList.toggle("below-cutoff", !shownRole && eligible);
        r.classList.toggle("cutoff-hidden", !eligible);
      }}
    }}
    renderFilterChips();
  }}

  function applyVisibilityState() {{
    const filtered = hasActiveFilters();
    for (const ann of DATA.annotations) {{
      const sid = ann.id;
      const eligible = isAnnotationEligible(ann);
      const isPinned = state.pinnedId === sid;
      const isMatch = matchesFilter(ann);
      const inBand = state.inBandIds.has(sid);

      let active = false;
      if (state.mode === "clean" || !eligible) {{
        active = false;
      }} else if (state.mode === "all") {{
        active = !filtered || isMatch || isPinned;
      }} else {{
        active = inBand || isPinned || (filtered && isMatch);
      }}

      const rects = rectsById.get(sid) || [];
      for (const r of rects) {{
        r.classList.toggle("in-band", eligible && inBand);
        r.classList.toggle("visible-all", eligible && state.mode === "all" && active);
        r.classList.toggle("pinned", isPinned);
        r.classList.toggle("filter-hit", eligible && filtered && isMatch);
        r.classList.toggle("filter-dim", filtered && !isMatch && !isPinned);
      }}

      const card = cardById.get(sid);
      if (card) {{
        card.classList.toggle("active", active);
        card.classList.toggle("pinned", isPinned);
        card.classList.toggle("filter-dim", filtered && !isMatch && !isPinned);
      }}
    }}
    layoutAllPageMargins();
  }}

  function computeActiveBand() {{
    const vh = window.innerHeight || 900;
    const scrollY = window.scrollY || window.pageYOffset || 0;
    const maxScroll = Math.max(0, document.documentElement.scrollHeight - vh);

    let bandTop = vh * 0.16;
    let bandBottom = vh * 0.80;
    if (scrollY <= 40) {{
      bandTop = 64;
      bandBottom = vh * 0.90;
    }} else if (maxScroll > 0 && scrollY >= maxScroll - 40) {{
      bandTop = vh * 0.22;
      bandBottom = vh - 12;
    }}

    state.inBandIds.clear();
    for (const ann of DATA.annotations) {{
      const rects = rectsById.get(ann.id);
      if (!rects || rects.length === 0) continue;
      const box = rects[0].getBoundingClientRect();
      if (box.height === 0) continue;
      const mid = (box.top + box.bottom) * 0.5;
      if (mid >= bandTop && mid <= bandBottom) {{
        state.inBandIds.add(ann.id);
      }}
    }}
    if (scrollY <= 40 && state.inBandIds.size === 0) {{
      for (const ann of DATA.annotations.slice(0, 6)) {{
        state.inBandIds.add(ann.id);
      }}
    }}
    applyVisibilityState();
  }}

  let rafPending = false;
  function scheduleBandUpdate() {{
    if (rafPending) return;
    rafPending = true;
    window.requestAnimationFrame(() => {{
      rafPending = false;
      computeActiveBand();
    }});
  }}

  function setMode(nextMode) {{
    state.mode = nextMode;
    document.body.dataset.mode = nextMode;
    for (const btn of document.querySelectorAll("[data-mode-btn]")) {{
      btn.setAttribute("aria-pressed", String(btn.dataset.modeBtn === nextMode));
    }}
    applyVisibilityState();
  }}

  function setCutoff(nextCutoff) {{
    state.cutoff = nextCutoff;
    document.body.dataset.cutoff = nextCutoff;
    for (const btn of document.querySelectorAll("[data-cutoff-btn]")) {{
      btn.setAttribute("aria-pressed", String(btn.dataset.cutoffBtn === nextCutoff));
    }}
    refreshCutoffVisuals();
    applyVisibilityState();
    if (state.pinnedId !== null) renderDetail(state.pinnedId);
  }}

  function toggleFilter(type, key, btn) {{
    const target = type === "role" ? state.activeRoles : state.activeMarks;
    if (target.has(key)) {{
      target.delete(key);
      btn.setAttribute("aria-pressed", "false");
    }} else {{
      target.add(key);
      btn.setAttribute("aria-pressed", "true");
    }}
    updateFilterBadge();
    applyVisibilityState();
  }}

  function updateFilterBadge() {{
    const total = state.activeRoles.size + state.activeMarks.size;
    const badge = document.getElementById("filter-count");
    const clearBtn = document.getElementById("clear-filters");
    badge.textContent = String(total);
    badge.hidden = total === 0;
    clearBtn.hidden = total === 0;
  }}

  function clearFilters() {{
    state.activeRoles.clear();
    state.activeMarks.clear();
    for (const btn of document.querySelectorAll(".fchip")) {{
      btn.setAttribute("aria-pressed", "false");
    }}
    updateFilterBadge();
    applyVisibilityState();
  }}

  function togglePin(sid) {{
    if (state.pinnedId === sid) {{
      closeDetail();
      return;
    }}
    state.pinnedId = sid;
    renderDetail(sid);
    applyVisibilityState();
  }}

  function closeDetail() {{
    state.pinnedId = null;
    document.getElementById("detail").hidden = true;
    applyVisibilityState();
  }}

  function renderDetail(sid) {{
    const ann = annById.get(sid);
    if (!ann) return;
    const panel = document.getElementById("detail");
    document.getElementById("detail-title").textContent =
      "Page " + ann.page + " · sentence " + (ann.global_index + 1) + " · " + ann.column_side + " column";

    const body = document.getElementById("detail-body");
    body.textContent = "";

    const roleSec = el("div", "dsec");
    roleSec.appendChild(el("div", "dlabel", "Calibrated rhetorical role"));
    const statusLine = el("div", "");
    if (ann.role_accepted) {{
      statusLine.textContent =
        ann.role_label + " (p = " + ann.role_prob.toFixed(4) +
        " >= tau " + CAL.role_tau.toFixed(4) + ")";
    }} else if (ann.role_prob >= CAL.demo_role_cutoff) {{
      statusLine.textContent =
        ann.role_label + " (p = " + ann.role_prob.toFixed(4) +
        "; demo overlay >= " + CAL.demo_role_cutoff.toFixed(2) +
        ", below tau " + CAL.role_tau.toFixed(4) + ")";
    }} else {{
      statusLine.textContent =
        "below cutoff (top candidate: " + ann.role_label +
        ", p = " + ann.role_prob.toFixed(4) + ")";
    }}
    roleSec.appendChild(statusLine);

    roleSec.appendChild(el("div", "dlabel", "Top role probabilities"));
    const roleLabelMap = new Map(DATA.roles.map((r) => [r.key, r.label]));
    const topRoles = Object.entries(ann.role_probs)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3);
    for (const [rk, prob] of topRoles) {{
      const row = el("div", "prob-row");
      row.appendChild(el("span", "", roleLabelMap.get(rk) || rk));
      const bar = el("div", "prob-bar");
      const fill = el("span");
      fill.style.width = Math.round(prob * 100) + "%";
      bar.appendChild(fill);
      row.appendChild(bar);
      row.appendChild(el("span", "prob-val", prob.toFixed(3)));
      roleSec.appendChild(row);
    }}
    body.appendChild(roleSec);

    const markSec = el("div", "dsec");
    markSec.appendChild(el("div", "dlabel", "All discourse mark probabilities"));
    const sortedMarks = Object.entries(ann.all_marks).sort((a, b) => b[1] - a[1]);
    for (const [mk, prob] of sortedMarks) {{
      const curMarkThr = getMarkThresholdFor(mk);
      const row = el("div", "prob-row");
      const tag = (prob >= curMarkThr ? "● " : "○ ") + (markLabelByKey.get(mk) || mk);
      row.appendChild(el("span", "", tag));
      const bar = el("div", "prob-bar");
      const fill = el("span");
      fill.style.width = Math.round(prob * 100) + "%";
      if (prob < curMarkThr) fill.style.opacity = "0.35";
      bar.appendChild(fill);
      row.appendChild(bar);
      row.appendChild(el("span", "prob-val", prob.toFixed(3)));
      markSec.appendChild(row);
    }}
    body.appendChild(markSec);

    panel.hidden = false;
  }}

  initTheme();
  renderDetailsMeta();
  renderLegend();
  renderPages();
  refreshCutoffVisuals();

  window.addEventListener("scroll", scheduleBandUpdate, {{ passive: true }});
  window.addEventListener("resize", () => {{
    layoutAllPageMargins();
    scheduleBandUpdate();
  }}, {{ passive: true }});
  computeActiveBand();

  for (const btn of document.querySelectorAll("[data-mode-btn]")) {{
    btn.addEventListener("click", () => setMode(btn.dataset.modeBtn));
  }}
  for (const btn of document.querySelectorAll("[data-cutoff-btn]")) {{
    btn.addEventListener("click", () => setCutoff(btn.dataset.cutoffBtn));
  }}
  document.getElementById("theme-toggle").addEventListener("click", toggleTheme);
  document.getElementById("clear-filters").addEventListener("click", clearFilters);
  document.getElementById("detail-close").addEventListener("click", closeDetail);
  document.getElementById("filter-toggle").addEventListener("click", () => {{
    const strip = document.getElementById("filterstrip");
    const toggle = document.getElementById("filter-toggle");
    strip.hidden = !strip.hidden;
    toggle.setAttribute("aria-expanded", String(!strip.hidden));
  }});
  document.getElementById("legend-toggle").addEventListener("click", () => {{
    const panel = document.getElementById("legend-panel");
    setLegendOpen(panel.hidden);
  }});
  document.getElementById("legend-close").addEventListener("click", () => {{
    setLegendOpen(false);
    document.getElementById("legend-toggle").focus();
  }});
  document.addEventListener("click", (ev) => {{
    const panel = document.getElementById("legend-panel");
    const toggle = document.getElementById("legend-toggle");
    if (!panel.hidden && !panel.contains(ev.target) && !toggle.contains(ev.target)) {{
      setLegendOpen(false);
    }}
  }});
  document.addEventListener("keydown", (ev) => {{
    if (ev.key === "Escape") {{
      const panel = document.getElementById("legend-panel");
      if (!panel.hidden) {{
        setLegendOpen(false);
        document.getElementById("legend-toggle").focus();
      }} else if (state.pinnedId !== null) {{
        closeDetail();
      }}
    }}
  }});
}})();
</script>
</body>
</html>
"""


def build_showcase(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    pdf_path: Path = DEFAULT_PDF_PATH,
    checkpoint_dir: Path | None = None,
    calibration_path: Path | None = None,
    bundle_dir: Path | None = None,
    predictions_json_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    doc_id: str = DEFAULT_DOC_ID,
    role_tau: float = DEFAULT_ROLE_TAU,
    role_temperature: float = DEFAULT_ROLE_TEMPERATURE,
    mark_temperatures: Mapping[str, float] = DEFAULT_MARK_TEMPERATURES,
    mark_threshold: float = DEFAULT_MARK_THRESHOLD,
    demo_role_cutoff: float = DEFAULT_DEMO_ROLE_CUTOFF,
    demo_mark_cutoff: float = DEFAULT_DEMO_MARK_CUTOFF,
    dpi: int = DEFAULT_RENDER_DPI,
    page_words_override: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build deterministic showcase-data.json, index.html, and rendered PDF pages."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    data = build_showcase_data(
        manifest_path=manifest_path,
        pdf_path=pdf_path,
        checkpoint_dir=checkpoint_dir,
        calibration_path=calibration_path,
        bundle_dir=bundle_dir,
        predictions_json_path=predictions_json_path,
        pages_dir=pages_dir,
        doc_id=doc_id,
        role_tau=role_tau,
        role_temperature=role_temperature,
        mark_temperatures=mark_temperatures,
        mark_threshold=mark_threshold,
        demo_role_cutoff=demo_role_cutoff,
        demo_mark_cutoff=demo_mark_cutoff,
        dpi=dpi,
        page_words_override=page_words_override,
    )
    html_text = render_showcase_html(data)

    (output_dir / "showcase-data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "index.html").write_text(html_text, encoding="utf-8")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Path to public ModernBERT-large + HybridSpanPool checkpoint dir (default: d206 best_model if present).",
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        default=None,
        help="Path to calibration.json paired with --checkpoint-dir (default: sibling calibration.json).",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Path to ModernBERT-large 9-head serve bundle (fallback when checkpoint-dir is absent).",
    )
    parser.add_argument(
        "--predictions-json",
        type=Path,
        default=None,
        help="Optional pre-computed calibrated sentence predictions JSON (skips ModernBERT inference).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--doc-id", default=DEFAULT_DOC_ID)
    parser.add_argument("--dpi", type=int, default=DEFAULT_RENDER_DPI)
    args = parser.parse_args(argv)

    data = build_showcase(
        manifest_path=args.manifest,
        pdf_path=args.pdf,
        checkpoint_dir=args.checkpoint_dir,
        calibration_path=args.calibration_json,
        bundle_dir=args.bundle_dir,
        predictions_json_path=args.predictions_json,
        output_dir=args.output_dir,
        doc_id=args.doc_id,
        dpi=args.dpi,
    )
    s = data["summary"]
    print(
        f"built PDF overlay showcase in {args.output_dir}: {data['doc_id']} "
        f"({s['page_count']} pages, {s['body_pages_covered']} body pages covered, "
        f"{s['total_sentences']} body sentences, {s['demo_role_sentences']} demo roles, "
        f"{s['accepted_role_sentences']} strict roles; per_page={s['per_page_annotations']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
