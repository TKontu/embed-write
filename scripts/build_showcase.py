#!/usr/bin/env python3
"""Build the static original-PDF overlay model showcase webpage (D-205, D-197, I8, I9).

Caller: standalone CLI, unwired by design in product code::

    /opt/venv/bin/python3 scripts/build_showcase.py --output-dir /work/embed-write/output/showcase

Renders an open-license (CC BY 4.0) public arXiv paper PDF as high-DPI page
images via PyMuPDF (``pymupdf``), aligns OOD-01 sentence predictions
(``mv134-r313/table-public.jsonl`` + ``mv141-r313/predictions.npz``) to exact
normalized PDF bounding boxes, and writes a 100% offline, zero-CDN static site
(``index.html``, ``showcase-data.json``, ``pages/page-01.png`` .. ``page-NN.png``).

Strict D-205 invariants:
- Original PDF rendered as-is (zero copied paper prose in JSON or HTML).
- Zero text reflow (0 px PDF page shift across all display modes & filters).
- Left side margin for rhetorical roles, right side margin for objective
  discourse marks, with deterministic non-overlapping vertical layout.
- Zero GPU, zero network/CDN calls, lazy ``numpy`` and ``pymupdf`` imports
  (I9), zero private data, and strictly descriptive non-directive UI copy
  (D-197, I8).
"""

from __future__ import annotations

import argparse
import html
import json
import math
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
DEFAULT_SECTIONS_PATH = DEFAULT_MAIN_ROOT / "output/public-ood-eval/sections.jsonl"
DEFAULT_TABLE_PATH = DEFAULT_MAIN_ROOT / "output/moves/mv134-r313/table-public.jsonl"
DEFAULT_PREDICTIONS_PATH = DEFAULT_MAIN_ROOT / "output/moves/mv141-r313/predictions.npz"
DEFAULT_PDF_PATH = DEFAULT_MAIN_ROOT / "output/public-ood-eval/raw/arxiv_physics__2612.21702.pdf"
DEFAULT_OUTPUT_DIR = DEFAULT_MAIN_ROOT / "output/showcase"

# Default open-license CC BY 4.0 arXiv paper (7 pages, 104 sentences, 84 evaluated in OOD-01).
DEFAULT_DOC_ID = "arxiv_physics__2612.21702"
DEFAULT_RENDER_DPI = 160

SCHEMA_VERSION = "embed-write-showcase/2"
PAGE_ID = "d205-pdf-overlay-showcase-v2"

LOG_CLIP_EPS = 1e-12
DEFAULT_ROLE_TAU = 0.7301686230853879
DEFAULT_ROLE_TEMPERATURE = 1.7187544612595582
DEFAULT_MARK_THRESHOLD = 0.50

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

# Exact 9-class role order from mv141-r313/freeze.json with Paul Tol palette.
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

STATIC_UI_COPY: tuple[str, ...] = (
    "Semantic Text Workbench — Original PDF Overlay Showcase",
    "Highlight on scroll",
    "Show all",
    "Clean paper",
    "Filters",
    "Clear filters",
    "Theme",
    "Rhetorical role",
    "Discourse marks",
    "below cutoff",
    "below cutoff · slow-layer triage",
    "Calibrated rhetorical role",
    "Top role probabilities",
    "All discourse mark probabilities",
    "Scroll to illuminate sentence overlays on the original PDF; left margin shows rhetorical role, right margin shows objective discourse marks.",
    "Click any highlighted sentence or margin label to pin its calibrated probabilities.",
)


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


def _load_predictions_npz(path: Path) -> dict[str, list[list[float]]]:
    """Lazy-import numpy solely to read stored .npz probability arrays (I9)."""
    import numpy as np  # lazy by design (invariant I9)

    with np.load(path) as npz:
        required = ("role", *MARK_KEYS)
        missing = [k for k in required if k not in npz.files]
        if missing:
            raise ValueError(f"predictions.npz missing required head(s): {missing}")
        return {k: npz[k].astype(np.float64).tolist() for k in required}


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


def _split_norm_tokens(text: str) -> list[str]:
    """Normalize unicode ligatures/punctuation and split into lowercase alphanumeric tokens."""
    norm = unicodedata.normalize("NFKC", text).lower()
    return [tok for tok in re.findall(r"[a-z0-9]+", norm) if tok]


def _token_matches_pdf(pdf_tok: str, sent_tok: str) -> bool:
    """Match a PDF token against a sentence token, tolerating attached superscript digits."""
    if pdf_tok == sent_tok:
        return True
    if (
        len(sent_tok) >= 4
        and pdf_tok.startswith(sent_tok)
        and pdf_tok[len(sent_tok) :].isdigit()
    ):
        return True
    return False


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


def match_sentences_to_page_words(
    sentences: Sequence[Mapping[str, Any]],
    page_words: Sequence[Mapping[str, Any]],
    *,
    min_match_ratio: float = 0.65,
) -> dict[str, dict[str, Any]]:
    """Align sentences to PyMuPDF word tuples across pages and emit normalized rects.

    Pure Python (zero pymupdf dependency). Handles hyphenated line breaks,
    compound hyphenated words, ligatures/punctuation differences, inline math
    gaps between HTML and PDF, and multi-line/multi-column/cross-page spans.
    """
    stream: list[tuple[str, int, list[tuple[int, Sequence[Any]]]]] = []
    page_dims: dict[int, tuple[float, float]] = {}

    for pinfo in page_words:
        page_num = int(pinfo["page"])
        page_dims[page_num] = (float(pinfo["width_pt"]), float(pinfo["height_pt"]))
        words = list(pinfo.get("words") or ())
        i = 0
        while i < len(words):
            w = words[i]
            txt = str(w[4])
            if txt.endswith("-") and len(txt) > 1 and i + 1 < len(words):
                nxt = words[i + 1]
                cur_line = (int(w[5]), int(w[6])) if len(w) > 6 else (0, i)
                nxt_line = (int(nxt[5]), int(nxt[6])) if len(nxt) > 6 else (0, i + 1)
                if nxt_line != cur_line:
                    joined_parts = _split_norm_tokens(txt[:-1] + str(nxt[4]))
                    for pt in joined_parts:
                        stream.append((pt, page_num, [(page_num, w), (page_num, nxt)]))
                    i += 2
                    continue
            for pt in _split_norm_tokens(txt):
                stream.append((pt, page_num, [(page_num, w)]))
            i += 1

    tok_pos: dict[str, list[int]] = {}
    for idx, (tok, _, _) in enumerate(stream):
        tok_pos.setdefault(tok, []).append(idx)

    results: dict[str, dict[str, Any]] = {}
    cursor = 0
    stream_len = len(stream)
    if stream_len == 0:
        return results

    for sent in sentences:
        sid = str(sent["id"])
        stoks = _split_norm_tokens(str(sent.get("text", "")))
        if not stoks:
            continue

        n = len(stoks)
        candidates: list[tuple[float, float, int, int, list[int]]] = []

        for k in (3, 2, 1):
            if n < k:
                continue
            max_off = min(n - k + 1, 14)
            for off in range(max_off):
                gram = stoks[off : off + k]
                if k == 1 and len(gram[0]) < 4:
                    continue
                for p in tok_pos.get(gram[0], ()):
                    if p + k > stream_len:
                        continue
                    if not all(
                        _token_matches_pdf(stream[p + j][0], gram[j]) for j in range(k)
                    ):
                        continue

                    est_start = max(0, p - off)
                    matched_indices: list[int] = []
                    cur_p = est_start
                    scan_limit = min(stream_len, est_start + max(n * 4 + 60, 90))
                    si = 0
                    matched_tokens = 0
                    while si < n and cur_p < scan_limit:
                        target = stoks[si]
                        compound = (target + stoks[si + 1]) if si + 1 < n else None
                        found: int | None = None
                        step_si = 1
                        cur_page = stream[cur_p][1]
                        local_lim = min(scan_limit, cur_p + 25)
                        for q in range(cur_p, local_lim):
                            st = stream[q][0]
                            if _token_matches_pdf(st, target):
                                found = q
                                break
                            if compound is not None and _token_matches_pdf(st, compound):
                                found = q
                                step_si = 2
                                break
                        # If not found in local window, allow jumping over a page header/caption
                        if found is None and local_lim < scan_limit:
                            ext_lim = min(scan_limit, cur_p + 80)
                            for q in range(local_lim, ext_lim):
                                if stream[q][1] != cur_page:
                                    st = stream[q][0]
                                    if _token_matches_pdf(st, target):
                                        found = q
                                        break
                                    if compound is not None and _token_matches_pdf(
                                        st, compound
                                    ):
                                        found = q
                                        step_si = 2
                                        break
                        if found is not None:
                            matched_indices.append(found)
                            matched_tokens += step_si
                            cur_p = found + 1
                            si += step_si
                        else:
                            si += 1

                    ratio = matched_tokens / n
                    if ratio >= min_match_ratio and matched_indices:
                        span_len = matched_indices[-1] - matched_indices[0] + 1
                        dist_pen = 0.25 if matched_indices[0] < cursor - 15 else 0.0
                        prox = abs(matched_indices[0] - cursor) / max(1, stream_len)
                        score = (
                            ratio
                            - dist_pen
                            - 0.15 * prox
                            - 0.05 * max(0.0, (span_len - n) / max(1, n))
                        )
                        candidates.append(
                            (score, ratio, matched_indices[0], matched_indices[-1], matched_indices)
                        )
            if candidates and max(c[1] for c in candidates) >= 0.85:
                break

        if not candidates:
            continue

        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_ratio, _, best_end, best_indices = candidates[0]

        word_entries: list[tuple[int, Sequence[Any]]] = []
        for idx in best_indices:
            word_entries.extend(stream[idx][2])

        spans = _merge_word_boxes_by_line(word_entries, page_dims)
        if not spans:
            continue

        primary = spans[0]
        first_rect = primary["rects"][0]
        anchor_y = round((first_rect[1] + first_rect[3]) * 0.5, 5)
        anchor_x_left = round(min(r[0] for r in primary["rects"]), 5)
        anchor_x_right = round(max(r[2] for r in primary["rects"]), 5)

        results[sid] = {
            "page": int(primary["page"]),
            "spans": spans,
            "anchor_y": anchor_y,
            "anchor_x_left": anchor_x_left,
            "anchor_x_right": anchor_x_right,
            "matched_ratio": round(best_ratio, 4),
        }
        cursor = best_end + 1

    return results


def layout_margin_labels(
    items: Sequence[Mapping[str, Any]],
    *,
    min_gap: float = 0.006,
    top_bound: float = 0.01,
    bottom_bound: float = 0.99,
) -> list[dict[str, Any]]:
    """Deterministic 1D non-overlapping vertical layout for side-margin labels.

    Each item provides ``id``, ``target_y`` (desired vertical center), and
    ``height`` (normalized in ``[0, 1]``). Returns placed records sorted by
    final ``y`` with strictly zero vertical overlap (``next.y >= prev.bottom + min_gap``).
    """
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

    # Forward sweep: resolve overlaps downward
    for i in range(1, n):
        min_top = ys[i - 1] + ordered[i - 1]["height"] + min_gap
        if ys[i] < min_top:
            ys[i] = min_top

    # Backward sweep: pull back inside bottom_bound if room exists above
    overflow = (ys[-1] + ordered[-1]["height"]) - bottom_bound
    if overflow > 0.0:
        ys[-1] = max(top_bound, ys[-1] - overflow)
        for i in range(n - 2, -1, -1):
            max_top = ys[i + 1] - ordered[i]["height"] - min_gap
            if ys[i] > max_top:
                ys[i] = max_top

        # Final forward clamp from top_bound so top items never go negative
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
    sections_path: Path = DEFAULT_SECTIONS_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    pdf_path: Path = DEFAULT_PDF_PATH,
    pages_dir: Path | None = None,
    doc_id: str = DEFAULT_DOC_ID,
    section_ids: Sequence[str] | None = None,
    role_tau: float = DEFAULT_ROLE_TAU,
    role_temperature: float = DEFAULT_ROLE_TEMPERATURE,
    mark_temperatures: Mapping[str, float] = DEFAULT_MARK_TEMPERATURES,
    mark_threshold: float = DEFAULT_MARK_THRESHOLD,
    dpi: int = DEFAULT_RENDER_DPI,
    page_words_override: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble deterministic D-205 PDF-overlay showcase payload (zero copied prose)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs_by_id = {d["doc_id"]: d for d in manifest.get("documents", [])}
    if doc_id not in docs_by_id:
        raise ValueError(f"document {doc_id!r} not found in {manifest_path}")
    doc_meta = docs_by_id[doc_id]
    assert_public_document(doc_meta)

    sections_in_order: list[dict[str, Any]] = []
    with sections_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("doc") == doc_id:
                sections_in_order.append(row)

    if section_ids is not None:
        by_sid = {s["section"]: s for s in sections_in_order}
        missing_secs = [sid for sid in section_ids if sid not in by_sid]
        if missing_secs:
            raise ValueError(f"section(s) {missing_secs} not found for {doc_id!r} in {sections_path}")
        selected_sections = [by_sid[sid] for sid in section_ids]
    else:
        if not sections_in_order:
            raise ValueError(f"no sections found for {doc_id!r} in {sections_path}")
        selected_sections = sections_in_order

    row_index: dict[tuple[str, str, int], int] = {}
    with table_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("doc") == doc_id:
                row_index[(row["doc"], row["section"], int(row["sentence"]))] = idx

    preds = _load_predictions_npz(predictions_path)

    if page_words_override is not None:
        page_words = list(page_words_override)
    else:
        if pages_dir is None:
            raise ValueError("pages_dir is required when rendering a real PDF")
        page_words = _render_pdf_pages(pdf_path, pages_dir, dpi=dpi)

    # Collect sentences in reading order strictly in memory for alignment (never written to JSON/HTML)
    raw_sentences: list[dict[str, Any]] = []
    global_idx = 0
    for sec_ord, sec in enumerate(selected_sections, start=1):
        sid = str(sec["section"])
        sec_sent_idx = 0
        for para in sec.get("paragraphs", []):
            for sent_text in para.get("frame", []):
                raw_sentences.append(
                    {
                        "id": f"{sid}-s{sec_sent_idx}",
                        "section_id": sid,
                        "section_number": sec_ord,
                        "section_index": sec_sent_idx,
                        "global_index": global_idx,
                        "text": str(sent_text),
                    }
                )
                sec_sent_idx += 1
                global_idx += 1

    alignment = match_sentences_to_page_words(raw_sentences, page_words)

    role_counts: dict[str, int] = {k: 0 for k in ROLE_CLASSES}
    mark_counts: dict[str, int] = {k: 0 for k in MARK_KEYS}

    total_sentences = len(raw_sentences)
    scored_sentences = 0
    matched_total_sentences = 0
    matched_scored_sentences = 0
    accepted_role_sentences = 0
    below_cutoff_sentences = 0

    annotations: list[dict[str, Any]] = []
    for item in raw_sentences:
        sent_id = item["id"]
        sid = item["section_id"]
        sec_sent_idx = item["section_index"]
        match = alignment.get(sent_id)
        if match is not None:
            matched_total_sentences += 1

        pred_idx = row_index.get((doc_id, sid, sec_sent_idx))
        if pred_idx is None:
            continue
        scored_sentences += 1
        if match is None:
            continue
        matched_scored_sentences += 1

        raw_role = preds["role"][pred_idx]
        cal_role = apply_temperature_row(raw_role, role_temperature)
        best_i = max(range(len(cal_role)), key=lambda i: cal_role[i])
        role_key = ROLE_CLASSES[best_i]
        role_prob = round(cal_role[best_i], 4)
        role_accepted = cal_role[best_i] >= role_tau
        if role_accepted:
            accepted_role_sentences += 1
            role_counts[role_key] += 1
        else:
            below_cutoff_sentences += 1

        role_probs_map = {
            ROLE_CLASSES[i]: round(cal_role[i], 4) for i in range(len(ROLE_CLASSES))
        }

        active_marks: list[dict[str, Any]] = []
        all_marks: dict[str, float] = {}
        for m_spec in MARK_SPECS:
            m_key = m_spec["key"]
            m_temp = float(mark_temperatures.get(m_key, 1.0))
            m_cal = apply_temperature_row(preds[m_key][pred_idx], m_temp)
            p_pos = round(m_cal[1], 4)
            all_marks[m_key] = p_pos
            if m_cal[1] >= mark_threshold:
                mark_counts[m_key] += 1
                active_marks.append(
                    {
                        "key": m_key,
                        "label": m_spec["label"],
                        "prob": p_pos,
                    }
                )

        role_spec = ROLE_BY_KEY[role_key]
        annotations.append(
            {
                "id": sent_id,
                "section_id": sid,
                "section_number": item["section_number"],
                "section_index": sec_sent_idx,
                "global_index": item["global_index"],
                "page": match["page"],
                "spans": match["spans"],
                "anchor_y": match["anchor_y"],
                "anchor_x_left": match["anchor_x_left"],
                "anchor_x_right": match["anchor_x_right"],
                "matched_ratio": match["matched_ratio"],
                "role_key": role_key,
                "role_label": role_spec["label"],
                "role_short": role_spec["short"],
                "role_color": role_spec["color"],
                "role_prob": role_prob,
                "role_accepted": role_accepted,
                "role_probs": role_probs_map,
                "marks": active_marks,
                "all_marks": all_marks,
            }
        )

    # Precompute deterministic non-overlapping normalized margin positions per page
    ann_by_id = {a["id"]: a for a in annotations}
    pages_grouped: dict[int, list[dict[str, Any]]] = {}
    for ann in annotations:
        pages_grouped.setdefault(int(ann["page"]), []).append(ann)

    for page_num, page_anns in pages_grouped.items():
        left_items = [
            {"id": a["id"], "target_y": a["anchor_y"], "height": 0.026}
            for a in page_anns
        ]
        for placed in layout_margin_labels(left_items, min_gap=0.005):
            ann_by_id[placed["id"]]["left_layout_y"] = placed["y"]

        right_items = [
            {
                "id": a["id"],
                "target_y": a["anchor_y"],
                "height": 0.026 + 0.014 * max(0, (len(a["marks"]) - 1) // 2),
            }
            for a in page_anns
            if a["marks"]
        ]
        for placed in layout_margin_labels(right_items, min_gap=0.005):
            ann_by_id[placed["id"]]["right_layout_y"] = placed["y"]
        for a in page_anns:
            a.setdefault("right_layout_y", None)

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

    tau_str = f"{role_tau:.4f}"
    temp_str = f"{role_temperature:.4f}"
    abs_url = str(doc_meta.get("abs_url") or doc_meta["url"])
    license_url = str(doc_meta.get("license_url") or "https://creativecommons.org/licenses/by/4.0/")

    subtitle = (
        f"Original CC BY 4.0 arXiv PDF rendered as-is with translucent sentence overlays "
        f"from LLM-consensus distilled ModernBERT-large 9-head predictions (expert_count = 0, "
        f"provisional; calibrated role cutoff tau = {tau_str}, T = {temp_str}, G-04 cautious mode). "
        f"Refreshable from the D-201/D-204 public-only HF checkpoint."
    )

    meta = {
        "Source": f"arXiv {doc_meta.get('source_id', doc_id)} ({doc_meta.get('arxiv_category', 'public')})",
        "URL": abs_url,
        "License": str(doc_meta["license"]),
        "Model": "ModernBERT-large 9-head (1 role + 8 discourse marks, LLM-consensus distilled)",
        "Provenance": "LLM-built, expert_count = 0, provisional (D-197 / I8 strictly descriptive)",
        "Calibration": f"role cutoff tau = {tau_str}, T = {temp_str} (G-04 cautious mode); marks p >= {mark_threshold:.2f}",
        "Coverage": (
            f"{len(pages_meta)} original PDF pages; {matched_scored_sentences}/{scored_sentences} "
            f"evaluated sentences aligned ({accepted_role_sentences} above role cutoff, "
            f"{below_cutoff_sentences} below cutoff)"
        ),
        "Refresh": "Refreshable from D-201/D-204 public-only HF checkpoint",
    }

    roles_list = [
        {
            "key": spec["key"],
            "label": spec["label"],
            "short": spec["short"],
            "description": spec["description"],
            "color": spec["color"],
            "count": role_counts[spec["key"]],
        }
        for spec in ROLE_SPECS
    ]

    marks_list = [
        {
            "key": spec["key"],
            "label": spec["label"],
            "description": spec["description"],
            "count": mark_counts[spec["key"]],
        }
        for spec in MARK_SPECS
    ]

    payload: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "id": PAGE_ID,
        "doc_id": doc_id,
        "title": str(doc_meta["title"]),
        "subtitle": subtitle,
        "source_url": abs_url,
        "license": str(doc_meta["license"]),
        "license_url": license_url,
        "meta": meta,
        "calibration": {
            "role_tau": round(role_tau, 6),
            "role_temperature": round(role_temperature, 6),
            "mark_threshold": round(mark_threshold, 4),
            "mark_temperatures": {k: round(float(v), 6) for k, v in mark_temperatures.items()},
        },
        "summary": {
            "page_count": len(pages_meta),
            "section_count": len(selected_sections),
            "total_sentences": total_sentences,
            "scored_sentences": scored_sentences,
            "matched_total_sentences": matched_total_sentences,
            "matched_scored_sentences": matched_scored_sentences,
            "accepted_role_sentences": accepted_role_sentences,
            "below_cutoff_sentences": below_cutoff_sentences,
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
    inline_json = _safe_inline_json(data)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>{page_title} — Original PDF Overlay Showcase</title>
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
#bar .in{{min-height:52px;padding:6px 14px;display:flex;align-items:center;gap:10px;max-width:100%}}
.ttl{{flex:1 1 auto;min-width:0;display:flex;align-items:baseline;gap:10px}}
#bar h1{{font:650 15px/1.3 var(--sans);letter-spacing:-.01em;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
#bar .sub{{font-size:12px;color:var(--ink-3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:0 1 auto}}
.controls{{display:flex;align-items:center;gap:6px;flex:none}}
.seg{{display:inline-flex;align-items:center;background:var(--bg);border:1px solid var(--chrome-line);border-radius:7px;padding:2px;gap:2px}}
.seg button{{border:0;background:transparent;border-radius:5px;padding:4px 9px;font-size:12px;line-height:1.25;cursor:pointer;color:var(--ink-2);white-space:nowrap;min-height:28px;transition:background .15s,color .15s}}
.seg button:hover{{color:var(--ink)}}
.seg button[aria-pressed=true]{{background:var(--chrome);color:var(--ink);font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.08)}}
.ib{{border:1px solid transparent;background:transparent;border-radius:6px;padding:5px 8px;cursor:pointer;font-size:12px;display:inline-flex;align-items:center;gap:5px;color:var(--ink-2);min-height:30px;white-space:nowrap}}
.ib:hover,.ib[aria-expanded=true]{{background:var(--hover);color:var(--ink)}}
.ib .badge{{background:var(--focus);color:#fff;border-radius:999px;padding:0 5px;font-size:11px;font-weight:600;line-height:1.5;min-width:17px;text-align:center}}
.ib .badge[hidden]{{display:none}}

/* ---------- slim sticky filter strip ---------- */
#filterstrip{{display:flex;align-items:center;gap:6px;min-height:38px;padding:4px 12px;border-top:1px solid var(--chrome-line);background:var(--chrome)}}
#filterstrip[hidden]{{display:none}}
#chips{{flex:1 1 auto;min-width:0;display:flex;align-items:center;gap:4px;overflow-x:auto;scrollbar-width:none;padding:2px 4px}}
#chips::-webkit-scrollbar{{display:none}}
.chip-sep{{width:1px;height:18px;background:var(--chrome-line);flex:none;margin:0 4px}}
.fchip{{display:inline-flex;align-items:center;gap:5px;border:1px solid var(--chip-border);background:var(--chip-bg);color:var(--ink-2);border-radius:999px;padding:2px 9px;font-size:12px;line-height:1.4;cursor:pointer;white-space:nowrap;flex:none;min-height:26px;transition:background .15s,border-color .15s,color .15s}}
.fchip:hover{{border-color:var(--ink-3);color:var(--ink)}}
.fchip[aria-pressed=true]{{background:var(--ink);color:var(--surface);border-color:var(--ink)}}
.fchip .sw{{width:9px;height:9px;border-radius:50%;flex:none;background:var(--c)}}
.fchip .n{{opacity:.72;font-variant-numeric:tabular-nums;font-size:11px}}
#clear-filters{{flex:none;border:0;background:transparent;color:var(--focus);cursor:pointer;font-size:12px;padding:4px 7px;border-radius:6px;white-space:nowrap}}
#clear-filters:hover{{background:var(--hover)}}
#clear-filters[hidden]{{display:none}}

/* ---------- paper header card ---------- */
#stage{{max-width:1260px;margin:16px auto 96px;padding:0 16px}}
#intro-card{{max-width:760px;margin:0 auto 18px;background:var(--surface);border:1px solid var(--chrome-line);border-radius:6px;padding:18px 22px;box-shadow:var(--shadow)}}
#intro-card h2{{font:650 18.5px/1.28 var(--sans);letter-spacing:-.01em;margin:0 0 6px}}
#intro-card .dsub{{font:italic 13.5px/1.45 var(--serif);color:var(--ink-2);margin:0 0 10px}}
.dmeta{{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:11.5px;line-height:1.45;color:var(--ink-3);margin:0 0 10px;padding:0 0 10px;border-bottom:1px solid var(--rule)}}
.dmeta .mi{{display:inline-flex;gap:5px;max-width:100%}}
.dmeta dt{{font-weight:600;color:var(--ink-2)}}
.dmeta dd{{margin:0;overflow-wrap:anywhere}}
.dmeta a{{color:var(--focus);text-decoration:none}}
.dmeta a:hover{{text-decoration:underline}}
.hint-line{{font-size:12px;color:var(--ink-3);margin:0}}

/* ---------- 3-column PDF overlay page rows (0 px reflow) ---------- */
.page-stack{{display:flex;flex-direction:column;gap:24px}}
.page-row{{
  display:grid;
  grid-template-columns:200px minmax(0,760px) 220px;
  justify-content:center;
  align-items:stretch;
  gap:14px;
}}
.margin-col{{position:relative;min-height:100%}}
.margin-head{{
  position:sticky;top:98px;z-index:5;
  font:600 10.5px/1.2 var(--sans);text-transform:uppercase;letter-spacing:.06em;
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
  background:color-mix(in srgb,var(--rc) 20%,transparent);
  border-bottom:1.5px solid color-mix(in srgb,var(--rc) 55%,transparent);
  opacity:0;
  transition:opacity .28s ease,background-color .2s ease,box-shadow .2s ease;
}}
.hl-rect.below-cutoff{{
  background:rgba(107,114,128,.12);
  border-bottom:1.25px dotted rgba(107,114,128,.65);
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

/* ---------- left & right margin cards with connector ticks ---------- */
.margin-card{{
  position:absolute;
  left:0;right:0;
  display:flex;
  align-items:center;
  gap:4px;
  opacity:0;
  pointer-events:none;
  transform:translateY(3px);
  transition:opacity .26s ease,transform .26s ease,top .18s ease;
}}
.margin-left .margin-card{{justify-content:flex-end;padding-right:10px}}
.margin-right .margin-card{{justify-content:flex-start;padding-left:10px}}

.margin-left .margin-card::after,
.margin-right .margin-card::before{{
  content:"";
  position:absolute;
  top:50%;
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

.role-pill{{
  border:1px solid color-mix(in srgb,var(--rc) 42%,transparent);
  background:color-mix(in srgb,var(--rc) 11%,var(--surface));
  color:var(--rc);
  border-radius:999px;
  padding:2px 8px;
  font:600 11px/1.3 var(--sans);
  display:inline-flex;align-items:center;gap:5px;
  cursor:pointer;max-width:100%;white-space:nowrap;
  box-shadow:0 1px 2px rgba(0,0,0,.05);
}}
:root[data-theme=dark] .role-pill{{
  color:color-mix(in srgb,var(--rc) 42%,#ffffff);
  background:color-mix(in srgb,var(--rc) 24%,var(--surface));
  border-color:color-mix(in srgb,var(--rc) 52%,transparent);
}}
.role-pill .dot{{width:6px;height:6px;border-radius:50%;background:currentColor;flex:none}}
.role-pill.muted{{
  color:var(--muted-pill-ink);
  background:var(--muted-pill-bg);
  border-color:var(--rule);
  font-weight:500;
}}
.margin-card.pinned .role-pill,
.margin-card.pinned .mark-cluster{{
  box-shadow:0 0 0 1.5px var(--focus);
}}

.mark-cluster{{
  display:inline-flex;flex-wrap:wrap;gap:3px;
  background:var(--surface);
  border:1px solid var(--chip-border);
  border-radius:6px;
  padding:2px 5px;
  cursor:pointer;
  max-width:100%;
  box-shadow:0 1px 2px rgba(0,0,0,.04);
}}
.mark-pill{{
  display:inline-flex;align-items:center;
  font:500 10px/1.25 var(--mono);
  padding:1px 4px;border-radius:3px;
  color:var(--ink-2);background:var(--chip-bg);
}}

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

/* ---------- responsive tablet & mobile <= 980px ---------- */
@media (max-width:980px){{
  #bar .in{{padding:6px 10px;flex-wrap:wrap;gap:6px}}
  .ttl{{flex:1 1 100%;min-width:0}}
  #bar .sub{{display:none}}
  .controls{{width:100%;justify-content:space-between;gap:4px}}
  .seg button{{padding:4px 7px;font-size:11.5px}}
  .ib{{padding:4px 7px;font-size:11.5px}}
  #stage{{margin:10px auto 72px;padding:0 8px}}
  #intro-card{{padding:14px 14px;margin-bottom:12px}}
  #intro-card h2{{font-size:16.5px}}
  .page-row{{grid-template-columns:minmax(0,1fr);gap:0}}
  .margin-col{{display:none}}
  .page-stack{{gap:12px}}
  #detail{{left:0;right:0;bottom:0;width:100%;border-radius:14px 14px 0 0;max-height:60vh}}
}}
</style>
</head>
<body data-mode="scroll">
<header id="bar">
  <div class="in">
    <div class="ttl">
      <h1 id="bar-title">Embed-Write PDF Overlay Showcase</h1>
      <span class="sub" id="bar-sub"></span>
    </div>
    <div class="controls">
      <div class="seg" role="group" aria-label="Overlay display mode">
        <button type="button" data-mode-btn="scroll" aria-pressed="true">Highlight on scroll</button>
        <button type="button" data-mode-btn="all" aria-pressed="false">Show all</button>
        <button type="button" data-mode-btn="clean" aria-pressed="false">Clean paper</button>
      </div>
      <button type="button" class="ib" id="filter-toggle" aria-expanded="true" aria-controls="filterstrip">
        Filters <span class="badge" id="filter-count" hidden>0</span>
      </button>
      <button type="button" class="ib" id="theme-toggle" aria-label="Toggle light or dark theme">Theme</button>
    </div>
  </div>
  <div id="filterstrip" aria-label="Role and discourse mark filters">
    <div id="chips"></div>
    <button type="button" id="clear-filters" hidden>Clear filters</button>
  </div>
</header>

<main id="stage">
  <section id="intro-card" aria-label="Paper metadata and provenance">
    <h2 id="doc-title"></h2>
    <p class="dsub" id="doc-sub"></p>
    <dl class="dmeta" id="doc-meta"></dl>
    <p class="hint-line">Scroll to illuminate sentence overlays on the original PDF; left margin shows rhetorical role, right margin shows objective discourse marks. Click any highlighted sentence or margin label to pin its calibrated probabilities.</p>
  </section>
  <div id="pages" class="page-stack"></div>
</main>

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

  const state = {{
    mode: "scroll",
    activeRoles: new Set(),
    activeMarks: new Set(),
    pinnedId: null,
    inBandIds: new Set(),
  }};

  const annById = new Map();
  const rectsById = new Map();
  const leftCardById = new Map();
  const rightCardById = new Map();
  const pageViews = [];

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

  function renderHeaderAndMeta() {{
    document.getElementById("bar-title").textContent = "Embed-Write PDF Overlay Showcase";
    document.getElementById("bar-sub").textContent = DATA.license + " · Original PDF · ModernBERT-large 9-head";
    document.getElementById("doc-title").textContent = DATA.title;
    document.getElementById("doc-sub").textContent = DATA.subtitle;

    const dl = document.getElementById("doc-meta");
    dl.textContent = "";
    for (const [k, v] of Object.entries(DATA.meta)) {{
      const item = el("div", "mi");
      item.appendChild(el("dt", "", k + ":"));
      const dd = el("dd", "");
      if (k === "URL" && typeof v === "string" && v.startsWith("https://")) {{
        const a = el("a", "", v);
        a.href = v;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        dd.appendChild(a);
      }} else if (k === "License" && DATA.license_url) {{
        const a = el("a", "", String(v));
        a.href = DATA.license_url;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        dd.appendChild(a);
      }} else {{
        dd.textContent = String(v);
      }}
      item.appendChild(dd);
      dl.appendChild(item);
    }}
  }}

  function renderFilterChips() {{
    const container = document.getElementById("chips");
    container.textContent = "";

    for (const role of DATA.roles) {{
      if (role.count === 0) continue;
      const btn = el("button", "fchip");
      btn.type = "button";
      btn.dataset.filterType = "role";
      btn.dataset.filterKey = role.key;
      btn.setAttribute("aria-pressed", "false");
      btn.title = role.label + ": " + role.description;
      const sw = el("span", "sw");
      sw.style.setProperty("--c", role.color);
      btn.appendChild(sw);
      btn.appendChild(el("span", "", role.short));
      btn.appendChild(el("span", "n", String(role.count)));
      btn.addEventListener("click", () => toggleFilter("role", role.key, btn));
      container.appendChild(btn);
    }}

    container.appendChild(el("span", "chip-sep"));

    for (const mark of DATA.marks) {{
      if (mark.count === 0) continue;
      const btn = el("button", "fchip");
      btn.type = "button";
      btn.dataset.filterType = "mark";
      btn.dataset.filterKey = mark.key;
      btn.setAttribute("aria-pressed", "false");
      btn.title = mark.label + ": " + mark.description;
      btn.appendChild(el("span", "", mark.label));
      btn.appendChild(el("span", "n", String(mark.count)));
      btn.addEventListener("click", () => toggleFilter("mark", mark.key, btn));
      container.appendChild(btn);
    }}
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
    const isDesktop = window.innerWidth > 980;
    if (!isDesktop) return;
    for (const pv of pageViews) {{
      const h = pv.canvas.clientHeight || pv.img.clientHeight;
      if (!h) continue;
      const leftEntries = [];
      const rightEntries = [];
      for (const ann of pv.anns) {{
        const lc = leftCardById.get(ann.id);
        if (lc && lc.classList.contains("active")) {{
          leftEntries.push({{
            id: ann.id,
            el: lc,
            targetY: ann.anchor_y * h,
            height: lc.offsetHeight || 22,
          }});
        }}
        const rc = rightCardById.get(ann.id);
        if (rc && rc.classList.contains("active")) {{
          rightEntries.push({{
            id: ann.id,
            el: rc,
            targetY: ann.anchor_y * h,
            height: rc.offsetHeight || 24,
          }});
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
      leftCol.appendChild(el("div", "margin-head", "Rhetorical role"));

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
      rightCol.appendChild(el("div", "margin-head", "Discourse marks"));

      const pageAnns = annsByPage.get(p.page) || [];
      for (const ann of pageAnns) {{
        // Left margin role label
        const lc = el("div", "margin-card");
        lc.dataset.sid = ann.id;
        lc.style.top = Math.round((ann.left_layout_y || ann.anchor_y) * 900) + "px";
        const rbtn = el("button", "role-pill" + (ann.role_accepted ? "" : " muted"));
        rbtn.type = "button";
        if (ann.role_accepted) {{
          rbtn.style.setProperty("--rc", ann.role_color);
          rbtn.appendChild(el("span", "dot"));
          rbtn.appendChild(el("span", "", ann.role_short));
        }} else {{
          rbtn.textContent = "below cutoff";
        }}
        rbtn.title = ann.role_accepted
          ? ann.role_label + " (p = " + ann.role_prob.toFixed(3) + ")"
          : "below cutoff · slow-layer triage (top: " + ann.role_label + ", p = " + ann.role_prob.toFixed(3) + ")";
        rbtn.addEventListener("click", () => togglePin(ann.id));
        lc.appendChild(rbtn);
        leftCol.appendChild(lc);
        leftCardById.set(ann.id, lc);

        // Right margin discourse mark cluster
        if (ann.marks && ann.marks.length > 0) {{
          const rc = el("div", "margin-card");
          rc.dataset.sid = ann.id;
          rc.style.top = Math.round((ann.right_layout_y || ann.anchor_y) * 900) + "px";
          const mbtn = el("button", "mark-cluster");
          mbtn.type = "button";
          for (const m of ann.marks) {{
            mbtn.appendChild(el("span", "mark-pill", m.label));
          }}
          mbtn.addEventListener("click", () => togglePin(ann.id));
          rc.appendChild(mbtn);
          rightCol.appendChild(rc);
          rightCardById.set(ann.id, rc);
        }}
      }}

      row.appendChild(leftCol);
      row.appendChild(canvas);
      row.appendChild(rightCol);
      container.appendChild(row);
      pageViews.push({{ page: p.page, row, canvas, img, anns: pageAnns }});
    }}

    // Populate highlight rects across all spans (including cross-page sentences)
    for (const ann of DATA.annotations) {{
      const list = rectsById.get(ann.id);
      for (const sp of ann.spans) {{
        const layer = hlLayerByPage.get(sp.page);
        if (!layer) continue;
        for (const r of sp.rects) {{
          const box = el("div", "hl-rect" + (ann.role_accepted ? "" : " below-cutoff"));
          box.dataset.sid = ann.id;
          box.dataset.page = String(sp.page);
          box.style.left = (r[0] * 100).toFixed(4) + "%";
          box.style.top = (r[1] * 100).toFixed(4) + "%";
          box.style.width = ((r[2] - r[0]) * 100).toFixed(4) + "%";
          box.style.height = ((r[3] - r[1]) * 100).toFixed(4) + "%";
          if (ann.role_accepted) {{
            box.style.setProperty("--rc", ann.role_color);
          }}
          box.setAttribute("role", "button");
          box.tabIndex = 0;
          box.setAttribute(
            "aria-label",
            "Section " + ann.section_number + " sentence " + (ann.section_index + 1) +
            ": " + (ann.role_accepted ? ann.role_label : "below cutoff")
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
    const roleMatch = state.activeRoles.size > 0 && ann.role_accepted && state.activeRoles.has(ann.role_key);
    const markMatch = state.activeMarks.size > 0 && ann.marks.some((m) => state.activeMarks.has(m.key));
    return roleMatch || markMatch;
  }}

  function applyVisibilityState() {{
    const filtered = hasActiveFilters();
    for (const ann of DATA.annotations) {{
      const sid = ann.id;
      const isPinned = state.pinnedId === sid;
      const isMatch = matchesFilter(ann);
      const inBand = state.inBandIds.has(sid);

      let active = false;
      if (state.mode === "clean") {{
        active = false;
      }} else if (state.mode === "all") {{
        active = !filtered || isMatch || isPinned;
      }} else {{
        active = inBand || isPinned || (filtered && isMatch);
      }}

      const rects = rectsById.get(sid) || [];
      for (const r of rects) {{
        r.classList.toggle("in-band", inBand);
        r.classList.toggle("visible-all", state.mode === "all" && active);
        r.classList.toggle("pinned", isPinned);
        r.classList.toggle("filter-hit", filtered && isMatch);
        r.classList.toggle("filter-dim", filtered && !isMatch && !isPinned);
      }}

      const lc = leftCardById.get(sid);
      if (lc) {{
        lc.classList.toggle("active", active);
        lc.classList.toggle("pinned", isPinned);
        lc.classList.toggle("filter-dim", filtered && !isMatch && !isPinned);
      }}
      const rc = rightCardById.get(sid);
      if (rc) {{
        rc.classList.toggle("active", active);
        rc.classList.toggle("pinned", isPinned);
        rc.classList.toggle("filter-dim", filtered && !isMatch && !isPinned);
      }}
    }}
    layoutAllPageMargins();
  }}

  function computeActiveBand() {{
    const vh = window.innerHeight || 900;
    const scrollY = window.scrollY || window.pageYOffset || 0;
    const maxScroll = Math.max(0, document.documentElement.scrollHeight - vh);

    let bandTop = vh * 0.22;
    let bandBottom = vh * 0.72;
    if (scrollY <= 40) {{
      bandTop = 64;
      bandBottom = vh * 0.88;
    }} else if (maxScroll > 0 && scrollY >= maxScroll - 40) {{
      bandTop = vh * 0.28;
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
      for (const ann of DATA.annotations.slice(0, 4)) {{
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
      "Section " + ann.section_number + " · sentence " + (ann.section_index + 1) + " · page " + ann.page;

    const body = document.getElementById("detail-body");
    body.textContent = "";

    const roleSec = el("div", "dsec");
    roleSec.appendChild(el("div", "dlabel", "Calibrated rhetorical role"));
    const statusLine = el("div", "");
    if (ann.role_accepted) {{
      statusLine.textContent =
        ann.role_label + " (p = " + ann.role_prob.toFixed(4) +
        " >= tau " + DATA.calibration.role_tau.toFixed(4) + ")";
    }} else {{
      statusLine.textContent =
        "below cutoff · slow-layer triage (top candidate: " + ann.role_label +
        ", p = " + ann.role_prob.toFixed(4) +
        " < tau " + DATA.calibration.role_tau.toFixed(4) + ")";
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
    const markLabelMap = new Map(DATA.marks.map((m) => [m.key, m.label]));
    const sortedMarks = Object.entries(ann.all_marks).sort((a, b) => b[1] - a[1]);
    for (const [mk, prob] of sortedMarks) {{
      const row = el("div", "prob-row");
      const tag = (prob >= DATA.calibration.mark_threshold ? "● " : "○ ") + (markLabelMap.get(mk) || mk);
      row.appendChild(el("span", "", tag));
      const bar = el("div", "prob-bar");
      const fill = el("span");
      fill.style.width = Math.round(prob * 100) + "%";
      if (prob < DATA.calibration.mark_threshold) fill.style.opacity = "0.35";
      bar.appendChild(fill);
      row.appendChild(bar);
      row.appendChild(el("span", "prob-val", prob.toFixed(3)));
      markSec.appendChild(row);
    }}
    body.appendChild(markSec);

    panel.hidden = false;
  }}

  initTheme();
  renderHeaderAndMeta();
  renderFilterChips();
  renderPages();

  window.addEventListener("scroll", scheduleBandUpdate, {{ passive: true }});
  window.addEventListener("resize", () => {{
    layoutAllPageMargins();
    scheduleBandUpdate();
  }}, {{ passive: true }});
  computeActiveBand();

  for (const btn of document.querySelectorAll("[data-mode-btn]")) {{
    btn.addEventListener("click", () => setMode(btn.dataset.modeBtn));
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
  document.addEventListener("keydown", (ev) => {{
    if (ev.key === "Escape" && state.pinnedId !== null) {{
      closeDetail();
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
    sections_path: Path = DEFAULT_SECTIONS_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    pdf_path: Path = DEFAULT_PDF_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    doc_id: str = DEFAULT_DOC_ID,
    section_ids: Sequence[str] | None = None,
    role_tau: float = DEFAULT_ROLE_TAU,
    role_temperature: float = DEFAULT_ROLE_TEMPERATURE,
    mark_temperatures: Mapping[str, float] = DEFAULT_MARK_TEMPERATURES,
    mark_threshold: float = DEFAULT_MARK_THRESHOLD,
    dpi: int = DEFAULT_RENDER_DPI,
    page_words_override: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build deterministic D-205 showcase-data.json, index.html, and rendered PDF pages."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    data = build_showcase_data(
        manifest_path=manifest_path,
        sections_path=sections_path,
        table_path=table_path,
        predictions_path=predictions_path,
        pdf_path=pdf_path,
        pages_dir=pages_dir,
        doc_id=doc_id,
        section_ids=section_ids,
        role_tau=role_tau,
        role_temperature=role_temperature,
        mark_temperatures=mark_temperatures,
        mark_threshold=mark_threshold,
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
    parser.add_argument("--sections", type=Path, default=DEFAULT_SECTIONS_PATH)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE_PATH)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--doc-id", default=DEFAULT_DOC_ID)
    parser.add_argument("--dpi", type=int, default=DEFAULT_RENDER_DPI)
    parser.add_argument(
        "--sections-list",
        nargs="+",
        default=None,
        help="Optional subset of section IDs (default: all sections in the paper).",
    )
    args = parser.parse_args(argv)

    data = build_showcase(
        manifest_path=args.manifest,
        sections_path=args.sections,
        table_path=args.table,
        predictions_path=args.predictions,
        pdf_path=args.pdf,
        output_dir=args.output_dir,
        doc_id=args.doc_id,
        section_ids=tuple(args.sections_list) if args.sections_list else None,
        dpi=args.dpi,
    )
    s = data["summary"]
    print(
        f"built D-205 PDF overlay showcase in {args.output_dir}: {data['doc_id']} "
        f"({s['page_count']} pages, {s['section_count']} sections, "
        f"{s['matched_scored_sentences']}/{s['scored_sentences']} evaluated sentences aligned, "
        f"{s['accepted_role_sentences']} accepted roles, {s['below_cutoff_sentences']} below cutoff)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
