#!/usr/bin/env python3
"""Build the static scroll-folding model showcase webpage (D-203, D-197, I8, I9).

Caller: standalone CLI, unwired by design in product code::

    python3 scripts/build_showcase.py --output-dir /work/embed-write/output/showcase

Reads one open-license (CC BY 4.0) public arXiv paper excerpt from OOD-01
(``output/public-ood-eval/sections.jsonl`` + ``manifest.json``) aligned with
stored 9-head ``ModernBERT-large`` predictions (``mv134-r313/table-public.jsonl``
+ ``mv141-r313/predictions.npz``) and writes a self-contained static site
(``index.html`` + ``showcase-data.json``) matching the ``reviewserver``
``doc-review`` design family.

Zero GPU, zero network calls at build time, zero top-level NumPy/PyTorch imports
(I9: ``numpy`` is imported lazily only when loading ``.npz``), zero private data,
and strictly descriptive non-directive UI labels (D-197, I8).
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.signals import lint_non_directive_label

DEFAULT_MAIN_ROOT = Path("/work/embed-write")

DEFAULT_MANIFEST_PATH = DEFAULT_MAIN_ROOT / "output/public-ood-eval/manifest.json"
DEFAULT_SECTIONS_PATH = DEFAULT_MAIN_ROOT / "output/public-ood-eval/sections.jsonl"
DEFAULT_TABLE_PATH = DEFAULT_MAIN_ROOT / "output/moves/mv134-r313/table-public.jsonl"
DEFAULT_PREDICTIONS_PATH = DEFAULT_MAIN_ROOT / "output/moves/mv141-r313/predictions.npz"
DEFAULT_OUTPUT_DIR = DEFAULT_MAIN_ROOT / "output/showcase"

# Default open-license CC BY 4.0 arXiv paper excerpt:
# 3 consecutive sections (Related Work -> Trade-off -> Method), 8 paragraphs,
# 42 sentences (40 evaluated in OOD-01, 6 accepted roles, all 8 marks active).
DEFAULT_DOC_ID = "arxiv_cs__2612.25141"
DEFAULT_SECTION_IDS: tuple[str, ...] = ("sec-2", "sec-3", "sec-4")

SCHEMA_VERSION = "embed-write-showcase/1"
PAGE_ID = "d203-scroll-folding-showcase-v1"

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
    "Semantic Text Workbench — Scroll-Folding Model Showcase",
    "Fold on scroll",
    "Expand all",
    "Clean text",
    "Filters",
    "Clear filters",
    "Theme",
    "below cutoff · slow-layer triage",
    "outside OOD-01 evaluation window",
    "Calibrated rhetorical role",
    "Active discourse marks",
    "Top role probabilities",
    "All discourse mark probabilities",
    "Click or press Enter on any sentence to pin its inline annotations.",
    "Scroll to watch roles and discourse marks fold smoothly into the text.",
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
        raise ValueError(f"only CC BY 4.0 open-license excerpts are allowed, got license={lic!r}")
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


def collect_ui_copy(data: Mapping[str, Any]) -> list[str]:
    """Collect all UI-authored strings (excluding external paper prose) for D-197/I8 lint."""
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
    doc_id: str = DEFAULT_DOC_ID,
    section_ids: Sequence[str] = DEFAULT_SECTION_IDS,
    role_tau: float = DEFAULT_ROLE_TAU,
    role_temperature: float = DEFAULT_ROLE_TEMPERATURE,
    mark_temperatures: Mapping[str, float] = DEFAULT_MARK_TEMPERATURES,
    mark_threshold: float = DEFAULT_MARK_THRESHOLD,
) -> dict[str, Any]:
    """Assemble deterministic showcase JSON payload from public OOD-01 & stored predictions."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs_by_id = {d["doc_id"]: d for d in manifest.get("documents", [])}
    if doc_id not in docs_by_id:
        raise ValueError(f"document {doc_id!r} not found in {manifest_path}")
    doc_meta = docs_by_id[doc_id]
    assert_public_document(doc_meta)

    wanted_sections = list(section_ids)
    sections_by_id: dict[str, dict[str, Any]] = {}
    with sections_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("doc") == doc_id and row.get("section") in wanted_sections:
                sections_by_id[row["section"]] = row

    missing_secs = [sid for sid in wanted_sections if sid not in sections_by_id]
    if missing_secs:
        raise ValueError(f"section(s) {missing_secs} not found for {doc_id!r} in {sections_path}")

    row_index: dict[tuple[str, str, int], int] = {}
    with table_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("doc") == doc_id:
                row_index[(row["doc"], row["section"], int(row["sentence"]))] = idx

    preds = _load_predictions_npz(predictions_path)

    role_counts: dict[str, int] = {k: 0 for k in ROLE_CLASSES}
    mark_counts: dict[str, int] = {k: 0 for k in MARK_KEYS}

    total_sentences = 0
    evaluated_sentences = 0
    accepted_role_sentences = 0
    below_cutoff_sentences = 0
    paragraph_count = 0
    global_sent_idx = 0

    built_sections: list[dict[str, Any]] = []
    for sid in wanted_sections:
        sec = sections_by_id[sid]
        sec_sent_idx = 0
        built_paragraphs: list[dict[str, Any]] = []

        for p_idx, para in enumerate(sec.get("paragraphs", [])):
            paragraph_count += 1
            built_sentences: list[dict[str, Any]] = []
            for sent_text in para.get("frame", []):
                total_sentences += 1
                key = (doc_id, sid, sec_sent_idx)
                pred_idx = row_index.get(key)
                sent_id = f"{sid}-s{sec_sent_idx}"

                if pred_idx is not None:
                    evaluated_sentences += 1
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
                        ROLE_CLASSES[i]: round(cal_role[i], 4)
                        for i in range(len(ROLE_CLASSES))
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
                    built_sentences.append(
                        {
                            "id": sent_id,
                            "global_index": global_sent_idx,
                            "section_index": sec_sent_idx,
                            "text": sent_text,
                            "scored": True,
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
                else:
                    built_sentences.append(
                        {
                            "id": sent_id,
                            "global_index": global_sent_idx,
                            "section_index": sec_sent_idx,
                            "text": sent_text,
                            "scored": False,
                            "role_key": None,
                            "role_label": None,
                            "role_short": None,
                            "role_color": None,
                            "role_prob": None,
                            "role_accepted": False,
                            "role_probs": {},
                            "marks": [],
                            "all_marks": {},
                        }
                    )

                sec_sent_idx += 1
                global_sent_idx += 1

            built_paragraphs.append(
                {
                    "id": f"{sid}-p{p_idx}",
                    "sentences": built_sentences,
                }
            )

        built_sections.append(
            {
                "id": sid,
                "heading": sec.get("heading", sid),
                "paragraphs": built_paragraphs,
            }
        )

    unscored_sentences = total_sentences - evaluated_sentences
    tau_str = f"{role_tau:.4f}"
    temp_str = f"{role_temperature:.4f}"

    subtitle = (
        f"Open-license arXiv excerpt ({doc_meta['license']}) annotated with LLM-consensus "
        f"distilled ModernBERT-large 9-head predictions (expert_count = 0, provisional; "
        f"calibrated role cutoff tau = {tau_str}, T = {temp_str}, G-04 cautious mode). "
        f"Refreshable from the D-201/D-202 public-only HF checkpoint once trained."
    )

    meta = {
        "Source": f"arXiv {doc_meta.get('source_id', doc_id)} ({doc_meta.get('arxiv_category', 'public')})",
        "URL": str(doc_meta["url"]),
        "License": str(doc_meta["license"]),
        "Model": "ModernBERT-large 9-head (1 role + 8 discourse marks, LLM-consensus distilled)",
        "Provenance": "LLM-built, expert_count = 0, provisional (D-197 / I8 strictly descriptive)",
        "Calibration": f"role cutoff tau = {tau_str}, T = {temp_str} (G-04 cautious mode); marks p >= {mark_threshold:.2f}",
        "Excerpt": (
            f"{len(built_sections)} consecutive sections, {paragraph_count} paragraphs, "
            f"{total_sentences} sentences ({evaluated_sentences} evaluated; "
            f"{accepted_role_sentences} above role cutoff, {below_cutoff_sentences} below cutoff)"
        ),
        "Refresh": "Refreshable from D-201/D-202 public-only HF checkpoint once trained",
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
        "source_url": str(doc_meta["url"]),
        "license": str(doc_meta["license"]),
        "meta": meta,
        "calibration": {
            "role_tau": round(role_tau, 6),
            "role_temperature": round(role_temperature, 6),
            "mark_threshold": round(mark_threshold, 4),
            "mark_temperatures": {k: round(float(v), 6) for k, v in mark_temperatures.items()},
        },
        "summary": {
            "section_count": len(built_sections),
            "paragraph_count": paragraph_count,
            "total_sentences": total_sentences,
            "scored_sentences": evaluated_sentences,
            "unscored_sentences": unscored_sentences,
            "accepted_role_sentences": accepted_role_sentences,
            "below_cutoff_sentences": below_cutoff_sentences,
        },
        "roles": roles_list,
        "marks": marks_list,
        "sections": built_sections,
    }

    validate_ui_copy(payload)
    return payload


def _safe_inline_json(data: Mapping[str, Any]) -> str:
    """Serialize JSON safely for embedding inside a <script type="application/json"> tag."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return raw.replace("</", "<\\/")


def render_showcase_html(data: Mapping[str, Any]) -> str:
    """Render a self-contained static HTML showcase page in the doc-review design family."""
    validate_ui_copy(data)
    page_title = html.escape(str(data["title"]), quote=True)
    inline_json = _safe_inline_json(data)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title} — Scroll-Folding Model Showcase</title>
<style>
@import url("https://cdn.jsdelivr.net/npm/@fontsource-variable/inter@5/index.css");
@import url("https://cdn.jsdelivr.net/npm/@fontsource-variable/source-serif-4@5/index.css");
:root{{
  --bg:#eef0f3; --paper:#fffefb; --ink:#1d1f22; --ink-2:#4a4f57; --ink-3:#6b717a; --rule:#d9d6cf;
  --chrome:#ffffff; --chrome-line:#dde2e8; --hover:#f1f4f8; --focus:#0b5cad;
  --shadow:0 1px 2px rgba(0,0,0,.08),0 4px 16px rgba(0,0,0,.06);
  --chip-bg:#f4f6f9; --chip-border:#d7dde5; --muted-pill-bg:#f2f3f5; --muted-pill-ink:#616770;
  --band-line:rgba(11,92,173,.14);
  --serif:'Source Serif 4 Variable','Source Serif 4','Iowan Old Style',Charter,Georgia,serif;
  --sans:'Inter Variable',Inter,'Segoe UI',system-ui,-apple-system,sans-serif;
  --mono:ui-monospace,'SF Mono',Menlo,Consolas,'Liberation Mono',monospace;
  color-scheme:light dark;
}}
:root[data-theme=dark]{{
  --bg:#0e1114; --paper:#222428; --ink:#e7e5e0; --ink-2:#b9bcc2; --ink-3:#9298a1; --rule:#3a3d43;
  --chrome:#161a1f; --chrome-line:#262c33; --hover:#1d2228; --focus:#7db8ef;
  --shadow:0 1px 2px rgba(0,0,0,.4),0 4px 16px rgba(0,0,0,.3);
  --chip-bg:#1c2128; --chip-border:#313842; --muted-pill-bg:#2a2e35; --muted-pill-ink:#a4aab4;
  --band-line:rgba(125,184,239,.20);
  color-scheme:dark;
}}
*{{box-sizing:border-box}}
html{{-webkit-text-size-adjust:100%}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 var(--sans)}}
button{{font:inherit;color:inherit}}
:focus-visible{{outline:2px solid var(--focus);outline-offset:2px;border-radius:4px}}
.sr{{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}}

/* ---------- sticky 52px top bar (doc-review chrome) ---------- */
#bar{{position:sticky;top:0;z-index:30;background:var(--chrome);border-bottom:1px solid var(--chrome-line)}}
#bar .in{{height:52px;padding:0 12px 0 16px;display:flex;align-items:center;gap:10px;max-width:100%}}
.ttl{{flex:1 1 auto;min-width:0;display:flex;align-items:baseline;gap:10px}}
#bar h1{{font:650 15px/1.3 var(--sans);letter-spacing:-.005em;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
#bar .sub{{font-size:12.5px;color:var(--ink-3);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:0 1 auto}}
.controls{{display:flex;align-items:center;gap:6px;flex:none}}
.seg{{display:inline-flex;align-items:center;background:var(--bg);border:1px solid var(--chrome-line);border-radius:7px;padding:2px;gap:2px}}
.seg button{{border:0;background:transparent;border-radius:5px;padding:4px 9px;font-size:12.5px;line-height:1.25;cursor:pointer;color:var(--ink-2);white-space:nowrap;min-height:28px;transition:background .15s,color .15s}}
.seg button:hover{{color:var(--ink)}}
.seg button[aria-pressed=true]{{background:var(--chrome);color:var(--ink);font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.08)}}
.ib{{border:1px solid transparent;background:transparent;border-radius:6px;padding:5px 8px;cursor:pointer;font-size:12.5px;display:inline-flex;align-items:center;gap:5px;color:var(--ink-2);min-height:32px;white-space:nowrap}}
.ib:hover,.ib[aria-expanded=true]{{background:var(--hover);color:var(--ink)}}
.ib .badge{{background:var(--focus);color:#fff;border-radius:999px;padding:0 5px;font-size:11px;font-weight:600;line-height:1.5;min-width:17px;text-align:center}}
.ib .badge[hidden]{{display:none}}

/* ---------- slim sticky filter strip under top bar ---------- */
#filterstrip{{display:flex;align-items:center;gap:6px;min-height:38px;padding:4px 12px;border-top:1px solid var(--chrome-line);background:var(--chrome)}}
#filterstrip[hidden]{{display:none}}
#chips{{flex:1 1 auto;min-width:0;display:flex;align-items:center;gap:4px;overflow-x:auto;scrollbar-width:none;padding:2px 4px}}
#chips::-webkit-scrollbar{{display:none}}
.chip-sep{{width:1px;height:18px;background:var(--chrome-line);flex:none;margin:0 4px}}
.fchip{{display:inline-flex;align-items:center;gap:5px;border:1px solid var(--chip-border);background:var(--chip-bg);color:var(--ink-2);border-radius:999px;padding:2px 9px;font-size:12px;line-height:1.4;cursor:pointer;white-space:nowrap;flex:none;min-height:26px;transition:background .15s,border-color .15s,color .15s}}
.fchip:hover{{border-color:var(--ink-3);color:var(--ink)}}
.fchip[aria-pressed=true]{{background:var(--ink);color:var(--paper);border-color:var(--ink)}}
.fchip .sw{{width:9px;height:9px;border-radius:50%;flex:none;background:var(--c)}}
.fchip .n{{opacity:.7;font-variant-numeric:tabular-nums;font-size:11px}}
.fchip[aria-pressed=true] .n{{opacity:.85}}
#clear-filters{{flex:none;border:0;background:transparent;color:var(--focus);cursor:pointer;font-size:12px;padding:4px 7px;border-radius:6px;white-space:nowrap}}
#clear-filters:hover{{background:var(--hover)}}
#clear-filters[hidden]{{display:none}}

/* ---------- centered paper column ---------- */
#stage{{max-width:780px;margin:20px auto 96px;padding:0 16px}}
#paper{{background:var(--paper);box-shadow:var(--shadow);border-radius:2px;padding:36px 56px 72px;position:relative}}
.doc{{font:15px/1.68 var(--sans);color:var(--ink);font-optical-sizing:auto}}
.doc .dtitle{{font:650 22px/1.24 var(--sans);letter-spacing:-.012em;margin:0 0 8px}}
.doc .dsub{{font:italic 14.5px/1.45 var(--serif);color:var(--ink-2);margin:0 0 12px}}
.dmeta{{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12px;line-height:1.45;color:var(--ink-3);margin:0 0 20px;padding:0 0 14px;border-bottom:1px solid var(--rule)}}
.dmeta .mi{{display:inline-flex;gap:5px;max-width:100%}}
.dmeta dt{{font-weight:600;color:var(--ink-2)}}
.dmeta dd{{margin:0;overflow-wrap:anywhere}}
.dmeta a{{color:var(--focus);text-decoration:none}}
.dmeta a:hover{{text-decoration:underline}}
.doc h2{{font:640 17.5px/1.35 var(--sans);letter-spacing:-.005em;margin:26px 0 10px;color:var(--ink)}}
.doc p{{margin:0 0 15px;text-align:left}}
.hint-line{{font-size:12.5px;color:var(--ink-3);margin:-6px 0 16px}}

/* ---------- scroll-folding sentence spans ---------- */
.sent{{position:relative;cursor:pointer;border-radius:3px;padding:1px 0;transition:background-color .28s ease,box-shadow .2s ease}}
.sent:hover{{background-color:rgba(127,127,127,.08)}}
.sent.pinned{{box-shadow:0 0 0 1.5px var(--focus);background-color:color-mix(in srgb,var(--focus) 8%,transparent)}}
.sent.filter-dim{{opacity:.38}}
.sent.unscored{{cursor:default}}
.sent.unscored:hover{{background-color:transparent}}

/* subtle underline cue when unfolded in fold/expand mode */
body:not([data-mode="clean"]) .sent.unfolded.accepted .sent-text{{
  text-decoration:underline;
  text-decoration-color:color-mix(in srgb,var(--rc) 52%,transparent);
  text-decoration-thickness:1.5px;
  text-underline-offset:3px;
  background:color-mix(in srgb,var(--rc) 9%,transparent);
  border-radius:2px;
}}
body:not([data-mode="clean"]) .sent.unfolded.below-cutoff .sent-text{{
  text-decoration:underline dotted;
  text-decoration-color:var(--ink-3);
  text-decoration-thickness:1.25px;
  text-underline-offset:3px;
}}

/* inline folding capsules (role lead + mark trail) */
.fold-lead,.fold-trail{{
  display:inline-flex;
  align-items:center;
  vertical-align:baseline;
  gap:4px;
  max-width:0;
  opacity:0;
  margin:0;
  padding:0;
  overflow:hidden;
  white-space:nowrap;
  pointer-events:none;
  transform:translateY(-1px) scale(.92);
  transform-origin:left center;
  transition:max-width .38s cubic-bezier(.22,1,.36,1),
             opacity .26s ease,
             transform .34s cubic-bezier(.22,1,.36,1),
             margin .34s cubic-bezier(.22,1,.36,1);
}}
.fold-trail{{transform-origin:left center}}

body:not([data-mode="clean"]) .sent.unfolded .fold-lead,
body:not([data-mode="clean"]) .sent.pinned .fold-lead{{
  max-width:260px;
  opacity:1;
  margin:0 5px 0 2px;
  transform:translateY(-1px) scale(1);
}}
body:not([data-mode="clean"]) .sent.unfolded .fold-trail,
body:not([data-mode="clean"]) .sent.pinned .fold-trail{{
  max-width:520px;
  opacity:1;
  margin:0 4px 0 5px;
  transform:translateY(-1px) scale(1);
}}
body[data-mode="clean"] .fold-lead,
body[data-mode="clean"] .fold-trail{{
  max-width:0!important;
  opacity:0!important;
  margin:0!important;
}}

.role-pill{{
  display:inline-flex;align-items:center;gap:4px;
  font:600 11px/1.35 var(--sans);
  letter-spacing:.01em;
  padding:1px 7px;
  border-radius:999px;
  color:var(--rc);
  background:color-mix(in srgb,var(--rc) 13%,var(--paper));
  border:1px solid color-mix(in srgb,var(--rc) 38%,transparent);
}}
:root[data-theme=dark] .role-pill{{
  color:color-mix(in srgb,var(--rc) 45%,#ffffff);
  background:color-mix(in srgb,var(--rc) 24%,var(--paper));
  border-color:color-mix(in srgb,var(--rc) 50%,transparent);
}}
.role-pill .dot{{width:6px;height:6px;border-radius:50%;background:currentColor;flex:none}}
.role-pill.muted{{
  color:var(--muted-pill-ink);
  background:var(--muted-pill-bg);
  border-color:var(--rule);
  font-weight:500;
}}
.mark-pill{{
  display:inline-flex;align-items:center;
  font:500 10.5px/1.3 var(--mono);
  padding:1px 6px;
  border-radius:4px;
  color:var(--ink-2);
  background:var(--chip-bg);
  border:1px solid var(--chip-border);
}}

/* ---------- compact descriptive detail popover ---------- */
#detail{{
  position:fixed;right:20px;bottom:20px;z-index:40;
  width:min(380px,calc(100vw - 32px));max-height:70vh;overflow:auto;
  background:var(--paper);border:1px solid var(--chrome-line);border-radius:10px;
  box-shadow:0 10px 32px rgba(0,0,0,.18);padding:14px 16px;font-size:13px;line-height:1.45;
}}
#detail[hidden]{{display:none}}
#detail .dh{{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0 0 8px;padding-bottom:8px;border-bottom:1px solid var(--rule)}}
#detail .dh strong{{font-size:13px;font-weight:650}}
#detail .close-btn{{border:1px solid var(--chrome-line);background:transparent;border-radius:6px;padding:2px 8px;cursor:pointer;font-size:12px;color:var(--ink-2)}}
#detail .close-btn:hover{{background:var(--hover);color:var(--ink)}}
#detail .dsec{{margin:10px 0 0}}
#detail .dlabel{{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--ink-3);margin:0 0 5px}}
.prob-row{{display:grid;grid-template-columns:minmax(0,1fr) 72px 44px;align-items:center;gap:8px;margin:3px 0;font-size:12px}}
.prob-bar{{height:6px;background:var(--bg);border-radius:999px;overflow:hidden}}
.prob-bar span{{display:block;height:100%;background:var(--focus);border-radius:999px}}
.prob-val{{font-family:var(--mono);font-size:11.5px;text-align:right;color:var(--ink-2);font-variant-numeric:tabular-nums}}
.mark-grid{{display:flex;flex-wrap:wrap;gap:4px}}

/* ---------- reduced motion ---------- */
@media (prefers-reduced-motion:reduce){{
  .fold-lead,.fold-trail,.sent,.seg button,.fchip{{transition:none!important}}
}}

/* ---------- responsive mobile <= 760px ---------- */
@media (max-width:760px){{
  #bar .in{{height:auto;min-height:52px;padding:6px 10px;flex-wrap:wrap;gap:6px}}
  .ttl{{flex:1 1 100%;min-width:0}}
  #bar .sub{{display:none}}
  .controls{{width:100%;justify-content:space-between;gap:4px}}
  .seg button{{padding:4px 7px;font-size:11.5px}}
  .ib{{padding:4px 7px;font-size:11.5px}}
  #stage{{margin:0 auto 72px;padding:0}}
  #paper{{padding:18px 16px 40px;border-radius:0;box-shadow:none}}
  .doc .dtitle{{font-size:18.5px;margin-bottom:6px}}
  .doc .dsub{{font-size:13.5px;margin-bottom:10px}}
  .dmeta{{gap:2px 10px;font-size:11px;margin-bottom:12px;padding-bottom:8px}}
  .dmeta .mi{{flex-wrap:wrap}}
  body:not([data-mode="clean"]) .sent.unfolded .fold-trail,
  body:not([data-mode="clean"]) .sent.pinned .fold-trail{{max-width:100%;flex-wrap:wrap;white-space:normal}}
  #detail{{left:0;right:0;bottom:0;width:100%;border-radius:14px 14px 0 0;max-height:60vh}}
}}
</style>
</head>
<body data-mode="fold">
<header id="bar">
  <div class="in">
    <div class="ttl">
      <h1 id="bar-title">Scroll-Folding Model Showcase</h1>
      <span class="sub" id="bar-sub"></span>
    </div>
    <div class="controls">
      <div class="seg" role="group" aria-label="Annotation display mode">
        <button type="button" data-mode-btn="fold" aria-pressed="true">Fold on scroll</button>
        <button type="button" data-mode-btn="expand" aria-pressed="false">Expand all</button>
        <button type="button" data-mode-btn="clean" aria-pressed="false">Clean text</button>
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
  <article id="paper" class="doc">
    <h1 class="dtitle" id="doc-title"></h1>
    <p class="dsub" id="doc-sub"></p>
    <dl class="dmeta" id="doc-meta"></dl>
    <p class="hint-line">Scroll to watch roles and discourse marks fold smoothly into the text. Click or press Enter on any sentence to pin its inline annotations.</p>
    <div id="doc-body"></div>
  </article>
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
  const dataEl = document.getElementById("showcase-data");
  const DATA = JSON.parse(dataEl.textContent);

  const state = {{
    mode: "fold",
    activeRoles: new Set(),
    activeMarks: new Set(),
    pinnedId: null,
    inBandIds: new Set(),
  }};

  const sentenceById = new Map();
  const nodeById = new Map();
  const orderedNodes = [];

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

  function el(tag, cls, text) {{
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }}

  function renderHeaderAndMeta() {{
    document.getElementById("bar-title").textContent = "Embed-Write Model Showcase";
    document.getElementById("bar-sub").textContent = DATA.license + " · ModernBERT-large 9-head";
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

  function renderDocument() {{
    const body = document.getElementById("doc-body");
    body.textContent = "";

    for (const sec of DATA.sections) {{
      const h2 = el("h2", "", sec.heading);
      h2.id = sec.id;
      body.appendChild(h2);

      for (const para of sec.paragraphs) {{
        const p = el("p");
        p.id = para.id;

        para.sentences.forEach((sent, idx) => {{
          sentenceById.set(sent.id, {{ sent, sectionHeading: sec.heading }});
          const span = el("span", "sent");
          span.dataset.sid = sent.id;

          if (!sent.scored) {{
            span.classList.add("unscored");
            span.title = "outside OOD-01 evaluation window";
            span.appendChild(el("span", "sent-text", sent.text));
          }} else {{
            span.tabIndex = 0;
            span.setAttribute("role", "button");
            span.setAttribute("aria-pressed", "false");
            if (sent.role_accepted) {{
              span.classList.add("accepted");
              span.style.setProperty("--rc", sent.role_color);
            }} else {{
              span.classList.add("below-cutoff");
            }}

            const lead = el("span", "fold-lead");
            lead.setAttribute("aria-hidden", "true");
            if (sent.role_accepted) {{
              const rp = el("span", "role-pill");
              rp.appendChild(el("span", "dot"));
              rp.appendChild(el("span", "", sent.role_short));
              lead.appendChild(rp);
            }} else {{
              const mp = el("span", "role-pill muted", "below cutoff · slow-layer triage");
              lead.appendChild(mp);
            }}
            span.appendChild(lead);

            span.appendChild(el("span", "sent-text", sent.text));

            if (sent.marks.length > 0) {{
              const trail = el("span", "fold-trail");
              trail.setAttribute("aria-hidden", "true");
              for (const m of sent.marks) {{
                trail.appendChild(el("span", "mark-pill", m.label));
              }}
              span.appendChild(trail);
            }}

            span.addEventListener("click", () => togglePin(sent.id));
            span.addEventListener("keydown", (ev) => {{
              if (ev.key === "Enter" || ev.key === " ") {{
                ev.preventDefault();
                togglePin(sent.id);
              }}
            }});
            orderedNodes.push(span);
          }}

          nodeById.set(sent.id, span);
          p.appendChild(span);
          if (idx < para.sentences.length - 1) {{
            p.appendChild(document.createTextNode(" "));
          }}
        }});

        body.appendChild(p);
      }}
    }}
  }}

  function hasActiveFilters() {{
    return state.activeRoles.size > 0 || state.activeMarks.size > 0;
  }}

  function matchesFilter(sent) {{
    if (!hasActiveFilters()) return true;
    const roleMatch = state.activeRoles.size > 0 && sent.role_accepted && state.activeRoles.has(sent.role_key);
    const markMatch = state.activeMarks.size > 0 && sent.marks.some((m) => state.activeMarks.has(m.key));
    if (state.activeRoles.size > 0 && state.activeMarks.size > 0) {{
      return roleMatch || markMatch;
    }}
    return roleMatch || markMatch;
  }}

  function applyVisibilityState() {{
    const filtered = hasActiveFilters();
    for (const span of orderedNodes) {{
      const sid = span.dataset.sid;
      const rec = sentenceById.get(sid);
      const sent = rec.sent;
      const isPinned = state.pinnedId === sid;
      const isMatch = matchesFilter(sent);

      span.classList.toggle("pinned", isPinned);
      span.setAttribute("aria-pressed", String(isPinned));
      span.classList.toggle("filter-dim", filtered && !isMatch && !isPinned);

      let unfold = false;
      if (state.mode === "clean") {{
        unfold = false;
      }} else if (state.mode === "expand") {{
        unfold = !filtered || isMatch || isPinned;
      }} else {{
        // Fold on scroll: unfold sentences in the active reading band, pinned, or filter-matched
        unfold = state.inBandIds.has(sid) || isPinned || (filtered && isMatch);
      }}
      span.classList.toggle("unfolded", unfold);
    }}
  }}

  function computeActiveBand() {{
    const vh = window.innerHeight || 900;
    const scrollY = window.scrollY || window.pageYOffset || 0;
    const maxScroll = Math.max(0, document.documentElement.scrollHeight - vh);

    let bandTop = vh * 0.30;
    let bandBottom = vh * 0.66;

    if (scrollY <= 36) {{
      // Near top of page: unfold visible opening prose band while leaving lower sentences folded
      bandTop = 52;
      bandBottom = vh * 0.88;
    }} else if (maxScroll > 0 && scrollY >= maxScroll - 36) {{
      // Near bottom of page: extend band to bottom so closing sentences unfold
      bandTop = vh * 0.34;
      bandBottom = vh - 12;
    }}

    state.inBandIds.clear();
    for (const span of orderedNodes) {{
      const rect = span.getBoundingClientRect();
      if (rect.height === 0) continue;
      const mid = (rect.top + rect.bottom) * 0.5;
      if (mid >= bandTop && mid <= bandBottom) {{
        state.inBandIds.add(span.dataset.sid);
      }}
    }}
    if (scrollY <= 36 && state.inBandIds.size === 0) {{
      for (const span of orderedNodes.slice(0, 3)) {{
        state.inBandIds.add(span.dataset.sid);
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

  function setupScrollFolding() {{
    if ("IntersectionObserver" in window) {{
      const io = new IntersectionObserver(
        () => scheduleBandUpdate(),
        {{ rootMargin: "-28% 0px -28% 0px", threshold: [0, 0.25, 0.5, 1] }}
      );
      for (const span of orderedNodes) io.observe(span);
    }}
    window.addEventListener("scroll", scheduleBandUpdate, {{ passive: true }});
    window.addEventListener("resize", scheduleBandUpdate, {{ passive: true }});
    computeActiveBand();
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
    const rec = sentenceById.get(sid);
    if (!rec || !rec.sent.scored) return;
    const sent = rec.sent;
    const panel = document.getElementById("detail");
    document.getElementById("detail-title").textContent =
      rec.sectionHeading + " · sentence " + (sent.section_index + 1);

    const body = document.getElementById("detail-body");
    body.textContent = "";

    const roleSec = el("div", "dsec");
    roleSec.appendChild(el("div", "dlabel", "Calibrated rhetorical role"));
    const statusLine = el("div", "");
    if (sent.role_accepted) {{
      statusLine.textContent =
        sent.role_label + " (p = " + sent.role_prob.toFixed(4) +
        " >= tau " + DATA.calibration.role_tau.toFixed(4) + ")";
    }} else {{
      statusLine.textContent =
        "below cutoff · slow-layer triage (top candidate: " + sent.role_label +
        ", p = " + sent.role_prob.toFixed(4) +
        " < tau " + DATA.calibration.role_tau.toFixed(4) + ")";
    }}
    roleSec.appendChild(statusLine);

    roleSec.appendChild(el("div", "dlabel", "Top role probabilities"));
    const roleLabelMap = new Map(DATA.roles.map((r) => [r.key, r.label]));
    const topRoles = Object.entries(sent.role_probs)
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
    const sortedMarks = Object.entries(sent.all_marks).sort((a, b) => b[1] - a[1]);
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
  renderDocument();
  setupScrollFolding();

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
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    doc_id: str = DEFAULT_DOC_ID,
    section_ids: Sequence[str] = DEFAULT_SECTION_IDS,
    role_tau: float = DEFAULT_ROLE_TAU,
    role_temperature: float = DEFAULT_ROLE_TEMPERATURE,
    mark_temperatures: Mapping[str, float] = DEFAULT_MARK_TEMPERATURES,
    mark_threshold: float = DEFAULT_MARK_THRESHOLD,
) -> dict[str, Any]:
    """Build deterministic showcase-data.json and self-contained index.html."""
    data = build_showcase_data(
        manifest_path=manifest_path,
        sections_path=sections_path,
        table_path=table_path,
        predictions_path=predictions_path,
        doc_id=doc_id,
        section_ids=section_ids,
        role_tau=role_tau,
        role_temperature=role_temperature,
        mark_temperatures=mark_temperatures,
        mark_threshold=mark_threshold,
    )
    html_text = render_showcase_html(data)

    output_dir.mkdir(parents=True, exist_ok=True)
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
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--doc-id", default=DEFAULT_DOC_ID)
    parser.add_argument(
        "--sections-list",
        nargs="+",
        default=list(DEFAULT_SECTION_IDS),
        help="Consecutive section IDs to include in the excerpt.",
    )
    args = parser.parse_args(argv)

    data = build_showcase(
        manifest_path=args.manifest,
        sections_path=args.sections,
        table_path=args.table,
        predictions_path=args.predictions,
        output_dir=args.output_dir,
        doc_id=args.doc_id,
        section_ids=tuple(args.sections_list),
    )
    s = data["summary"]
    print(
        f"built showcase in {args.output_dir}: {data['doc_id']} "
        f"({s['section_count']} sections, {s['paragraph_count']} paragraphs, "
        f"{s['total_sentences']} sentences, {s['scored_sentences']} evaluated, "
        f"{s['accepted_role_sentences']} accepted roles, {s['below_cutoff_sentences']} below cutoff)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
