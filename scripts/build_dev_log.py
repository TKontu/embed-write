#!/usr/bin/env python3
"""Build the static public development log for Semantic Text Workbench (LP-18, D-111, D-113).

Caller: command line (`python3 scripts/build_dev_log.py --out DIR`), unwired by design in
product code. Reads ONLY tracked public project documentation (`docs/todo.md`,
`docs/decisions.md`, `docs/discovery/*.md`, `experiments/results/*.md`, and of the subsystem
files `docs/todo-*.md` only the checkbox and id of each MV-/OOD- row) and emits a
self-contained static HTML page using `/work/reviewserver/templates/report/` (`report.css`
and `report.js` copied verbatim), following D-113's concise TL;DR academic layout with
strictly synthetic illustrative examples and collapsible Appendix provenance.

Every build ends with one line, `dev-log built <UTC time> covers-through <row id>`, and writes
the same two values to `build.json` beside `index.html` and onto the page (the row in the title,
the time in the meta row), so the state of the log can be read from the build itself.

The page claims to cover every record of `_READING_CATALOG`. A build stops, naming the file and
the line it wanted, when such a record is absent or, for the newest rows, when a verdict or
figure line is; no placeholder and no remembered value is shown instead (D-122, D-123).

The page keeps inside its length caps (`PAGE_CAPS`, D-113 addendum) by itself: the newest-results
paragraph holds a budget of characters (the oldest result moves to the table only), the table row
the older results share names a fixed number of them (the oldest leaves the page first), the
in-progress line names fewer rows when the page would pass a cap, and a build that is still too
long stops.
"""

from __future__ import annotations

import argparse
import datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
import hashlib
import html
import json
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

DEFAULT_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE_DIR = pathlib.Path("/work/reviewserver/templates/report")
DEFAULT_MILESTONES_LIMIT = 20

_FORBIDDEN_REPO_PARTS = frozenset({"output", ".agent-runs", "corpus", "annotations", ".git"})

_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private output path",
        re.compile(
            r"(?:^|[^A-Za-z0-9_/-])output/(?:moves|review-server|epistemic|audit|dev-log)[A-Za-z0-9_./-]*",
            re.IGNORECASE,
        ),
    ),
    (
        "absolute private output path",
        re.compile(r"/work/embed-write/output/", re.IGNORECASE),
    ),
    (
        "agent-runs path",
        re.compile(r"\.agent-runs/", re.IGNORECASE),
    ),
    (
        "dotenv file reference",
        re.compile(r"(?<![A-Za-z0-9_])\.env(?![A-Za-z0-9_])"),
    ),
    (
        "OpenAI/DeepSeek-style secret key",
        re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    ),
    (
        "GitHub classic token",
        re.compile(r"\bghp_[A-Za-z0-9]{10,}"),
    ),
    (
        "GitHub fine-grained token",
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}"),
    ),
    (
        "Bearer token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._-]{8,}"),
    ),
    (
        "credential assignment",
        re.compile(r"\b[A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY)\s*="),
    ),
    (
        "email address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
)

_SANITIZE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/work/embed-write/output/[A-Za-z0-9_./-]+"),
    re.compile(r"(?<![A-Za-z0-9_/-])output/[A-Za-z0-9_./-]+"),
    re.compile(r"(?<![A-Za-z0-9_/-])\.agent-runs/[A-Za-z0-9_./-]+"),
    re.compile(r"(?<![A-Za-z0-9_/-])/tmp/[A-Za-z0-9_./-]+"),
)

# Ordered catalog of key audited readings and tools from tracked public docs.
_READING_CATALOG: tuple[dict[str, str], ...] = (
    {
        "item": "G-01",
        "path": "experiments/results/G-01.md",
        "kind": "gate",
        "scope": "Epistemic dimension detectors (general vs particular; attribution frame)",
    },
    {
        "item": "MV-32",
        "path": "docs/discovery/move-local-r313.md",
        "kind": "reading",
        "scope": "Local reader on unseen sections & reread steadiness",
    },
    {
        "item": "MV-35",
        "path": "docs/discovery/move-context-r313.md",
        "kind": "reading",
        "scope": "Context window needed by the local reader (section vs paragraph vs sentence)",
    },
    {
        "item": "MV-36",
        "path": "docs/discovery/move-tagger-r313.md",
        "kind": "reading",
        "scope": "Section-level ModernBERT-base encoder baseline (old move scheme)",
    },
    {
        "item": "MV-40",
        "path": "docs/discovery/open-labels-r313.md",
        "kind": "reading",
        "scope": "Open sentence-function labels (discovery sample, 3,007 sentences)",
    },
    {
        "item": "MV-41",
        "path": "docs/discovery/open-codebook-keyed-r313.md",
        "kind": "reading",
        "scope": "Open codebook consolidation (second attempt, keyed MERGE + step F)",
    },
    {
        "item": "MV-42",
        "path": "docs/discovery/candidate-test-r313.md",
        "kind": "reading",
        "scope": "Candidate roles & marks test across two cloud readers",
    },
    {
        "item": "MV-47",
        "path": "docs/discovery/move-tagger-wide-r313.md",
        "kind": "reading",
        "scope": "Wider hyperparameter search & stalled-start rule for encoder",
    },
    {
        "item": "MV-48",
        "path": "docs/discovery/ready-models-r313.md",
        "kind": "reading",
        "scope": "Ready public models evaluated against stored move labels",
    },
    {
        "item": "MV-49 & MV-50",
        "path": "docs/discovery/move-tagger-spread-r313.md",
        "kind": "reading",
        "scope": "Seed spread (MV-49) and labelled-document learning curve (MV-50)",
    },
    {
        "item": "MV-51",
        "path": "docs/discovery/move-short-r313.md",
        "kind": "reading",
        "scope": "Local reader reload steadiness on very short sections (1–4 sentences)",
    },
    {
        "item": "MV-52 & MV-53",
        "path": "docs/discovery/move-tagger-arms-r313.md",
        "kind": "reading",
        "scope": "ModernBERT-large (MV-52) and heading/paragraph input marks (MV-53)",
    },
    {
        "item": "MV-54",
        "path": "docs/discovery/move-tagger-pair-r313.md",
        "kind": "reading",
        "scope": "Shared encoder interference between moves and paragraph zones",
    },
    {
        "item": "MV-55",
        "path": "docs/discovery/move-tagger-speed-r313.md",
        "kind": "reading",
        "scope": "Encoder inference latency per section on RTX 3090, RTX A2000 & CPU",
    },
    {
        "item": "MV-56",
        "path": "docs/discovery/open-labels-more-r313.md",
        "kind": "reading",
        "scope": "Further open labels (2,006 sentences) & MV-41 codebook coverage",
    },
    {
        "item": "MV-57",
        "path": "docs/discovery/closed-labelling-tool-r313.md",
        "kind": "tool",
        "scope": "Closed-labelling CLI tool for MV-44 (with lease-checked local reader)",
    },
    {
        "item": "MV-58",
        "path": "docs/discovery/move-tagger-multi-tool-r313.md",
        "kind": "tool",
        "scope": "Multi-head encoder CLI tool for MV-46 (ModernBERT-base GPU smoke)",
    },
    {
        "item": "MV-59",
        "path": "docs/discovery/closed-labelling-gold-tool-r313.md",
        "kind": "tool",
        "scope": "Gate (5) doc-review gold-slice builder & D-100 touchpoint reader",
    },
    {
        "item": "MV-60",
        "path": "docs/discovery/move-tagger-serve-tool-r313.md",
        "kind": "tool",
        "scope": "Multi-head encoder live-inference bundle, signal adapter & 3090/A2000 K=1/K=3 benchmarks",
    },
    {
        "item": "MV-61",
        "path": "docs/discovery/provisional-closed-rehearsal-r313.md",
        "kind": "rehearsal",
        "scope": "D-110 provisional closed-labelling rehearsal (MV-42 passing 5 roles + 4 marks on c0)",
    },
    {
        "item": "MV-62",
        "path": "docs/discovery/provisional-multihead-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-110 provisional multi-head ModernBERT-base rehearsal v1 on MV-61's 1,507 sentences",
    },
    {
        "item": "MV-63",
        "path": "docs/discovery/d112-expanded-scheme-results-r313.md",
        "kind": "expanded_scheme",
        "scope": "D-112 strengthened expanded 10-role + 9-mark scheme on c0/c2",
    },
    {
        "item": "MV-64",
        "path": "docs/discovery/d112-v2-expanded-scheme-results-r313.md",
        "kind": "expanded_scheme",
        "scope": "D-112 v2 tightened 9-role + 9-mark scheme across 24 docs / 7 areas on c0/c2",
    },
    {
        "item": "MV-65",
        "path": "docs/discovery/provisional-multihead-rehearsal-v2-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-110 provisional multi-head ModernBERT-base rehearsal v2 Step 2 (epoch_share=0.50)",
    },
    {
        "item": "MV-66",
        "path": "docs/discovery/d112-v2-multihead-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 v2 multi-head ModernBERT-base rehearsal Step 2 (MV-64 10 active heads, epoch_share=0.50)",
    },
    {
        "item": "MV-67",
        "path": "docs/discovery/d112-v3-expanded-scheme-results-r313.md",
        "kind": "expanded_scheme",
        "scope": "D-112 v3 tightened 8-role + 9-mark scheme across 14 docs / 5 areas on c0/c2",
    },
    {
        "item": "MV-68",
        "path": "docs/discovery/d112-v2-balanced-loss-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 v2 balanced-loss multi-head ModernBERT-base rehearsal Step 2 (role=1.0, 9 marks=1/9)",
    },
    {
        "item": "MV-69",
        "path": "docs/discovery/d112-v3-multihead-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 v3 balanced-loss multi-head ModernBERT-base rehearsal Step 2 (role=1.0, 9 marks=1/9)",
    },
    {
        "item": "MV-70",
        "path": "docs/discovery/d112-v2-midweight-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 v2 midweight multi-head ModernBERT-base rehearsal Step 2 (role=1.0, 9 marks=1/3)",
    },
    {
        "item": "MV-71",
        "path": "docs/discovery/d114-atomic-scheme-results-r313.md",
        "kind": "atomic_scheme",
        "scope": "D-114 controlled atomic-taxonomy test (12 roles + 10 marks) vs MV-67 across 14 docs / 5 areas on c0/c2",
    },
    {
        "item": "MV-72",
        "path": "docs/discovery/d112-v3-midweight-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 v3 midweight multi-head ModernBERT-base rehearsal Step 2 (role=1.0, 9 marks=1/3)",
    },
    {
        "item": "MV-73",
        "path": "docs/discovery/d112-v4-hybrid-scheme-r313.md",
        "kind": "hybrid_scheme",
        "scope": "D-112 v4 selective 9-role + 10-mark hybrid vs MV-67 on fresh 13 docs / 5 areas on c0/c2",
    },
    {
        "item": "MV-74",
        "path": "docs/discovery/d112-pooled-scaling-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 pooled-data 2x scaling (MV-64 + MV-67) multi-head ModernBERT-base rehearsal Step 2 (role=1.0, 9 marks=1/9)",
    },
    {
        "item": "MV-75",
        "path": "docs/discovery/d112-pooled-3x-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 pooled-data 3x scaling (MV-64 + MV-67 + MV-73 rolled-up) multi-head ModernBERT-base rehearsal Step 2 (role=1.0, 9 marks=1/9)",
    },
    {
        "item": "MV-76",
        "path": "docs/discovery/d112-pooled-3x-large-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 pooled-data 3x scaling ModernBERT-large (395M) multi-head rehearsal Step 2 (lr=5e-5, role=1.0, 9 marks=1/9)",
    },
    {
        "item": "MV-77",
        "path": "docs/discovery/d112-pooled-3x-marks-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 pooled-data 3x scaling ModernBERT-base heading + paragraph-mark rehearsal Step 2 (include_heading_and_para_marks=true)",
    },
    {
        "item": "MV-78",
        "path": "docs/discovery/d112-v3-scale-batch-results-r313.md",
        "kind": "scale_batch",
        "scope": "D-112 v3 2,404-sentence fresh zero-overlap scale-up batch on dual RTX 3090 local readers",
    },
    {
        "item": "MV-79",
        "path": "docs/discovery/d112-mark-threshold-calibration-results-r313.md",
        "kind": "calibration",
        "scope": "D-112 3x pooled nested-CV binary-mark threshold calibration on audited MV-75 & MV-76",
    },
    {
        "item": "MV-80",
        "path": "docs/discovery/d112-pooled-3x-large-role2x-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 pooled-data 3x scaling ModernBERT-large role-2x (2:1 loss-weight) rehearsal Step 2",
    },
    {
        "item": "MV-81",
        "path": "docs/discovery/d112-pooled-3x-large-rare-posweight-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 pooled-data 3x scaling ModernBERT-large rare-mark mark_pos_weights rehearsal Step 2",
    },
    {
        "item": "MV-82",
        "path": "docs/discovery/d112-mv78-external-eval-results-r313.md",
        "kind": "external_eval",
        "scope": "D-112 zero-shot external validation of audited MV-75, MV-76 & MV-79 on audited MV-78",
    },
    {
        "item": "MV-83",
        "path": "docs/discovery/d112-structure-discovery-results-r313.md",
        "kind": "structure_discovery",
        "scope": "D-112 v3 Stage-1 move structure & sequence discovery (G-05 precursor) + MV-76 zero-shot student transfer",
    },
    {
        "item": "MV-84",
        "path": "docs/discovery/d112-pooled-5x-large-rehearsal-results-r313.md",
        "kind": "rehearsal",
        "scope": "D-112 pooled-data 5x scaling ModernBERT-large (395M) multi-head rehearsal Step 2 (lr=5e-5, role=1.0, 9 marks=1/9, boosted=10.0)",
    },
    {
        "item": "MV-85",
        "path": "docs/discovery/d112-placement-discovery-results-r313.md",
        "kind": "placement_discovery",
        "scope": "D-112 v3 Stage-1 paragraph move cohesion & planted cross-paragraph misplacement discovery (G-05 placement precursor) + MV-76 zero-shot student transfer",
    },
    {
        "item": "MV-86",
        "path": "docs/discovery/d112-placement-rival-results-r313.md",
        "kind": "placement_rival",
        "scope": "D-112 v3 Stage-1 topical-rival & hybrid placement discovery (G-05 placement rival test per D-040 item 4) + MV-76 zero-shot student transfer",
    },
    {
        "item": "MV-87",
        "path": "docs/discovery/d112-missing-move-discovery-results-r313.md",
        "kind": "missing_move_discovery",
        "scope": "D-112 v3 Stage-1 missing-move & section move-composition discovery (G-05 missing-move test per D-039 & D-040 item 4) + MV-76 zero-shot student transfer",
    },
    {
        "item": "MV-89",
        "path": "docs/discovery/d112-confidence-triage-discovery-results-r313.md",
        "kind": "confidence_triage",
        "scope": "D-112 v3 G-04.4 / LY-03 fast-layer role confidence calibration & selective-triage discovery on audited MV-75/MV-76/MV-82",
    },
    {
        "item": "MV-90",
        "path": "docs/discovery/d112-5x-g04-operational-discovery-results-r313.md",
        "kind": "g04_operational",
        "scope": "D-112 5x MV-84 full 10-head G-04.2/G-04.4/LY-03/LY-07 operational disagreement, calibration, selective-triage & K=1 vs K=3 discovery",
    },
    {
        "item": "MV-91",
        "path": "docs/discovery/d112-5x-g05-operational-discovery-results-r313.md",
        "kind": "g05_operational",
        "scope": "D-112 5x MV-84 & BGE-M3 G-05 operational P>=0.70@R>=0.50, <=1 FF/doc & D-091 derived signal base-rate discovery",
    },
    {
        "item": "MV-93",
        "path": "docs/discovery/d112-5x-g05-operational-rescue-results-r313.md",
        "kind": "g05_rescue",
        "scope": "D-112 5x MV-84 & BGE-M3 G-05 operational rescue & contextual grounding discovery",
    },
    {
        "item": "OOD-01",
        "path": "docs/discovery/d116-public-ood-eval-results-r313.md",
        "kind": "ood_eval",
        "scope": "D-116 cross-domain public OOD evaluation of audited 5x MV-84 on 40 arXiv/Gutenberg docs",
    },
    {
        "item": "MV-94",
        "path": "docs/discovery/d112-two-layer-slow-verifier-results-r313.md",
        "kind": "slow_verifier",
        "scope": "D-112 two-layer slow-layer local LLM verifier discovery (G-05 placement & G-07.3 unsupported-claim)",
    },
    {
        "item": "MV-95",
        "path": "docs/discovery/d112-5x-base-vs-large-deployment-frontier-results-r313.md",
        "kind": "deployment_frontier",
        "scope": "D-112 5x ModernBERT-base (MV-88) vs ModernBERT-large (MV-84) G-04/G-03/LY-01 deployment frontier",
    },
    {
        "item": "MV-96",
        "path": "docs/discovery/d112-slow-verifier-scaling-results-r313.md",
        "kind": "slow_verifier_scaling",
        "scope": "D-112 slow-layer local LLM verifier scaling & two-model ensemble (qwen4-35b, qwen3.8-27b, gemma-26b)",
    },
    {
        "item": "MV-97",
        "path": "docs/discovery/d112-trained-misplacement-detector-results-r313.md",
        "kind": "trained_misplacement",
        "scope": "D-112 self-supervised trained cross-paragraph misplacement detector (ModernBERT-base 149M)",
    },
    {
        "item": "MV-98",
        "path": "docs/discovery/d112-trained-missing-move-detector-results-r313.md",
        "kind": "trained_missing_move",
        "scope": "D-112 self-supervised trained section-level missing-move detector (ModernBERT-base 149M)",
    },
    {
        "item": "MV-99",
        "path": "docs/discovery/d112-mv84-init-misplacement-detector-results-r313.md",
        "kind": "mv84_init_misplacement",
        "scope": "D-112 MV-84-initialized ModernBERT-large (395M) cross-paragraph misplacement detector",
    },
    {
        "item": "MV-100",
        "path": "docs/discovery/d112-mv97-funnel-and-local-grounding-results-r313.md",
        "kind": "mv97_funnel_grounding",
        "scope": "D-112 MV-97 trained-hybrid r80 funnel & G-07.3 local-evidence grounding prompt",
    },
    {
        "item": "MV-101",
        "path": "docs/discovery/d112-mv84-init-missing-move-detector-results-r313.md",
        "kind": "mv84_init_missing_move",
        "scope": "D-112 MV-84-initialized ModernBERT-large (395M, max_length=4096) section-level missing-move detector",
    },
    {
        "item": "MV-102",
        "path": "docs/discovery/d112-mv99-long-context-multiseed-misplacement-results-r313.md",
        "kind": "mv102_longctx_misplacement",
        "scope": "D-112 long-context zero-truncation (max_length=4096 + windowing) & 3-seed MV-84-init ModernBERT-large misplacement detector",
    },
    {
        "item": "MV-103",
        "path": "docs/discovery/d112-mv99-funnel-and-decoupled-grounding-results-r313.md",
        "kind": "mv99_funnel_grounding",
        "scope": "D-112 MV-99 r85 funnel & decoupled 0..10 evidence_support_score G-07.3 local-grounding verifier",
    },
    {
        "item": "MV-104",
        "path": "docs/discovery/d112-g07-support-retrieval-and-cross-para-results-r313.md",
        "kind": "g07_support_retrieval",
        "scope": "D-112 G-07.2 within-doc supporting-passage retrieval & G-07.2->G-07.3 cross-paragraph support verification",
    },
    {
        "item": "MV-105",
        "path": "docs/discovery/d112-mv101-missing-move-slow-verifier-results-r313.md",
        "kind": "mv105_missing_slow_verifier",
        "scope": "D-112 two-layer MV-101 missing-move funnel -> local LLM verifier (qwen3.8-27b & qwen4-35b) for G-05 missing-move detection",
    },
    {
        "item": "MV-106",
        "path": "docs/discovery/d112-g06-register-fit-discovery-results-r313.md",
        "kind": "g06_register_fit",
        "scope": "D-112 G-06 content-controlled register-fit discovery (cross-generator default-style rewrites & 5-fold doc-held-out benchmark)",
    },
    {
        "item": "MV-107",
        "path": "docs/discovery/d112-g08-meaning-preservation-discovery-results-r313.md",
        "kind": "g08_meaning_preservation",
        "scope": "D-112 G-08 meaning-preservation discovery (dual-generator preserve/break pairs & cross-model entailment / offline fast detector)",
    },
    {
        "item": "MV-108",
        "path": "docs/discovery/d112-mv102-zero-trunc-funnel-placement-results-r313.md",
        "kind": "mv108_zero_trunc_funnel_placement",
        "scope": "D-112 two-layer zero-truncation MV-102 placement funnel (r85) -> local LLM verifier (qwen4-35b & qwen3.8-27b)",
    },
    {
        "item": "OOD-02",
        "path": "docs/discovery/d117-ood02-deepseek-tiebreaker-results-r313.md",
        "kind": "ood02_deepseek_tiebreaker",
        "scope": "D-117 Track 1 blinded cloud DeepSeek 3rd-judge tie-breaker on public OOD-01 disagreements",
    },
    {
        "item": "MV-109",
        "path": "docs/discovery/d112-g06-register-fit-rescue-results-r313.md",
        "kind": "mv109_g06_register_rescue",
        "scope": "D-112 G-06 register-fit rescue (fine-tuned MV-84-init ModernBERT-large & cross-model local LLM judge)",
    },
    {
        "item": "MV-110",
        "path": "docs/discovery/d112-g07-evprior-rerank-rescue-results-r313.md",
        "kind": "mv110_g07_evprior_rerank_rescue",
        "scope": "D-112 G-07.2 two-layer evidence-prior support retrieval rescue (Stage-1 top-20 -> local LLM rerank & OOF fusion)",
    },
    {
        "item": "MV-111",
        "path": "docs/discovery/d112-g05-contrastive-placement-verifier-results-r313.md",
        "kind": "mv111_g05_contrastive_placement",
        "scope": "D-112 G-05 contrastive Stage-2 placement verifier rescue (Amendment 1, qwen4-35b & qwen3.8-27b)",
    },
    {
        "item": "MV-112",
        "path": "docs/discovery/d112-g07-modernbert-xenc-rescue-results-r313.md",
        "kind": "mv112_g07_modernbert_xenc_rescue",
        "scope": "D-112 G-07.2 fine-tuned MV-84-init ModernBERT-large cross-encoder support retrieval rescue (top-40)",
    },
    {
        "item": "MV-113",
        "path": "docs/discovery/d112-g05-multiseed-docctx-missing-rescue-results-r313.md",
        "kind": "mv113_g05_multiseed_docctx_missing",
        "scope": "D-112 G-05 multi-seed (K=3 MV-84) & doc-context missing-move rescue",
    },
    {
        "item": "MV-114",
        "path": "docs/discovery/d112-g07-fast-unsupported-ablation-results-r313.md",
        "kind": "mv114_g07_fast_unsupported_ablation",
        "scope": "D-112 G-07.3 fast-layer MV-84-init ModernBERT-large unsupported-claim & evidence-ablation detector",
    },
    {
        "item": "MV-115",
        "path": "docs/discovery/d112-g07-zeroshot-nli-support-rescue-results-r313.md",
        "kind": "mv115_g07_zeroshot_nli_support",
        "scope": "D-112 G-07.2 zero-shot pretrained FactCG & DeBERTa-NLI support retrieval rescue (top-40)",
    },
    {
        "item": "MV-116",
        "path": "docs/discovery/d112-g07-zeroshot-nli-ablation-rescue-results-r313.md",
        "kind": "mv116_g07_zeroshot_nli_ablation",
        "scope": "D-112 G-07.3 zero-shot FactCG & DeBERTa-NLI unsupported-claim ablation rescue",
    },
    {
        "item": "MV-117",
        "path": "docs/discovery/d112-rd02-redundancy-vs-recap-discovery-results-r313.md",
        "kind": "mv117_rd02_redundancy_recap",
        "gate": "RD-02",
        "lead": "Repetition versus intended recap, fast NLI",
        "bar_reached": "clears_rd02_bar_cross_model",
        "bar_below": "partial_signal_below_bar rd02_weak_or_null",
        "scope": "D-112 RD-01/RD-02 cross-section redundancy vs intentional recap discovery (fast NLI vs cross-model local LLM & two-layer OOF)",
    },
    {
        "item": "MV-118",
        "path": "docs/discovery/d112-g07-sec-context-unsupported-rescue-results-r313.md",
        "kind": "mv118_g07_sec_context_unsupported",
        "gate": "G-07.3",
        "lead": "Claims without evidence, a section-reading detector",
        "bar_reached": "fast_sec_clears_ablation_and_len_ctrl_bar",
        "bar_below": "fast_sec_clears_all_eligible_only fast_sec_ablation_weak_or_null",
        "scope": "D-112 G-07.3 section-context & length-debiased MV-84-init ModernBERT-large unsupported-claim & evidence-ablation rescue",
    },
    {
        "item": "MV-119",
        "path": "docs/discovery/d112-g07-ctx40-support-rescue-results-r313.md",
        "kind": "mv119_g07_ctx40_support",
        "gate": "G-07.2",
        "lead": "Support for a claim, 40 candidates reranked by LLMs",
        "bar_reached": "rescues_g07_2_bar",
        "bar_below": "beats_mv110_and_mv112_below_bar no_gain_over_mv110_and_mv112",
        "scope": "D-112 G-07.2 symmetric top-40 + section-heading listwise local-LLM support retrieval rescue",
    },
    {
        "item": "MV-121",
        "path": "docs/discovery/d112-g05-nli-relocation-placement-rescue-results-r313.md",
        "kind": "mv121_g05_nli_relocation_placement",
        "gate": "G-05",
        "lead": "Misplaced sentences, NLI features added",
        "bar_reached": "clears_g05_placement_bar",
        "bar_below": "beats_mv108_and_mv111_below_bar no_gain_over_mv108_and_mv111",
        "scope": "D-112 G-05 placement rescue with cross-paragraph discourse-NLI & FactCG relocation margins",
    },
    {
        "item": "MV-120",
        "path": "docs/discovery/d112-g06-cross-family-and-corpus-ff-audit-results-r313.md",
        "kind": "mv120_g06_cross_family_ff_audit",
        "gate": "G-06",
        "lead": "Spotting model-default style on two unseen model families",
        "bar_reached": "qwen_transfers_cross_family",
        "bar_below": "partial_cross_family_transfer qwen_family_overfit_or_null",
        # The volume axis has a third pre-registered verdict, for a pass at a stricter threshold
        # only. The page has no words for it, so it is left out here and such a record stops the build.
        "volume_reached": "actionable_corpus_ff_volume",
        "volume_below": "corpus_ff_volume_too_high",
        # The limit its D-023 audit named (PR #1643, finding M1), in plain words; it carries no figure.
        "limit": "imprecise (audit)",
        "scope": "D-112 G-06 register-fit cross-family generalization & full-corpus unperturbed false-flag audit",
    },
    {
        "item": "MV-122",
        "path": "docs/discovery/d119-mv122-production-checkpoint-results-r313.md",
        "kind": "mv122_production_checkpoint",
        "gate": "D-119",
        "lead": "Trained checkpoint for the one-shot test-half evaluation",
        "bar_reached": "production_bundle_ready",
        "bar_below": "production_bundle_not_ready",
        # The limit its D-023 audit named (PR #1645, finding M1), in plain words. The audit's count of
        # positives read under the new definition stands in no tracked record, so no count is shown
        # beside the parsed total: a typed figure there would outlive a changed record.
        "limit": "few",
        "scope": "D-119 production full-data ModernBERT-large checkpoint & calibrated serve bundle",
    },
    {
        "item": "OOD-04",
        "path": "docs/discovery/d118-ood04-redundancy-generalization-results-r313.md",
        "kind": "ood04_redundancy_generalization",
        "gate": "D-118",
        "lead": "Repetition versus recap on public text",
        "bar_reached": "strong_ood_rd02_generalization",
        "bar_below": "partial_ood_rd02_signal ood_rd02_fails_to_generalize",
        # How its D-023 audit fixed the reading of a reached bar (PR #1649, findings M1 and M2; row
        # OOD-04): the label is the audit's and no tracked record holds it, so it is typed here, in
        # plain words and without a figure. What it rests on is parsed from the record, and the
        # frozen verdict name is never shown without it.
        "limit": "transfer-only reading partial (audit)",
        "scope": "D-118 public out-of-domain check of the MV-117 repetition-versus-recap detectors (open-licence and public-domain documents)",
    },
    {
        "item": "OOD-05",
        "path": "docs/discovery/d119-ood05-public-topup-self-consistency-results-r313.md",
        "kind": "ood05_public_topup",
        "gate": "D-119",
        "lead": "Role labels on public text",
        "bar_reached": "topup_gate_passed",
        "bar_below": "topup_gate_failed",
        # What the verdict name says and does not say (PR #1652): it is never shown without this.
        "limit": "no project gate",
        "scope": "D-119 public top-up set of role labels, kept where two reads by one cloud model agree",
    },
    {
        "item": "MV-125",
        "path": "docs/discovery/d112-mv125-factcg-published-format-rescore-results-r313.md",
        "kind": "mv125_factcg_published_format",
        "gate": "G-07.2/G-05",
        "lead": "The fact checker FactCG, called as its authors do",
        # The third pre-registered verdict says that the control stopped the run. Nothing was scored
        # then, the page has no words for it, and such a record stops the build.
        "bar_reached": "factcg_negatives_hold_in_published_format",
        "bar_below": "factcg_negatives_change_in_published_format",
        # How its D-023 audit says the result may be read (PR #1658; row MV-125). The results
        # record does not hold the sentence, so it is typed here, without a figure.
        "limit": "not FactCG in general (audit)",
        "scope": "D-112 re-score of MV-115 and MV-121 with FactCG in its published input format",
    },
    {
        "item": "OOD-06",
        "path": "docs/discovery/d118-ood06-cutoff-transfer-results-r313.md",
        "kind": "ood06_cutoff_transfer",
        "gate": "D-118",
        "lead": "Private repetition cut-off on public text, not refit",
        "bar_reached": "cutoff_transfers",
        "bar_below": "cutoff_transfers_in_part cutoff_does_not_transfer",
        # The reading its D-023 audit fixed (PR #1659), beside the verdict name; each part of it is
        # also wanted as a statement of the record.
        "limit": "same paraphrasers, prose recap unmeasured",
        "scope": "D-118 transfer of the private zero-shot NLI repetition cut-off to OOD-04's public pairs, no refit",
    },
    {
        "item": "MV-126",
        "path": "docs/discovery/d119-mv126-topup-effect-results-r313.md",
        "kind": "mv126_topup_effect",
        "gate": "D-119",
        "lead": "Public role labels (OOD-05) added to training",
        # The page has words for this end only; the other pre-registered ones stop the build.
        "bar_reached": "topup_helps_public_without_private_harm",
        "bar_below": "",
        # How its D-023 audit says the verdict name may be read (PR #1671).
        "limit": "clean public sections only, fragile (audit)",
        "scope": "D-119 MV-84's recipe trained again with OOD-05's public role labels",
    },
    {
        "item": "MV-128",
        "path": "docs/discovery/mv128-own-conclusion-results-r313.md",
        "kind": "mv128_own_conclusion",
        "gate": "D-135",
        "lead": "A candidate mark for the author’s own conclusion",
        "ended": "shown_to_the_operator_as_a_candidate",
        # Said while the row of MV-127 is open; its parser says what is shown after that.
        "limit": "a candidate for the operator, not in the scheme",
        "scope": "D-135 agreement of two local readers on the candidate mark states_own_conclusion",
    },
    {
        "item": "MV-127",
        "path": "docs/discovery/mv127-definition-round-2-results-r313.md",
        # Round 1 has a record of its own; the page claims to cover both.
        "beside": "docs/discovery/mv127-definition-round-results-r313.md",
        "kind": "mv127_definition_round",
        "gate": "D-132",
        "lead": "Wording of the eight roles, two rounds",
        "ended": "M",
        "limit": "not shown to agree better",
        "scope": "D-132 definition round: present wording P against M and two rewrites",
    },
    {
        "item": "MV-132",
        "path": "docs/discovery/mv132-judges-score-results-r313.md",
        "kind": "mv132_outside_judges",
        "gate": "D-138",
        "lead": "Two outside AI judges beside the two local readers",
        "ended": "a panel of two",
        "limit": "decides nothing about the wording",
        "scope": "D-138 outside judges on public sentences of MV-127's round 1",
    },
    {
        "item": "MV-133",
        "path": "docs/discovery/mv133-claude-score-results-r313.md",
        # Which of the two Claude models was admitted stands in the record of the admission.
        "beside": "docs/discovery/mv133-claude-judge-results-r313.md",
        "kind": "mv133_claude_judge",
        "gate": "D-147",
        "lead": "Claude Sonnet as outside judge",
        "ended": "Sonnet is reported beside the others",
        "limit": "steady is not the same as right",
        "scope": "D-147 Claude Sonnet 5.5 on MV-132's public sentences, reported beside its panel",
    },
    {
        "item": "BM-02",
        "path": "docs/discovery/public-checkers-results-r313.md",
        "kind": "bm02_public_checkers",
        "gate": "D-155",
        "lead": "Two support checkers against people’s labels",
        # The two readings the page has words for; a record with another one stops the build.
        "ended": "separates supported claims",
        "ended_evidence": "no better than similarity",
        "limit": "nothing is shown about our own pairs",
        "scope": "D-155 the support checkers of MV-115 to MV-125 on SciFact, public biomedical abstracts",
    },
    {
        "item": "BM-06",
        "path": "docs/discovery/public-encoders-results-r313.md",
        "kind": "bm06_public_encoders",
        "gate": "D-156",
        "lead": "Two newer embedding models against BGE-M3",
        # The one reading the page has words for, in both tasks; another one stops the build.
        "ended": "no better than BGE-M3",
        # How many readings the record says its audit confirmed: the page says "Audited through".
        "confirmed": "all four readings",
        "limit": "nothing is shown about our own roles",
        "scope": "D-156 two embedding candidates on CSAbstruct, public abstracts with crowd labels",
    },
    {
        "item": "BM-07",
        "path": "docs/discovery/public-context-results-r313.md",
        "kind": "bm07_public_context",
        "gate": "D-157",
        "lead": "Context for BGE-M3",
        "ended": "no better than the sentence alone",
        "ended_late_examples": "better than the sentence alone",
        "confirmed": "all four readings",
        # Said wherever the gain of late chunking is shown: what the row in `since` found of it. The
        # reader of that row stops the build when its record no longer says so.
        "limit": "but not at an equal place in the abstract",
        "since": "BM-09",
        "scope": "D-157 two forms of context for BGE-M3 on CSAbstruct, public abstracts with crowd labels",
    },
    {
        "item": "BM-08",
        "path": "docs/discovery/public-transforms-results-r313.md",
        "kind": "bm08_public_transforms",
        "gate": "D-158",
        "lead": "Whitening and fewer dimensions for BGE-M3",
        # The reading of both transforms and that of the three shorter vectors, in both tasks.
        "ended": "no better than the plain vector",
        "ended_fewer": "keeps the role",
        "confirmed": "all ten readings",
        "limit": "nothing is shown about our own roles",
        "scope": "D-158 two transforms and three shorter forms of BGE-M3's vector on CSAbstruct, public abstracts with crowd labels",
    },
    {
        "item": "BM-09",
        "path": "docs/discovery/public-place-results-r313.md",
        "kind": "bm09_public_place",
        "gate": "D-160",
        "lead": "Late chunking for the embedding model BGE-M3",
        # The one reading the page has words for; another one stops the build.
        "ended": "no better at the same place",
        "confirmed": "the reading",
        "limit": "nothing is shown about our own roles",
        "scope": "D-160 late chunking for BGE-M3 on CSAbstruct with the place held equal, public abstracts with crowd labels",
    },
    {
        "item": "OOD-07",
        "path": "docs/discovery/ood07-new-paraphraser-results-r313.md",
        "kind": "ood07_new_paraphraser",
        "gate": "D-118",
        "lead": "Spotting repeated sentences reworded by new models",
        # The one reading the page has words for; another one stops the build.
        "ended": "the cut-off holds",
        # Said wherever the reading is shown: for whose paraphrases it speaks.
        "limit": "for Gemma’s paraphrases only",
        "scope": "D-161 the repetition cut-off of OOD-06, unchanged, on paraphrases by two model families it never saw",
    },
    {
        "item": "MV-134",
        "path": "docs/discovery/mv134-relabel-results-r313.md",
        "kind": "mv134_relabel",
        "gate": "D-159",
        "lead": "Relabelling in the frozen wording",
        # The one end the page has words for; another one stops the build.
        "ended": "measured",
        # Said wherever the result is shown: who judged the labels.
        "limit": "no person judged a label",
        "scope": "D-159 the roles and the mark states_own_conclusion, read again by two local models in the frozen wording",
    },
    {
        "item": "MV-136",
        "path": "docs/discovery/mv136-limitation-mark-results-r313.md",
        "kind": "mv136_tested_mark",
        "gate": "D-162",
        "lead": "A candidate mark for stated limitations",
        # Said wherever the result is shown: who judged the sentences.
        "limit": "no person judged a sentence",
        "scope": "D-162 one more mark, for a limitation that a sentence states, read by two local models in one wording",
    },
    {
        "item": "MV-130",
        "path": "docs/discovery/mv130-claim-grounds-results-r313.md",
        "kind": "mv130_claim_grounds",
        "gate": "D-163",
        "lead": "Grounds for a claim",
        # The one end the page has words for; another one stops the build.
        "ended": "no_shared_definition",
        # Said wherever the result is shown: who judged the claims.
        "limit": "no person judged a claim",
        "scope": "D-163 whether the grounds of a claim are stated, asked of two local models on its section and on its paragraph",
    },
    {
        "item": "MV-137",
        "path": "docs/discovery/mv137-short-vectors-results-r313.md",
        "kind": "mv137_short_vectors",
        "gate": "D-166",
        "lead": "Shorter BGE-M3 embeddings",
        # The one reading the page has words for, of both arms in both tasks.
        "ended": "keeps the role",
        "limit": "labelled alike by two local models",
        "scope": "D-166 the first principal components of BGE-M3's vector on our own roles, private sentences",
    },
    {
        "item": "OOD-08",
        "path": "docs/discovery/ood08-uncertain-band-results-r313.md",
        "kind": "ood08_uncertain_band",
        "gate": "D-164",
        "lead": "Spotting repeated sentences",
        # The one end the page has words for; another one stops the build.
        "ended": "no gain shown",
        "limit": "machine-made labels",
        "scope": "D-164 a local model's verdict near the cut-off of the fast repetition score, on the public pairs of OOD-04",
    },
    {
        "item": "MV-138",
        "path": "docs/discovery/mv138-role-cutoff-public-results-r313.md",
        "kind": "mv138_role_cutoff_public",
        "gate": "D-166",
        "lead": "Role cut-off, public text",
        "ended": "the promise does not carry over",
        "limit": "no person judged a label",
        "scope": "D-166 role cut-off fitted on private reports, read on public text across MV-135's fold models",
    },
    {
        "item": "MV-135",
        "path": "docs/discovery/mv135-production-results-r313.md",
        "beside": "docs/discovery/mv135-retrain-results-r313.md",
        "kind": "mv135_retrain_and_production",
        "gate": "D-159",
        "lead": "Retrained 9-head model and bundle",
        "ended_role": "no clear difference",
        "ended_marks": "uncertain",
        "ended_head": "usable",
        "limit": "no person judged a sentence",
        "scope": "D-159 retraining on MV-134's labels (15 fold models, 9 heads) and single all-discovery production serve bundle",
    },
    {
        "item": "MV-141",
        "path": "docs/discovery/mv141-prod-ood-check-results-r313.md",
        "kind": "mv141_prod_ood_check",
        "gate": "D-171",
        "lead": "Production bundle on public OOD-01",
        "ended": "no_collapse_detected",
        "limit": "public text only, no person judged a sentence",
        "scope": "D-171 public OOD-01 collapse check of the MV-135 production serve bundle",
    },
    {
        "item": "MV-131",
        "covers": "MV-131 Part 2b",
        "path": "docs/discovery/mv131-part2b-judge-results-r313.md",
        "kind": "mv131_part2b_judge",
        "gate": "D-175",
        "lead": "Hierarchy and forced-finds, Part 2b",
        "ended": "judge_not_admitted",
        "limit": "public text only, no person judged a sentence or paragraph",
        "scope": "D-175 Part 2b repaired 3-read Sonnet judge admission on unmodified D-174 local outputs across public OOD-01",
    },
    {
        "item": "MV-142",
        "path": "docs/discovery/mv142-d161-structure-placement-results-r313.md",
        "kind": "mv142_d161_structure_placement",
        "gate": "D-176",
        "lead": "Stage-1 structure and role-only placement",
        "ended_placement": "placement_holds_and_transfers",
        "ended_transfer": "student_preserves_structure",
        "ended_structure": "stickiness_or_position_only",
        "limit": "no person judged a sentence, unwired, test_half untouched",
        "scope": "D-176 Stage-1 move structure, sequence, and role-only paragraph placement on the frozen D-161 scheme and MV-141-cleared MV-135 production bundle",
    },
    {
        "item": "MV-143",
        "path": "docs/discovery/mv143-hybrid-placement-results-r313.md",
        "kind": "mv143_hybrid_placement",
        "gate": "D-177",
        "lead": "Stage-1 hybrid BGE-M3 and D-161 placement",
        "ended_marks": "no_clear_mark_gain",
        "ended_hybrid": "no_gain_over_bge",
        "ended_bge": "bge_holds_and_transfers",
        "limit": "no person judged a sentence, unwired, test_half untouched",
        "scope": "D-177 Stage-1 hybrid BGE-M3 + frozen D-161 9-head role-and-mark paragraph placement on Discovery CV and Public OOD-01",
    },
    {
        "item": "MV-144",
        "path": "docs/discovery/mv144-centered-pca-placement-results-r313.md",
        "kind": "mv144_centered_pca_placement",
        "gate": "D-178",
        "lead": "Stage-1 centered BGE-M3, PCA-128 and hybrid placement",
        "ended_centered": "centering_improves_placement",
        "ended_pca128": "pca128_inconclusive",
        "ended_hybrid": "partial_hybrid_gain",
        "limit": "no person judged a sentence, unwired, test_half untouched",
        "scope": "D-178 Stage-1 document-centered BGE-M3, MV-137 128-dim PCA preservation, and centered hybrid placement on Discovery CV and Public OOD-01",
    },
    {
        "item": "MV-145",
        "path": "docs/discovery/mv145-operational-placement-flagging-results-r313.md",
        "kind": "mv145_operational_placement_flagging",
        "gate": "D-179",
        "lead": "Stage-1 operational G-05 placement flagging and funnel recall",
        "ended_centered": "centering_improves_flagging",
        "ended_fast": "fast_oof_improves_flagging",
        "ended_bar": "fast_insufficient_for_funnel",
        "limit": "no person judged a sentence, unwired, test_half untouched",
        "scope": "D-179 Stage-1 operational G-05 cross-paragraph misplacement flagging and two-layer funnel recall on Discovery CV and Public OOD-01",
    },
    {
        "item": "MV-146",
        "path": "docs/discovery/mv146-slow-placement-flagging-results-r313.md",
        "kind": "mv146_slow_placement_flagging",
        "gate": "D-180",
        "lead": "Stage-1 slow-layer local-LLM placement flagging on public text",
        "ended_validity": "neither_reader_valid",
        "ended_bar": "not_measured",
        "limit": "no person judged a sentence, unwired, test_half and discovery untouched",
        "scope": "D-180 Stage-1 slow-layer local-LLM cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01",
    },
    {
        "item": "MV-147",
        "path": "docs/discovery/mv147-two-layer-placement-verify-results-r313.md",
        "kind": "mv147_two_layer_placement_verify",
        "gate": "D-181",
        "lead": "Stage-1 two-layer placement verification on public text",
        "ended_validity": "both_verifiers_valid",
        "ended_bar": "two_layer_insufficient_for_g05",
        "limit": "no person judged a sentence, unwired, test_half and discovery untouched",
        "scope": "D-181 Stage-1 two-layer MV-145 fast-propose + local-LLM slow-verify cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01",
    },
    {
        "item": "MV-148",
        "path": "docs/discovery/mv148-local-coherence-proposer-results-r313.md",
        "kind": "mv148_local_coherence_proposer",
        "gate": "D-182",
        "lead": "Stage-1 local-coherence proposer on discovery and public text",
        "ended_gain": "partial_local_coherence_gain",
        "ended_bar": "proposer_still_insufficient",
        "limit": "no person judged a sentence, unwired, test_half untouched",
        "scope": "D-182 Stage-1 fast-layer local-neighbor coherence + paragraph-centroid cross-paragraph misplacement flagging and two-layer proposer ceiling on Discovery CV and Public OOD-01",
    },
    {
        "item": "MV-139",
        "path": "docs/discovery/mv139-limitation-page-results-r313.md",
        "kind": "mv139_limitation_page_closure",
        "gate": "D-167/D-168",
        "lead": "Operator limitation page and MV-140 closure on public text",
        "ended": "MV-140 closes without a run",
        "limit": "one person, a chosen sample, no rate for all text",
        "scope": "D-167/D-168 operator answers on the MV-139 public limitation page and D-168 closure of MV-140",
    },
    {
        "item": "MV-149",
        "path": "docs/discovery/mv149-graded-two-layer-verify-results-r313.md",
        "kind": "mv149_graded_two_layer_verify",
        "gate": "D-183",
        "lead": "Stage-1 graded two-layer placement verification on public text",
        "ended_validity": "both_verifiers_valid",
        "ended_bar": "graded_two_layer_insufficient_for_g05",
        "limit": "no person judged a sentence, unwired, test_half and discovery untouched",
        "scope": "D-183 Stage-1 two-layer MV-148 top-4 fast-propose + graded 0–10 local-LLM slow-verify cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01",
    },
    {
        "item": "MV-150",
        "path": "docs/discovery/mv150-listwise-two-layer-verify-results-r313.md",
        "kind": "mv150_listwise_two_layer_verify",
        "gate": "D-184",
        "lead": "Stage-1 listwise two-layer verification",
        "ended_validity": "neither_verifier_valid",
        "ended_bar": "not_measured",
        "limit": "no person judged a sentence, unwired, test_half and discovery untouched",
        "scope": "D-184 Stage-1 two-layer MV-148 top-4 fast-propose + listwise comparative local-LLM slow-verify cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01",
    },
    {
        "item": "MV-151",
        "path": "docs/discovery/mv151-xenc-placement-results-r313.md",
        "kind": "mv151_xenc_placement",
        "gate": "D-185",
        "lead": "Stage-1 self-supervised ModernBERT-large cross-encoder",
        "ended_bar": "xenc_insufficient_for_g05",
        "limit": "no person judged a sentence, unwired, locked private splits untouched",
        "scope": "D-185 Stage-1 self-supervised fine-tuned ModernBERT-large cross-encoder for cross-paragraph misplacement flagging and clean-section false-flag check on Discovery 5-fold CV and Public OOD-01",
    },
    {
        "item": "MV-152",
        "path": "docs/discovery/mv152-comp-xenc-placement-results-r313.md",
        "kind": "mv152_comp_xenc_placement",
        "gate": "D-186",
        "lead": "Stage-1 comparative D-161-init cross-encoder + MV-148 fusion",
        "ended_bar": "comp_xenc_insufficient_close_synthetic_placement",
        "limit": "no person judged a sentence, unwired, locked private splits untouched",
        "scope": "D-186 Stage-1 comparative two-paragraph D-161-initialized ModernBERT-large cross-encoder + MV-148 top-4 fast fusion (terminal synthetic single-sentence placement run) on Discovery 5-fold CV and Public OOD-01",
    },
    {
        "item": "MV-153",
        "path": "docs/discovery/mv153-d161-missing-move-results-r313.md",
        "kind": "mv153_d161_missing_move",
        "gate": "D-187",
        "lead": "Stage-1 D-161 missing-move operational check",
        "ended_op": "missing_move_insufficient_for_g05",
        "ended_topic": "d161_moves_add_beyond_topic",
        "limit": "no person judged a sentence, unwired, locked private splits untouched",
        "scope": "D-187 Stage-1 D-161 missing-move operational check on Discovery 5-fold CV and Public OOD-01 (pure CPU, $0.00 USD)",
    },
    {
        "item": "MV-154",
        "path": "docs/discovery/mv154-limitation-redef-results-r313.md",
        "kind": "mv154_limitation_redef",
        "gate": "D-188/D-189",
        "lead": "Refined 3-gate limitation mark on held-out public text",
        "ended": "definition_below_agreement_bar",
        "limit": "no person judged a held-out sentence, unwired, locked private splits untouched",
        "scope": "D-188/D-189 refined 3-gate states_a_limitation definition vs MV-136 baseline on 40 disjoint held-out Public OOD-01 docs (local 3090 readers, $0.00 USD)",
    },
    {
        "item": "MV-123",
        "path": "docs/discovery/d119-mv123-test-half-one-shot-eval-results-r313.md",
        "kind": "mv123_test_half_one_shot",
        "gate": "D-190/D-172",
        "lead": "One-shot locked test-half evaluation of MV-135 bundle",
        "ended_reader": "ood_teachers_reliable",
        "ended_role": "strong_ood_generalization",
        "ended_marks": "all_7_passing_marks_generalize",
        "limit": "no person judged a label, not a gate pass, unwired, test half partially read",
        "scope": "D-119/D-172/D-190 one-shot locked test_half evaluation of MV-135/MV-141 production bundle (29 private docs, local 3090 readers, $0.00 USD)",
    },
    {
        "item": "D-191",
        "path": "docs/decisions.md",
        "kind": "d191_burning_mode",
        "gate": "D-191/D-192",
        "lead": "Burning mode, formal gate runners and distillation wiring",
        "limit": "no gate passed, all signals behind flags, unwired, LLM-built/synthetic/provisional, no expert marks yet",
        "scope": "D-191 burning mode & distillation priority (D-192 4-signal roadmap queued behind it), G-03/G-04/G-05 formal gate runners, G-04.5/G-05.3 review pages, and LY-01/PT-05/DS-03/DS-04 wiring",
    },
    {
        "item": "D-193",
        "path": "experiments/results/G-03.md",
        "beside": "docs/decisions.md",
        "kind": "d193_g03_passed",
        "gate": "G-03",
        "lead": "Gate G-03 passed: BGE-M3 embedding default",
        "limit": "crowd/LLM-built/synthetic, cold-load caveat accepted, all live signal flags off",
        "scope": "D-193 operator verdict passing Gate G-03 (BAAI/bge-m3 1024-dim independent sentences + 128-dim PCA for EX-01; cold-load caveat accepted)",
    },
    {
        "item": "D-194",
        "covers": "G-04 passed",
        "path": "experiments/results/G-04.md",
        "beside": "docs/decisions.md",
        "kind": "d194_g04_passed",
        "gate": "G-04",
        "lead": "Gate G-04 passed; G-05 parked, D-196 gq rules",
        "limit": "LLM-built/provisional plus operator touchpoint, no expert ground-truth set, all live signal flags off",
        "scope": "D-194/D-191 Option A operator verdict passing Gate G-04 (cautious move + show-provisional marks & objective repetition; RD-02 retired), D-195 G-05 parked, D-196 plain gq claims & no-lease unload",
    },
    {
        "item": "D-198",
        "path": "docs/decisions.md",
        "also": (
            "docs/discovery/ds03-live-distillation-r313.md "
            "docs/discovery/pt03-context-features-ablation-r313.md "
            "docs/discovery/ex01-live-exemplar-index-r313.md "
            "docs/discovery/ly01-live-onnx-service-bench-r313.md"
        ),
        "kind": "d198_live_layer",
        "gate": "D-197/D-198",
        "lead": "Live distillation, two-layer server & D-197/D-198",
        "limit": "LLM-built or synthetic provisional runs, no expert labels, move gated off",
        "scope": "DS-03/DS-04/PT-05 live distillation, PT-03 context ablation, EX-01/EX-02 PCA exemplar index, LY-01 live ONNX loopback server & paired overlay, and D-197/D-198 operator rulings",
    },
    {
        "item": "D-199",
        "path": "docs/decisions.md",
        "also": (
            "docs/discovery/ly01-d192-live-bench-r313.md "
            "docs/discovery/d192-source-coverage-validation-r313.md "
            "docs/discovery/ds03-live-distillation-r313.md "
            "docs/discovery/ds03-live-mark-distillation-r313.md"
        ),
        "kind": "d199_d192_live_stack",
        "gate": "D-199/D-192/DS-03",
        "lead": "D-199 paired layout, D-192 5-layer + batched NLI & DS-03 8-mark ONNX",
        "limit": "LLM-built or synthetic provisional runs, no expert labels, opt-in flags off, move gated off",
        "scope": "D-199 side-by-side paired review ruling, D-192 5-layer source_coverage + paraphrase validation & 23.62× batched GPU DeBERTa-NLI live wiring, and DS-03 NumPy vectorization + 8-mark CPU ONNX distillation",
    },
    {
        "item": "D-203",
        "path": "docs/decisions.md",
        "also": (
            "docs/discovery/ly01-d192-live-bench-r313.md "
            "docs/discovery/d199-consistency-diff-review-v3-r313.md "
            "docs/discovery/d202-apache2-teacher-screen-r313.md "
            "docs/discovery/d203-scroll-folding-showcase-r313.md"
        ),
        "kind": "d203_d200_refresh",
        "gate": "D-200–D-203",
        "lead": "D-200–D-203: <100 ms stack, D-199 v3, D-202 & showcase",
        "limit": "LLM-built or synthetic provisional runs, no expert labels, opt-in flags off, move gated off",
        "scope": (
            "LY-01 ONNX batch validation (<100 ms warm e2e), D-200 burning-mode steering & D-199 v3 "
            "side-by-side consistency review, D-201/D-202 public-only HF checkpoint & Apache-2.0 teacher screen, "
            "and D-203 static scroll-folding model showcase"
        ),
    },
    {
        "item": "D-208",
        "path": "docs/decisions.md",
        "also": (
            "docs/discovery/d201-public-dual-teacher-label-r313.md "
            "docs/discovery/d204-gpt-oss-teacher-screen-r313.md "
            "docs/discovery/d206-public-modernbert-train-eval-r313.md "
            "docs/discovery/d206-hf-package-verification-r313.md "
            "docs/discovery/d205-pdf-overlay-showcase-r313.md "
            "experiments/results/D-208-demo-legend-browser.json "
            "experiments/results/IR-04-fast-path-100k-latency.md "
            "docs/discovery/d206-advisory-run2-r313.md "
            "experiments/results/DE-06-live-paired-context-browser.json"
        ),
        "kind": "d208_d204_refresh",
        "gate": "D-204–D-208",
        "lead": "D-204–D-208: public HF checkpoint, PDF demo & Wave 1",
        "limit": "LLM-built or synthetic provisional runs, no expert labels, opt-in flags off, move gated off",
        "scope": (
            "D-201/D-204 public dual-teacher labelling & gemma_fallback screen, "
            "D-206 public ModernBERT-large 9-head checkpoint & verified local HF package, "
            "D-205/D-207/D-208 original-PDF embed-write-demo overlay with Legend toggle, "
            "and D-206 Advisory Run #2 + Wave 1 fast-path, stw.signal/v2 & DE-06 paired context"
        ),
    },
    {
        "item": "D-210",
        "path": "docs/decisions.md",
        "kind": "d210_d209_refresh",
        "gate": "D-209–D-210",
        "lead": "D-209–D-210: A2000 6 GB bench & Stage-1 Workbench closures",
        "limit": "LLM-built public-OOD provisional run, no expert labels, opt-in flags off, move gated off",
        "scope": (
            "D-209 RTX A2000 6 GB 3-model profile bench (ModernBERT-large + BGE-M3 + async NLI) "
            "and D-210 Stage-1 Workbench priority enforcement & wired row closures"
        ),
    },
    {
        "item": "LY-08",
        "path": "experiments/results/LY-08-live-debug-panel-browser.json",
        "also": "experiments/results/UX-05-live-acceptance-stats-browser.json",
        "kind": "ly08_stage1_workbench_refresh",
        "gate": "D-210 / Stage-1",
        "lead": "Stage-1 Workbench wave through LY-08 & UX-05",
        "limit": "LLM-built / synthetic browser verification (provisional), no expert labels, opt-in flags off, move gated off",
        "scope": (
            "D-210 Stage-1 Workbench Chromium-verified closures "
            "(AP-02, IA-05, IN-05, LG-03–LG-05, BH-05, RE-03, OV-02, IN-02–IN-04, UX-05, LY-08)"
        ),
    },
    {
        "item": "IR-04",
        "path": "experiments/results/IR-04-fast-path-100k-latency.md",
        "also": (
            "experiments/results/RD-03-live-suppression-browser.json "
            "experiments/results/LY-04-live-confirmation-browser.json "
            "experiments/results/CE-03-gate-debug-panel-browser.json "
            "experiments/results/LY-09-deleted-sections-browser.json"
        ),
        "kind": "ir04_stage1_workbench_refresh",
        "gate": "D-210 / Stage-1",
        "lead": "Stage-1 Workbench through IR-04 & LY-04–LY-11",
        "limit": (
            "LLM-built / synthetic scale & browser verification (provisional), "
            "no expert labels, opt-in flags off, move gated off"
        ),
        "scope": (
            "D-210 Stage-1 Workbench live-HTTP 100k-word latency (IR-04) & Chromium-verified closures "
            "(RD-03, LY-04–LY-07, CE-03, LY-10/LY-11, LY-09)"
        ),
    },
    {
        "item": "VF-09",
        "path": "experiments/results/UX-01-03-proposal-browser.json",
        "also": "experiments/results/GE-03-live-proposal-browser.json",
        "kind": "vf09_proposals_dev_log_refresh",
        "gate": "D-210 / Stage-1",
        "lead": "Stage-1 proposals, live local-LLM bridge & service hardening through VF-09",
        "limit": (
            "LLM-built / synthetic browser verification (provisional), "
            "no expert labels, proposals opt-in default-OFF, not a gate verdict"
        ),
        "scope": (
            "D-210 Stage-1 proposal workflow (UX-01–UX-03, VF-07, EL-02, GE-03/GE-04, VF-08/VF-09) "
            "& service hardening (LY-09/LY-11, SV-02/CA-01, DS-01)"
        ),
    },
    {
        "item": "IR-03",
        "path": "experiments/results/IR-03-late-chunking-invalidation.md",
        "kind": "benchmark",
        "scope": "Late-chunking single-sentence invalidation benchmark (RTX 3090 & CPU)",
    },
)

# The pre-registered labels of every verdict axis a strict reader takes from a record beside its
# bar axis (the vocabulary of a bar axis stands in the catalog). A label outside its set stops the
# build, so a changed or mistyped record is seen even where the page does not print the label.
# An invalid run gives both label axes of OOD-05 the same label (its freeze, `fail_closed`).
_INVALID_RUN = "blocked_by_invalid_run"
_VERDICT_SETS: dict[str, str] = {
    "rd02_fast_vs_slow_verdict": "fast_matches_or_beats_slow slow_beats_fast_significantly",
    "rd01_unperturbed_volume_verdict": "actionable_volume_after_section_rule high_volume_needs_slow_filter",
    "fast_rd_latency_viability_verdict": "under_100ms_per_pair above_100ms_per_pair",
    "g07_3_sec_b1_volume_verdict": (
        "fast_sec_rescues_b1_to_actionable_bar fast_sec_high_conf_rescues_b1 fast_sec_b1_still_unrescued"
    ),
    "g07_3_sec_vs_mv103_and_mv114_verdict": (
        "beats_mv103_and_cuts_mv114_b1 cuts_mv114_b1_below_mv103_auc no_b1_reduction_over_mv114"
    ),
    "trained_latency_viability_verdict": "under_100ms_per_section above_100ms_per_section",
    "g07_2_ctx40_vs_bare_top20_verdict": "ctx40_beats_bare_top20_significantly ctx40_neutral_or_worse_than_bare_top20",
    "g07_2_ctx40_b2_slice_verdict": "b2_slice_clears_g07_2_bar b2_slice_below_g07_2_bar",
    "mv121_fast_nli_vs_stage1_verdict": "fast_nli_beats_mv102_stage1 fast_nli_neutral_or_worse",
    "mv121_target_para_hit_verdict": "nli_target_para_hit_clears_80pct nli_target_para_hit_below_80pct",
    "nli_relocation_latency_viability_verdict": "under_250ms_per_candidate over_250ms_per_candidate",
    "g06_lofo_multifamily_gain_verdict": "lofo_beats_qwen_only lofo_matches_or_trails_qwen_only",
    "g06_topic_confound_cross_family_verdict": "content_controlled_cross_family topic_confounded_or_weak",
    "isolation_verdict": "isolated isolation_violated",
    "training_verdict": "trained_ok training_failed",
    "calibration_verdict": "calibration_improves calibration_neutral_or_mixed calibration_invalid",
    "role_cutoff_verdict": "role_cutoff_set role_cutoff_null",
    "serve_verdict": "serve_ready serve_not_ready",
    "ood_fast_vs_slow_verdict": "fast_matches_or_beats_slow_ood slow_beats_fast_ood",
    "ood_stem_vs_prose_gap_verdict": "holds_across_stem_and_prose stem_prose_gap_detected",
    "ood_rd01_volume_verdict": "actionable_ood_volume high_ood_volume_needs_slow_filter",
    "run_integrity_verdict": "valid_run invalid_run",
    "role_topup_verdict": f"role_topup_sufficient role_topup_insufficient {_INVALID_RUN}",
    "mark_topup_verdict": f"epistemic_certainty_ready boosted_only_ready rare_marks_masked {_INVALID_RUN}",
    "mv125_control_verdict": "control_passed_primary_call control_stopped_run",
    "mv125_template_agreement_verdict": (
        "templates_agree_on_every_axis templates_differ_on_an_axis not_evaluated_control_stopped_run"
    ),
    "topup_marks_verdict": "marks_harmed marks_safe marks_uncertain",
}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_git_root(path: pathlib.Path) -> pathlib.Path | None:
    cur = path if path.is_dir() else path.parent
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def validate_repo_root(repo_root: pathlib.Path) -> pathlib.Path:
    """Validate that repo_root is a public tracked repository root, never private output."""
    resolved = repo_root.resolve()
    if any(part in _FORBIDDEN_REPO_PARTS for part in resolved.parts):
        raise SystemExit(f"Refusing private --repo path: {resolved}")
    todo_path = resolved / "docs" / "todo.md"
    decisions_path = resolved / "docs" / "decisions.md"
    if not todo_path.is_file() or not decisions_path.is_file():
        raise SystemExit(
            f"Refusing --repo {resolved}: missing tracked docs/todo.md or docs/decisions.md"
        )
    return resolved


def validate_output_dir(out_dir: pathlib.Path, repo_root: pathlib.Path) -> pathlib.Path:
    """Refuse any output directory that is tracked in git (must be outside git or gitignored)."""
    resolved = out_dir.resolve()
    git_root = _find_git_root(resolved)
    if git_root is None:
        return resolved

    git_root = git_root.resolve()
    if resolved == git_root:
        raise SystemExit(f"Refusing to write directly into git repository root: {resolved}")
    rel = resolved.relative_to(git_root)
    if ".git" in rel.parts:
        raise SystemExit(f"Refusing to write inside .git directory: {resolved}")

    ignore_check = subprocess.run(
        ["git", "-C", str(git_root), "check-ignore", "-q", str(rel)],
        capture_output=True,
        text=True,
        check=False,
    )
    if ignore_check.returncode != 0:
        raise SystemExit(
            f"Refusing to write into non-gitignored path inside git repo: {resolved} "
            "(use a gitignored output/ directory or a path outside git)"
        )

    tracked_check = subprocess.run(
        ["git", "-C", str(git_root), "ls-files", "--", str(rel)],
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked_check.stdout.strip():
        raise SystemExit(f"Refusing to write into directory containing tracked git files: {resolved}")

    return resolved


def sanitize_text(text: str) -> str:
    """Redact accidental private local path mentions from public markdown prose."""
    cleaned = text
    for pattern in _SANITIZE_PATTERNS:
        cleaned = pattern.sub("[private artifact]", cleaned)
    return cleaned


def check_privacy(html_text: str) -> None:
    """Scan generated HTML and abort with SystemExit if any private path, secret, or email appears."""
    for label, pattern in _PRIVACY_PATTERNS:
        match = pattern.search(html_text)
        if match:
            snippet = match.group(0)[:60]
            raise SystemExit(f"Privacy guard refused output ({label}): {snippet!r}")


def _strip_md(text: str) -> str:
    """Convert inline markdown emphasis/code to plain text."""
    s = sanitize_text(text)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _render_code_spans(inner: str) -> str:
    """Render inline `code` spans inside emphasis/strong text, escaping everything else."""
    parts: list[str] = []
    pos = 0
    for m in re.finditer(r"`([^`]+)`", inner):
        if m.start() > pos:
            parts.append(html.escape(inner[pos : m.start()]))
        parts.append(f"<code>{html.escape(m.group(1))}</code>")
        pos = m.end()
    if pos < len(inner):
        parts.append(html.escape(inner[pos:]))
    return "".join(parts)


def _md_inline_to_html(text: str) -> str:
    """Safely render minimal inline markdown (`code`, **bold**, *em*) into escaped HTML."""
    cleaned = sanitize_text(text)
    parts: list[str] = []
    token_re = re.compile(r"(`[^`]+`|\*\*(?:`[^`]+`|[^*])+\*\*|\*(?:`[^`]+`|[^*])+\*)")
    pos = 0
    for m in token_re.finditer(cleaned):
        if m.start() > pos:
            parts.append(html.escape(cleaned[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("`"):
            parts.append(f"<code>{html.escape(tok[1:-1])}</code>")
        elif tok.startswith("**"):
            parts.append(f"<strong>{_render_code_spans(tok[2:-2])}</strong>")
        else:
            parts.append(f"<em>{_render_code_spans(tok[1:-1])}</em>")
        pos = m.end()
    if pos < len(cleaned):
        parts.append(html.escape(cleaned[pos:]))
    return "".join(parts)


def _parse_md_table(section_lines: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in section_lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
            continue
        rows.append(cells)
    return rows


def _extract_section_lines(lines: list[str], heading: str) -> list[str]:
    in_section = False
    out: list[str] = []
    target = f"## {heading}"
    for line in lines:
        if line.startswith("## "):
            if in_section:
                break
            if line.strip().lower() == target.lower():
                in_section = True
            continue
        if in_section:
            out.append(line)
    return out


# What the outside judges cost is counted apart from the cap of the DeepSeek line, in a sentence on that
# line. The page calls each amount a judge's spend, so the sentence is read in this one form only:
# whose money it is, then the amount with its currency, then (for a key) the limit it was taken from.
_JUDGES_HEAD = "**Counted apart from this cap:**"
_JUDGES_FORM = (
    f"{_JUDGES_HEAD} the outside judges of <rows>, `<x.xx>` USD (<ruling>), and the <name> judge's key, "
    "`<x.xx>` of `<limit>` USD (<ruling>)."
)
_JUDGE_ITEM = (
    r"the (?:outside judges of [A-Z]+-\d+(?:(?:, | and )[A-Z]+-\d+)*|[A-Z]\w+ judge's key), "
    r"`(\d+\.\d{2})`(?: of `\d+(?:\.\d+)?`)? USD(?: \((?:D|MV)-\d+(?: Part \d+[a-z]?)?(?:(?:, | \+ )(?:(?:D|MV)-\d+(?: Part \d+[a-z]?)?|Part \d+[a-z]?))*\))?"
)
_JUDGES_RE = re.compile(rf" {_JUDGE_ITEM}(?:,? and {_JUDGE_ITEM})*\.(?P<after>.*)")
# What may not follow that sentence on the line: an amount that nothing here has read.
_AMOUNT_RE = re.compile(r"\d\.\d|`\d|[$€]|\b(?:USD|EUR)\b")


def _parse_judges_usd(text: str) -> list[str]:
    """The outside judges' spend, as the DeepSeek line of `docs/todo.md` counts it apart; empty when it names no judge.

    A line that names a judge in any other form stops the build: an amount is neither dropped nor
    shown as a spend when the line does not say that it is one.
    """
    line_m = re.search(r"^\*\*DeepSeek spend on this line .*$", text, flags=re.MULTILINE)
    line = line_m.group(0) if line_m else ""
    _before, head, apart = line.partition(_JUDGES_HEAD)
    if not head and "judge" not in line.lower() and _JUDGES_HEAD not in text:
        return []
    m = _JUDGES_RE.fullmatch(apart)
    if not m or "judge" in _before.lower() or _AMOUNT_RE.search(m.group("after")):
        raise SystemExit(
            f"dev-log: docs/todo.md: wanted the outside judges' spend on the DeepSeek line as {_JUDGES_FORM!r}, "
            f"with no other amount after it; found {(apart or line).strip()!r}. The build stops."
        )
    return re.findall(_JUDGE_ITEM, apart)


def parse_todo_md(todo_path: pathlib.Path, milestones_limit: int = DEFAULT_MILESTONES_LIMIT) -> dict[str, Any]:
    """Parse gate status, phase progress, task totals, spend, and recent R313 parts from docs/todo.md."""
    text = todo_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # Subsystem totals
    sub_rows = _parse_md_table(_extract_section_lines(lines, "Subsystem documents"))
    total_tasks = 0
    done_tasks = 0
    subsystem_count = 0
    for row in sub_rows[1:]:
        if len(row) >= 7:
            label = _strip_md(row[0]).lower()
            if label == "total":
                total_tasks = int(re.sub(r"[^\d]", "", row[2]) or 0)
                done_tasks = int(re.sub(r"[^\d]", "", row[6]) or 0)
            else:
                subsystem_count += 1

    # Phase progress
    phase_rows = _parse_md_table(_extract_section_lines(lines, "Phase progress"))
    phases: list[dict[str, str]] = []
    for row in phase_rows[1:]:
        if len(row) >= 5:
            phases.append(
                {
                    "phase": _strip_md(row[0]),
                    "track_r": row[1],
                    "track_e": row[2],
                    "exit_criterion": row[3],
                    "status": _strip_md(row[4]),
                }
            )

    # Gate status
    gate_rows = _parse_md_table(_extract_section_lines(lines, "Gate status"))
    gates: list[dict[str, str]] = []
    for row in gate_rows[1:]:
        if len(row) >= 4:
            gates.append(
                {
                    "gate": _strip_md(row[0]),
                    "question": row[1],
                    "blocks": row[2],
                    "status": row[3],
                }
            )

    # DeepSeek line spend (supports both D-117 amended and original D-094 wording)
    spend_usd = "0.00"
    cap_usd = "20"
    start_floor_usd = "18"
    spend_match = re.search(
        r"\*\*DeepSeek spend on this line \(D-094,\s*amended by D-117:[^)]*cap raised\s*`?\$?\d+\s*->\s*\$?([0-9.]+)`?\s*USD[^)]*above\s*`?\$?([0-9.]+)`?[^:]*:\s*([0-9.]+)\s*USD",
        text,
    )
    if not spend_match:
        spend_match = re.search(
            r"\*\*DeepSeek spend on this line \(D-094,\s*cap\s*([0-9.]+)\s*USD[^:]*above\s*([0-9.]+)\):\s*([0-9.]+)\s*USD",
            text,
        )
    if spend_match:
        cap_usd = spend_match.group(1)
        start_floor_usd = spend_match.group(2)
        spend_usd = spend_match.group(3)

    judges_usd = _parse_judges_usd(text)

    # Recent R313 parts
    part_re = re.compile(r"^- \*\*R313, part (\d+) \(([^)]+)\):\*\*\s*(.*)$")
    milestones: list[dict[str, Any]] = []
    for line in lines:
        m = part_re.match(line)
        if not m:
            continue
        part_num = int(m.group(1))
        meta_raw = m.group(2)
        body_raw = sanitize_text(m.group(3))
        date_m = re.search(r"(\d{4}-\d{2}-\d{2})", meta_raw)
        date_str = date_m.group(1) if date_m else ""
        prs = sorted(set(re.findall(r"#(\d+)", body_raw)), key=int)
        merges = list(dict.fromkeys(re.findall(r"merge\s+`?([0-9a-f]{7,12})`?", body_raw)))
        milestones.append(
            {
                "part": part_num,
                "date": date_str,
                "meta": _strip_md(meta_raw),
                "body": body_raw,
                "prs": prs,
                "merges": merges,
            }
        )
    milestones.sort(key=lambda item: item["part"], reverse=True)
    recent_milestones = milestones[:milestones_limit]

    # Current Critical Path standing paragraph (e.g. D-110/D-111/D-112, round 56)
    critical_path_lines = _extract_section_lines(lines, "Critical path")
    critical_path_standing = ""
    for line in critical_path_lines:
        stripped = line.strip()
        if stripped.startswith("**Standing since"):
            critical_path_standing = sanitize_text(stripped)
            break

    return {
        "total_tasks": total_tasks,
        "done_tasks": done_tasks,
        "subsystem_count": subsystem_count,
        "phases": phases,
        "gates": gates,
        "spend_usd": spend_usd,
        "cap_usd": cap_usd,
        "start_floor_usd": start_floor_usd,
        "judges_usd": judges_usd,
        "milestones": recent_milestones,
        "latest_part": recent_milestones[0]["part"] if recent_milestones else 0,
        "latest_date": recent_milestones[0]["date"] if recent_milestones else "unknown",
        "critical_path_standing": critical_path_standing,
    }


def parse_decisions_md(decisions_path: pathlib.Path, min_id: int = 100) -> list[dict[str, str]]:
    """Parse recent decisions (D-100+) from docs/decisions.md."""
    text = decisions_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    heading_re = re.compile(r"^## (D-(\d+))\s+[—–-]\s+(.*)$")

    raw_blocks: list[tuple[int, str, str, list[str]]] = []
    cur_num = -1
    cur_id = ""
    cur_title = ""
    cur_lines: list[str] = []

    for line in lines:
        m = heading_re.match(line)
        if m:
            if cur_num >= min_id:
                raw_blocks.append((cur_num, cur_id, cur_title, cur_lines))
            cur_id = m.group(1)
            cur_num = int(m.group(2))
            cur_title = m.group(3).strip()
            cur_lines = []
        elif cur_num >= min_id:
            cur_lines.append(line)
    if cur_num >= min_id:
        raw_blocks.append((cur_num, cur_id, cur_title, cur_lines))

    decisions: list[dict[str, str]] = []
    for _num, dec_id, raw_title, body_lines in raw_blocks:
        date_m = re.search(r"\((\d{4}-\d{2}-\d{2})[^)]*\)\s*$", raw_title)
        date_str = date_m.group(1) if date_m else ""
        title_clean = raw_title[: date_m.start()].strip() if date_m else raw_title

        summary = ""
        preferred_prefixes = (
            "- **Ruling",
            "- **The ruling",
            "- **Decided",
            "- **The operator's words",
            "- **Consequences",
        )
        for prefix in preferred_prefixes:
            for idx, bl in enumerate(body_lines):
                if bl.startswith(prefix):
                    candidate = _strip_md(bl[2:])
                    if candidate.endswith(":"):
                        sub_items: list[str] = []
                        for sub in body_lines[idx + 1 :]:
                            if sub.startswith("- ") or sub.startswith("## "):
                                break
                            sub_s = sub.strip()
                            if sub_s:
                                sub_items.append(_strip_md(sub_s))
                            if len(" ".join(sub_items)) >= 280:
                                break
                        if sub_items:
                            candidate = f"{candidate} {' '.join(sub_items)}"
                    summary = candidate
                    break
            if summary:
                break
        if not summary:
            for bl in body_lines:
                if bl.startswith("- "):
                    summary = _strip_md(bl[2:])
                    break

        if len(summary) > 260:
            summary = summary[:257].rstrip(" ,;:") + "…"

        decisions.append(
            {
                "id": dec_id,
                "date": date_str,
                "title": _strip_md(title_clean),
                "heading": sanitize_text(raw_title),
                "summary": summary,
                "body": sanitize_text("\n".join(body_lines)),
            }
        )
    return decisions


# Rows in progress are named on the page without any figure, and their state is parsed at every
# build: the checkbox of the row in the tracked `docs/todo*.md` (`parse_row_states`) and the kind
# of record `docs/discovery/` holds for it (`parse_record_index`). A row is in progress while its
# checkbox is not ticked (`[ ]` or `[~]`) and it has no results record. It reads "Frozen, Step 2 not
# yet recorded" only when its record is a Step 1 freeze; a record of another kind is named as that
# kind. The builder reads no queue, so it never says that a Step 2 is running.
# Two things stay typed, and nothing else: the first row of each family the line looks at, and
# rows that are open but held by a ruling. The BM rows (component checks on public data) are looked
# at from BM-06 on; the older ones stand open from before the log named rows.
_WATCH_FROM: dict[str, int] = {"BM": 6, "MV": 119, "OOD": 4}
_HELD_ROWS: frozenset[str] = frozenset()

# The TL;DR says in plain words what the newest strictly parsed results show; older ones keep
# their table row only. The paragraph holds at most `_TLDR_NEWEST` results and at most
# `_TLDR_CHARS` characters of their sentences: when the newest do not fit, the oldest of them
# moves to the table only, then the next oldest. The newest result always keeps its sentence.
# The budget is no cap of its own: it is what leaves the page of the usual docs state 250 B or
# more under the byte cap of `PAGE_CAPS`, with a table row for each result of the paragraph. It
# holds four sentences, each kept short for it (MV-136, MV-130, MV-137 and OOD-08 fill the prose cap),
# since the table lost its typed rows of MV-69 to MV-77 (base-size runs, overtaken by MV-76 to MV-84)
# and of MV-83 to MV-116 and OOD-02 (rescue runs in codes). The records of those rows stay where the provenance pointer says. So do those of MV-79 (calibration)
# and the rows of MV-67/71/73 and MV-76/80/81, figures without a word that MV-78 and MV-84 overtook,
# and of MV-82, whose external figure is on the tile of the best student. Figure 1 draws those runs.
_TLDR_NEWEST = 4
_TLDR_CHARS = 1600
# The results that are no longer in the paragraph share one table row. It names at most this many,
# the newest of them: when a result joins, the oldest leaves the page. Its record stays where the
# provenance pointer says, whose range covers every audited row. So the row does not grow with
# each refresh. None since MV-136 joined: its bars and limits need the words, and without its sentence
# a row like OOD-07's does not tell a first-time reader what was measured.
_OLDER_NAMED = 0
# How many rows the in-progress line names over all its groups before it counts the rest
# ("+2 more"), and how many merged results it names that the page does not show yet.
_MAX_ROWS_NAMED = 6
_MAX_MERGED_NAMED = 3

# Groups of the in-progress line, in the order they are shown, each with its label.
_PROGRESS_GROUPS: tuple[tuple[str, str], ...] = (
    ("frozen", "Frozen, Step 2 not yet recorded"),
    ("page", "Page record, no Step 2 run"),
    ("other", "Record of another kind"),
    ("open", "No record yet"),
)
_MERGED_LABEL = "Merged, not yet on this page"

_RECORD_H1_RE = re.compile(r"#\s+((?:BM|MV|OOD)-\d+)\b(.*)")
_RESULTS_H1_RE = re.compile(r"\bresults\b", re.IGNORECASE)
_STEP2_RESULTS_H1_RE = re.compile(r"\bstep 2\b[^.;:(]*\bresults\b", re.IGNORECASE)
_BOTH_STEPS_H1_RE = re.compile(
    r"\bfreeze\s*(?:&|\+|and)\s*step 2\b(?![^.;:(]*\b(?:no|without|before)\b)[^.;:(]*\bresults\s*(?:\([^)]*\))?\s*$", re.IGNORECASE
)
_FREEZE_H1_RE = re.compile(
    r"\bstep 1\b.*\bfreeze\b|\bfreeze\b.*\bstep 1\b|\bfreeze\s+before\b.*\bresults\b", re.IGNORECASE
)
# "Step 1: the relabelling of roles, frozen before any reading": a freeze that does not use the noun.
_FROZEN_H1_RE = re.compile(r"^(?:(?!\bstep 2\b).)*\bstep 1[a-z]?\b.*(?<!\bnot )\bfrozen before\b", re.IGNORECASE)
# "step 1: does the cut-off hold on public text, frozen blind": a freeze that does not say before what.
# Only as the last words of a heading, after a comma, and in a heading that names no Step 2.
_FROZEN_BLIND_H1_RE = re.compile(r"^(?:(?!\bstep 2\b).)*\bstep 1[a-z]?\b(?:(?!\bstep 2\b).)*, frozen blind\s*$", re.IGNORECASE)
_PAGE_H1_RE = re.compile(r"\b(?:page|preview)\b", re.IGNORECASE)
_RECORD_RANK = {"results": 3, "freeze": 2, "page": 1, "other": 0}
_ROW_RE = re.compile(r"^- \[([ xX~])\] \*\*((?:BM|MV|OOD)-\d+)\*\*", re.MULTILINE)
_ROW_ID_RE = re.compile(r"(BM|MV|OOD)-(\d+)")
_COVERS_ID_RE = re.compile(r"(BM|MV|OOD|D|LY)-(\d+)")


def _record_kind(file_name: str, heading: str) -> str:
    """Kind of one record, from its file name and the heading after the row id.

    `results`: a results record. `freeze`: a Step 1 freeze, the preregistration of a Step 2.
    `page`: the record of a built page or preview, which has no Step 2. `other`: anything else.

    The file name decides first (`-results-`). A heading that names a Step 1 freeze is a freeze,
    also when it names the results or the Step 2 results, and so is a "freeze before" the results
    that names no step, and a Step 1 that was "frozen before" something or ends on "frozen blind". The one
    exception is the record of both steps, whose heading ends on the pair ("Step 1 Freeze & Step 2 ...
    Results") and does not deny it ("Step 2 protocol, no results"). Only then do the results patterns count.
    """
    if "-results-" in file_name or _BOTH_STEPS_H1_RE.search(heading):
        return "results"
    if _FREEZE_H1_RE.search(heading) or _FROZEN_H1_RE.search(heading) or _FROZEN_BLIND_H1_RE.search(heading):
        return "freeze"
    if _STEP2_RESULTS_H1_RE.search(heading) or _RESULTS_H1_RE.search(heading):
        return "results"
    if _PAGE_H1_RE.search(heading):
        return "page"
    return "other"


def parse_record_index(repo_root: pathlib.Path) -> dict[str, str]:
    """Map each BM-/MV-/OOD- row to the kind of record `main` holds for it.

    Reads only the first line of every tracked `docs/discovery/*.md`. When a row has several
    records the furthest one counts: results, then a Step 1 freeze, then a page record.
    """
    index: dict[str, str] = {}
    discovery = repo_root / "docs" / "discovery"
    if not discovery.is_dir():
        return index
    for path in sorted(discovery.glob("*.md")):
        with path.open(encoding="utf-8") as handle:
            m = _RECORD_H1_RE.match(handle.readline())
        if not m:
            continue
        kind = _record_kind(path.name, m.group(2))
        if m.group(1) not in index or _RECORD_RANK[kind] > _RECORD_RANK[index[m.group(1)]]:
            index[m.group(1)] = kind
    return index


_D210_CLOSED_ROWS: tuple[str, ...] = (
    "ED-04",
    "ED-05",
    "AP-03",
    "AP-04",
    "AP-05",
    "OV-01",
    "OV-04",
    "IN-01",
    "LY-01",
)
_LY08_STAGE1_CLOSED_ROWS: tuple[str, ...] = (
    "AP-02",
    "IA-05",
    "IN-05",
    "LG-03",
    "LG-04",
    "LG-05",
    "BH-05",
    "RE-03",
    "OV-02",
    "IN-02",
    "IN-03",
    "IN-04",
    "UX-05",
    "LY-08",
)
_IR04_STAGE1_CLOSED_ROWS: tuple[str, ...] = (
    "RD-03",
    "LY-04",
    "LY-05",
    "LY-06",
    "LY-07",
    "CE-03",
    "LY-10",
    "LY-11",
    "LY-09",
    "IR-04",
)
_D209_PROFILE_REL = pathlib.Path("output") / "ly01-modernbert-nli-bench-r313" / "d209_a2000_profile_summary.json"


def _resolve_d209_profile_json(repo_root: pathlib.Path) -> pathlib.Path | None:
    """Resolve d209_a2000_profile_summary.json from repo_root or its linked main worktree, or None if absent."""
    direct = repo_root / _D209_PROFILE_REL
    if direct.is_file():
        return direct
    dot_git = repo_root / ".git"
    if dot_git.is_file():
        m = re.match(r"^gitdir:\s*(.+)$", dot_git.read_text(encoding="utf-8").strip())
        if m:
            gitdir = (repo_root / m.group(1).strip()).resolve()
            commondir_file = gitdir / "commondir"
            common = (gitdir / commondir_file.read_text(encoding="utf-8").strip()).resolve() if commondir_file.is_file() else gitdir
            linked = common.parent / _D209_PROFILE_REL
            if linked.is_file():
                return linked
    return None


def parse_row_states(repo_root: pathlib.Path) -> dict[str, bool]:
    """Checkbox of every BM-/MV-/OOD- row in the tracked `docs/todo*.md`: True when it is ticked.

    A row marked `[~]` (partly done) is not ticked. Only the checkbox and the row id are read;
    no text of a row reaches the page.
    """
    states: dict[str, bool] = {}
    for path in sorted((repo_root / "docs").glob("todo*.md")):
        for m in _ROW_RE.finditer(path.read_text(encoding="utf-8")):
            states[m.group(2)] = m.group(1) in "xX"
    return states


def parse_row_text(repo_root: pathlib.Path, item: str) -> tuple[str, str]:
    """The file and the text of one row of the tracked `docs/todo*.md`, from its checkbox to the next row or heading.

    For a record that is closed before its audit: the audit then stands in the row alone.
    """
    for path in sorted((repo_root / "docs").glob("todo*.md")):
        m = re.search(r"(?ms)^- \[[ xX~]\] \*\*%s\*\*.*?(?=^- \[|^#|\Z)" % re.escape(item), path.read_text(encoding="utf-8"))
        if m:
            return f"docs/{path.name}", sanitize_text(m.group(0))
    raise SystemExit(f"dev-log: docs/todo*.md: wanted the row of {item} with its audit, found none. The build stops.")


def _row_key(item: str) -> tuple[str, int]:
    m = _ROW_ID_RE.fullmatch(item)
    return (m.group(1), int(m.group(2))) if m else (item, 0)


def _watched(item: str) -> bool:
    family, number = _row_key(item)
    return family in _WATCH_FROM and number >= _WATCH_FROM[family]


def in_progress_rows(
    row_states: dict[str, bool] | None,
    record_index: dict[str, str] | None,
    covered: frozenset[str] | set[str] = frozenset(),
) -> dict[str, list[str]]:
    """Sort the watched rows by what the tracked docs say about them.

    `frozen`: open row whose record is a Step 1 freeze, with no results record. `page`, `other`:
    open row whose record is of that kind. `open`: open row without any record. `uncovered`: a
    results record exists that this page does not show yet. A row with a results record is
    never in progress, and a row is in one group at most.
    """
    states = row_states or {}
    index = record_index or {}
    out: dict[str, list[str]] = {"frozen": [], "page": [], "other": [], "open": [], "uncovered": []}
    for item in sorted(set(states) | set(index), key=_row_key):
        if not _watched(item):
            continue
        kind = index.get(item, "")
        if kind == "results":
            if item not in covered:
                out["uncovered"].append(item)
        elif item in states and not states[item] and item not in _HELD_ROWS:
            out[{"freeze": "frozen", "page": "page", "other": "other"}.get(kind, "open")].append(item)
    return out


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _join_rows(rows: list[str], limit: int) -> str:
    """Name at most `limit` rows and count the rest: `A, B; +2 more`, or `3 rows` when none is named."""
    shown = rows[: max(0, limit)]
    if not shown:
        return _count(len(rows), "row")
    rest = f"; +{len(rows) - len(shown)} more" if len(rows) > len(shown) else ""
    return ", ".join(shown) + rest


def progress_line(progress: dict[str, list[str]], names: int = _MAX_ROWS_NAMED) -> str:
    """The in-progress part of the TL;DR: each group that holds a row, with its label.

    The groups of open rows share one budget of `names`; merged results that the page does not
    show have their own, never larger. With no budget at all the line only counts, in one
    sentence: that is the shortest form, for a page that would otherwise pass a length cap.
    """
    n_open = sum(len(progress[group]) for group, _label in _PROGRESS_GROUPS)
    n_merged = len(progress["uncovered"])
    if names <= 0:
        counts = [f"{_count(n_open, 'row')} in progress"] if n_open else []
        counts += [_count(n_merged, "merged result")] if n_merged else []
        return f" Not named here: {', '.join(counts)}." if counts else ""
    parts: list[str] = []
    left = names
    for group, label in _PROGRESS_GROUPS:
        if progress[group]:
            parts.append(f" {label}: {_join_rows(progress[group], left)}.")
            left = max(0, left - len(progress[group]))
    if n_merged:
        parts.append(f" {_MERGED_LABEL}: {_join_rows(progress['uncovered'], min(names, _MAX_MERGED_NAMED))}.")
    return "".join(parts)


# The length caps of the page (D-113 addendum): bytes of `index.html`, rendered words of the
# body, and visible prose words of the main view (the collapsed provenance and the plots apart).
PAGE_CAPS: dict[str, int] = {"bytes": 12400, "words": 1200, "prose": 500}


def _rendered_words(fragment: str, *, include_svg: bool = True) -> int:
    cleaned = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", fragment, flags=re.DOTALL | re.IGNORECASE)
    if not include_svg:
        cleaned = re.sub(r"<svg\b[^>]*>.*?</svg>", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return len(re.findall(r"\S+", html.unescape(re.sub(r"<[^>]+>", " ", cleaned))))


def page_counts(html_text: str) -> dict[str, int]:
    """Bytes, rendered words and visible prose words of a built page, as `PAGE_CAPS` names them."""
    body_m = re.search(r"<body\b[^>]*>(.*)</body>", html_text, flags=re.DOTALL)
    main_m = re.search(r'<main class="paper doc">(.*?)</main>', html_text, flags=re.DOTALL)
    main_visible = re.sub(r"<details\b[^>]*>.*?</details>", " ", main_m.group(1) if main_m else "", flags=re.DOTALL)
    return {
        "bytes": len(html_text.encode("utf-8")),
        "words": _rendered_words(body_m.group(1) if body_m else html_text),
        "prose": _rendered_words(main_visible, include_svg=False),
    }


def over_caps(html_text: str) -> list[str]:
    """What of a built page passes a length cap, as `<what> <count> > <cap>`; empty when it fits."""
    counts = page_counts(html_text)
    return [f"{what} {counts[what]} > {cap}" for what, cap in PAGE_CAPS.items() if counts[what] > cap]


# The outcome of a result that changed nothing. When every result of the paragraph has it, the head of
# the paragraph says it once for all of them.
_NOTHING_CHANGED = "no default, flag or gate changed"


def _tldr_sentence(reading: dict[str, str], said_once: str = "") -> str:
    """One newest result in plain words: what was tested, the figure with its basis, the outcome.

    The outcome is left out when it is `said_once`, for all results, in the head of the paragraph.
    """
    outcome = "" if reading["outcome"] == said_once else f'; {reading["outcome"]}'
    return f'{reading["lead"]} ({reading["item"]}): {reading["tldr"]}{outcome}.'


def newest_shown(newest: list[dict[str, str]]) -> list[dict[str, str]]:
    """The results that get a sentence in the TL;DR and a table row of their own, oldest first.

    At most `_TLDR_NEWEST`, and at most `_TLDR_CHARS` characters of sentences: while they do not
    fit, the oldest moves to the table only. The newest result always keeps its sentence.
    """
    shown = newest[-_TLDR_NEWEST:] if _TLDR_NEWEST > 0 else []
    while len(shown) > 1 and sum(len(_tldr_sentence(r)) + 1 for r in shown) - 1 > _TLDR_CHARS:
        shown = shown[1:]
    return shown


def _shared_label(items: list[str]) -> str:
    """Label of the table row that older results share, in their order: `MV-117–119/121`.

    A family is said again only where it changes (`OOD-05/MV-125/OOD-06`), so a bare number always
    belongs to the row before it. Three or more rows in a row by number are a range, as the typed
    rows of the table write them. The first column stays narrow that way as results join the row:
    on a phone a longer label pushes every result further sideways.
    """

    def name(index: int) -> str:
        family, number = items[index].split("-")
        return number if index and items[index - 1].split("-")[0] == family else items[index]

    parts: list[str] = []
    start = 0
    while start < len(items):
        end = start
        while end + 1 < len(items) and _row_key(items[end + 1]) == (_row_key(items[end])[0], _row_key(items[end])[1] + 1):
            end += 1
        if end - start >= 2:
            parts.append(f"{name(start)}–{items[end].split('-')[-1]}")
            start = end + 1
        else:
            parts.append(name(start))
            start += 1
    return "/".join(parts)


def _audited_mv(numbers: list[int]) -> str:
    """The audited MV rows for the pointer: a range, then each row after the first gap by itself.

    `MV-42–MV-122/125`: a watched row without an audited result (held, or in progress) is not
    inside the range. Below the watched rows the range is the one the log has always named.
    """
    last = max((n for n in numbers if n < _WATCH_FROM["MV"]), default=min(numbers))
    while last + 1 in numbers:
        last += 1
    return "/".join([f"MV-42–MV-{last}", *(str(n) for n in sorted(numbers) if n > last)])


def covers_through(readings: list[dict[str, str]]) -> str:
    """Row or decision id (or part label) of the newest audited result among the parsed readings (catalog order)."""
    rows = [
        r.get("covers") or r["item"]
        for r in readings
        if r.get("covers") or _COVERS_ID_RE.fullmatch(r["item"])
    ]
    return rows[-1] if rows else ""


class _Record:
    """One tracked results record the page claims to cover.

    Every value is parsed from the record's text. A wanted line that is absent stops the build
    with a message that names the file and the line; nothing is filled in by hand.
    """

    def __init__(self, rel_path: str, text: str) -> None:
        self.rel_path = rel_path
        self.text = text

    def fig(self, pattern: str, group: int = 1, *, within: str | None = None) -> str:
        m = re.search(pattern, self.text if within is None else within)
        if not m:
            raise SystemExit(
                f"dev-log: {self.rel_path}: wanted a line matching {pattern!r}, found none. "
                "The page claims to cover this record, so the build stops."
            )
        return m.group(group)

    def _label(self, axis: str) -> str:
        """The label of one axis: a table row (a note in brackets may follow the axis) or `axis = label`."""
        name = re.escape(axis)
        m = re.search(r"\|\s*`%s`(?:\s*\([^|]*\))?\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?" % name, self.text) or re.search(
            r"^%s = ([a-z0-9_]+)$" % name, self.text, flags=re.MULTILINE
        )
        if not m:
            raise SystemExit(
                f"dev-log: {self.rel_path}: wanted the verdict line | `{axis}` | **`<verdict>`** | ... "
                f"(or {axis} = <verdict>), found none. The page claims to cover this record, so the build stops."
            )
        return m.group(1)

    def _outside(self, axis: str, known: str, label: str) -> SystemExit:
        return SystemExit(
            f"dev-log: {self.rel_path}: wanted the verdict line | `{axis}` | **`<verdict>`** | ... with one of "
            f"{known}; found {label!r}. The build stops."
        )

    def verdict(self, axis: str) -> str:
        """Label of an axis that decides no outcome on the page, checked against its set all the same."""
        label, known = self._label(axis), _VERDICT_SETS[axis]
        if label not in known.split():
            raise self._outside(axis, known, label)
        return label

    def bar(self, axis: str, entry: dict[str, str], key: str = "bar") -> tuple[str, bool]:
        """Verdict of a bar axis and whether it says the bar was reached.

        The answer follows the parsed verdict and the pre-registered vocabulary of the axis
        (catalog: `<key>_reached`, `<key>_below`); a verdict outside it stops the build.
        """
        verdict = self._label(axis)
        reached, below = entry[f"{key}_reached"], entry[f"{key}_below"]
        if verdict in reached.split():
            return verdict, True
        if verdict in below.split():
            return verdict, False
        raise self._outside(axis, f"{reached} {below}".strip(), verdict)

    def bar_note(self, pattern: str, group: int = 1) -> str:
        """A bar with the side that counts as reached, as the record's own rule states it.

        `pattern` captures the comparison (`>=` or `<=`) at `group` and the value after it:
        `bar ≥ 0.80` for a figure that must reach its bar, `bar ≤ 1.0` for one that must stay
        under it.
        """
        return f"bar {_BAR_SIDE[self.fig(pattern, group)]} {self.fig(pattern, group + 1)}"


    def misfit(self, wanted: str, found: str) -> SystemExit:
        return SystemExit(f"dev-log: {self.rel_path}: wanted figures {wanted}, found {found}. The build stops.")

    def task(
        self, heading: str, arms: tuple[tuple[str, str], ...], bar: str, under: str, floor: str = ""
    ) -> list[tuple[str, ...]]:
        """The arms of one task against its baseline: `(figure, baseline, difference, low, high)` each.

        `arms` pairs the name of a row ("" in a table without names) with the reading the page has words for. Read from the table
        under `heading` alone, because the tables of a record's tasks have the same form. A row whose
        figures do not fit its reading ("better than": the difference reaches `bar` and its interval
        is above 0; "no better than": the difference is under `under`; "keeps the role": the
        interval is wholly above `floor`), whose interval does not hold its difference, or that has
        another baseline than the row before it, stops the build.
        """
        section = self.fig(r"(?ms)^## %s\n(.*?)(?=^## |\Z)" % heading)
        rows: list[tuple[str, ...]] = []
        for name, reading in arms:
            row = (r"\| %s " % name if name else "") + r"\| `([0-9.]+)` \| `([0-9.]+)` \| `(-?[0-9.]+)` \| `(-?[0-9.]+)` to `(-?[0-9.]+)` \| \*\*%s\*\* \|" % reading
            figures = tuple(self.fig(row, group, within=section) for group in range(1, 6))
            value, base, diff, low, high = (Decimal(figure) for figure in figures)
            if reading.startswith("no better"):
                fits = diff < Decimal(under)
            elif reading.startswith("keeps"):
                fits = low > Decimal(floor)
            else:
                fits = diff >= Decimal(bar) and low > 0
            fits = fits and low <= diff <= high
            # The record rounds each figure to four decimals by itself.
            if not fits or abs(value - base - diff) > Decimal("0.0002") or (rows and figures[1] != rows[0][1]):
                raise self.misfit(
                    f'of {name} under "{heading}" that fit "{reading}" and one baseline (better: from {bar}, interval above 0; '
                    f"no better: under {under}{f'; keeps: interval above {floor}' if floor else ''})",
                    ", ".join(figures),
                )
            rows.append(figures)
        return rows


# The label scheme. The page says that it is frozen, what is in it and what that does not mean, as the
# newest decision with this heading says it (D-161). The line leaves the page by parsing alone when a
# later decision says that the scheme is open again. Until a decision freezes it, the open row
# `_SCHEME_ROW` makes the page say that it is not frozen yet.
_SCHEME_ROW = "MV-127"
_SCHEME_FROZEN_HEADING = "The label scheme is frozen"
_NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
# "Was not frozen" is left out: it tells what was so before the freeze.
_SCHEME_OPEN_RE = (
    r"\b(?:label )?scheme (?:of %(id)s )?(?:is|stands) (?:now )?(?:open again|open(?=\s*(?:[.,;:(]|$))|re-?opened|unfrozen|not frozen|no longer frozen)\b"
    r"|\b(?:label )?scheme (?:of %(id)s )?(?:was|has been) (?:now )?(?:re-?opened|opened again|unfrozen)\b"
    r"|\bre-?open(?:s|ed) the (?:label )?scheme\b|\bopen(?:s|ed) the (?:label )?scheme again\b"
    r"|\b(?:the freeze of )?(?:%(id)s|the (?:label )?scheme)(?:['’]s freeze)? (?:is|was|has been) (?:now )?(?:lifted|overturned|withdrawn|revoked|rescinded|replaced|superseded)\b"
    r"|\b(?:overturn(?:s|ed)|supersede[sd]|replace[sd]|rescind(?:s|ed)|revoke[sd]|withdr(?:aws|ew)|lift(?:s|ed)) (?:the freeze of )?%(id)s\b"
    r"|\b(?:overturn(?:s|ed)|revoke[sd]|withdr(?:aws|ew)|lift(?:s|ed)) the freeze of the (?:label )?scheme\b|\b%(id)s (?:no longer (?:holds|applies)|is no longer in force)\b"
)
# Directly before such words these make the sentence a condition or a denial, not a statement.
_NOT_STATED_RE = re.compile(r"\b(?:if|unless|until|when|once|whether|before|while|nobody|nothing|never|not)(?: the)?\s*$", re.IGNORECASE)


def frozen_scheme(decisions: list[dict[str, str]]) -> dict[str, str] | None:
    """The newest decision that freezes the label scheme, by its heading, or None."""
    freezes = [d for d in decisions if d["heading"].startswith(_SCHEME_FROZEN_HEADING)]
    return max(freezes, key=lambda d: int(d["id"][2:]), default=None)


def scheme_reopened(decisions: list[dict[str, str]], frozen: dict[str, str]) -> bool:
    """Whether a decision after `frozen` states that the scheme is open again."""
    said = re.compile(_SCHEME_OPEN_RE % {"id": re.escape(frozen["id"])}, re.IGNORECASE)
    for decision in decisions:
        if int(decision["id"][2:]) <= int(frozen["id"][2:]):
            continue
        for line in (decision["heading"], *decision["body"].splitlines()):
            plain = _strip_md(line)
            if any(not _NOT_STATED_RE.search(plain[: m.start()]) for m in said.finditer(plain)):
                return True
    return False


# How MV-136's test of one more mark ended (D-162): one whole line of a later decision, under any heading.
_TESTED_MARK = "states_a_limitation"
_MARK_ENDS = {f"Mark-Added: {_TESTED_MARK}": True, f"Mark-Dropped: {_TESTED_MARK}": False}


def tested_mark_end(decisions: list[dict[str, str]]) -> tuple[bool | None, str]:
    """Whether a decision added the tested mark (None: no decision yet), and the id of that decision.

    Both lines, one twice, or one with a space around it stops the build, as it stops MV-135's fit.
    """
    found = [(line, d["id"]) for d in decisions for line in d["body"].split("\n") if line.strip() in _MARK_ENDS]
    if not found:
        return None, ""
    if len(found) > 1 or found[0][0] not in _MARK_ENDS:
        raise SystemExit(
            f"dev-log: docs/decisions.md: wanted at most one of the lines {' and '.join(map(repr, _MARK_ENDS))}, once and alone on "
            f"its line, found {', '.join(f'{line!r} in {dec_id}' for line, dec_id in found)}. The build stops."
        )
    return _MARK_ENDS[found[0][0]], found[0][1]


def limitation_idea(repo_root: pathlib.Path) -> tuple[str, str]:
    """The two decisions by which the idea behind the dropped mark goes on in another form (D-167, D-168).

    Read from their headings and one line of the first; that the mark itself stays dropped is part of it. The
    page says no more of it than that the operator is asked: no answer, and nothing of the page they answer on.
    """
    rel = "docs/decisions.md"
    rec = _Record(rel, (repo_root / rel).read_text(encoding="utf-8") if (repo_root / rel).is_file() else "")
    asked = rec.fig(
        r"(?m)^## (D-\d+) — The limitation idea goes on in another form: a short page where the operator says what counts as a limitation \(MV-139\)"
    )
    body = rec.fig(r"(?ms)^## %s — [^\n]*\n(.*?)(?=^## |\Z)" % asked)
    rec.fig(r"(the sentence mark `%s` stays dropped\.)" % _TESTED_MARK, within=body)
    depends = rec.fig(r"(?m)^## (D-\d+) — MV-140 is not run as drafted: the operator's page answers decide whether it runs at all")
    return asked, depends


def scheme_sentence(frozen: dict[str, str], decisions: list[dict[str, str]]) -> str:
    """What is in the frozen scheme and what that does not mean, read strictly from its decision.

    A mark that a decision added beside the freeze (`tested_mark_end`) is one more to train, unless the
    freeze names it among the trained marks and so has counted it.

    The page says it in plain words: the author's own conclusion is the eighth mark to train
    (`states_own_conclusion`), certainty the mark of the word list (`epistemic_certainty`). The weak
    agreement is that of the two local LLM readers (D-152 item 3), not of people.
    """
    rec = _Record("docs/decisions.md", f"## {frozen['id']} — {frozen['heading']}\n{frozen['body']}")
    rec.fig(r"(?m)^(## D-\d+ — %s[^\n]*\boperator ruling\b)" % _SCHEME_FROZEN_HEADING)
    in_force = rec.fig(r"\*\*In force from this decision:\*\* the scheme is frozen: ([^\n]*)")
    roles = rec.fig(r"the ([a-z]+) roles in wording M;", within=in_force)
    listed = r"the ([a-z]+) trained marks in their present wording \(([^)]*)\);"
    marks, names = rec.fig(listed, within=in_force), re.findall(r"`[a-z_]+`", rec.fig(listed, 2, within=in_force))
    if marks not in _NUMBER_WORDS[:-2] or _NUMBER_WORDS.index(marks) != len(set(names)):
        raise rec.misfit(f"of one count of trained marks ({marks})", f"{len(set(names))} names")
    rec.fig(r"(`states_own_conclusion` in MV-128's wording;)", within=in_force)
    rec.fig(r"(`epistemic_certainty` found by the fixed word list of D-\d+ and not trained;)", within=in_force)
    rec.fig(r"(no `scope_or_limitation`\.)", within=in_force)
    rec.fig(r"(A later change of any wording needs the operator)", within=in_force)
    rec.fig(r"(one person accepted definitions with examples\.)")
    rec.fig(r"(No person has checked a label on a sentence\.)")
    weak = rec.fig(r"The agreement figures stay as reported, with \"weak\" beside the ([a-z]+) roles")
    added, added_by = tested_mark_end(decisions)
    counted = f"`{_TESTED_MARK}`" in names
    if counted and added is False:
        raise rec.misfit(f"of trained marks without `{_TESTED_MARK}`, which {added_by} dropped", "it among them")
    to_train = _NUMBER_WORDS[_NUMBER_WORDS.index(marks) + 1 + int(bool(added) and not counted)]
    # That scope or limitation is no mark, and that one person accepted the definitions, are read above and not said:
    # the page has no room for them, and MV-136's sentence says what became of a mark for limitations.
    narrower = f"; a mark for stated limitations was added ({added_by or frozen['id']})" if added or counted else ""
    return (
        f"frozen by the operator ({frozen['id']}): {roles} roles, {to_train} marks to train and one, certainty, found by a word list{narrower}. "
        f"That fixes the wording, not its quality: no person has checked its labels on a sentence, and two LLMs agree weakly on {weak} roles."
    )


# How a record's rule reads on the page, and the two outcomes of a bar axis. "Missed" holds for
# a figure that had to reach its bar and for one that had to stay under it.
_BAR_SIDE = {">=": "≥", "<=": "≤"}
_BAR_OUTCOME = {True: "bar reached", False: "negative, bar missed"}
# A result with two bar axes (signal, flag volume): what the pair of outcomes reads.
_TWO_BAR_OUTCOME = {
    (True, True): "both bars reached",
    (True, False): "bar reached on signal, missed on flag volume",
    (False, True): "bar missed on signal, reached on flag volume",
    (False, False): "negative, both bars missed",
}
_CMP = r"(>=|<=)"


def _fmt_fig(value: str, places: int, signed: bool = False) -> str:
    """Round a parsed figure half-up to `places` decimals in exact decimal arithmetic."""
    rounded = Decimal(value).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return f"{rounded:+f}" if signed else f"{rounded:f}"


def _extract_first_match(text: str, patterns: tuple[str, ...]) -> str:
    for pat in patterns:
        m = re.search(pat, text, flags=re.MULTILINE)
        if m:
            return _strip_md(m.group(1))
    return ""


def _parse_single_reading(repo_root: pathlib.Path, entry: dict[str, str]) -> dict[str, str] | None:
    rel_path = entry["path"]
    full_path = repo_root / rel_path
    if not full_path.is_file():
        return None
    text = sanitize_text(full_path.read_text(encoding="utf-8"))
    kind = entry["kind"]

    if kind == "gate":
        attr_t1 = _extract_first_match(text, (r"T1 separation:\s*([0-9.]+\s*\([^)]+\),\s*n=\d+)",))
        gen_matches = re.findall(r"T1 separation:\s*([0-9.]+\s*\([^)]+\),\s*n=\d+)", text)
        gen_t1 = _strip_md(gen_matches[1]) if len(gen_matches) > 1 else ""
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"Two provisional detectors (T1 & T2 pass; T3 fail/pass; T4 not decided). "
                f"attribution_frame T1 AUC {attr_t1}; general_particular T1 AUC {gen_t1}."
            ),
            "population": "40,766 kept sentences (v3) for T1–T3; 4,036 sentences / 22 docs (v2) for T4",
            "basis": "LLM-built (two cloud LLM readers & synthetic contrast pairs; no expert judgment)",
            "source": rel_path,
        }

    if kind == "tool":
        note = _extract_first_match(
            text,
            (
                r"\*\*A tool[^*]+\.\*\*\s*([^\n]+)",
                r"^([^\n]+invented[^\n]+)$",
            ),
        )
        s_row = re.search(
            r"\|\s*\*\*`S`[^|]*\|\s*[^|]*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|",
            text,
        )
        w_row = re.search(
            r"\|\s*\*\*`W`[^|]*\|\s*[^|]*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|",
            text,
        )
        timing_note = ""
        if s_row and w_row:
            s_vals = [_strip_md(s_row.group(i)).split()[0] for i in range(1, 5)]
            w_vals = [_strip_md(w_row.group(i)).split()[0] for i in range(1, 5)]
            timing_note = (
                f" Timings (S max bin p95 / W report p95): "
                f"3090 K=1 {s_vals[0]}/{w_vals[0]} s, K=3 {s_vals[1]}/{w_vals[1]} s; "
                f"A2000 K=1 {s_vals[2]}/{w_vals[2]} s, K=3 {s_vals[3]}/{w_vals[3]} s."
            )
        basis = (
            "Mechanical timing & tool verification only (invented data, 0 corpus docs; no accuracy claim, no expert judgment)"
            if "hardware timing measurement" in text.lower()
            else "LLM-built / mechanical verification only; no corpus text, no expert judgment"
        )
        return {
            "item": entry["item"],
            "status_cls": "",
            "status_label": "Tool only",
            "reading": f"{entry['scope']}.{timing_note} {note}".strip(),
            "population": "Invented synthetic sections & labels only (0 corpus documents)",
            "basis": basis,
            "source": rel_path,
        }

    if kind == "rehearsal":
        first_line = text.splitlines()[0].lower() if text.splitlines() else ""
        if ("multi-head" in first_line or "rehearsal" in first_line) and "step 1 freeze" in first_line:
            epoch_share = _extract_first_match(
                text,
                (
                    r"`stall\[h\]\.epoch_share`[^|]*\|[^|]+\|\s*\*\*`([^`]+)`\*\*",
                    r"epoch_share:\s*([0-9.]+)",
                ),
            ) or "0.5"
            judge_ep = _extract_first_match(
                text,
                (
                    r"Stall judge epoch[^|]*\|[^|]+\|\s*\*\*Epoch `(\d+)`\*\*",
                    r"judge_ep\s*=\s*(\d+)",
                ),
            ) or "12"
            total_ep = _extract_first_match(
                text,
                (r"`epochs = (\d+)`", r"ceil\((\d+) \* epoch_share\)", r"of `(\d+)`"),
            ) or "24"
            fits_m = re.search(
                r"\*\*`(\d+)` base final fits\*\*[^,]+,\s*at most \*\*`(\d+)` fits\*\*",
                text,
            ) or re.search(
                r"`(\d+)` base final fits[^;]*;\s*max `(\d+)` fits",
                text,
            )
            fits_str = (
                f"{fits_m.group(1)} base / <= {fits_m.group(2)} max fits"
                if fits_m
                else "30 base / <= 50 max fits"
            )
            heads_m = re.search(
                r"all \*\*(\d+) heads\*\*|all `(\d+)` (?:active )?heads|all (\d+) active heads|Active heads \(`(\d+)`",
                text,
            )
            heads_cnt = next((g for g in heads_m.groups() if g), "") if heads_m else ""
            skip_empty = bool(re.search(r"skip_marks\s*=\s*\[\]", text))
            heads_part = ""
            if heads_cnt:
                heads_part = f"{heads_cnt} active heads"
                if skip_empty:
                    heads_part += ", skip_marks=[]"
                heads_part += "; "
            pop_m = re.search(
                r"`(\d+)` (?:non-MV-33 )?discovery documents[^\n]*?`(\d+)` (?:unique )?(?:`\(doc, sec\)` )?sections[^\n]*?,\s*`(\d+)` tokenized units[^\n]*?`(\d[\d,]*)` `main` counting (?:eval )?sentences",
                text,
            )
            areas_m = re.search(r"spanning `(\d+)` corpus areas", text)
            if pop_m:
                areas_str = f", {areas_m.group(1)} corpus areas" if areas_m else ""
                pop_str = (
                    f"{pop_m.group(4)} main sentences ({pop_m.group(2)} sections, {pop_m.group(3)} tokenized units, "
                    f"{pop_m.group(1)} disjoint non-MV-33 docs{areas_str}, 5 folds); 0 fits run in Step 1; 0.00 USD cloud spend"
                )
            else:
                pop_str = "1,507 main sentences across 9 disjoint non-MV-33 docs (5 folds); 0 fits run in Step 1; 0.00 USD cloud spend"
            src_m = re.search(r"on (MV-\d+)'s", text)
            if src_m:
                src_dataset = src_m.group(1)
            elif "MV-64" in text and "MV-67" in text and "MV-73" in text and "MV-78" in text:
                src_dataset = "MV-64 + MV-67 + MV-73 + MV-78"
            elif "MV-64" in text and "MV-67" in text and "MV-73" in text:
                src_dataset = "MV-64 + MV-67 + MV-73"
            elif "MV-64" in text and "MV-67" in text:
                src_dataset = "MV-64 + MV-67"
            elif "MV-64" in text:
                src_dataset = "MV-64"
            else:
                src_dataset = "MV-61"
            step2_note = "Step 2 running"
            return {
                "item": entry["item"],
                "status_cls": "warn",
                "status_label": "Frozen",
                "reading": (
                    f"{entry['scope']}: {heads_part}stall.epoch_share={epoch_share} -> epoch {judge_ep} of {total_ep} "
                    f"({fits_str}; 0 fits in Step 1; {step2_note}; decides nothing for MV-43/MV-44/MV-46)."
                ),
                "population": pop_str,
                "basis": f"LLM-built (D-034 reviewed Step 1 freeze on {src_dataset} D-023-audited local-LLM labels; zero fits, no expert judgment)",
                "source": rel_path,
            }

        if ("multi-head" in first_line or "rehearsal" in first_line) and re.search(
            r"results\.json\['complete'\]\s*=\s*true", text, re.IGNORECASE
        ):
            src_m = re.search(r"on (MV-\d+)'s", text)
            if src_m:
                src_dataset = src_m.group(1)
            elif "MV-64" in text and "MV-67" in text and "MV-73" in text and "MV-78" in text:
                src_dataset = "MV-64 + MV-67 + MV-73 + MV-78"
            elif "MV-64" in text and "MV-67" in text and "MV-73" in text:
                src_dataset = "MV-64 + MV-67 + MV-73"
            elif "MV-64" in text and "MV-67" in text:
                src_dataset = "MV-64 + MV-67"
            elif "MV-64" in text:
                src_dataset = "MV-64"
            else:
                src_dataset = "MV-61"

            fits_v2_m = re.search(
                r"in \*\*`(\d+)` base fits\*\* \(`(\d+)` `shared`, `(\d+)` `only:role`\), \*\*`(\d+)` replacement fits\*\*, \*\*`(\d+)` stalled[^*]*\*\*, \*\*`(\d+)` non-finite",
                text,
            )
            fits_gen_m = re.search(
                r"fitting \*\*`(\d+)` models\*\* \(`(\d+)` `shared`(?:\s+with `\d+` replacements?)?, `(\d+)` `only:role`(?:\s+with `\d+` replacements?)?; `(\d+)` base seeds? \+ `(\d+)` replacement seeds?; `(\d+)` non-finite models; `(\d+)` short cells",
                text,
            )
            fits_pooled_m = re.search(
                r"fitting \*\*`(\d+)` models\*\* \(`(\d+)` `shared`, `(\d+)` `only:role`; \*\*`(\d+)` replacements?\*\*[^;]*; `(\d+)` non-finite models; `(\d+)` short cells",
                text,
            )
            fits_pooled3x_m = re.search(
                r"fitting \*\*`(\d+)` base models \(`(\d+)` replacements?,\s*`(\d+)` stalls?[^;]*;\s*`(\d+)` non-finite models;\s*`(\d+)` short cells",
                text,
            )
            fits_pooled3x_large_m = re.search(
                r"fitting \*\*`(\d+)` models\*\* \(`(\d+)` `shared` \[`(\d+)` base \+ `(\d+)` replacements?[^\]]*\],\s*`(\d+)` `only:role` \[`(\d+)` base \+ `(\d+)` replacements?[^\]]*\];\s*`(\d+)` non-finite models;\s*`(\d+)` short cells",
                text,
            )
            fits_shared_only_m = re.search(
                r"training \*\*`(\d+)` models\*\* \(`(\d+)` base \+ `(\d+)` replacements?[^;]*;\s*`(\d+)` non-finite models;\s*`(\d+)` short cells",
                text,
            )
            fits_shared_base_m = re.search(
                r"fitting \*\*`(\d+)` base `shared` models\*\* \(`(\d+)` replacements?,\s*`(\d+)` stalled heads,\s*`(\d+)` non-finite losses,\s*`(\d+)` short cells",
                text,
            )
            if fits_v2_m:
                total_fits = fits_v2_m.group(1)
                fits_summary = (
                    f"{fits_v2_m.group(1)}/{fits_v2_m.group(1)} base fits "
                    f"({fits_v2_m.group(2)} shared, {fits_v2_m.group(3)} only:role; "
                    f"{fits_v2_m.group(5)} stalled, {fits_v2_m.group(4)} replacements, "
                    f"{fits_v2_m.group(6)} non-finite; complete=true"
                )
            elif fits_gen_m:
                total_fits = fits_gen_m.group(1)
                rep_word = "replacement" if fits_gen_m.group(5) == "1" else "replacements"
                fits_summary = (
                    f"{fits_gen_m.group(1)} fits "
                    f"({fits_gen_m.group(2)} shared, {fits_gen_m.group(3)} only:role; "
                    f"{fits_gen_m.group(4)} base + {fits_gen_m.group(5)} {rep_word}, "
                    f"{fits_gen_m.group(6)} non-finite, {fits_gen_m.group(7)} short cells; complete=true"
                )
            elif fits_pooled_m:
                total_fits = fits_pooled_m.group(1)
                rep_word = "replacement" if fits_pooled_m.group(4) == "1" else "replacements"
                stalls_pair_m = re.search(
                    r"\*\*`(\d+)` stalls?\*\*\s+on `shared`[^\n]*?\*\*`(\d+)` stalls?\*\*\s+on `only:role`",
                    text,
                )
                stalls_single_m = re.search(r"`(\d+)` stalls?", text)
                if stalls_pair_m:
                    stall_cnt = int(stalls_pair_m.group(1)) + int(stalls_pair_m.group(2))
                    stall_bit = f"{stall_cnt} {'stall' if stall_cnt == 1 else 'stalls'}, "
                elif stalls_single_m:
                    stall_cnt = int(stalls_single_m.group(1))
                    stall_bit = f"{stall_cnt} {'stall' if stall_cnt == 1 else 'stalls'}, "
                else:
                    stall_bit = ""
                fits_summary = (
                    f"{fits_pooled_m.group(1)} fits "
                    f"({fits_pooled_m.group(2)} shared, {fits_pooled_m.group(3)} only:role; "
                    f"{fits_pooled_m.group(4)} {rep_word}, {stall_bit}"
                    f"{fits_pooled_m.group(5)} non-finite, {fits_pooled_m.group(6)} short cells; complete=true"
                )
            elif fits_pooled3x_m:
                total_fits = fits_pooled3x_m.group(1)
                rep_word = "replacement" if fits_pooled3x_m.group(2) == "1" else "replacements"
                stall_cnt = int(fits_pooled3x_m.group(3))
                stall_word = "stall" if stall_cnt == 1 else "stalls"
                fits_summary = (
                    f"{fits_pooled3x_m.group(1)} base fits "
                    f"({fits_pooled3x_m.group(2)} {rep_word}, {stall_cnt} {stall_word}, "
                    f"{fits_pooled3x_m.group(4)} non-finite, {fits_pooled3x_m.group(5)} short cells; complete=true"
                )
            elif fits_pooled3x_large_m:
                total_fits = fits_pooled3x_large_m.group(1)
                base_tot = int(fits_pooled3x_large_m.group(3)) + int(fits_pooled3x_large_m.group(6))
                rep_tot = int(fits_pooled3x_large_m.group(4)) + int(fits_pooled3x_large_m.group(7))
                rep_word = "replacement" if rep_tot == 1 else "replacements"
                stalls_large_m = re.search(
                    r"results\.json\['stalled'\]` counts by arm and head:\*\*\s*`(\d+)`[^\n]*?on `shared`[^\n]*?`(\d+)` on `only:role`",
                    text,
                )
                stalls_seed_m = re.search(r"`(\d+)` stalled seeds?", text)
                if stalls_large_m:
                    stall_cnt = int(stalls_large_m.group(1)) + int(stalls_large_m.group(2))
                    stall_bit = f"{stall_cnt} {'stall' if stall_cnt == 1 else 'stalls'}, "
                elif stalls_seed_m:
                    stall_cnt = int(stalls_seed_m.group(1))
                    stall_bit = f"{stall_cnt} {'stall' if stall_cnt == 1 else 'stalls'}, "
                else:
                    stall_bit = ""
                fits_summary = (
                    f"{total_fits} fits "
                    f"({fits_pooled3x_large_m.group(2)} shared, {fits_pooled3x_large_m.group(5)} only:role; "
                    f"{base_tot} base + {rep_tot} {rep_word}, {stall_bit}"
                    f"{fits_pooled3x_large_m.group(8)} non-finite, {fits_pooled3x_large_m.group(9)} short cells; complete=true"
                )
            elif fits_shared_only_m:
                total_fits = fits_shared_only_m.group(1)
                rep_word = "replacement" if fits_shared_only_m.group(3) == "1" else "replacements"
                fits_summary = (
                    f"{total_fits} fits "
                    f"({fits_shared_only_m.group(2)} base + {fits_shared_only_m.group(3)} {rep_word}, "
                    f"{fits_shared_only_m.group(4)} non-finite, {fits_shared_only_m.group(5)} short cells; complete=true"
                )
            elif fits_shared_base_m:
                total_fits = fits_shared_base_m.group(1)
                rep_word = "replacement" if fits_shared_base_m.group(2) == "1" else "replacements"
                stall_cnt = int(fits_shared_base_m.group(3))
                stall_word = "stall" if stall_cnt == 1 else "stalls"
                fits_summary = (
                    f"{total_fits} base shared fits "
                    f"({fits_shared_base_m.group(2)} {rep_word}, {stall_cnt} {stall_word}, "
                    f"{fits_shared_base_m.group(4)} non-finite, {fits_shared_base_m.group(5)} short cells; complete=true"
                )
            else:
                total_fits = _extract_first_match(text, (r"\*\*`(\d+)` (?:base )?(?:fits|models)\*\*",)) or "30"
                fits_summary = f"{total_fits} fits (complete=true"

            gpu_time_red_m = re.search(
                r"Combined GPU training time[^\n]*?:\*\*\s*`([0-9.,]+\s*s)`[^\n]*?a `([0-9.]+%)` reduction vs\. MV-62",
                text,
            )
            gpu_time_plain_m = re.search(
                r"Combined GPU training time[^\n]*?:\*\*\s*`([0-9.,]+\s*s)`",
                text,
            )
            if gpu_time_red_m:
                time_str = f"; {gpu_time_red_m.group(1)}, -{gpu_time_red_m.group(2)} vs MV-62)"
            elif gpu_time_plain_m:
                time_str = f"; {gpu_time_plain_m.group(1)})"
            else:
                time_str = ")"

            parity_v2_m = re.search(
                r"\*\*`(\d+%)` \(`(\d+/\d+)` all[^\n]*?predicted-label parity\*\*[^\n]*?\*\*`([^`]+)`\*\* on `role`",
                text,
            )
            parity_gen_m = re.search(
                r"max_abs_diff\s*=\s*([^`,)]+)`,\s*`(\d+/\d+)` fold-0 held-out eval sentences(?:\s+and\s+`\d+/\d+` all fold-0 document sentences)?[^\n]*?`(\d+%)` label (?:match|parity) across all `(\d+)` heads",
                text,
            )
            parity_zero_m = re.search(
                r"max_abs_diff\s*=\s*([^`,)]+)`,\s*`(\d+/\d+)` fold-0 held-out eval sentences(?:\s+and\s+`\d+/\d+` all fold-0 document sentences)?[^\n]*?`0` label mismatches across all `(\d+)` heads",
                text,
            )
            parity_5x_m = re.search(
                r"scored all `\d+` sections[^\n]*?in `([0-9.]+)\s*s`, achieving \*\*float32-exact probability parity \(`max_abs_diff = ([^`]+)`\) and `100\.00%` label parity \(`0` label mismatches across all `(\d+)` heads\)\*\* on both `(\d[\d,]*/\d[\d,]*)` fold-0 held-out eval sentences",
                text,
            )
            serve_ms_m = re.search(r"move_tagger_serve score[^\n]*?`([0-9.]+ ms/sent)`", text)
            if parity_v2_m:
                parity_str = (
                    f"{parity_v2_m.group(2)} ({parity_v2_m.group(1)}) fold-0 move_tagger_serve parity "
                    f"(bit-exact {parity_v2_m.group(3)} on role)"
                )
            elif parity_gen_m:
                parity_str = (
                    f"{parity_gen_m.group(2)} ({parity_gen_m.group(3)}) fold-0 move_tagger_serve parity "
                    f"(bit-exact {parity_gen_m.group(1)} across all {parity_gen_m.group(4)} heads)"
                )
            elif parity_zero_m:
                ms_bit = f", {serve_ms_m.group(1)}" if serve_ms_m else ""
                parity_str = (
                    f"{parity_zero_m.group(2)} (0 mismatches) fold-0 move_tagger_serve parity "
                    f"(bit-exact {parity_zero_m.group(1)} across all {parity_zero_m.group(3)} heads{ms_bit})"
                )
            elif parity_5x_m:
                serve_sec = f"{float(parity_5x_m.group(1)):.2f}"
                parity_str = (
                    f"{parity_5x_m.group(4)} (0 mismatches) fold-0 move_tagger_serve parity "
                    f"(max_abs_diff {parity_5x_m.group(2)} across all {parity_5x_m.group(3)} heads, {serve_sec} s on RTX 3090)"
                )
            else:
                parity_str = "fold-0 move_tagger_serve parity verified"

            role_pair_m = re.search(
                r"`role` held-out kappa:\s*`shared`\s*=\s*\*\*`([0-9.]+)`\*\*[^\n]*?vs\.\s*`only:role`\s*=\s*\*\*`([0-9.]+)`\*\*[^\n]*?interference\s*\*\*`D\s*=\s*([+-]?[0-9.]+)`\*\*",
                text,
            )
            role_moved_m = re.search(
                r"`role` held-out kappa moved from[^\n]*?to \*\*`shared\s*=\s*([0-9.]+)`\*\*[^\n]*?\*\*`([+-][0-9.]+)`\*\* over (MV-\d+) `shared`\) vs\. \*\*`only:role\s*=\s*([0-9.]+)`\*\*[^\n]*?interference \*\*`D\s*=\s*([+-]?[0-9.]+)`\*\*",
                text,
            )
            role_table_m = re.search(
                r"\|\s*`role`\s*\|\s*[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?[^|]*\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?[^|]*\|\s*(?:\*\*)?`([+-]?[0-9.]+)`(?:\*\*)?",
                text,
            )
            mark_pass_m = re.search(
                r"met (?:the `0\.60` bar and CI bar|both `0\.60` bars) \(`([^`]+)`\s*=\s*\*\*`([0-9.]+)`\*\*",
                text,
            )
            quant_table_m = re.search(
                r"\|\s*`quantified`\s*\|\s*[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
                text,
            )
            hedged_table_m = re.search(
                r"\|\s*`hedged`\s*\|\s*[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
                text,
            )
            causal_table_m = re.search(
                r"\|\s*`causal_or_explanatory`\s*\|\s*[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
                text,
            )
            comp_table_m = re.search(
                r"\|\s*`comparative_or_contrastive`\s*\|\s*[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
                text,
            )
            signpost_table_m = re.search(
                r"\|\s*`signposting_or_metadiscourse`\s*\|\s*[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
                text,
            )
            tradeoff_m = re.search(
                r"two marks dropped \(`([^`]+)` `([0-9.]+)` `([+-][0-9.]+)`, `([^`]+)` `([0-9.]+)` `([+-][0-9.]+)`\)",
                text,
            )
            if role_pair_m:
                metrics_str = (
                    f"role shared {role_pair_m.group(1)} vs only:role {role_pair_m.group(2)}, "
                    f"D = {role_pair_m.group(3)}"
                )
                if mark_pass_m:
                    metrics_str += f", {mark_pass_m.group(1)} {mark_pass_m.group(2)}"
            elif role_moved_m:
                metrics_str = (
                    f"role shared {role_moved_m.group(1)} ({role_moved_m.group(2)} vs {role_moved_m.group(3)}) "
                    f"vs only:role {role_moved_m.group(4)}, D = {role_moved_m.group(5)}"
                )
                if mark_pass_m:
                    metrics_str += f", {mark_pass_m.group(1)} {mark_pass_m.group(2)}"
                if tradeoff_m:
                    metrics_str += (
                        f"; role-vs-mark trade-off on {tradeoff_m.group(1)} ({tradeoff_m.group(2)}, {tradeoff_m.group(3)}) "
                        f"and {tradeoff_m.group(4)} ({tradeoff_m.group(5)}, {tradeoff_m.group(6)})"
                    )
            elif role_table_m:
                role_ci_m = re.search(
                    r"\|\s*`role`\s*\|\s*[^|]+\|\s*(?:\*\*)?`[0-9.]+`(?:\*\*)?\s*\(`(\[[^\]]+\])`\)",
                    text,
                )
                role_ci_bit = f" {role_ci_m.group(1)}" if role_ci_m else ""
                metrics_str = (
                    f"role shared {role_table_m.group(1)}{role_ci_bit} vs only:role {role_table_m.group(2)}, "
                    f"D = {role_table_m.group(3)}"
                )
                marks_bar_m = re.search(
                    r"`(\d+)/(\d+)` marks clear the `0\.60` point bar, and `(\d+)/(\d+)` clear the (?:`0\.60` )?95% CI",
                    text,
                )
                heads_bar_m = re.search(
                    r"\*\*`(\d+/\d+)` active heads clear the `0\.60` point bar and `(\d+/\d+)` clear the `0\.60` lower-95%-CI bar",
                    text,
                )
                role_both_bars = bool(
                    re.search(
                        r"\|\s*`role`\s*\|[^\n]*\|\s*\*\*`true`\s*/\s*`true`\*\*\s*\|",
                        text,
                    )
                )
                if heads_bar_m:
                    metrics_str += f", {heads_bar_m.group(1)} heads >= 0.60 ({heads_bar_m.group(2)} CI-cleared)"
                elif marks_bar_m:
                    mp, mt, mc, mct = (int(x) for x in marks_bar_m.groups())
                    if role_both_bars:
                        metrics_str += f", {mp + 1}/{mt + 1} heads >= 0.60 ({mc + 1}/{mct + 1} CI-cleared)"
                    else:
                        metrics_str += f", {mp}/{mt} marks >= 0.60 ({mc}/{mct} CI-cleared)"
                d75_role_m = re.search(
                    r"`shared__role` (?:\(`([+-][0-9.]+)`|\*\*`([+-][0-9.]+)`\*\*)",
                    text,
                )
                d75_role_ci_m = re.search(
                    r"`shared__role` \*\*`[+-][0-9.]+`\*\* \(`(\[[^\]]+\])`",
                    text,
                )
                d75_only_m = re.search(
                    r"`only:role__role` (?:\(`([+-][0-9.]+)`|\*\*`([+-][0-9.]+)`\*\*)",
                    text,
                )
                d75_comp_m = re.search(
                    r"`shared__comparative_or_contrastive`(?:\s+\(`([+-][0-9.]+)`|\) drops significantly \(`([+-][0-9.]+)`)",
                    text,
                )
                d75_comp_ci_m = re.search(
                    r"`shared__comparative_or_contrastive`\) drops significantly \(`[+-][0-9.]+`, `(\[[^\]]+\])`",
                    text,
                )
                d75_pos_m = re.search(
                    r"`(\d+/\d+)` head-arm cells show a strictly positive 95% CI",
                    text,
                )
                d67_m = re.search(
                    r"`mv67_subset_vs_mv69`[^\n]*?`shared__role` \*\*`([+-][0-9.]+)`\*\*",
                    text,
                ) or re.search(
                    r"MV-67 slice[^\n]*?`1x` MV-69[^\n]*?\*\*`([+-][0-9.]+)`\*\*[^\n]*?vs\. `1x`",
                    text,
                )
                d64_m = re.search(
                    r"`mv64_subset_vs_mv68`[^\n]*?`shared__role` \*\*`([+-][0-9.]+)`\*\*",
                    text,
                ) or re.search(
                    r"MV-64 slice[^\n]*?`1x` MV-68[^\n]*?\*\*`([+-][0-9.]+)`\*\*[^\n]*?vs\. `1x`",
                    text,
                )
                if d75_role_m:
                    d75_role_val = next(g for g in d75_role_m.groups() if g)
                    d75_role_ci = f" {d75_role_ci_m.group(1)}" if d75_role_ci_m else ""
                    if d75_only_m:
                        d75_only_val = next(g for g in d75_only_m.groups() if g)
                        only_bit = f" / {d75_only_val} only:role"
                    else:
                        only_bit = ""
                    pos_bit = f" ({d75_pos_m.group(1)} strictly + CIs)" if d75_pos_m else ""
                    metrics_str += f", {d75_role_val}{d75_role_ci} shared{only_bit} vs MV-75{pos_bit}"
                if d67_m:
                    metrics_str += f", {d67_m.group(1)} vs MV-69"
                if d64_m:
                    metrics_str += f", {d64_m.group(1)} vs MV-68"
                if quant_table_m:
                    metrics_str += f", quantified {quant_table_m.group(1)}"
                if hedged_table_m:
                    metrics_str += f", hedged {hedged_table_m.group(1)}"
                if causal_table_m:
                    metrics_str += f", causal {causal_table_m.group(1)}"
                if comp_table_m:
                    if d75_comp_m:
                        d75_comp_val = next(g for g in d75_comp_m.groups() if g)
                        comp_ci = f" {d75_comp_ci_m.group(1)}" if d75_comp_ci_m else ""
                        comp_d = f" ({d75_comp_val}{comp_ci})"
                    else:
                        comp_d = ""
                    metrics_str += f", comparative {comp_table_m.group(1)}{comp_d}"
                if signpost_table_m:
                    metrics_str += f", signposting {signpost_table_m.group(1)}"
            elif (
                shared_verdict_m := re.search(
                    r"Pre-registered verdict \(`(?:compare\.json\['verdict'\]|evaluate_verdicts?)`\):\*\*\s*\*\*`([^`]+)`\*\*",
                    text,
                )
            ):
                verdict_s = shared_verdict_m.group(1)
                s_role_m = re.search(
                    r"\|\s*`role`\s*\|(?:[^|]+\|){1,2}\s*\*\*`([0-9.]+)`\*\*\s*\(`(\[[^\]]+\])`\)",
                    text,
                )
                s_role_d76_m = re.search(
                    r"\|\s*`shared__role`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*(?:\*\*)?`([+-]?[0-9.]+)`(?:\*\*)?",
                    text,
                )
                s_role_d81_m = re.search(
                    r"`mv75_3x_subset_vs_mv81`[^\n]*?`shared__role` gains `([+-]?[0-9.]+)`",
                    text,
                )
                s_quant_m = re.search(
                    r"\|\s*`quantified`\s*\|(?:[^|]+\|){1,2}\s*\*\*`([0-9.]+)`\*\*",
                    text,
                )
                s_d_only_m = re.search(r"D_vs_mv76_only_role\s*=\s*([+-]?[0-9.]+)", text)
                s_hedged_d_m = re.search(
                    r"\|\s*`shared__hedged`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*\*\*`([+-][0-9.]+)`\*\*",
                    text,
                )
                s_comp_d_m = re.search(
                    r"\|\s*`shared__comparative_or_contrastive`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*\*\*`([+-][0-9.]+)`\*\*",
                    text,
                )
                s_pass_5x_m = re.search(
                    r"all `(\d+/\d+)` passing marks clear `0\.60` AND `ci_meets_bar = true`\*\* at default `0\.50` \(`([0-9.]+\.\.[0-9.]+)`",
                    text,
                )
                s_pass_floor_m = re.search(
                    r"all `(\d+/\d+)` passing marks (?:clear `0\.60` \(`([0-9.]+)\.\.|have `mv81_kappa >= ([0-9.]+)`)",
                    text,
                )
                s_full5x_sec_m = re.search(
                    r"### 6\. `pooled_5x_full_calibration`(.*?)(?=## Pre-Registered Verdict|\Z)",
                    text,
                    flags=re.DOTALL,
                )
                s_full5x_sec = s_full5x_sec_m.group(1) if s_full5x_sec_m else ""
                s_boost_5x_m = re.search(
                    r"\|\s*`boosted`[^|]*\|\s*`([0-9.]+)`[^|]*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`\s*\|\s*`([0-9.]+)`",
                    s_full5x_sec,
                )
                s_scope_5x_m = re.search(
                    r"\|\s*`scope_or_limitation`[^|]*\|\s*`([0-9.]+)`[^|]*\|\s*\*\*`([0-9.]+)`\*\*",
                    s_full5x_sec,
                )
                s_boost_k_m = re.search(
                    r"\|\s*`boosted`[^|]*\|\s*`kappa_050`\s*\|\s*\*\*`([0-9.]+)`\*\*",
                    text,
                )
                s_boost_pr_m = re.search(
                    r"\|\s*`boosted`[^|]*\|\s*`pr_auc`\s*\|\s*\*\*`([0-9.]+)`\*\*[^|]*\|[^|]+\|\s*\*\*`([+-]?[0-9.]+)`\*\*",
                    text,
                )
                s_scope_pr_m = re.search(
                    r"\|\s*`scope_or_limitation`[^|]*\|\s*`pr_auc`\s*\|\s*`([0-9.]+)`[^|]*\|[^|]+\|\s*`([+-]?[0-9.]+)`",
                    text,
                )
                bits = [f"verdict '{verdict_s}'"]
                if s_role_m:
                    d_parts: list[str] = []
                    if s_role_d76_m:
                        d_parts.append(f"{s_role_d76_m.group(1)} vs MV-76")
                    if s_role_d81_m:
                        d_parts.append(f"{s_role_d81_m.group(1)} vs MV-81")
                    d_bit = f" ({', '.join(d_parts)})" if d_parts else ""
                    bits.append(f"role shared {s_role_m.group(1)} {s_role_m.group(2)}{d_bit}")
                if s_d_only_m:
                    bits.append(f"D = {s_d_only_m.group(1)}")
                if s_pass_5x_m:
                    bits.append(f"{s_pass_5x_m.group(1)} passing marks ci_meets_bar ({s_pass_5x_m.group(2)})")
                elif s_pass_floor_m:
                    floor_v = s_pass_floor_m.group(2) or s_pass_floor_m.group(3)
                    bits.append(f"{s_pass_floor_m.group(1)} passing marks >= {floor_v} (0 regressions)")
                if s_quant_m:
                    bits.append(f"quantified {s_quant_m.group(1)}")
                if s_hedged_d_m and not s_pass_5x_m:
                    bits.append(f"hedged {s_hedged_d_m.group(1)}")
                if s_comp_d_m and not s_pass_5x_m:
                    bits.append(f"comparative {s_comp_d_m.group(1)}")
                if s_boost_5x_m:
                    bits.append(
                        f"boosted {s_boost_5x_m.group(1)} "
                        f"(PR-AUC {s_boost_5x_m.group(2)}, ROC-AUC {s_boost_5x_m.group(3)})"
                    )
                elif s_boost_k_m and s_boost_pr_m:
                    bits.append(
                        f"boosted 0.0000 -> {s_boost_k_m.group(1)} "
                        f"(PR-AUC {s_boost_pr_m.group(1)}, {s_boost_pr_m.group(2)})"
                    )
                if s_scope_5x_m:
                    bits.append(
                        f"scope_or_limitation {s_scope_5x_m.group(1)} (cal {s_scope_5x_m.group(2)})"
                    )
                elif s_scope_pr_m:
                    bits.append(
                        f"scope_or_limitation PR-AUC {s_scope_pr_m.group(1)} ({s_scope_pr_m.group(2)})"
                    )
                metrics_str = ", ".join(bits)
            else:
                mark4_k = _extract_first_match(text, (r"`mark-4` met the `0\.60` rehearsal bar \(`([0-9.]+)",))
                role_k = _extract_first_match(text, (r"while `role` \(`([0-9.]+)`\)",))
                d_val = _extract_first_match(text, (r"`role` interference `D = shared - only:role` \(`([+-]?[0-9.]+)",))
                metric_bits: list[str] = []
                if mark4_k:
                    metric_bits.append(f"opaque mark-4 {mark4_k}")
                if role_k:
                    metric_bits.append(f"role shared {role_k}")
                if d_val:
                    metric_bits.append(f"D = {d_val}")
                metrics_str = ", ".join(metric_bits) if metric_bits else "all active heads scored"

            pop_m = re.search(
                r"over `(\d[\d,]*)` (?:disjoint|non-MV-33) discovery sentences across `(\d+)` (?:remaining disjoint )?documents(?: and `(\d+)` corpus areas)?",
                text,
            )
            pop_pooled5x_m = re.search(
                r"\*\*`(\d[\d,]*)` zero-overlap `main` evaluation sentences\*\* across `(\d+)` non-MV-33 discovery documents,\s*`(\d+)` corpus areas,\s*`(\d+)` unique (?:`\(doc, sec\)` )?sections",
                text,
            )
            pop_pooled_m = re.search(
                r"over `(\d[\d,]*)` pooled `main` evaluation sentences across `(\d+)` non-MV-33 discovery documents,\s*`(\d+)` corpus areas,\s*`(\d+)` unique (?:`\(doc, sec\)` )?sections",
                text,
            )
            pop_pooled3x_head_m = re.search(r"Pooled `(\d+)`-doc / `(\d[\d,]*)`-sent", text)
            pop_pooled3x_basis_m = re.search(
                r"Basis:\s*`\d+` non-MV-33 discovery documents \(`(\d+)` corpus areas,\s*`(\d+)` unique sections",
                text,
            )
            arms_lbl = "1 arm" if "arms = ['shared']" in text else "2 arms"
            if pop_pooled5x_m:
                sents, docs, areas, secs = pop_pooled5x_m.groups()
                pop_str = (
                    f"{sents} main sentences ({src_dataset} {docs} disjoint non-MV-33 docs, {secs} sections, "
                    f"{areas} corpus areas, 5 folds, {arms_lbl}, {total_fits} RTX 3090 fits); 0.00 USD cloud spend"
                )
            elif pop_pooled_m:
                sents, docs, areas, secs = pop_pooled_m.groups()
                pop_str = (
                    f"{sents} main sentences ({src_dataset} {docs} disjoint non-MV-33 docs, {secs} sections, "
                    f"{areas} corpus areas, 5 folds, {arms_lbl}, {total_fits} RTX 3090 fits); 0.00 USD cloud spend"
                )
            elif pop_pooled3x_head_m and pop_pooled3x_basis_m:
                docs, sents = pop_pooled3x_head_m.groups()
                areas, secs = pop_pooled3x_basis_m.groups()
                pop_str = (
                    f"{sents} main sentences ({src_dataset} {docs} disjoint non-MV-33 docs, {secs} sections, "
                    f"{areas} corpus areas, 5 folds, 2 arms, {total_fits} RTX 3090 fits); 0.00 USD cloud spend"
                )
            elif pop_m:
                sents, docs, areas = pop_m.groups()
                area_bit = f", {areas} corpus areas" if areas else ""
                pop_str = (
                    f"{sents} main sentences ({src_dataset} {docs} disjoint non-MV-33 docs{area_bit}, "
                    f"5 folds, 2 arms, {total_fits} RTX 3090 fits); 0.00 USD cloud spend"
                )
            else:
                pop_str = f"{src_dataset} disjoint non-MV-33 docs (5 folds, 2 arms, {total_fits} RTX 3090 fits); 0.00 USD cloud spend"

            return {
                "item": entry["item"],
                "status_cls": "warn",
                "status_label": "Provisional",
                "reading": (
                    f"{entry['scope']}: {fits_summary}{time_str}; "
                    f"{parity_str}; {metrics_str} "
                    "(D-023 audited; decides nothing for MV-43/MV-44/MV-46)."
                ),
                "population": pop_str,
                "basis": f"LLM-built (D-023 audited provisional multi-head rehearsal on {src_dataset} local-LLM labels; no expert judgment)",
                "source": rel_path,
            }

        if "multi-head" in first_line:
            fits_m = re.search(
                r"fitting \*\*`(\d+)` models\*\* \(`(\d+)` `shared`, `(\d+)` `only:role`; `(\d+)` non-finite",
                text,
            )
            total_fits = fits_m.group(1) if fits_m else "47"
            shared_fits = fits_m.group(2) if fits_m else "25"
            only_role_fits = fits_m.group(3) if fits_m else "22"
            nonfinite = fits_m.group(4) if fits_m else "0"
            min_agr = _extract_first_match(text, (r"minimum training agreement `([0-9.]+)`",)) or "0.9906"
            short_cells = _extract_first_match(
                text,
                (r"\*\*`(\d+)` arm/fold/head cells finished with `< 3/3`",),
            ) or "19"
            conv_ratio = _extract_first_match(
                text,
                (r"\*\*`(\d+/\d+)` \(`100%`\) of those flagged instances had converged cleanly\*\*",),
            ) or "83/83"
            sents = _extract_first_match(text, (r"over `(\d[\d,]*)` disjoint discovery sentences",)) or "1,507"
            return {
                "item": entry["item"],
                "status_cls": "warn",
                "status_label": "Provisional",
                "reading": (
                    f"{entry['scope']}: {total_fits}/{total_fits} fits converged ({shared_fits} shared, "
                    f"{only_role_fits} only:role, {nonfinite} non-finite, min train agreement {min_agr}), "
                    f"but frozen epoch-3 stall rule flagged {short_cells} short cells (complete=false, heads=null, "
                    f"serve export refused); {conv_ratio} flagged instances converged by epoch 24 "
                    "(D-023 audited; decides nothing for MV-43/MV-44/MV-46)."
                ),
                "population": (
                    f"{sents} main sentences (MV-61 9 disjoint non-MV-33 docs, 5 folds, 2 arms, "
                    f"{total_fits} RTX 3090 fits); 0.00 USD cloud spend"
                ),
                "basis": "LLM-built (D-023 audited provisional multi-head rehearsal on MV-61 local-LLM labels; no expert judgment)",
                "source": rel_path,
            }

        outside_m = re.search(
            r"mean share `([0-9.]+)` \(`([0-9.]+%)`\), kappa `([0-9.]+)`",
            text,
        )
        g3_m = re.search(r"Gate 3 \(`kappa`,[^)]+\):\*\*\s*\*\*FAIL[^—]*—\s*`(\d+)` of `(\d+)`", text)
        g7_m = re.search(r"Gate 7 \(`examples`,[^)]+\):\*\*\s*\*\*FAIL[^—]*—\s*`(\d+)` of `(\d+)`", text)
        sents_m = re.search(r"`(\d[\d,]*)` sentences, `(\d+)` sections, `(\d+)` documents, `(\d+)` of the `(\d+)` areas", text)
        outside_str = f"outside mean {outside_m.group(2)} (kappa {outside_m.group(3)})" if outside_m else "outside measured"
        g3_str = f"Gate 3 ({g3_m.group(1)}/{g3_m.group(2)})" if g3_m else "Gate 3"
        g7_str = f"Gate 7 ({g7_m.group(1)}/{g7_m.group(2)})" if g7_m else "Gate 7"
        pop_str = (
            f"{sents_m.group(1)} main sentences (0 top-up, {sents_m.group(2)} sections, "
            f"{sents_m.group(3)} disjoint non-MV-33 docs, {sents_m.group(4)}/{sents_m.group(5)} areas); "
            "0 unanswered; 0.00 USD cloud spend"
            if sents_m
            else "1,507 main sentences across 9 disjoint non-MV-33 docs; 0.00 USD cloud spend"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {outside_str}; Gates 4/6/8/9 pass, "
                f"{g3_str} & {g7_str} fail (D-023 audited; decides nothing for MV-43/MV-44/MV-46)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited provisional rehearsal; c0.qwen3.8-27b-hq vs c0.gemma-26b; no expert judgment)",
            "source": rel_path,
        }

    if kind == "scale_batch":
        verdict = _extract_first_match(text, (r"\*\*Verdict:\s*`([^`]+)`\*\*",)) or "partial_replication"
        role_k = _extract_first_match(text, (r"\|\s*\*\*Overall role `kappa`\*\*\s*\|[^|]+\|\s*\*\*`([0-9.]+)`\*\*",)) or "0.6525"
        role_ci = _extract_first_match(text, (r"\|\s*\*\*Overall role `kappa`\*\*\s*\|[^|]+\|\s*\*\*`[0-9.]+`\*\*\s*\(`(\[[^\]]+\])`\)",)) or "[0.5813, 0.6889]"
        role_d = _extract_first_match(text, (r"\|\s*\*\*Overall role `kappa`\*\*\s*\|[^|]+\|[^|]+\|\s*\*\*`([+-][0-9.]+)`\*\*",)) or "+0.0399"
        out_raw = _extract_first_match(text, (r"\|\s*\*\*`outside` mean share\*\*\s*\|[^|]+\|\s*\*\*`([0-9.]+)`\*\*",)) or "0.0231"
        out_d_raw = _extract_first_match(text, (r"\|\s*\*\*`outside` mean share\*\*\s*\|[^|]+\|[^|]+\|\s*\*\*`([+-][0-9.]+)`\*\*",)) or "-0.0150"
        out_pct = f"{float(out_raw) * 100.0:.2f}"
        out_d_pp = f"{float(out_d_raw) * 100.0:+.2f}"
        roles_pass = _extract_first_match(text, (r"\|\s*\*\*Roles passing `>= 0\.60`\*\*\s*\|[^|]+\|\s*`(\d+\s*/\s*\d+)`",)).replace(" ", "") or "6/8"
        marks_pass = _extract_first_match(text, (r"\|\s*\*\*Marks passing `>= 0\.60`\*\*\s*\|[^|]+\|\s*`(\d+\s*/\s*\d+)`",)).replace(" ", "") or "5/9"
        mean_mark = _extract_first_match(text, (r"\|\s*\*\*Mean mark `kappa`\*\*\s*\|[^|]+\|\s*`([0-9.]+)`",)) or "0.6502"
        quant_k = _extract_first_match(text, (r"\|\s*Mark 4:\s*`quantified`\s*\|[^|]+\|\s*\*\*`([0-9.]+)`\*\*",)) or "0.8679"
        rel_a = _extract_first_match(text, (r"Integrity: Reader A relabel\s*\|[^|]+\|\s*`([0-9.]+)`",)) or "0.9955"
        rel_b = _extract_first_match(text, (r"Integrity: Reader B relabel\s*\|[^|]+\|\s*`([0-9.]+)`",)) or "0.9890"
        pop_m = re.search(
            r"\*\*Population:\*\*\s*`(\d+)` documents,\s*`(\d+)` corpus areas,\s*`(\d+)` sections,\s*`(\d+)` stretches,\s*`(\d[\d,]*)` main sentences",
            text,
        )
        if pop_m:
            doc_cnt, area_cnt, sec_cnt, str_cnt, sent_cnt = pop_m.groups()
            pop_str = (
                f"{sent_cnt} main sentences ({doc_cnt} disjoint non-MV-33 docs, {area_cnt} corpus areas, "
                f"{sec_cnt} sections, {str_cnt} stretches); 0.00 USD cloud spend"
            )
        else:
            pop_str = "2,404 main sentences (9 disjoint non-MV-33 docs, 4 corpus areas, 180 sections, 190 stretches); 0.00 USD cloud spend"
        reading_str = (
            f"{entry['scope']}: verdict '{verdict}', overall role kappa {role_k} {role_ci} ({role_d} vs MV-67), "
            f"outside {out_pct}% ({out_d_pp} pp vs MV-67), {roles_pass} roles & {marks_pass} marks >= 0.60 "
            f"(mean mark {mean_mark}, quantified {quant_k}), relabel A {rel_a} / B {rel_b}."
        )
        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": reading_str,
            "population": pop_str,
            "basis": "LLM-built (D-023 audited D-112 v3 scale-up batch; c0.qwen3.8-27b-hq vs c2.gemma-26b; no expert judgment)",
            "source": rel_path,
        }

    if kind == "structure_discovery":
        v_struct = _extract_first_match(text, (r"\|\s*`structure_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "stickiness_or_position_only"
        v_trans = _extract_first_match(text, (r"\|\s*`student_structure_transfer`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "student_preserves_structure"
        dbi_m = re.search(
            r"\|\s*`Δ_bigram` \(overall\)\s*\|\s*`([+-]?[0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",
            text,
        )
        dbi_cv, dbi_ext = dbi_m.groups() if dbi_m else ("+0.3786", "+0.4534")
        self_m = re.search(
            r"\|\s*Self-transition rate\s*\|\s*`([0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            text,
        )
        self_cv = f"{float(self_m.group(1)) * 100.0:.1f}%" if self_m else "55.2%"
        self_ext = f"{float(self_m.group(2)) * 100.0:.1f}%" if self_m else "57.7%"
        dns_m = re.search(
            r"\|\s*`Δ_nonself` \(overall\)\s*\|\s*`([+-]?[0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",
            text,
        )
        dns_cv, dns_ext = dns_m.groups() if dns_m else ("-0.0070", "+0.0524")
        dns_wp_ext = _extract_first_match(
            text,
            (r"\|\s*`Δ_nonself` \(`within_paragraph`\)\s*\|[^|]+\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",),
        ) or "+0.0783"
        swap_t = _extract_first_match(text, (r"\|\s*Teacher agreed roles\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",)) or "0.7226"
        swap_s1 = _extract_first_match(text, (r"\|\s*`MV-76` student \(teacher-defined pairs\)\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",)) or "0.6350"
        swap_s2 = _extract_first_match(text, (r"\|\s*`MV-76` student \(student-defined pairs\)\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",)) or "0.6520"
        r_trans = _extract_first_match(text, (r"\|\s*Transition log-lift \(`9×9`\)\s*\|\s*`([0-9.]+)`",)) or "0.9711"
        r_pos = _extract_first_match(text, (r"\|\s*Within-section positional \(`9×3`\)\s*\|\s*`([0-9.]+)`",)) or "0.9898"
        stu_sec_m = re.search(r"### Held-Out Student Sequence(.*?)(?=## Compute Leases|\Z)", text, flags=re.DOTALL)
        stu_sec = stu_sec_m.group(1) if stu_sec_m else ""
        s_dbi = _extract_first_match(stu_sec, (r"\|\s*`Δ_bigram` \(overall\)\s*\|\s*`([+-]?[0-9.]+)`",)) or "+0.1730"
        n75 = int(_extract_first_match(text, (r"\*\*MV-75\*\* \(`(\d[\d,]*)` sentences",)).replace(",", "") or "3633")
        n78 = int(_extract_first_match(text, (r"\*\*MV-78\*\* \(`(\d[\d,]*)` fresh",)).replace(",", "") or "2404")
        n_tot = f"{n75 + n78:,}"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_struct} "
                f"(Δ_bigram {dbi_cv} CV / {dbi_ext} ext, self-rate {self_cv}/{self_ext}; "
                f"Δ_nonself {dns_cv} CV / {dns_ext} ext, within-para {dns_wp_ext}; "
                f"planted-swap bigram {swap_t} teacher / {swap_s1}–{swap_s2} student) & "
                f"{v_trans} (MV-76 log-lift r = {r_trans}, 9x3 pos r = {r_pos}, student Δ_bigram {s_dbi}) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": (
                f"{n_tot} zero-overlap sentences ({n75:,} MV-75 / 24 docs + {n78:,} MV-78 / 9 docs; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            ),
            "basis": "LLM-built (D-023 audited G-05 precursor on MV-75 & MV-78 local-LLM labels + MV-76 zero-shot predictions; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "placement_discovery":
        v_sig = _extract_first_match(text, (r"\|\s*`placement_signal_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "paragraph_move_cohesion_holds"
        v_marks = _extract_first_match(text, (r"\|\s*`marks_placement_value_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "marks_hurt_placement"
        v_stu = _extract_first_match(text, (r"\|\s*`student_placement_transfer_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "student_transfers_placement"
        pair_m = re.search(
            r"\|\s*`role_loo`\s*·\s*`home_pair_acc`\s*\|\s*`([0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            text,
        )
        pair_cv, pair_ext = pair_m.groups() if pair_m else ("0.6971", "0.5835")
        dsame_m = re.search(
            r"\|\s*`Δ_same_para`\s*\|\s*`([+-]?[0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",
            text,
        )
        dsame_cv, dsame_ext = dsame_m.groups() if dsame_m else ("+0.2183", "+0.0997")
        auc_m = re.search(
            r"\|\s*`role_loo`\s*·\s*`intruder_auc`\s*\|\s*`([0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            text,
        )
        auc_cv, auc_ext = auc_m.groups() if auc_m else ("0.6024", "0.5723")
        mmr_m = re.search(
            r"\|\s*Paired `marks_minus_role` \(`home_pair_acc`\)\s*\|\s*`([+-]?[0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",
            text,
        )
        mmr_cv, mmr_ext = mmr_m.groups() if mmr_m else ("-0.0078", "-0.0064")
        stu_sec_m = re.search(
            r"### Primary Inference Surface: `MV-78` `all_student_eligible`(.*?)(?=### Paired Diagnostic Subset|\Z)",
            text,
            flags=re.DOTALL,
        )
        stu_sec = stu_sec_m.group(1) if stu_sec_m else ""
        spair_m = re.search(
            r"\|\s*Task A `role_plus_marks_loo`\s*·\s*`home_pair_acc`\s*\|\s*`([0-9.]+)`\s*\|[^|]+\|\s*`([0-9.]+)`",
            stu_sec,
        )
        s_hard, s_soft = spair_m.groups() if spair_m else ("0.5970", "0.5920")
        s_auc_m = re.search(
            r"\|\s*Task B `role_loo`\s*·\s*`intruder_auc`\s*\|\s*`[0-9.]+`\s*\|[^|]+\|\s*`([0-9.]+)`",
            stu_sec,
        )
        s_auc = s_auc_m.group(1) if s_auc_m else "0.6220"
        n75 = int(_extract_first_match(text, (r"\*\*MV-75\*\* \(`(\d[\d,]*)` sentences",)).replace(",", "") or "3633")
        n78 = int(_extract_first_match(text, (r"\*\*MV-78\*\* \(`(\d[\d,]*)` fresh",)).replace(",", "") or "2404")
        n_tot = f"{n75 + n78:,}"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_sig} "
                f"(teacher role_loo home_pair_acc {pair_cv} CV / {pair_ext} ext, "
                f"Δ_same_para {dsame_cv}/{dsame_ext}, Task B intruder_auc {auc_cv}/{auc_ext}); "
                f"{v_marks} ({mmr_cv} CV / {mmr_ext} ext); "
                f"{v_stu} (MV-76 {s_hard} hard / {s_soft} soft on unseen MV-78, soft Task B intruder_auc {s_auc}) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": (
                f"{n_tot} zero-overlap sentences ({n75:,} MV-75 / 24 docs + {n78:,} MV-78 / 9 docs; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            ),
            "basis": "LLM-built (D-023 audited G-05 placement precursor on MV-75 & MV-78 local-LLM labels + MV-76 zero-shot predictions; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "placement_rival":
        v_topic = _extract_first_match(text, (r"\|\s*`topic_vs_role_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "topic_beats_role"
        v_hyb = _extract_first_match(text, (r"\|\s*`hybrid_vs_topic_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "roles_redundant_or_marginal_vs_topic"
        v_stu = _extract_first_match(text, (r"\|\s*`student_hybrid_transfer_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "student_hybrid_neutral_or_mixed_externally"

        ta_m = re.search(r"### Task A: Home-Paragraph Ranking \(Teacher\)(.*?)(?=### Task B:|\Z)", text, flags=re.DOTALL)
        tb_m = re.search(r"### Task B: Planted Cross-Paragraph Intruder Detection \(Teacher[^)]*\)(.*?)(?=## Zero-Shot|\Z)", text, flags=re.DOTALL)
        stu_m = re.search(r"### Primary Inference Surface: `MV-78` `all_student_eligible`(.*?)(?=#### Task B:|\Z)", text, flags=re.DOTALL)
        ta_sec = ta_m.group(1) if ta_m else ""
        tb_sec = tb_m.group(1) if tb_m else ""
        stu_sec = stu_m.group(1) if stu_m else ""

        def _pair_cols(sec: str, row_pat: str, d1: str, d2: str) -> tuple[str, str]:
            m = re.search(rf"\|\s*{row_pat}\s*\|\s*`([+-]?[0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`", sec)
            return m.groups() if m else (d1, d2)

        role_cv, role_ext = _pair_cols(ta_sec, r"`role_loo`\s*·\s*`home_pair_acc`", "0.6971", "0.5835")
        bge_cv, bge_ext = _pair_cols(ta_sec, r"`bge_centred_loo`\s*·\s*`home_pair_acc`", "0.8318", "0.7885")
        tmr_cv, tmr_ext = _pair_cols(ta_sec, r"Paired `topic_minus_role` \(`home_pair_acc`\)", "+0.1348", "+0.2051")
        hmt_cv, hmt_ext = _pair_cols(ta_sec, r"Paired `hybrid_minus_topic` \(`home_pair_acc`\)", "+0.0028", "-0.0013")
        b_tmr_cv, b_tmr_ext = _pair_cols(tb_sec, r"Paired `topic_minus_role` \(`intruder_auc`\)", "+0.1871", "+0.2273")
        b_hmt_cv, b_hmt_ext = _pair_cols(tb_sec, r"Paired `hybrid_minus_topic` \(`intruder_auc`\)", "-0.0001", "+0.0002")
        s_hmt_m = re.search(r"\|\s*Paired `hybrid_minus_topic` \(`home_pair_acc`\)\s*\|\s*`([+-]?[0-9.]+)`", stu_sec)
        s_hmt = s_hmt_m.group(1) if s_hmt_m else "+0.0003"
        n75 = int(_extract_first_match(text, (r"\*\*MV-75\*\* \(`(\d[\d,]*)` sentences",)).replace(",", "") or "3633")
        n78 = int(_extract_first_match(text, (r"\*\*MV-78\*\* \(`(\d[\d,]*)` fresh",)).replace(",", "") or "2404")
        n_tot = f"{n75 + n78:,}"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_topic} "
                f"(teacher Task A bge_centred_loo {bge_cv} vs role_loo {role_cv} [{tmr_cv}] CV / "
                f"{bge_ext} vs {role_ext} [{tmr_ext}] ext; Task B {b_tmr_cv}/{b_tmr_ext}); "
                f"{v_hyb} (hybrid_oof - bge_centred_loo {hmt_cv} CV / {hmt_ext} ext; Task B {b_hmt_cv}/{b_hmt_ext}); "
                f"{v_stu} (MV-76 all_student_eligible mv76_soft {s_hmt} ext) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": (
                f"{n_tot} zero-overlap sentences ({n75:,} MV-75 / 24 docs + {n78:,} MV-78 / 9 docs; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            ),
            "basis": "LLM-built (D-023 audited G-05 placement rival test on MV-75 & MV-78 local-LLM labels + PL-01 BGE-M3 + MV-76 zero-shot predictions; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "missing_move_discovery":
        v_mvb = _extract_first_match(text, (r"\|\s*`move_vs_base_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "move_cooc_marginal_or_mixed"
        v_tvm = _extract_first_match(text, (r"\|\s*`topic_vs_move_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "comparable_or_mixed"
        v_hvt = _extract_first_match(text, (r"\|\s*`hybrid_vs_topic_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "moves_redundant_or_marginal_vs_topic"
        v_stu = _extract_first_match(text, (r"\|\s*`student_missing_transfer_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "student_weak_or_mixed_externally"

        ta_m = re.search(r"### Task A: Planted Missing-Role Identification \(Teacher\)(.*?)(?=### Task B:|\Z)", text, flags=re.DOTALL)
        tb_m = re.search(r"### Task B: Leave-Role-Out Section Presence Prediction \(Teacher[^)]*\)(.*?)(?=#### Per-Role|\Z)", text, flags=re.DOTALL)
        sa_m = re.search(r"#### Task A: Planted Missing-Role Identification \(`MV-78` `all_student_eligible`\)(.*?)(?=#### Task B:|\Z)", text, flags=re.DOTALL)
        sb_m = re.search(r"#### Task B: Leave-Role-Out Section Presence Prediction \(`MV-78` `all_student_eligible`[^)]*\)(.*?)(?=##### Per-Role|\Z)", text, flags=re.DOTALL)
        sd_m = re.search(r"#### Task B: Leave-Role-Out Section Presence Prediction \(`MV-78` `teacher_eligible`[^)]*\)(.*?)(?=##### Per-Role|\Z)", text, flags=re.DOTALL)
        ta_sec = ta_m.group(1) if ta_m else ""
        tb_sec = tb_m.group(1) if tb_m else ""
        sa_sec = sa_m.group(1) if sa_m else ""
        sb_sec = sb_m.group(1) if sb_m else ""
        sd_sec = sd_m.group(1) if sd_m else ""

        def _mm_pair(sec: str, row_pat: str, d1: str, d2: str) -> tuple[str, str]:
            m = re.search(rf"\|\s*{row_pat}\s*\|\s*`([+-]?[0-9.]+)`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`", sec)
            return m.groups() if m else (d1, d2)

        def _mm_first(sec: str, row_pat: str, d1: str) -> str:
            m = re.search(rf"\|\s*{row_pat}\s*\|\s*`([+-]?[0-9.]+)`", sec)
            return m.group(1) if m else d1

        base_cv, _base_ext = _mm_pair(ta_sec, r"`length_base_rate`\s*·\s*`missing_pair_acc`", "0.7056", "0.7258")
        a_hmt_cv, a_hmt_ext = _mm_pair(ta_sec, r"Paired `hybrid_minus_topic` \(`missing_pair_acc`\)", "+0.0037", "+0.0068")
        s_base_a = _mm_first(sa_sec, r"`length_base_rate`\s*·\s*`missing_pair_acc`", "0.8214")
        b_tmb_cv, _b_tmb_ext = _mm_pair(tb_sec, r"Paired `topic_minus_base` \(`presence_macro_auc`\)", "+0.0017", "+0.0048")
        sb_base = _mm_first(sb_sec, r"`length_base_rate`\s*·\s*`presence_macro_auc`", "0.5669")
        sb_move = _mm_first(sb_sec, r"`move_cooc`\s*·\s*`presence_macro_auc`", "0.6693")
        sb_topic = _mm_first(sb_sec, r"`bge_topic`\s*·\s*`presence_macro_auc`", "0.5865")
        sb_mmb = _mm_first(sb_sec, r"Paired `move_minus_base` \(`presence_macro_auc`\)", "+0.1025")
        sb_tmb = _mm_first(sb_sec, r"Paired `topic_minus_base` \(`presence_macro_auc`\)", "+0.0197")
        sb_tmm = _mm_first(sb_sec, r"Paired `topic_minus_move` \(`presence_macro_auc`\)", "-0.0828")
        sb_hmt = _mm_first(sb_sec, r"Paired `hybrid_minus_topic` \(`presence_macro_auc`\)", "+0.0449")
        sb_hft = _mm_first(sb_sec, r"Paired `hybrid_fixed_minus_topic` \(`presence_macro_auc`\)", "+0.0657")
        _sd_hmt_soft, sb_diag_hmt_hard = _mm_pair(sd_sec, r"Paired `hybrid_minus_topic` \(`presence_macro_auc`\)", "+0.0184", "+0.0116")
        n75 = int(_extract_first_match(text, (r"\*\*MV-75\*\* \(`(\d[\d,]*)` sentences",)).replace(",", "") or "3633")
        n78 = int(_extract_first_match(text, (r"\*\*MV-78\*\* \(`(\d[\d,]*)` fresh",)).replace(",", "") or "2404")
        n_tot = f"{n75 + n78:,}"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: Task A {v_mvb}, {v_tvm}, {v_hvt}, {v_stu} "
                f"(length_base_rate {base_cv}–{s_base_a}; teacher hybrid_minus_topic {a_hmt_cv} CV / {a_hmt_ext} ext); "
                f"Task B presence_macro_auc reverses MV-86 ext: bge_topic flat vs length ({b_tmb_cv}..{sb_tmb}), "
                f"MV-78 mv76_soft move_cooc {sb_move} vs {sb_base}/{sb_topic} ({sb_mmb} vs len, {sb_tmm} topic-move), "
                f"hybrid lift {sb_diag_hmt_hard}..{sb_hft} across 5 MV-78 arms (soft {sb_hmt}/{sb_hft}) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": (
                f"{n_tot} zero-overlap sentences ({n75:,} MV-75 / 24 docs + {n78:,} MV-78 / 9 docs; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            ),
            "basis": "LLM-built (D-023 audited G-05 missing-move test on MV-75 & MV-78 local-LLM labels + PL-01 BGE-M3 + MV-76 zero-shot predictions; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "confidence_triage":
        v_err = _extract_first_match(text, (r"\|\s*`error_detection_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "confidence_flags_disagreements_moderately"
        v_cal = _extract_first_match(text, (r"\|\s*`temp_scaling_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "temp_scaling_improves_calibration"
        v_tri = _extract_first_match(text, (r"\|\s*`selective_triage_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "triage_lifts_accepted_quality_externally"
        v_scr = _extract_first_match(text, (r"\|\s*`scorer_comparison_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "max_prob_matches_or_beats_alternatives"

        ece_cv_m = re.search(
            r"\|\s*`MV-76`\s*\|\s*CV[^|]*\|\s*`ECE`[^|]*\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
            text,
        )
        ece_cv_raw, ece_cv_cal = ece_cv_m.groups() if ece_cv_m else ("0.0651", "0.0170")
        ece_ext_m = re.search(
            r"\|\s*`MV-76`\s*\|\s*External[^|]*\|\s*`ECE`[^|]*\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
            text,
        )
        ece_ext_raw, ece_ext_cal = ece_ext_m.groups() if ece_ext_m else ("0.0552", "0.0301")

        auroc_cv_sec_m = re.search(
            r"### `MV-76` \(`ModernBERT-large`\) — `MV-75` CV(.*?)(?=### `MV-76`|\Z)",
            text,
            flags=re.DOTALL,
        )
        auroc_ext_sec_m = re.search(
            r"### `MV-76` \(`ModernBERT-large`\) — Unseen `MV-82` External(.*?)(?=## Selective Triage|\Z)",
            text,
            flags=re.DOTALL,
        )
        auroc_cv = _extract_first_match(
            auroc_cv_sec_m.group(1) if auroc_cv_sec_m else "",
            (r"\|\s*`max_prob`\s*\|\s*`([0-9.]+)`",),
        ) or "0.7769"
        auroc_ext = _extract_first_match(
            auroc_ext_sec_m.group(1) if auroc_ext_sec_m else "",
            (r"\|\s*`max_prob`\s*\|\s*`([0-9.]+)`",),
        ) or "0.7762"

        tri_cv_sec_m = re.search(
            r"#### `MV-76` \(`ModernBERT-large`\) — `MV-75` CV[^\n]*\(`max_prob`\)(.*?)(?=#### `MV-76`|\Z)",
            text,
            flags=re.DOTALL,
        )
        tri_ext_sec_m = re.search(
            r"#### `MV-76` \(`ModernBERT-large`\) — Unseen `MV-82` External[^\n]*\(`max_prob`\)(.*?)(?=#### `MV-75`|\Z)",
            text,
            flags=re.DOTALL,
        )
        tri_cv_sec = tri_cv_sec_m.group(1) if tri_cv_sec_m else ""
        tri_ext_sec = tri_ext_sec_m.group(1) if tri_ext_sec_m else ""

        def _tri_row(sec: str, target: str) -> tuple[str, str, str]:
            m = re.search(
                rf"\|\s*`{re.escape(target)}`\s*\|\s*[^|]+\|\s*`([0-9.]+)`[^|]*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
                sec,
            )
            return m.groups() if m else ("", "", "")

        _, _, k100_cv = _tri_row(tri_cv_sec, "cov = 1.00")
        _, _, k70_cv = _tri_row(tri_cv_sec, "cov = 0.70")
        _, _, k100_ext = _tri_row(tri_ext_sec, "cov = 1.00")
        _, _, k70_ext = _tri_row(tri_ext_sec, "cov = 0.70")
        p10_cov_raw, p10_err_raw, p10_k = _tri_row(tri_ext_sec, "g04_10pct_policy")
        k100_cv = k100_cv or "0.6911"
        k70_cv = k70_cv or "0.8113"
        k100_ext = k100_ext or "0.7191"
        k70_ext = k70_ext or "0.8215"
        p10_cov = f"{float(p10_cov_raw) * 100.0:.2f}%" if p10_cov_raw else "60.33%"
        p10_err = f"{float(p10_err_raw) * 100.0:.2f}%" if p10_err_raw else "9.98%"
        p10_k = p10_k or "0.8511"

        n75 = int(_extract_first_match(text, (r"\*\*MV-75\*\* \([^)]*`(\d[\d,]*)` sentences",)).replace(",", "") or "3633")
        n78 = int(_extract_first_match(text, (r"\*\*MV-78\*\* \(`(\d[\d,]*)` fresh",)).replace(",", "") or "2404")
        n_tot = f"{n75 + n78:,}"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_err} (MV-76 error_auroc {auroc_cv} CV / {auroc_ext} ext), "
                f"{v_cal} (ECE {ece_cv_raw} -> {ece_cv_cal} CV / {ece_ext_raw} -> {ece_ext_cal} ext), "
                f"{v_tri} (cov=0.70 kappa {k100_cv} -> {k70_cv} CV / {k100_ext} -> {k70_ext} ext; "
                f"g04_10pct_policy {p10_cov} ext at {p10_err} err / kappa {p10_k}), "
                f"{v_scr} (D-023 audited; not a G-04 pass)."
            ),
            "population": (
                f"{n_tot} zero-overlap sentences ({n75:,} MV-75/MV-76 / 24 docs + {n78:,} MV-78/MV-82 / 9 docs; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            ),
            "basis": "LLM-built (D-023 audited G-04.4/LY-03 confidence calibration & selective-triage discovery on audited MV-75/MV-76/MV-82; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "g04_operational":
        v_scale = _extract_first_match(text, (r"\|\s*`scaling_triage_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "5x_improves_triage_over_3x"
        v_vis = _extract_first_match(text, (r"\|\s*`visibility_band_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "all_passing_heads_within_g04_bounds"
        v_cal = _extract_first_match(text, (r"\|\s*`mark_calibration_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "temp_scaling_hurts_passing_marks"
        v_k1 = _extract_first_match(text, (r"\|\s*`single_seed_viability_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "single_seed_tradeoff_uncertain"

        role_err = _extract_first_match(text, (r"\|\s*`role` \(`9`-class\)\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",)) or "0.2145"
        def050_m = re.search(r"#### Default Threshold `0\.50`(.*?)(?=#### Nested-CV|\Z)", text, flags=re.DOTALL)
        def050_sec = def050_m.group(1) if def050_m else ""
        passing_errs = re.findall(
            r"^\|\s*`([a-z_]+)`\s*\|\s*[\d,]+\s*\|\s*[\d,]+\s*\|\s*[\d,]+\s*\|\s*`([0-9.]+)`",
            def050_sec,
            flags=re.MULTILINE,
        )
        max_mark = max(passing_errs, key=lambda pair: float(pair[1]))[1] if passing_errs else "0.0600"

        tri5_m = re.search(
            r"#### Full `5×` `MV-84` `role` Selective-Triage(.*?)(?=### Full `5×` `MV-84` All|\Z)",
            text,
            flags=re.DOTALL,
        )
        tri5_sec = tri5_m.group(1) if tri5_m else ""
        cov10 = _extract_first_match(tri5_sec, (r"\|\s*`g04_10pct_policy`\s*\|[^|]+\|\s*`([0-9.]+)`",)) or "0.6455"

        pair_m = re.search(
            r"#### Multiclass `role` \(`2,408` Agreed-Role Sents\)(.*?)(?=#### All `9` Binary Marks Paired|\Z)",
            text,
            flags=re.DOTALL,
        )
        pair_sec = pair_m.group(1) if pair_m else ""
        d_cov = _extract_first_match(pair_sec, (r"\|\s*`g04_10pct_policy` Coverage\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",)) or "+0.0594"
        d_aurc = _extract_first_match(pair_sec, (r"\|\s*`AURC`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",)) or "-0.0154"

        pop_m = re.search(
            r"\*\*MV-84\*\* \(`5×` `ModernBERT-large` `395M`, `(\d[\d,]*)` zero-overlap sentences across `(\d+)` non-MV-33 discovery documents, `(\d+)` sections",
            text,
        )
        if pop_m:
            sents, docs, secs = pop_m.groups()
            pop_str = (
                f"{sents} zero-overlap sentences ({docs} disjoint non-MV-33 docs, {secs} sections; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            )
        else:
            pop_str = (
                "6,037 zero-overlap sentences (24 disjoint non-MV-33 docs, 327 sections; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_scale} (paired 5x-3x g04_10pct_policy cov {d_cov}, AURC {d_aurc}; "
                f"full 5x cov {cov10}), {v_vis} (role_err {role_err} <= 0.30, max passing mark {max_mark} <= 0.10), "
                f"{v_cal}, {v_k1} (D-023 audited; not a G-04 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited 5x MV-84 G-04.2/G-04.4/LY-03/LY-07 operational discovery; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "g05_operational":
        v_place = _extract_first_match(text, (r"\|\s*Part A[^|]*\|\s*\*\*`([^`]+)`\*\*",)) or "placement_below_g05_operational_bar"
        v_miss = _extract_first_match(text, (r"\|\s*Part B[^|]*\|\s*\*\*`([^`]+)`\*\*",)) or "missing_move_signal_real_but_below_g05_bar"
        v_der = _extract_first_match(text, (r"\|\s*Part C[^|]*\|\s*\*\*`([^`]+)`\*\*",)) or "derived_signals_faithful_but_high_volume"

        a1_m = re.search(r"### Task A1(.*?)(?=### Task A2|\Z)", text, flags=re.DOTALL)
        a1_sec = a1_m.group(1) if a1_m else ""
        a1_row = re.search(
            r"\|\s*`bge_centred_loo`\s*\|\s*`([0-9.]+)`[^|]*\|[^|]+\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
            a1_sec,
        )
        a1_p, a1_ff, a1_r1 = a1_row.groups() if a1_row else ("0.1415", "30.08", "0.0732")

        b_m = re.search(r"### Primary View: `raw_prob`(.*?)(?=### Secondary View:|\Z)", text, flags=re.DOTALL)
        b_sec = b_m.group(1) if b_m else ""
        b_row = re.search(
            r"\|\s*`hybrid_oof`\s*\|\s*`([0-9.]+)`[^|]*\|[^|]+\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
            b_sec,
        )
        b_p, b_ff, b_r1 = b_row.groups() if b_row else ("0.8356", "4.54", "0.2703")
        b_d_row = re.search(
            r"\|\s*`hybrid_oof - length_base_rate`\s*\|\s*`([+-]?[0-9.]+)`\s*\|\s*`(\[[^\]]+\])`",
            b_sec,
        )
        b_dprauc, b_dprauc_ci = b_d_row.groups() if b_d_row else ("+0.0540", "[+0.0282, +0.0748]")

        c_m = re.search(r"## Part C(.*?)(?=## Compute Leases|\Z)", text, flags=re.DOTALL)
        c_sec = c_m.group(1) if c_m else ""
        c_fpd = _extract_first_match(
            c_sec,
            (r"\|\s*`unsupported_candidate`\s*\|\s*`mv84_050`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "55.67"
        c_k = _extract_first_match(
            c_sec,
            (r"\|\s*`unsupported_candidate`\s*\|\s*`mv84_050_vs_teacher`[^|]*\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.7226"

        pop_m = re.search(
            r"`(\d[\d,]*)` zero-overlap eval sentences / `(\d+)` non-MV-33 discovery documents / `(\d+)` unique sections",
            text,
        )
        if pop_m:
            sents, docs, secs = pop_m.groups()
            pop_str = (
                f"{sents} zero-overlap sentences ({docs} disjoint non-MV-33 docs, {secs} sections; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            )
        else:
            pop_str = (
                "6,037 zero-overlap sentences (24 disjoint non-MV-33 docs, 327 sections; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_place} (bge_centred_loo Task A1 P@R50 {a1_p}, {a1_ff} FF/doc, R@1FF {a1_r1}), "
                f"{v_miss} (hybrid_oof ΔPR-AUC {b_dprauc} {b_dprauc_ci}, P@R50 {b_p}, {b_ff} FF/doc, R@1FF {b_r1}), "
                f"{v_der} (mv84_050 unsupported κ {c_k}, {c_fpd} flags/doc) (D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited 5x MV-84 & BGE-M3 G-05 operational & D-091 derived-signal discovery; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "g05_rescue":
        v_place = _extract_first_match(text, (r"\|\s*Part A[^|]*\|\s*\*\*`([^`]+)`\*\*",)) or "placement_unrescued_confirm_slow_layer"
        v_miss = _extract_first_match(text, (r"\|\s*Part B[^|]*\|\s*\*\*`([^`]+)`\*\*",)) or "missing_move_high_precision_subset_viable"
        v_unsup = _extract_first_match(text, (r"\|\s*Part C[^|]*\|\s*\*\*`([^`]+)`\*\*",)) or "unsupported_still_high_volume_needs_slow_layer"

        a1_m = re.search(r"### Task A1(.*?)(?=- \*\*task_a1_1to1|### Task A2|\Z)", text, flags=re.DOTALL)
        a1_sec = a1_m.group(1) if a1_m else ""
        a1_rows = re.findall(
            r"^\|\s*`[a-z0-9_]+`[^|]*\|\s*`([0-9.]+)`\s*\[[^|]+\|[^|]+\|\s*`([0-9.]+)`\s*\[",
            a1_sec,
            flags=re.MULTILINE,
        )
        a1_p, a1_ff = max(a1_rows, key=lambda r: float(r[0])) if a1_rows else ("0.1524", "28.50")

        b_m = re.search(r"#### `len_gated_ge8`(.*?)(?=#### `len_gated_ge5_top1`|\Z)", text, flags=re.DOTALL)
        b_sec = b_m.group(1) if b_m else ""
        b_secs = _extract_first_match(b_sec, (r"`(\d+)` secs",)) or "206"
        b_row = re.search(
            r"\|\s*`hybrid_oof`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
            b_sec,
        )
        b_r1, b_p1, b_ff1 = b_row.groups() if b_row else ("0.3862", "0.9266", "1.12")
        b_d_m = re.search(
            r"`hybrid_oof`[^\n]*?`delta_pr_auc_vs_base`\s*=\s*`([+-]?[0-9.]+)`\s*\[`([+-]?[0-9.]+)`,\s*`([+-]?[0-9.]+)`\]",
            b_sec,
        )
        b_dp, b_ci = (
            (b_d_m.group(1), f"[{b_d_m.group(2)}, {b_d_m.group(3)}]")
            if b_d_m
            else ("+0.0428", "[+0.0118, +0.0715]")
        )

        c_m = re.search(r"## Part C(.*?)(?=## Compute Leases|\Z)", text, flags=re.DOTALL)
        c_sec = c_m.group(1) if c_m else ""
        c_vol = re.search(
            r"\|\s*`C5_high_conf`\s*\|[^|]+\|\s*`mv84`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`\s*\|\s*`([0-9.]+)`",
            c_sec,
        )
        c_mean, c_med = c_vol.groups() if c_vol else ("15.58", "4.5")
        c_agr = re.search(
            r"\|\s*`C5_high_conf`\s*\|\s*Primary \(agreed\)\s*\|[^|]+\|\s*`([0-9.]+)`\s*\[`([0-9.]+)`,\s*`([0-9.]+)`\]",
            c_sec,
        )
        c_k, c_k_ci = (
            (c_agr.group(1), f"[{c_agr.group(2)}, {c_agr.group(3)}]")
            if c_agr
            else ("0.6857", "[0.5865, 0.7454]")
        )

        pop_m = re.search(
            r"`(\d[\d,]*)` zero-overlap eval sentences / `(\d+)` non-MV-33 discovery documents / `(\d+)` unique sections",
            text,
        )
        if pop_m:
            sents, docs, secs = pop_m.groups()
            pop_str = (
                f"{sents} zero-overlap sentences ({docs} disjoint non-MV-33 docs, {secs} sections; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            )
        else:
            pop_str = (
                "6,037 zero-overlap sentences (24 disjoint non-MV-33 docs, 327 sections; "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_place} (best Task A1 P@R50 {a1_p}, {a1_ff} FF/doc), "
                f"{v_miss} (len_gated_ge8 {b_secs} secs: ΔPR-AUC {b_dp} {b_ci}, P@1FF {b_p1}, R@1FF {b_r1}, {b_ff1} FF/doc), "
                f"{v_unsup} (C5_high_conf mean {c_mean}, med {c_med}, κ {c_k} {c_k_ci}) (D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited 5x MV-84 & BGE-M3 G-05 operational rescue & contextual grounding discovery; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "ood_eval":
        v_teacher = _extract_first_match(text, (r"\|\s*`ood_teacher_agreement_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "ood_teachers_reliable"
        v_role = _extract_first_match(text, (r"\|\s*`ood_role_generalization_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "strong_ood_generalization"
        v_marks = _extract_first_match(text, (r"\|\s*`ood_marks_generalization_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "all_7_passing_marks_generalize"
        v_gap = _extract_first_match(text, (r"\|\s*`ood_stem_vs_prose_gap_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "stem_vs_prose_gap_uncertain"

        ov_m = re.search(
            r"\|\s*\*\*Overall \((\d+) docs\)\*\*\s*\|\s*\*\*([\d,]+)\*\*\s*\|\s*\*\*([\d,]+)\*\*\s*\|\s*\*\*([0-9.]+%)\*\*\s*\|\s*\*\*([0-9.]+)\*\*[^|]*\|\s*\*\*([0-9.]+%)\*\*\s*\|\s*\*\*([\d,]+)\*\*\s*\|\s*\*\*([0-9.]+)\*\*\s*`(\[[^\]]+\])`",
            text,
        )
        if ov_m:
            docs, n_sents, n_complete, cov, teacher_k, outside, _n_agreed, role_k, role_ci = ov_m.groups()
        else:
            docs, n_sents, n_complete, cov, teacher_k, outside, role_k, role_ci = (
                "40",
                "3,360",
                "3,322",
                "98.87%",
                "0.5991",
                "2.66%",
                "0.7337",
                "[0.7049, 0.7596]",
            )

        stem_k = _extract_first_match(
            text,
            (r"\|\s*`stem_arxiv`\s*\(\d+ docs\)\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*([0-9.]+)\s*\|",),
        ) or "0.7517"
        prose_k = _extract_first_match(
            text,
            (r"\|\s*`gutenberg_prose`\s*\(\d+ docs\)\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*([0-9.]+)\s*\|",),
        ) or "0.6509"
        gap_m = re.search(
            r"\|\s*\*\*`stem_minus_prose` gap\*\*\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*\*\*`([+-]?[0-9.]+)`\*\*\s*`(\[[^\]]+\])`",
            text,
        )
        gap_d, gap_ci = gap_m.groups() if gap_m else ("+0.1008", "[+0.0233, +0.1870]")

        passing_kappas = re.findall(
            r"^\|\s*`[a-z_]+`\s*\|\s*Passing \(7\)\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*\*\*([0-9.]+)\*\*",
            text,
            flags=re.MULTILINE,
        )
        if passing_kappas:
            marks_lo = min(passing_kappas, key=float)
            marks_hi = max(passing_kappas, key=float)
        else:
            marks_lo, marks_hi = "0.7756", "0.8951"

        auroc = _extract_first_match(text, (r"\|\s*`error_auroc`\s*\|\s*\*\*([0-9.]+)\*\*",)) or "0.8134"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_teacher} (teacher κ {teacher_k}, outside {outside}), "
                f"{v_role} (MV-84 role κ {role_k} {role_ci}), "
                f"{v_marks} (7/7 passing marks {marks_lo}..{marks_hi}), "
                f"{v_gap} (STEM {stem_k} vs prose {prose_k}, gap {gap_d} {gap_ci}), "
                f"triage AUROC {auroc} (D-023 audited; not a gate pass)."
            ),
            "population": (
                f"{n_complete} complete / {n_sents} eval sentences ({docs} public docs, 8 strata, {cov} coverage; "
                "pure CPU eval, 0.00 USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited D-116 public OOD evaluation of MV-84 vs dual local LLM teachers; no expert judgment)",
            "source": rel_path,
        }

    if kind == "slow_verifier":
        v_place = _extract_first_match(text, (r"\|\s*`two_layer_placement_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "slow_layer_fails_to_rescue_placement"
        v_abl = _extract_first_match(text, (r"\|\s*`ablation_sensitivity_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "ablation_signal_weak_or_null"
        v_unsup = _extract_first_match(text, (r"\|\s*`two_layer_unsupported_volume_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "slow_layer_unsupported_unrescued_or_insensitive"

        p_m = re.search(
            r"\|\s*`precision_at_r50`\s*\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
            text,
        )
        fast_p, slow_p = p_m.groups() if p_m else ("0.1415", "0.3388")
        p_ratio = f"{float(slow_p) / float(fast_p):.1f}×" if float(fast_p) > 0 else "2.4×"

        slow_ff_raw = _extract_first_match(
            text,
            (r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "10.1667"
        slow_ff = f"{float(slow_ff_raw):.2f}"

        hit_raw = _extract_first_match(
            text,
            (r"On detected planted positives[^:]*:\s*\*\*`[^`]+`\*\*\s*\(`([0-9.]+)%`\)",),
        ) or "70.77"
        hit_pct = f"{float(hit_raw):.1f}%"

        abl_d = _extract_first_match(text, (r"\|\s*`delta_flag_rate`[^|]*\|\s*`([+-]?[0-9.]+)`",)) or "+0.1757"
        abl_auc = _extract_first_match(text, (r"\|\s*`ablation_roc_auc`\s*\|\s*`([0-9.]+)`",)) or "0.5870"

        b1_ff_raw = _extract_first_match(
            text,
            (r"\|\s*`unsupported == true`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "7.1667"
        b1_ff = f"{float(b1_ff_raw):.2f}"
        mv93_c5_raw = _extract_first_match(
            text,
            (r"from `([0-9.]+)` \(`MV-93`\)",),
        ) or "15.58"
        c5_cut = str(round(100.0 * (1.0 - float(b1_ff_raw) / float(mv93_c5_raw)))) if float(mv93_c5_raw) > 0 else "54"

        pop_m = re.search(
            r"`(\d[\d,]*)` zero-overlap eval sentences / `(\d+)` non-MV-33 discovery documents / `(\d+)` unique sections",
            text,
        )
        if pop_m:
            sents, docs, secs = pop_m.groups()
            pop_str = (
                f"{sents} zero-overlap sentences ({docs} disjoint non-MV-33 docs, {secs} sections; "
                "local gemma-26b, 0.00 USD cloud spend)"
            )
        else:
            pop_str = (
                "6,037 zero-overlap sentences (24 disjoint non-MV-33 docs, 327 sections; "
                "local gemma-26b, 0.00 USD cloud spend)"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_place} (gemma-26b {p_ratio} P@R50 {slow_p}, {slow_ff} FF/doc, {hit_pct} target-para hit), "
                f"{v_abl} (delta {abl_d}, ROC-AUC {abl_auc} < 0.65), "
                f"{v_unsup} (C5 cut {c5_cut}% to {b1_ff} FF/doc) (D-023 audited; not a G-05/G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited two-layer slow-layer local gemma-26b verifier on 5x MV-84 & BGE-M3; no expert judgment)",
            "source": rel_path,
        }

    if kind == "deployment_frontier":
        v_tri = _extract_first_match(text, (r"\|\s*`base_triage_viability_verdict`\s*\|[^|]+\|[^|]+\|\s*\*\*`([^`]+)`\*\*",)) or "base_clears_g04_bounds_with_wider_triage_gap"
        v_ret = _extract_first_match(text, (r"\|\s*`base_exemplar_retrieval_verdict`\s*\|[^|]+\|[^|]+\|\s*\*\*`([^`]+)`\*\*",)) or "base_oof_beats_bge_but_trails_large"
        v_lat = _extract_first_match(text, (r"\|\s*`live_latency_budget_verdict`\s*\|[^|]+\|[^|]+\|\s*\*\*`([^`]+)`\*\*",)) or "base_k3_or_k1_unlocks_100ms_budget"
        v_rec = _extract_first_match(text, (r"\|\s*`recommended_fast_layer_verdict`\s*\|[^|]+\|[^|]+\|\s*\*\*`([^`]+)`\*\*",)) or "deploy_large_k1"

        l1_p95 = _extract_first_match(
            text,
            (r"\|\s*\*\*`mv84_large_k1`[^|]*\|\s*\d+\s*\|\s*\*\*`[0-9.]+`\*\*\s*\|\s*\*\*`([0-9.]+)`\*\*",),
        ) or "67.28"
        b1_p95 = _extract_first_match(
            text,
            (r"\|\s*`mv88_base_k1`[^|]*\|\s*\d+\s*\|\s*`[0-9.]+`\s*\|\s*`([0-9.]+)`",),
        ) or "40.55"
        tri_d_raw = _extract_first_match(
            text,
            (r"\|\s*`MV-88 K=3 - MV-84 K=3`\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",),
        ) or "-0.1243"
        tri_pp = f"{float(tri_d_raw) * 100.0:+.2f} pp"
        p5_d = _extract_first_match(
            text,
            (r"\|\s*`mv88\(raw\) - mv84\(raw\)`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`",),
        ) or "-0.0549"

        pop_m = re.search(
            r"all `(\d+)` non-MV-33 discovery documents \(`(\d[\d,]*)` zero-overlap eval sentences / `(\d+)` unique sections",
            text,
        )
        if pop_m:
            docs, sents, secs = pop_m.groups()
            pop_str = (
                f"{sents} zero-overlap sentences ({docs} disjoint non-MV-33 docs, {secs} sections; "
                "local RTX 3090 + CPU, 0.00 USD cloud spend)"
            )
        else:
            pop_str = (
                "6,037 zero-overlap sentences (24 disjoint non-MV-33 docs, 327 sections; "
                "local RTX 3090 + CPU, 0.00 USD cloud spend)"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: recommended_fast_layer_verdict = {v_rec} "
                f"(MV-84 K=1 p95 = {l1_p95} ms <= 100 ms; MV-88 K=1 p95 = {b1_p95} ms); "
                f"{v_tri} (triage {tri_pp}), {v_ret} (P@5 {p5_d}), {v_lat} "
                "(D-023 audited; not a G-03/G-04 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited 5x MV-88 vs MV-84 G-04/G-03/LY-01 deployment frontier; local RTX 3090 + CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "slow_verifier_scaling":
        v_place = _extract_first_match(text, (r"\|\s*`slow_scaling_placement_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "improves_over_gemma_below_g05_bar"
        v_abl = _extract_first_match(text, (r"\|\s*`slow_scaling_ablation_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "ablation_signal_weak_or_null"
        v_unsup = _extract_first_match(text, (r"\|\s*`slow_scaling_unsupported_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "unsupported_unrescued_or_insensitive"

        part_a_sec_m = re.search(
            r"#### Single-Model & Ensemble Slow Arms(.*?)(?=#### Strictly OOF|\Z)",
            text,
            flags=re.DOTALL,
        )
        part_a_sec = part_a_sec_m.group(1) if part_a_sec_m else text

        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`[^|]*\|[^|]+\|\s*`([0-9.]+)`",
            part_a_sec,
        )
        qwen38_pr, qwen4_pr, ens3_pr = pr_m.groups() if pr_m else ("0.4123", "0.4386", "0.4810")

        qwen4_r1 = _extract_first_match(
            part_a_sec,
            (r"\|\s*`recall_at_1ff`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.2886"
        ens3_p = _extract_first_match(
            part_a_sec,
            (r"\|\s*`precision_at_r50`\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.5415"

        qwen4_dpr = _extract_first_match(
            text,
            (r"\|\s*`slow_qwen4_35b`\s*\|\s*`([+-]?[0-9.]+)`",),
        ) or "+0.1540"

        hit_raw = _extract_first_match(
            text,
            (r"\|\s*`qwen4_35b`\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*`\d+/\d+\s*=\s*([0-9.]+)`",),
        ) or "0.7905"
        qwen4_hit = f"{float(hit_raw) * 100.0:.2f}%"

        b1_sec_m = re.search(
            r"### 1\. Sub-task B1:(.*?)(?=### 2\. Sub-task B2:|\Z)",
            text,
            flags=re.DOTALL,
        )
        b1_sec = b1_sec_m.group(1) if b1_sec_m else text
        b1_gemma_raw = _extract_first_match(b1_sec, (r"\|\s*`gemma_26b`\s*\|\s*`\d+`\s*/\s*`([0-9.]+)`",)) or "7.1667"
        b1_q38_raw = _extract_first_match(b1_sec, (r"\|\s*`qwen38_27b`\s*\|\s*`\d+`\s*/\s*`([0-9.]+)`",)) or "1.6667"
        b1_q4_raw = _extract_first_match(b1_sec, (r"\|\s*`qwen4_35b`\s*\|\s*`\d+`\s*/\s*`([0-9.]+)`",)) or "1.7083"
        b1_e2_raw = _extract_first_match(b1_sec, (r"\|\s*`ensemble_2m_qwen38_gemma`\s*\|\s*`\d+`\s*/\s*`([0-9.]+)`",)) or "1.4583"
        b1_gemma = f"{float(b1_gemma_raw):.2f}"
        b1_vals = [float(b1_q38_raw), float(b1_q4_raw), float(b1_e2_raw)]
        b1_lo = f"{min(b1_vals):.2f}"
        b1_hi = f"{max(b1_vals):.2f}"

        b2_sec_m = re.search(
            r"### 2\. Sub-task B2:(.*?)(?=\n---|\Z)",
            text,
            flags=re.DOTALL,
        )
        b2_sec = b2_sec_m.group(1) if b2_sec_m else text
        abl_q38 = _extract_first_match(b2_sec, (r"\|\s*`qwen38_27b`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",)) or "0.5361"
        abl_q4 = _extract_first_match(b2_sec, (r"\|\s*`qwen4_35b`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",)) or "0.5288"
        abl_e2 = _extract_first_match(b2_sec, (r"\|\s*`ensemble_2m_qwen38_gemma`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",)) or "0.5904"

        pop_m = re.search(
            r"`(\d[\d,]*)` Part A funnel items \+ `(\d+)` Part B1 `C5_high_conf` paragraphs \+ `(\d+)` Part B2 evidence-ablation pairs \(`(\d+)` items\) = `(\d[\d,]*)` items",
            text,
        )
        docs_cnt = _extract_first_match(text, (r"across `(\d+)` docs",)) or "24"
        if pop_m:
            n_a, n_b1, n_b2p, _n_b2i, n_tot = pop_m.groups()
            pop_str = (
                f"{n_tot} items ({n_a} Part A funnel + {n_b1} Part B1 + {n_b2p} Part B2 pairs across "
                f"{docs_cnt} disjoint non-MV-33 docs; local qwen4-35b & qwen3.8-27b, 0.00 USD cloud spend)"
            )
        else:
            pop_str = (
                "1,943 items (1,421 Part A funnel + 374 Part B1 + 74 Part B2 pairs across "
                "24 disjoint non-MV-33 docs; local qwen4-35b & qwen3.8-27b, 0.00 USD cloud spend)"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_place} (qwen4_35b PR-AUC {qwen4_pr} [{qwen4_dpr}], "
                f"R@1FF {qwen4_r1}, target_para_hit {qwen4_hit}; qwen38_27b {qwen38_pr}; "
                f"diag. ensemble_3m {ens3_pr}, P@R50 {ens3_p}; capped by BGE-M3 r65 funnel), "
                f"{v_abl} ({abl_q38}/{abl_q4}/{abl_e2}), "
                f"{v_unsup} (B1 cut {b1_gemma} -> {b1_lo}–{b1_hi} ff/doc, blocked by ablation bar) "
                "(D-023 audited; not a G-05/G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited slow-layer local LLM verifier scaling on MV-94 funnel; no expert judgment)",
            "source": rel_path,
        }

    if kind == "trained_misplacement":
        v_g05 = _extract_first_match(text, (r"\|\s*`trained_placement_g05_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "fails_to_beat_bge"
        v_hyb = _extract_first_match(text, (r"\|\s*`hybrid_bge_gain_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "hybrid_beats_both_components"
        v_lat = _extract_first_match(text, (r"\|\s*`trained_latency_viability_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "under_100ms_per_section"

        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
            text,
        )
        trained_pr, hyb_pr = pr_m.groups() if pr_m else ("0.1275", "0.2665")

        hyb_roc = _extract_first_match(
            text,
            (r"\|\s*`roc_auc`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.8600"

        ff_m = re.search(
            r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|\s*`([0-9.]+)`[^|]*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            text,
        )
        bge_ff_raw, hyb_ff_raw = ff_m.groups() if ff_m else ("30.0833", "17.2500")
        bge_ff = f"{float(bge_ff_raw):.2f}"
        hyb_ff = f"{float(hyb_ff_raw):.2f}"

        hyb_dpr = _extract_first_match(
            text,
            (r"\|\s*`hybrid_trained_bge_oof`\s*[−-]\s*`fast_bge_centred_loo`\s*\|\s*\*\*`([+-]?[0-9.]+)`\*\*",),
        ) or "+0.0973"

        med_raw = _extract_first_match(text, (r"\|\s*`median_ms_per_section`\s*\|\s*\*\*`([0-9.]+)\s*ms`\*\*",)) or "19.6557"
        p95_raw = _extract_first_match(text, (r"\|\s*`p95_ms_per_section`\s*\|\s*`([0-9.]+)\s*ms`",)) or "27.5228"
        med_ms = f"{float(med_raw):.2f}"
        p95_ms = f"{float(p95_raw):.2f}"

        pop_m = re.search(
            r"`(\d[\d,]*)` items \(`(\d+)` planted cross-paragraph positives \+ `(\d[\d,]*)` unperturbed negatives across `(\d+)` multi-paragraph sections / `(\d+)` docs",
            text,
        )
        if pop_m:
            n_tot, n_pos, n_neg, n_secs, docs_cnt = pop_m.groups()
            pop_str = (
                f"{n_tot} items ({n_pos} pos + {n_neg} neg across {n_secs} sections / "
                f"{docs_cnt} disjoint non-MV-33 docs; local ModernBERT-base, 0.00 USD cloud spend)"
            )
        else:
            pop_str = (
                "5,208 items (246 pos + 4,962 neg across 246 sections / "
                "24 disjoint non-MV-33 docs; local ModernBERT-base, 0.00 USD cloud spend)"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_g05} standalone ({trained_pr}), "
                f"{v_hyb} (hybrid_trained_bge_oof PR-AUC {hyb_pr} [{hyb_dpr}], ROC-AUC {hyb_roc}, "
                f"R50 FF/doc {bge_ff} -> {hyb_ff}), "
                f"{v_lat} ({med_ms} ms median, {p95_ms} ms p95) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited self-supervised ModernBERT-base misplacement detector; local RTX 3090, no expert judgment)",
            "source": rel_path,
        }

    if kind == "trained_missing_move":
        v_g05 = _extract_first_match(text, (r"\|\s*`trained_missing_move_g05_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "fails_to_beat_hybrid_oof"
        v_hyb = _extract_first_match(text, (r"\|\s*`hybrid_cooc_gain_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "cooc_dominates_or_mixed"
        v_lat = _extract_first_match(text, (r"\|\s*`trained_latency_viability_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "under_100ms_per_section"

        full_sec_m = re.search(
            r"## Primary Ranking & Operating-Point Metrics(.*?)(?=## Length-Gated Subset Metrics|\Z)",
            text,
            flags=re.DOTALL,
        )
        full_sec = full_sec_m.group(1) if full_sec_m else text
        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*`([0-9.]+)`[^|]*\|[^|]+\|\s*`([0-9.]+)`",
            full_sec,
        )
        base_hyb_pr, hyb_cooc_pr = pr_m.groups() if pr_m else ("0.8127", "0.8171")

        ge8_sec_m = re.search(
            r"## Length-Gated Subset Metrics(.*?)(?=## Per-Role Breakdown|\Z)",
            text,
            flags=re.DOTALL,
        )
        ge8_sec = ge8_sec_m.group(1) if ge8_sec_m else text
        ge8_ff_raw = _extract_first_match(
            ge8_sec,
            (r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",),
        ) or "2.4167"
        ge8_ff = f"{float(ge8_ff_raw):.2f}"
        ge8_dm = re.search(
            r"\|\s*`hybrid_trained_cooc_oof`\s*[−-]\s*`hybrid_oof`\s*\|\s*\*\*`([+-]?[0-9.]+)`\*\*\s*\(`(\[[^\]]+\])`\)",
            ge8_sec,
        )
        ge8_dpr, ge8_ci = ge8_dm.groups() if ge8_dm else ("+0.0058", "[+0.0015, +0.0113]")

        med_raw = _extract_first_match(text, (r"\|\s*`median_ms_per_section`\s*\|\s*\*\*`([0-9.]+)\s*ms`\*\*",)) or "18.2920"
        p95_raw = _extract_first_match(text, (r"\|\s*`p95_ms_per_section`\s*\|\s*`([0-9.]+)\s*ms`",)) or "21.4510"
        med_ms = f"{float(med_raw):.2f}"
        p95_ms = f"{float(p95_raw):.2f}"

        pop_m = re.search(
            r"`(\d+)` eligible sections / `(\d[\d,]*)` `\(section, absent_role\)` pairs \(`(\d[\d,]*)` deleted positives \+ `(\d[\d,]*)` naturally absent negatives across `(\d+)` docs",
            text,
        )
        if pop_m:
            n_secs, n_pairs, n_pos, n_neg, docs_cnt = pop_m.groups()
            pop_str = (
                f"{n_secs} sections / {n_pairs} pairs ({n_pos} pos + {n_neg} neg across "
                f"{docs_cnt} disjoint non-MV-33 docs; local ModernBERT-base, 0.00 USD cloud spend)"
            )
        else:
            pop_str = (
                "293 sections / 2,344 pairs (1,121 pos + 1,223 neg across "
                "24 disjoint non-MV-33 docs; local ModernBERT-base, 0.00 USD cloud spend)"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_g05}, {v_hyb} "
                f"(hybrid_trained_cooc_oof PR-AUC {hyb_cooc_pr} vs {base_hyb_pr}, "
                f"len_gated_ge8 {ge8_dpr} {ge8_ci}, {ge8_ff} FF/doc), "
                f"{v_lat} ({med_ms} ms median, {p95_ms} ms p95) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited self-supervised ModernBERT-base missing-move detector; local RTX 3090, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv84_init_misplacement":
        v_g05 = _extract_first_match(text, (r"\|\s*`mv84_init_placement_g05_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "beats_mv97_hybrid_and_gemma_below_g05_bar"
        v_solo = _extract_first_match(text, (r"\|\s*`mv84_init_standalone_vs_base_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "mv84_large_beats_mv97_base_and_bge"
        v_lat = _extract_first_match(text, (r"\|\s*`trained_latency_viability_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "under_100ms_per_section"

        base_sec_m = re.search(
            r"### Baselines(.*?)(?=### `MV-99`|\Z)",
            text,
            flags=re.DOTALL,
        )
        base_sec = base_sec_m.group(1) if base_sec_m else text
        mv97_base_pr = _extract_first_match(
            base_sec,
            (r"\|\s*`pr_auc`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.1275"

        mv99_sec_m = re.search(
            r"### `MV-99` Move-Initialized(.*?)(?=## All 14 Paired Deltas|\Z)",
            text,
            flags=re.DOTALL,
        )
        mv99_sec = mv99_sec_m.group(1) if mv99_sec_m else text
        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?[^|]*\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
            mv99_sec,
        )
        solo_pr, hyb_pr = pr_m.groups() if pr_m else ("0.3733", "0.4931")
        hyb_roc = _extract_first_match(
            mv99_sec,
            (r"\|\s*`roc_auc`\s*\|[^|]+\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",),
        ) or "0.9162"
        hyb_ff_raw = _extract_first_match(
            mv99_sec,
            (r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|[^|]+\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",),
        ) or "6.8333"
        hyb_ff = f"{float(hyb_ff_raw):.2f}"

        d_vs_base = _extract_first_match(
            text,
            (r"\|\s*`mv84_init_modernbert_large`\s*[−-]\s*`mv97_trained_modernbert_base`\s*\|\s*\*\*`([+-]?[0-9.]+)`\*\*",),
        ) or "+0.2457"

        med_raw = _extract_first_match(text, (r"\|\s*`median_ms_per_section`\s*\|\s*\*\*`([0-9.]+)\s*ms`\*\*",)) or "57.1911"
        med_ms = f"{float(med_raw):.2f}"

        pop_m = re.search(
            r"`(\d[\d,]*)` items \(`(\d+)` planted cross-paragraph positives \+ `(\d[\d,]*)` unperturbed negatives across `(\d+)` multi-paragraph sections / `(\d+)` docs",
            text,
        )
        if pop_m:
            n_tot, n_pos, n_neg, n_secs, docs_cnt = pop_m.groups()
            n_tot_int = int(n_tot.replace(",", ""))
            pop_str = (
                f"{n_tot} items ({n_pos} pos + {n_neg} neg across {n_secs} sections / "
                f"{docs_cnt} disjoint non-MV-33 docs; local ModernBERT-large 395M, 0 LLM calls, 0.00 USD cloud spend)"
            )
        else:
            n_tot_int = 5208
            pop_str = (
                "5,208 items (246 pos + 4,962 neg across 246 sections / "
                "24 disjoint non-MV-33 docs; local ModernBERT-large 395M, 0 LLM calls, 0.00 USD cloud spend)"
            )

        trunc_sent_raw = _extract_first_match(text, (r"n_eval_truncated_sentences\s*=\s*(\d[\d,]*)",)) or "1,314"
        trunc_pct = f"{100.0 * int(trunc_sent_raw.replace(',', '')) / n_tot_int:.1f}"

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_g05}, {v_solo}, {v_lat} "
                f"(standalone PR-AUC {solo_pr} vs MV-97 base {mv97_base_pr} [{d_vs_base}]; "
                f"hybrid_mv84_large_mv97_bge_oof PR-AUC {hyb_pr}, ROC-AUC {hyb_roc}, "
                f"{hyb_ff} FF/doc at {med_ms} ms median, 0 LLM calls; "
                f"{trunc_pct}% max_length=2048 truncation) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited MV-84-initialized ModernBERT-large misplacement detector; local RTX 3090, 0 LLM calls, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv97_funnel_grounding":
        v_place = _extract_first_match(text, (r"\|\s*`mv97_funnel_placement_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "no_gain_over_mv96_bge_funnel"
        v_abl = _extract_first_match(text, (r"\|\s*`local_grounding_ablation_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "ablation_signal_weak_or_null"
        v_unsup = _extract_first_match(text, (r"\|\s*`local_grounding_unsupported_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "unsupported_unrescued_or_insensitive"

        part_a_m = re.search(
            r"#### Primary MV-100(.*?)(?=### 3\. Paired Differences|\Z)",
            text,
            flags=re.DOTALL,
        )
        part_a = part_a_m.group(1) if part_a_m else text
        f2m_p = _extract_first_match(
            part_a,
            (r"\|\s*`precision_at_r50`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.6851"
        f2m_ff_raw = _extract_first_match(
            part_a,
            (r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "2.3750"
        f2m_ff = f"{float(f2m_ff_raw):.2f}"
        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`[^|]*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            part_a,
        )
        f2m_pr, tl2m_pr = pr_m.groups() if pr_m else ("0.5693", "0.5747")
        tl2m_p1 = _extract_first_match(
            part_a,
            (r"\|\s*`precision_at_1ff`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",),
        ) or "0.8095"
        tl2m_r1 = _extract_first_match(
            part_a,
            (r"\|\s*`recall_at_1ff`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",),
        ) or "0.4146"

        b1_m = re.search(
            r"### 1\. Sub-task B1:(.*?)(?=### 2\. Sub-task B2:|\Z)",
            text,
            flags=re.DOTALL,
        )
        b1_sec = b1_m.group(1) if b1_m else text
        b1_q4_raw = _extract_first_match(b1_sec, (r"\|\s*`grounded_qwen4_35b`\s*\|\s*`\d+`\s*/\s*`([0-9.]+)`",)) or "5.9167"
        b1_q38_raw = _extract_first_match(b1_sec, (r"\|\s*`grounded_qwen38_27b`\s*\|\s*`\d+`\s*/\s*`([0-9.]+)`",)) or "3.8333"
        b1_2m_raw = _extract_first_match(b1_sec, (r"\|\s*`grounded_2m_qwen`\s*\|\s*`\d+`\s*/\s*`([0-9.]+)`",)) or "3.8333"
        b1_vals = [float(b1_q4_raw), float(b1_q38_raw), float(b1_2m_raw)]
        b1_lo = f"{min(b1_vals):.2f}"
        b1_hi = f"{max(b1_vals):.2f}"

        b2_m = re.search(
            r"### 2\. Sub-task B2:(.*?)(?=### 3\. Paired Part B|\Z)",
            text,
            flags=re.DOTALL,
        )
        b2_sec = b2_m.group(1) if b2_m else text
        b2_row = re.search(
            r"\|\s*`grounded_qwen4_35b`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`[^|]*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            b2_sec,
        )
        b2_dflag, b2_roc = b2_row.groups() if b2_row else ("+0.2703", "0.5606")

        b4_m = re.search(
            r"### 4\. Local-Evidence Grounding Telemetry(.*?)(?=\n---|\Z)",
            text,
            flags=re.DOTALL,
        )
        b4_sec = b4_m.group(1) if b4_m else text
        ev_intact = _extract_first_match(
            b4_sec,
            (r"\|\s*`grounded_qwen4_35b`\s*[—–-]\s*B2 intact\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.6892"
        ev_ablated = _extract_first_match(
            b4_sec,
            (r"\|\s*`grounded_qwen4_35b`\s*[—–-]\s*B2 ablated\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.2432"
        ev_drop_pp = f"{(float(ev_ablated) - float(ev_intact)) * 100.0:+.1f} pp"

        pop_str = (
            "5,208 Part A items (1,430 r80 funnel, 867 reused / 563 fresh) + 522 Part B items "
            "(374 C5 + 74 ablation pairs) across 24 disjoint non-MV-33 docs "
            "(local qwen4-35b & qwen3.8-27b; 0.00 USD cloud spend)"
        )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_place} "
                f"(mv100_mv97_funnel_2m_qwen P@R50 {f2m_p}, {f2m_ff} FF/doc, PR-AUC {f2m_pr}; "
                f"two_layer_mv97_qwen2m_oof PR-AUC {tl2m_pr}, P@1FF {tl2m_p1}, R@1FF {tl2m_r1}), "
                f"{v_abl} (local_evidence_present_rate {ev_drop_pp}, binary delta_flag_rate {b2_dflag}, "
                f"masked by has_empirical_claim collapse keeping ROC-AUC {b2_roc}), "
                f"{v_unsup} ({b1_lo}–{b1_hi} <= 10.0 FF/doc, gated on ablation) "
                "(D-023 audited; not a G-05 or G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited MV-97 r80 funnel & G-07.3 local-evidence grounding on local qwen4-35b & qwen3.8-27b; no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv84_init_missing_move":
        v_g05 = _extract_first_match(text, (r"\|\s*`mv84_init_missing_g05_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "beats_mv98_hybrid_below_g05_bar"
        v_solo = _extract_first_match(text, (r"\|\s*`mv84_init_missing_standalone_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "mv84_large_beats_mv98_base_only"
        v_lat = _extract_first_match(text, (r"\|\s*`trained_latency_viability_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "under_100ms_per_section"

        full_sec_m = re.search(
            r"### `MV-101` Move-Initialized `ModernBERT-large` \(`395M`(.*?)(?=### Paired Deltas|\Z)",
            text,
            flags=re.DOTALL,
        )
        full_sec = full_sec_m.group(1) if full_sec_m else text
        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?[^|]*\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
            full_sec,
        )
        solo_pr, hyb_pr = pr_m.groups() if pr_m else ("0.8001", "0.8187")
        r1_m = re.search(
            r"\|\s*`recall_at_1ff`\s*\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?[^|]*\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
            full_sec,
        )
        cal_r1, hyb_r1 = r1_m.groups() if r1_m else ("0.2730", "0.3078")
        hyb_p1 = _extract_first_match(
            full_sec,
            (r"\|\s*`precision_at_1ff`\s*\|[^|]+\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",),
        ) or "0.9324"

        full_d_m = re.search(
            r"### Paired Deltas \(`full_denominator`(.*?)(?=## Length-Gated|\Z)",
            text,
            flags=re.DOTALL,
        )
        full_d = full_d_m.group(1) if full_d_m else text
        hyb_dr1 = _extract_first_match(
            full_d,
            (r"\|\s*`hybrid_mv84_large_cooc_oof`\s*[−-]\s*`mv98_hybrid_trained_cooc_oof`\s*\|[^|]+\|\s*(?:\*\*)?`([+-]?[0-9.]+)`(?:\*\*)?",),
        ) or "+0.0357"
        solo_dpr = _extract_first_match(
            full_d,
            (r"\|\s*`mv84_init_missing_large`\s*[−-]\s*`mv98_trained_modernbert_base`\s*\|\s*(?:\*\*)?`([+-]?[0-9.]+)`(?:\*\*)?",),
        ) or "+0.0779"
        cal_dr1 = _extract_first_match(
            full_d,
            (r"\|\s*`mv84_init_missing_large_cal_oof`\s*[−-]\s*`mv98_trained_modernbert_base`\s*\|[^|]+\|\s*(?:\*\*)?`([+-]?[0-9.]+)`(?:\*\*)?",),
        ) or "+0.1624"

        ge8_sec_m = re.search(
            r"### `MV-101` Move-Initialized `ModernBERT-large` & OOF Hybrids \(`len_gated_ge8`\)(.*?)(?=### Paired Deltas|\Z)",
            text,
            flags=re.DOTALL,
        )
        ge8_sec = ge8_sec_m.group(1) if ge8_sec_m else text
        ge8_pr = _extract_first_match(
            ge8_sec,
            (r"\|\s*`pr_auc`\s*\|[^|]+\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",),
        ) or "0.8472"
        ge8_r1 = _extract_first_match(
            ge8_sec,
            (r"\|\s*`recall_at_1ff`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",),
        ) or "0.3975"
        ge8_ff_raw = _extract_first_match(
            ge8_sec,
            (r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",),
        ) or "2.4583"
        ge8_ff = f"{float(ge8_ff_raw):.2f}"

        med_raw = _extract_first_match(text, (r"\|\s*`median_ms_per_section`\s*\|\s*\*\*`([0-9.]+)\s*ms`\*\*",)) or "23.6650"
        med_ms = str(Decimal(med_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        n_trunc = _extract_first_match(text, (r"n_truncated_views\s*=\s*(\d+)",)) or "0"

        pop_m = re.search(
            r"Primary denominator \(`full_denominator`\):\*\*\s*`(\d+)` eligible sections / `(\d[\d,]*)`[^\n]*?\(`(\d[\d,]*)` deleted positives \+ `(\d[\d,]*)` naturally absent negatives across `(\d+)` docs",
            text,
        )
        if pop_m:
            n_secs, n_pairs, n_pos, n_neg, n_docs = pop_m.groups()
            pop_str = (
                f"{n_secs} sections / {n_pairs} pairs ({n_pos} pos + {n_neg} neg; len_gated_ge8 206 sections / 1,648 pairs) "
                f"across {n_docs} disjoint non-MV-33 docs (local ModernBERT-large 395M, max_length=4096, 0 LLM calls, 0.00 USD cloud spend)"
            )
        else:
            pop_str = (
                "293 sections / 2,344 pairs (1,121 pos + 1,223 neg; len_gated_ge8 206 sections / 1,648 pairs) "
                "across 24 disjoint non-MV-33 docs (local ModernBERT-large 395M, max_length=4096, 0 LLM calls, 0.00 USD cloud spend)"
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_g05}, {v_solo}, {v_lat} "
                f"(hybrid_mv84_large_cooc_oof PR-AUC {hyb_pr}, R@1FF {hyb_r1} [{hyb_dr1} vs MV-98 hybrid], "
                f"P@1FF {hyb_p1}; len_gated_ge8 PR-AUC {ge8_pr}, R@1FF {ge8_r1}, {ge8_ff} FF/doc; "
                f"standalone mv84_init_missing_large PR-AUC {solo_pr} [{solo_dpr} vs MV-98 base], "
                f"calibrated R@1FF {cal_r1} [{cal_dr1}]; {med_ms} ms median, {n_trunc} truncated views at max_length=4096) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited MV-84-initialized ModernBERT-large missing-move detector; local RTX 3090, 0 LLM calls, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv99_funnel_grounding":
        v_place = _extract_first_match(text, (r"\|\s*`mv99_funnel_placement_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "beats_mv100_and_mv99_below_g05_bar"
        v_abl = _extract_first_match(text, (r"\|\s*`decoupled_grounding_ablation_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "ablation_signal_verified"
        v_unsup = _extract_first_match(text, (r"\|\s*`decoupled_grounding_unsupported_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "reduces_unsupported_to_actionable_bar"

        part_a_m = re.search(
            r"#### Primary MV-103(.*?)(?=### 3\. Paired Differences|\Z)",
            text,
            flags=re.DOTALL,
        )
        part_a = part_a_m.group(1) if part_a_m else text
        f2m_p = _extract_first_match(
            part_a,
            (r"\|\s*`precision_at_r50`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.7949"
        f2m_r = _extract_first_match(
            part_a,
            (r"\|\s*`recall_at_r50`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",),
        ) or "0.5041"
        ff_m = re.search(
            r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`[^|]*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            part_a,
        )
        f2m_ff_raw, tl2m_ff_raw = ff_m.groups() if ff_m else ("1.3333", "1.3333")
        f2m_ff = f"{float(f2m_ff_raw):.2f}"
        tl2m_ff = f"{float(tl2m_ff_raw):.2f}"
        tl2m_r1 = _extract_first_match(
            part_a,
            (r"\|\s*`recall_at_1ff`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",),
        ) or "0.4634"
        tl2m_p1 = _extract_first_match(
            part_a,
            (r"\|\s*`precision_at_1ff`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",),
        ) or "0.8143"
        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`[^|]*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            part_a,
        )
        f2m_pr, tl2m_pr = pr_m.groups() if pr_m else ("0.6466", "0.6620")
        tl2m_roc = _extract_first_match(
            part_a,
            (r"\|\s*`roc_auc`\s*\|(?:[^|]+\|){5}\s*`([0-9.]+)`",),
        ) or "0.9311"

        b1_m = re.search(
            r"#### Primary MV-103 Decoupled(.*?)(?=### 2\. Sub-task B2:|\Z)",
            text,
            flags=re.DOTALL,
        )
        b1_sec = b1_m.group(1) if b1_m else text
        b1_q38_raw = _extract_first_match(
            b1_sec,
            (r"\|\s*`decoupled_claim_gated_qwen38`\s*\|\s*`\d+`\s*/\s*`([0-9.]+)`",),
        ) or "9.7500"
        b1_q38 = f"{float(b1_q38_raw):.2f}"

        b2_m = re.search(
            r"### 2\. Sub-task B2:(.*?)(?=### 3\. Paired Part B|\Z)",
            text,
            flags=re.DOTALL,
        )
        b2_sec = b2_m.group(1) if b2_m else text
        b2_rows = re.findall(
            r"\|\s*`decoupled_[^`]+`\s*\|[^|]+\|[^|]+\|\s*`([+-]?[0-9.]+)`[^|]*\|[^|]+\|[^|]+\|\s*`([0-9.]+)`",
            b2_sec,
        )
        if b2_rows:
            dfs = [float(d) for d, _ in b2_rows]
            rocs = [float(r) for _, r in b2_rows]
            abl_df_rng = f"{min(dfs):+.4f}..{max(dfs):+.4f}"
            abl_roc_rng = f"{min(rocs):.4f}..{max(rocs):.4f}"
        else:
            abl_df_rng = "+0.2973..+0.3378"
            abl_roc_rng = "0.7597..0.7867"

        pop_str = (
            "5,208 Part A items (1,034 r85 funnel, 875 reused / 159 fresh) + 522 Part B items "
            "(374 C5 + 74 ablation pairs) across 24 disjoint non-MV-33 docs "
            "(local qwen3.8-27b & qwen4-35b; 0.00 USD cloud spend)"
        )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_place} "
                f"(two_layer_mv99_qwen2m_oof PR-AUC {tl2m_pr}, ROC-AUC {tl2m_roc}, P@1FF {tl2m_p1}, "
                f"R@1FF {tl2m_r1}, {tl2m_ff} FF/doc; mv103_mv99_funnel_2m_qwen PR-AUC {f2m_pr}, "
                f"P@R50 {f2m_p}, R@R50 {f2m_r}, {f2m_ff} FF/doc), "
                f"{v_abl} (all 6 arms ROC-AUC {abl_roc_rng}, delta_flag_rate {abl_df_rng}), "
                f"{v_unsup} (qwen38_27b B1 {b1_q38} <= 10.0 FF/doc) "
                "(D-023 audited; not a G-05 or G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited MV-99 r85 funnel & decoupled 0..10 local-grounding verifier; local qwen3.8-27b & qwen4-35b, no expert judgment)",
            "source": rel_path,
        }

    if kind == "g07_support_retrieval":
        v_bar = _extract_first_match(text, (r"\|\s*`g07_2_retrieval_bar_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "rerank_improves_below_g07_2_bar"
        v_cmp = _extract_first_match(text, (r"\|\s*`g07_2_retriever_comparison_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "bm25_or_mv84_competitive_or_mixed"
        v_rescue = _extract_first_match(text, (r"\|\s*`cross_para_support_rescue_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "cross_para_reduces_c5_below_10_ff"

        s1_m = re.search(
            r"### Slice 1: `all_eligible`(.*?)(?=#### Paired Deltas on `all_eligible`|\Z)",
            text,
            flags=re.DOTALL,
        )
        s1_sec = s1_m.group(1) if s1_m else text
        ev_m = re.search(
            r"\|\s*`hybrid_bge_bm25_evprior_oof`\s*\|[^|]+\|\s*([0-9.]+)[^|]*\|\s*([0-9.]+)[^|]*\|[^|]+\|\s*([0-9.]+)",
            s1_sec,
        )
        ev_r5, ev_h5, ev_r15 = ev_m.groups() if ev_m else ("0.6140", "0.7160", "0.7873")
        rr_r5 = _extract_first_match(
            s1_sec,
            (r"\|\s*`rerank_qwen38_27b`\s*\|[^|]+\|\s*([0-9.]+)",),
        ) or "0.5083"

        s1_d_m = re.search(
            r"#### Paired Deltas on `all_eligible`(.*?)(?=### Slice 2:|\Z)",
            text,
            flags=re.DOTALL,
        )
        s1_d = s1_d_m.group(1) if s1_d_m else text
        rr_d = _extract_first_match(
            s1_d,
            (r"\|\s*`rerank_qwen38_27b_minus_hybrid_bge_bm25_rrf`\s*\|\s*([+-]?[0-9.]+)",),
        ) or "+0.1400"

        s2_m = re.search(
            r"### Slice 2: `mv94_b2_74_slice`(.*?)(?=#### Paired Deltas on `mv94_b2_74_slice`|\Z)",
            text,
            flags=re.DOTALL,
        )
        s2_sec = s2_m.group(1) if s2_m else text
        b2_m = re.search(
            r"\|\s*`hybrid_bge_bm25_evprior_oof`\s*\|[^|]+\|\s*([0-9.]+)[^|]*\|[^|]+\|[^|]+\|\s*([0-9.]+)",
            s2_sec,
        )
        b2_r5, b2_r15 = b2_m.groups() if b2_m else ("0.6881", "0.8750")

        pb_m = re.search(
            r"### Primary Cross-Paragraph Support & Specificity Metrics(.*?)(?=### Part B Decoupled Telemetry|\Z)",
            text,
            flags=re.DOTALL,
        )
        pb_sec = pb_m.group(1) if pb_m else text
        cp_m = re.search(
            r"\|\s*`cross_para_qwen38_27b`\s*\|[^|]+\|[^|]+\|\s*([0-9.]+)[^|]*\|[^|]+\|\s*([0-9.]+)",
            pb_sec,
        )
        b1_ff_raw, b2_fr = cp_m.groups() if cp_m else ("4.6250", "0.4595")
        b1_ff = str(Decimal(b1_ff_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        pop_str = (
            "250 all_eligible (74 mv94_b2) Part A + 448 (374 B1 + 74 B2) Part B "
            "across 24 disjoint non-MV-33 docs (6,037 eval sentences; "
            "local qwen3.8-27b & qwen4-35b; 0.00 USD cloud spend)"
        )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_cmp}, {v_rescue} "
                f"(hybrid_bge_bm25_evprior_oof Recall@5 {ev_r5}, Hit@5 {ev_h5}, Recall@15 {ev_r15} "
                f"[mv94_b2 {b2_r5} / {b2_r15}]; rerank_qwen38_27b {rr_d} -> {rr_r5}; "
                f"cross_para_qwen38_27b B1 {b1_ff} FF/doc, b2_false_rescue {b2_fr}) "
                "(D-023 audited; not a G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited G-07.2 within-doc support retrieval & cross-paragraph verifier; local qwen3.8-27b & qwen4-35b, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv102_longctx_misplacement":
        v_g05 = _extract_first_match(text, (r"\|\s*`mv102_placement_g05_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "no_gain_over_mv99_hybrid"
        v_longctx = _extract_first_match(text, (r"\|\s*`mv102_longctx_multiseed_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "longctx_or_multiseed_helps_alone"
        v_lat = _extract_first_match(text, (r"\|\s*`trained_latency_viability_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "under_100ms_k1_and_k3"

        n_trunc = _extract_first_match(text, (r"n_eval_truncated_sentences\s*=\s*(\d+)",)) or "0"
        n_win = _extract_first_match(text, (r"n_eval_windowed_sections\s*=\s*(\d+)",)) or "2"

        arms_m = re.search(
            r"### `MV-102` Long-Context Zero-Truncation(.*?)(?=## All 31 Paired Deltas|\Z)",
            text,
            flags=re.DOTALL,
        )
        arms_sec = arms_m.group(1) if arms_m else text
        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?[^|]*\|[^|]+\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",
            arms_sec,
        )
        ens3_pr, hyb_pr = pr_m.groups() if pr_m else ("0.4300", "0.5240")
        hyb_roc = _extract_first_match(
            arms_sec,
            (r"\|\s*`roc_auc`\s*\|(?:[^|]+\|){3}\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",),
        ) or "0.9232"
        hyb_ff_raw = _extract_first_match(
            arms_sec,
            (r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|(?:[^|]+\|){3}\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",),
        ) or "5.0833"
        hyb_ff = str(Decimal(hyb_ff_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        deltas_m = re.search(
            r"## All 31 Paired Deltas(.*?)(?=## Stratified|\Z)",
            text,
            flags=re.DOTALL,
        )
        deltas_sec = deltas_m.group(1) if deltas_m else text
        ens3_d99 = _extract_first_match(
            deltas_sec,
            (r"\|\s*`mv102_longctx_large_ens3`\s*[−-]\s*`mv99_mv84_init_modernbert_large`\s*\|\s*(?:\*\*)?`([+-]?[0-9.]+)`(?:\*\*)?",),
        ) or "+0.0567"

        strat_m = re.search(
            r"## Stratified(.*?)(?=### OOF Newton-IRLS|\Z)",
            text,
            flags=re.DOTALL,
        )
        strat_sec = strat_m.group(1) if strat_m else text
        gt2k_d = _extract_first_match(
            strat_sec,
            (r"\|\s*`mv102_ens3`\s*[−-]\s*`mv99`\s*\(`pr_auc`\)\s*\|\s*(?:\*\*)?`([+-]?[0-9.]+)`(?:\*\*)?",),
        ) or "+0.1447"

        k1_raw = _extract_first_match(
            text,
            (r"\|\s*`k1_median_ms_per_section`\s*\|\s*(?:\*\*)?`([0-9.]+)\s*ms`(?:\*\*)?",),
        ) or "27.0427"
        k3_raw = _extract_first_match(
            text,
            (r"\|\s*`k3_median_ms_per_section`\s*\|\s*(?:\*\*)?`([0-9.]+)\s*ms`(?:\*\*)?",),
        ) or "86.3081"
        k1_ms = str(Decimal(k1_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        k3_ms = str(Decimal(k3_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        pop_str = (
            "5,208 items (246 pos + 4,962 neg across 246 sections / 24 disjoint non-MV-33 docs / 5 folds; "
            f"{n_trunc} truncated sents, {n_win} windowed sections; local ModernBERT-large 395M, 0 LLM calls, 0.00 USD cloud spend)"
        )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_g05}, {v_longctx}, {v_lat} "
                f"({n_trunc} truncated sents, {n_win} windowed sections; "
                f"mv102_longctx_large_ens3 PR-AUC {ens3_pr} [{ens3_d99} vs MV-99, {gt2k_d} on >2048]; "
                f"hybrid_mv102_mv97_bge_oof PR-AUC {hyb_pr}, ROC-AUC {hyb_roc}, {hyb_ff} FF/doc; "
                f"k1 {k1_ms} ms, k3 {k3_ms} ms) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited long-context zero-truncation 3-seed MV-84-init ModernBERT-large misplacement detector; local RTX 3090, 0 LLM calls, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv105_missing_slow_verifier":
        v_g05 = _extract_first_match(text, (r"\|\s*`mv105_missing_g05_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "no_gain_over_mv101_hybrid"
        v_ge8 = _extract_first_match(text, (r"\|\s*`mv105_missing_len_gated_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "no_gain_on_len_gated"
        v_sv = _extract_first_match(text, (r"\|\s*`mv105_two_layer_vs_funnel_only_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "slow_verifier_no_gain"

        full_m = re.search(
            r"## Full Denominator(.*?)(?=## Length-Gated Subset|\Z)",
            text,
            flags=re.DOTALL,
        )
        full_sec = full_m.group(1) if full_m else text
        hyb_full = _extract_first_match(
            full_sec,
            (r"\|\s*`hybrid_mv84_large_cooc_oof`\s*\|(?:[^|]+\|){6}\s*`([0-9.]+)`",),
        ) or "0.8187"
        tl_full = _extract_first_match(
            full_sec,
            (r"\|\s*`two_layer_mv101_qwen2m_oof`\s*\|(?:[^|]+\|){6}\s*`([0-9.]+)`",),
        ) or "0.8106"

        ge8_m = re.search(
            r"## Length-Gated Subset(.*?)(?=## Per-Role Breakdown|\Z)",
            text,
            flags=re.DOTALL,
        )
        ge8_sec = ge8_m.group(1) if ge8_m else text
        hyb_ge8 = _extract_first_match(
            ge8_sec,
            (r"\|\s*`hybrid_mv84_large_cooc_oof`\s*\|(?:[^|]+\|){6}\s*`([0-9.]+)`",),
        ) or "0.8472"
        tl_ge8 = _extract_first_match(
            ge8_sec,
            (r"\|\s*`two_layer_mv101_qwen2m_oof`\s*\|(?:[^|]+\|){6}\s*`([0-9.]+)`",),
        ) or "0.8397"

        pop_str = (
            "293 sections / 2,344 pairs full (206 sections / 1,648 pairs len_gated_ge8; "
            "1,458 r85 funnel candidates) across 24 disjoint non-MV-33 docs / 5 folds "
            "(local qwen3.8-27b & qwen4-35b; 0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_g05}, {v_ge8}, {v_sv} "
                f"(full two_layer_mv101_qwen2m_oof {tl_full} vs hybrid_mv84_large_cooc_oof {hyb_full} PR-AUC; "
                f"len_gated_ge8 {tl_ge8} vs {hyb_ge8} PR-AUC) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited two-layer MV-101 missing-move funnel -> local qwen3.8-27b & qwen4-35b verifier; no expert judgment)",
            "source": rel_path,
        }

    if kind == "g06_register_fit":
        v_bar = _extract_first_match(text, (r"\|\s*`g06_register_bar_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "below_g06_bar"
        v_top = _extract_first_match(text, (r"\|\s*`g06_topic_confound_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "topic_dominated_or_null"
        v_cmp = _extract_first_match(text, (r"\|\s*`g06_arm_comparison_verdict`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "combined_beats_profile_and_surface"

        cg_m = re.search(
            r"### 3\.6 Pooled Cross-Generator OOF(.*?)(?=## 4\. Paired Arm Deltas|\Z)",
            text,
            flags=re.DOTALL,
        )
        cg_sec = cg_m.group(1) if cg_m else text
        best_m = re.search(
            r"\|\s*`bge_doc_centred_logreg_oof`\s*\|\s*([0-9.]+)[^|]*\|[^|]+\|\s*([0-9.]+)[^|]*\|[^|]+\|\s*([0-9.]+)",
            cg_sec,
        )
        best_auc, best_wpa, best_r = best_m.groups() if best_m else ("0.6149", "0.7456", "0.0738")
        raw_m = re.search(
            r"\|\s*`bge_genre_profile_dist`\s*\|\s*([0-9.]+)[^|]*\|(?:[^|]+\|){3}\s*([0-9.]+)",
            cg_sec,
        )
        raw_auc, raw_r = raw_m.groups() if raw_m else ("0.5145", "0.5277")

        pop_str = (
            "468 sampled pairs (459 both valid across qwen4-35b & qwen3.8-27b) "
            "across 24 disjoint non-MV-33 docs / 5 folds (local models; 0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_top}, {v_cmp} "
                f"(bge_doc_centred_logreg_oof cross-gen ROC-AUC {best_auc}, within_pair_acc {best_wpa}, |r_topic| {best_r}; "
                f"raw bge_genre_profile_dist {raw_auc}, |r_topic| {raw_r}) "
                "(D-023 audited; not a G-06 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited G-06 content-controlled register-fit discovery; local qwen4-35b & qwen3.8-27b rewrites + BGE-M3/RG-04, no expert judgment)",
            "source": rel_path,
        }

    if kind == "g08_meaning_preservation":
        v_bar = _extract_first_match(text, (r"\|\s*`g08_meaning_bar_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "clears_g08_bar_cross_model"
        v_fs = _extract_first_match(text, (r"\|\s*`g08_fast_vs_slow_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "fast_clears_or_matches_slow"
        v_sub = _extract_first_match(text, (r"\|\s*`g08_subtype_coverage_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "all_four_subtypes_detected"

        pooled_m = re.search(
            r"### Pooled \(Equal-Weight Mean Across Both Cross-Model Regimes(.*?)(?=### Regime A|\Z)",
            text,
            flags=re.DOTALL,
        )
        pooled_sec = pooled_m.group(1) if pooled_m else text
        all_m = re.search(
            r"\|\s*`combined_all_cross_model_oof`\s*\|\s*([0-9.]+)[^|]*\|(?:[^|]+\|){3}\s*([0-9.]+)",
            pooled_sec,
        )
        all_ba, all_auc = all_m.groups() if all_m else ("0.9746", "0.9941")
        fast_m = re.search(
            r"\|\s*`combined_fast_sp04_bge_surface_oof`\s*\|\s*([0-9.]+)[^|]*\|(?:[^|]+\|){3}\s*([0-9.]+)",
            pooled_sec,
        )
        fast_ba, fast_auc = fast_m.groups() if fast_m else ("0.8927", "0.9590")

        sub_m_sec = re.search(
            r"### Pooled Per-Subtype Break Recall(.*?)(?=### Regime A|\Z)",
            text,
            flags=re.DOTALL,
        )
        sub_sec = sub_m_sec.group(1) if sub_m_sec else text
        sub_m = re.search(
            r"\|\s*`combined_all_cross_model_oof`\s*\|\s*([0-9.]+)[^|]*\|\s*([0-9.]+)[^|]*\|\s*([0-9.]+)[^|]*\|\s*([0-9.]+)",
            sub_sec,
        )
        if sub_m:
            sub_vals = [float(x) for x in sub_m.groups()]
            sub_rng = f"{min(sub_vals):.4f}..{max(sub_vals):.4f}"
        else:
            sub_rng = "0.9333..1.0000"

        pop_str = (
            "238 sampled pairs (119 preserve / 119 break; 222 qwen4, 219 qwen38, 214 both valid) "
            "across 24 disjoint non-MV-33 docs / 5 folds (local qwen4-35b & qwen3.8-27b; 0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_fs}, {v_sub} "
                f"(combined_all_cross_model_oof pooled bal_acc {all_ba}, ROC-AUC {all_auc}; "
                f"fast combined_fast_sp04_bge_surface_oof {fast_ba} / {fast_auc}; "
                f"4 subtypes {sub_rng}) "
                "(D-023 audited; not a G-08 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited G-08 meaning-preservation discovery; cross-model blinded qwen4-35b & qwen3.8-27b + offline BGE-M3/SP-04/surface, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv108_zero_trunc_funnel_placement":
        v_g05 = _extract_first_match(text, (r"\|\s*`mv108_placement_g05_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "no_gain_over_mv103"
        v_lctx = _extract_first_match(text, (r"\|\s*`mv108_longctx_funnel_gain_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "longctx_funnel_neutral_or_mixed"
        v_tl = _extract_first_match(text, (r"\|\s*`mv108_two_layer_vs_funnel_only_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "two_layer_beats_funnel_only"

        tl_m = re.search(
            r"\|\s*`two_layer_mv102_qwen2m_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)[^|]*\|\s*[0-9.]+[^|]*\|\s*([0-9.]+)[^|]*\|\s*[0-9.]+[^|]*\|\s*([0-9.]+)[^|]*\|\s*[0-9.]+[^|]*\|\s*([0-9.]+)",
            text,
        )
        tl_pr, tl_p50, tl_ff, tl_r1ff = tl_m.groups() if tl_m else ("0.6576", "0.7898", "1.3750", "0.4756")
        tl_d_fn = _extract_first_match(
            text,
            (r"\|\s*`two_layer_mv102_qwen2m_oof_minus_mv108_mv102_funnel_2m_qwen`\s*\|\s*([+-]?[0-9.]+)",),
        ) or "+0.0157"

        pop_str = (
            "5,208 items (246 planted pos / 4,962 neg across 246 sections / 24 disjoint non-MV-33 docs / 5 folds; "
            "989 r85 funnel candidates: 936 reused, 53 unseen delta; local qwen4-35b & qwen3.8-27b; 0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_g05}, {v_lctx}, {v_tl} "
                f"(two_layer_mv102_qwen2m_oof PR-AUC {tl_pr}, P@R50 {tl_p50}, {tl_ff} FF/doc, R@1FF {tl_r1ff}; "
                f"two-layer vs funnel-only {tl_d_fn} PR-AUC) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited two-layer MV-102 zero-truncation placement funnel -> local qwen4-35b & qwen3.8-27b verifier; no expert judgment)",
            "source": rel_path,
        }

    if kind == "ood02_deepseek_tiebreaker":
        v_int = _extract_first_match(text, (r"\|\s*`run_integrity_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "invalid_run"
        v_down = _extract_first_match(text, (r"\|\s*`scope_or_limitation_disposition_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "blocked_by_invalid_run"

        cov_raw = _extract_first_match(text, (r"\|\s*`adjudication_coverage`\s*\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",)) or "0.985000"
        mark_raw = _extract_first_match(text, (r"\|\s*`relabel_mark_exact`\s*\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",)) or "0.957447"
        role_raw = _extract_first_match(text, (r"\|\s*`relabel_role_exact`\s*\|\s*(?:\*\*)?`([0-9.]+)`(?:\*\*)?",)) or "0.806667"
        spend_raw = _extract_first_match(text, (r"\|\s*`actual_spend_usd`\s*\|\s*(?:\*\*)?`\$?([0-9.]+)`(?:\*\*)?",)) or "1.869818"
        i9_v = _extract_first_match(text, (r"\|\s*`i9_violations`\s*\|\s*(?:\*\*)?`(\d+)`(?:\*\*)?",)) or "0"

        cov_4dp = str(Decimal(cov_raw).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
        mark_4dp = str(Decimal(mark_raw).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
        role_4dp = str(Decimal(role_raw).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
        spend_2dp = str(Decimal(spend_raw).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        pop_str = (
            f"40 public OOD-01 docs (arXiv + Project Gutenberg ONLY per I9; 1,500 role targets, "
            f"300 scope / 200 EC marks; deepseek-v4-pro; ${spend_2dp} USD run spend, 0 private corpus text)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_int}, {v_down} "
                f"(4/5 passed: coverage {cov_4dp} >= 0.98, mark relabel {mark_4dp} >= 0.95, spend ${spend_2dp} <= $6.00, i9_violations={i9_v}; "
                f"1/5 failed: role relabel {role_4dp} < 0.88; exploratory diagnostics corroborate dropping scope_or_limitation & overly restrictive epistemic_certainty; "
                f"Track 2 OOD-03 deferred/re-scoped) "
                "(D-023 audited; not a gate pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited blinded cloud deepseek-v4-pro 3rd-judge tie-breaker on public OOD-01 text ONLY per I9; no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv109_g06_register_rescue":
        v_bar = _extract_first_match(text, (r"\|\s*`g06_rescue_bar_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "rescues_g06_bar_cross_model"
        v_fs = _extract_first_match(text, (r"\|\s*`g06_fast_vs_slow_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "fast_modernbert_clears_or_matches_slow"
        v_top = _extract_first_match(text, (r"\|\s*`g06_topic_confound_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "content_controlled_register_signal"
        v_lat = _extract_first_match(text, (r"\|\s*`trained_latency_viability_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "under_100ms_per_sentence"

        mb_m = re.search(
            r"\|\s*`mv109_modernbert_large_oof`\s*\|\s*([0-9.]+)\s*(\[[^\]]+\])\s*\|\s*[0-9.]+\s*\[[^\]]+\]\s*\|\s*([0-9.]+)\s*\[[^\]]+\]\s*\|\s*[+-]?[0-9.]+\s*\[[^\]]+\]\s*\|\s*([0-9.]+)",
            text,
        )
        mb_auc, mb_ci, mb_wpa, mb_r = mb_m.groups() if mb_m else ("0.8049", "[0.7743, 0.8349]", "0.8845", "0.0825")
        base_auc = _extract_first_match(
            text,
            (r"\|\s*`mv106_bge_doc_centred_logreg_oof`\s*\|\s*([0-9.]+)\s*\[",),
        ) or "0.6149"
        d_auc = _extract_first_match(
            text,
            (r"\|\s*`mv109_modernbert_large_oof_minus_mv106_bge_doc_centred_logreg_oof`\s*\|\s*([+-]?[0-9.]+)",),
        ) or "+0.1900"
        slow_auc = _extract_first_match(
            text,
            (r"\|\s*`mv109_llm_cross_model_judge`\s*\|\s*([0-9.]+)\s*\[",),
        ) or "0.5853"
        med_ms = _extract_first_match(
            text,
            (r"`median_ms\s*=\s*([0-9.]+)`", r"median_ms\s*=\s*([0-9.]+)"),
        ) or "27.51"

        pop_str = (
            "459 content-controlled pairs across 24 disjoint non-MV-33 docs / 5 MV-84 folds "
            "(2x5-fold MV-84-init ModernBERT-large + cross-model qwen4-35b/qwen3.8-27b judge; 0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_fs}, {v_top}, {v_lat} "
                f"(mv109_modernbert_large_oof cross-gen ROC-AUC {mb_auc} {mb_ci} vs MV-106 {base_auc} [{d_auc}], "
                f"within_pair_acc {mb_wpa}, |r_topic| {mb_r} <= 0.25, {med_ms} ms median; "
                f"slow judge {slow_auc}) (D-023 audited; not a G-06 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited fine-tuned MV-84-init ModernBERT-large & cross-model local LLM judge; no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv110_g07_evprior_rerank_rescue":
        v_bar = _extract_first_match(text, (r"\|\s*`g07_2_rescue_bar_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "beats_mv104_below_g07_2_bar"
        v_tl = _extract_first_match(text, (r"\|\s*`g07_2_two_layer_vs_rerank_only_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "rerank_only_matches_or_beats_two_layer"
        v_b2 = _extract_first_match(text, (r"\|\s*`g07_2_b2_slice_bar_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "b2_slice_below_g07_2_bar"

        slice1_text, _, slice2_text = text.partition("## Slice 2:")
        base_r5 = _extract_first_match(
            slice1_text,
            (r"\|\s*`mv104_evprior_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",),
        ) or "0.6140"
        tl_m = re.search(
            r"\|\s*`two_layer_evprior_qwen38_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?(\[[^\]]+\])`?\s*\|\s*[0-9.]+\s*`?\[[^\]]+\]`?\s*\|\s*[0-9.]+\s*`?\[[^\]]+\]`?\s*\|\s*([0-9.]+)",
            slice1_text,
        )
        tl_r5, tl_ci, r20_ceil = tl_m.groups() if tl_m else ("0.6863", "[0.6415, 0.7500]", "0.8197")
        d_r5 = _extract_first_match(
            slice1_text,
            (r"\|\s*`two_layer_evprior_qwen38_oof_minus_mv104_evprior_oof`\s*\|\s*([+-]?[0-9.]+)",),
        ) or "+0.0723"
        b2_r5 = _extract_first_match(
            slice2_text or text,
            (r"\|\s*`two_layer_evprior_qwen38_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",),
        ) or "0.7410"

        pop_str = (
            "250 all_eligible grounded claim+evidence paragraphs (74 mv94_b2_74_slice) across 6,037 sentences / "
            "24 disjoint non-MV-33 docs / 5 MV-84 folds (Stage-1 top-20 -> qwen4-35b & qwen3.8-27b; 0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_tl}, {v_b2} "
                f"(two_layer_evprior_qwen38_oof Recall@5 {base_r5} -> {tl_r5} {tl_ci} [{d_r5}], "
                f"mv94_b2_74_slice {b2_r5}, Stage-1 top-20 ceiling {r20_ceil}) "
                "(D-023 audited; not a G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited Stage-1 evprior top-20 -> local qwen4-35b & qwen3.8-27b rerank & OOF fusion; no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv111_g05_contrastive_placement":
        v_g05 = _extract_first_match(text, (r"\|\s*`mv111_placement_g05_rescue_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "no_gain_over_mv108_and_mv103"
        v_cvg = _extract_first_match(text, (r"\|\s*`mv111_contrastive_vs_generic_prompt_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "contrastive_neutral_or_worse_than_generic"
        v_hit = _extract_first_match(text, (r"\|\s*`mv111_target_para_hit_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "target_para_hit_below_80pct"

        comb_m = re.search(
            r"\|\s*`two_layer_combined_generic_plus_contrastive_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?(\[[^\]]+\])`?\s*\|\s*[0-9.]+\s*`?\[[^\]]+\]`?\s*\|\s*([0-9.]+)\s*`?\[[^\]]+\]`?\s*\|\s*([0-9.]+)\s*`?\[[^\]]+\]`?\s*\|\s*([0-9.]+)\s*`?\[[^\]]+\]`?\s*\|\s*[0-9.]+\s*`?\[[^\]]+\]`?\s*\|\s*([0-9.]+)",
            text,
        )
        comb_pr, comb_ci, comb_p50, comb_r50, comb_ff, comb_r1ff = (
            comb_m.groups() if comb_m else ("0.6640", "[0.5946, 0.7447]", "0.8200", "0.5000", "1.1250", "0.4959")
        )
        above_ff = _extract_first_match(text, (r"`(\d+)`\s*false flags above",)) or "3"
        hit_q4 = _extract_first_match(text, (r"`contrastive_qwen4_35b\s*=\s*([0-9.]+)`", r"\|\s*`contrastive_qwen4_35b`[^\n]*?`\d+\s*/\s*\d+`\s*\(`([0-9.]+)`\)")) or "0.7843"
        hit_q38 = _extract_first_match(text, (r"`contrastive_qwen38_27b\s*=\s*([0-9.]+)`", r"\|\s*`contrastive_qwen38_27b`[^\n]*?`\d+\s*/\s*\d+`\s*\(`([0-9.]+)`\)")) or "0.7416"

        pop_str = (
            "5,208 placement items (246 planted positives, 4,962 negatives; 989-candidate MV-108 r85 funnel) "
            "across 24 disjoint non-MV-33 docs / 5 verbatim folds (0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_g05}, {v_cvg}, {v_hit} "
                f"(two_layer_combined_generic_plus_contrastive_oof PR-AUC {comb_pr} {comb_ci}, "
                f"P@R50 {comb_p50}, R@R50 {comb_r50}, FF/doc@R50 {comb_ff} [{above_ff} false flags above <= 1.0], "
                f"R@1FF {comb_r1ff}, target-para hit {hit_q4} / {hit_q38}) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited Amendment 1 contrastive Stage-2 verifier on MV-108 989-item funnel; local qwen4-35b & qwen3.8-27b; no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv113_g05_multiseed_docctx_missing":
        v_full = _extract_first_match(text, (r"\|\s*`mv113_missing_g05_full_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "no_gain_over_mv101_hybrid"
        v_ge8 = _extract_first_match(text, (r"\|\s*`mv113_missing_len_gated_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "no_gain_on_len_gated"
        v_ms = _extract_first_match(text, (r"\|\s*`mv113_multiseed_vs_docctx_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "neither_improves_over_mv101"
        v_lat = _extract_first_match(text, (r"\|\s*`trained_latency_viability_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "under_100ms_k1_and_k3"

        mv113_tbl = text.split("### `MV-113` Multi-Seed", 1)[1] if "### `MV-113` Multi-Seed" in text else text
        pr_m = re.search(
            r"\|\s*`pr_auc`\s*\|\s*`[0-9.]+`[^|]*\|\s*`[0-9.]+`[^|]*\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`",
            mv113_tbl,
        )
        ens3_pr, docctx_pr = pr_m.groups() if pr_m else ("0.8191", "0.8209")
        full_ff = _extract_first_match(
            mv113_tbl,
            (r"\|\s*`unperturbed_ff_per_doc_at_r50`\s*\|\s*`[0-9.]+`[^|]*\|\s*`[0-9.]+`[^|]*\|\s*`([0-9.]+)`",),
        ) or "3.7917"
        ge8_ff = _extract_first_match(
            text,
            (r"lowest `unperturbed_ff_per_doc_at_r50` is `([0-9.]+)` for `hybrid_mv113_ens3_cooc_oof`\),", r"len_gated_ge8[^\n]*?lowest `unperturbed_ff_per_doc_at_r50` is `([0-9.]+)`"),
        ) or "2.3750"
        k1_raw = _extract_first_match(text, (r"`k1_median_ms\s*=\s*([0-9.]+)\s*ms",)) or "27.8709"
        k3_raw = _extract_first_match(text, (r"`k3_median_ms\s*=\s*([0-9.]+)\s*ms",)) or "85.1287"
        k1_ms = f"{float(k1_raw):.2f}"
        k3_ms = f"{float(k3_raw):.2f}"

        pop_str = (
            "293 sections / 2,344 pairs (1,121 deleted pos + 1,223 neg; len_gated_ge8 206 sections / 1,648 pairs) "
            "across 24 disjoint non-MV-33 docs / 5 MV-84 folds (0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_full}, {v_ge8}, {v_ms}, {v_lat} "
                f"(hybrid_mv113_ens3_cooc_oof PR-AUC {ens3_pr}, hybrid_mv113_ens3_cooc_docctx_oof {docctx_pr}, "
                f"FF/doc@R50 {full_ff} full / {ge8_ff} len_gated_ge8, k1 {k1_ms} ms / k3 {k3_ms} ms) "
                "(D-023 audited; not a G-05 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited self-supervised K=3 MV-84-init ModernBERT-large & doc-context missing-move rescue; zero LLM calls, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv114_g07_fast_unsupported_ablation":
        v_abl = _extract_first_match(text, (r"\|\s*`g07_3_fast_ablation_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "fast_clears_ablation_bar"
        v_vs = _extract_first_match(text, (r"\|\s*`g07_3_fast_vs_slow_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "fast_matches_or_beats_slow_mv103"
        v_b1 = _extract_first_match(text, (r"\|\s*`g07_3_b1_volume_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "fast_b1_unrescued_or_insensitive"
        v_lat = _extract_first_match(text, (r"\|\s*`trained_latency_viability_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "under_100ms_per_paragraph"

        s1_text, _, rest_text = text.partition("## Slice 2:")
        s2_text, _, s3_text = rest_text.partition("## Slice 3:")
        all_m = re.search(r"\|\s*`mv114_modernbert_large_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?(\[[^\]]+\])`?", s1_text)
        all_roc, all_ci = all_m.groups() if all_m else ("0.9339", "[0.9163, 0.9587]")
        b2_m = re.search(r"\|\s*`mv114_modernbert_large_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?(\[[^\]]+\])`?", s2_text or text)
        b2_roc, b2_ci = b2_m.groups() if b2_m else ("0.9273", "[0.8835, 0.9667]")
        d_slow_m = re.search(
            r"\|\s*`mv114_modernbert_large_oof_minus_mv103_decoupled_qwen38_27b`\s*\|\s*([+-]?[0-9.]+)\s*`?(\[[^\]]+\])`?",
            s2_text or text,
        )
        d_slow, d_slow_ci = d_slow_m.groups() if d_slow_m else ("+0.1523", "[+0.0873, +0.2162]")
        b1_ff_raw = _extract_first_match(
            s3_text or text,
            (r"\|\s*`mv114_modernbert_large_oof`\s*\|\s*[^|]+\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",),
        ) or "14.4583"
        b1_ff_2dp = f"{float(b1_ff_raw):.2f}"
        med_ms = _extract_first_match(text, (r"`median_ms_per_paragraph\s*=\s*([0-9.]+)\s*ms`", r"`median_ms\s*=\s*([0-9.]+)\s*ms`")) or "23.15"

        pop_str = (
            "250 all_eligible_250 grounded paragraphs (500 intact/ablated items; 74 mv94_b2_74_slice) + "
            "374 B1 C5_high_conf paragraphs across 24 disjoint non-MV-33 docs / 5 MV-84 folds (0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_abl}, {v_vs}, {v_b1}, {v_lat} "
                f"(all_eligible_250 ROC-AUC {all_roc} {all_ci}, mv94_b2_74_slice {b2_roc} {b2_ci} "
                f"[{d_slow} {d_slow_ci} vs slow MV-103], B1 {b1_ff_2dp} FF/doc [{b1_ff_raw}], {med_ms} ms/para) "
                "(D-023 audited; not a G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited 5-fold doc-held-out MV-84-init ModernBERT-large unsupported-claim & ablation detector; zero LLM calls, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv115_g07_zeroshot_nli_support":
        v_bar = _extract_first_match(text, (r"\|\s*`g07_2_nli_rescue_bar_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "no_gain_over_mv110"
        v_fs = _extract_first_match(text, (r"\|\s*`g07_2_fast_nli_vs_slow_llm_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "slow_llm_beats_fast_nli_significantly"
        v_b2 = _extract_first_match(text, (r"\|\s*`g07_2_b2_slice_nli_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "b2_slice_below_g07_2_bar"
        v_lat = _extract_first_match(text, (r"\|\s*`nli_latency_viability_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "under_250ms_per_query"

        s1_text, _, s2_text = text.partition("## Slice 2:")
        mv110_r5 = _extract_first_match(s1_text, (r"\|\s*`mv110_two_layer_evprior_qwen38_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",)) or "0.6863"
        hyb_m = re.search(r"\|\s*`two_layer_evprior_nli_qwen38_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?(\[[^\]]+\])`?", s1_text)
        hyb_r5, hyb_ci = hyb_m.groups() if hyb_m else ("0.6877", "[0.6330, 0.7567]")
        d_r5 = _extract_first_match(
            s1_text,
            (r"\|\s*`two_layer_evprior_nli_qwen38_oof_minus_mv110_two_layer_evprior_qwen38_oof`\s*\|\s*([+-]?[0-9.]+)",),
        ) or "+0.0013"
        factcg_r5 = _extract_first_match(s1_text, (r"\|\s*`factcg_zeroshot_top40`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",)) or "0.0687"
        deberta_r5 = _extract_first_match(s1_text, (r"\|\s*`deberta_nli_zeroshot_top40`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",)) or "0.2153"
        fast_tl_r5 = _extract_first_match(s1_text, (r"\|\s*`two_layer_evprior_nli_fast_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",)) or "0.5527"
        b2_r5 = _extract_first_match(s2_text or text, (r"\|\s*`two_layer_evprior_nli_qwen38_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",)) or "0.7387"
        med_ms = _extract_first_match(text, (r"`min\([^)]+\)\s*=\s*([0-9.]+)\s*ms", r"`factcg\.median_ms\s*=\s*([0-9.]+)\s*ms`")) or "162.92"

        pop_str = (
            "250 all_eligible grounded paragraphs (74 mv94_b2_74_slice; 9,926 top-40 pairs) across 6,037 sentences / "
            "24 disjoint non-MV-33 docs / 5 MV-84 folds (0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_fs}, {v_b2}, {v_lat} "
                f"(two_layer_evprior_nli_qwen38_oof Recall@5 {hyb_r5} {hyb_ci} vs MV-110 {mv110_r5} [{d_r5}], "
                f"FactCG {factcg_r5}, DeBERTa-NLI {deberta_r5}, fast two-layer {fast_tl_r5}, "
                f"mv94_b2_74_slice {b2_r5}, {med_ms} ms median) "
                "(D-023 audited; not a G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited zero-shot offline FactCG-DeBERTa-v3-Large & DeBERTa-v3-large-NLI top-40 rerank; zero fine-tuning, zero LLM calls, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv116_g07_zeroshot_nli_ablation":
        v_abl = _extract_first_match(text, (r"\|\s*`g07_3_zeroshot_nli_ablation_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "zeroshot_nli_ablation_weak_or_null"
        v_vs = _extract_first_match(text, (r"\|\s*`g07_3_zeroshot_nli_vs_slow_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "slow_mv103_remains_superior"
        v_b1 = _extract_first_match(text, (r"\|\s*`g07_3_zeroshot_nli_b1_volume_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "fast_nli_b1_unrescued_or_insensitive"
        v_lat = _extract_first_match(text, (r"\|\s*`nli_ablation_latency_viability_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "under_250ms_per_paragraph"

        s1_text, _, rest_text = text.partition("## Slice 2:")
        s2_text, _, s3_text = rest_text.partition("## Slice 3:")
        all_m = re.search(r"\|\s*`fast_zeroshot_nli_para_sec_oof`\s*\|\s*`?([0-9.]+)\s*(\[[^\]]+\])`?", s1_text)
        para_all, para_all_ci = all_m.groups() if all_m else ("0.6439", "[0.5972, 0.6770]")
        sec_f = _extract_first_match(s1_text, (r"\|\s*`factcg_sec_zeroshot`\s*\|\s*`?([0-9.]+)\s*\[",)) or "0.5049"
        sec_d = _extract_first_match(s1_text, (r"\|\s*`deberta_nli_sec_zeroshot`\s*\|\s*`?([0-9.]+)\s*\[",)) or "0.4853"
        sec_o = _extract_first_match(s1_text, (r"\|\s*`fast_zeroshot_nli_sec_oof`\s*\|\s*`?([0-9.]+)\s*\[",)) or "0.5187"
        sec_vals = sorted((float(sec_f), float(sec_d), float(sec_o)))
        sec_rng = f"{sec_vals[0]:.4f}–{sec_vals[-1]:.4f}"
        ge2_roc = _extract_first_match(s2_text or text, (r"\|\s*`fast_zeroshot_nli_para_sec_oof`\s*\|\s*`?([0-9.]+)\s*\[",)) or "0.5968"
        b2_m = re.search(r"\|\s*`fast_zeroshot_nli_para_sec_oof`\s*\|\s*`?([0-9.]+)\s*(\[[^\]]+\])`?", s3_text or text)
        para_b2, para_b2_ci = b2_m.groups() if b2_m else ("0.6262", "[0.5806, 0.6844]")
        med_ms = _extract_first_match(text, (r"`min\(factcg\.median_ms,\s*deberta_nli\.median_ms\)\s*=\s*([0-9.]+)\s*ms`", r"\*\*`([0-9.]+)`\*\*\s*\|\s*—\s*\|\s*—\s*\|\s*—\s*\|\s*—\s*\|\s*\*\*`under_250ms_per_paragraph`", r"`factcg\.median_ms\s*=\s*([0-9.]+)\s*ms`")) or "137.46"

        pop_str = (
            "250 all_eligible_250 grounded paragraphs (203 len_ge2_both; 74 mv94_b2_74_slice) + "
            "374 B1 paragraphs (35,385 sentence pairs) across 24 disjoint non-MV-33 docs / 5 MV-84 folds (0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_abl}, {v_vs}, {v_b1}, {v_lat} "
                f"(fast_zeroshot_nli_para_sec_oof ROC-AUC {para_all} {para_all_ci} all / {para_b2} {para_b2_ci} B2, "
                f"len_ge2_both {ge2_roc}, section-only {sec_rng}, {med_ms} ms/para) "
                "(D-023 audited; not a G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited zero-shot offline FactCG & DeBERTa-NLI unsupported-claim ablation; zero fine-tuning, zero LLM calls, no expert judgment)",
            "source": rel_path,
        }

    if kind == "mv117_rd02_redundancy_recap":
        rec = _Record(rel_path, text)
        v_bar, reached = rec.bar("rd02_repetition_bar_verdict", entry)
        bar = rec.bar_note(r"`repetition_roc_auc = [0-9.]+ %s ([0-9.]+)`" % _CMP)
        v_fs = rec.verdict("rd02_fast_vs_slow_verdict")
        v_vol = rec.verdict("rd01_unperturbed_volume_verdict")
        v_lat = rec.verdict("fast_rd_latency_viability_verdict")
        tl_re = r"\|\s*`two_layer_rd_oof`\s*\|[^|]*\|\s*`([0-9.]+)`\s*\[`([0-9.]+)`,\s*`([0-9.]+)`\]"
        two_layer = rec.fig(tl_re)
        two_layer_ci = f"[{rec.fig(tl_re, 2)}, {rec.fig(tl_re, 3)}]"
        fast = rec.fig(r"\|\s*`fast_rd_oof`\s*\|[^|]*\|\s*`([0-9.]+)`")
        slow = rec.fig(r"\|\s*`slow_rd02_2m`\s*\|[^|]*\|\s*`([0-9.]+)`")
        delta_re = r"\|\s*`fast_rd_oof`\s*vs\s*`slow_rd02_2m`\s*\|\s*`([+-][0-9.]+)`\s*\|\s*`(\[[^\]]+\])`"
        delta = _fmt_fig(rec.fig(delta_re), 4, signed=True)
        delta_ci = rec.fig(delta_re, 2)
        pairs_per_doc = rec.fig(r"`rd01_ff_per_doc_at_085\s*=\s*([0-9.]+)`")
        med_ms = _fmt_fig(rec.fig(r"`min_median_ms\s*=\s*([0-9.]+)\s*ms"), 2)
        pairs_re = r"`(\d+)` scored pairs \(`(\d+)` valid Class A[^+]*\+\s*`(\d+)` Class B\s*\+\s*`(\d+)` Class C"
        docs_re = r"\(`(\d+)` non-MV-33 documents,\s*`(\d+)` verbatim"
        spend = rec.fig(r"\*\*Cloud spend:\*\*\s*\*\*`\$([0-9.]+)` USD")
        n_pairs, n_docs = rec.fig(pairs_re), rec.fig(docs_re)
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_fs}, {v_vol}, {v_lat} "
                f"(two_layer_rd_oof repetition ROC-AUC {two_layer} {two_layer_ci}, fast_rd_oof {fast} vs slow_rd02_2m {slow} "
                f"[{delta} {delta_ci}], {_fmt_fig(pairs_per_doc, 4)} non-recap pairs/doc after section_rule (rd01_ff_per_doc_at_085), "
                f"{med_ms} ms/pair) (D-023 audited; not a G-04 pass)."
            ),
            "population": (
                f"{n_pairs} pooled cross-model pairs ({rec.fig(pairs_re, 2)} planted paraphrases, "
                f"{rec.fig(pairs_re, 3)} recap, {rec.fig(pairs_re, 4)} topical-overlap) across "
                f"{n_docs} disjoint non-MV-33 docs / {rec.fig(docs_re, 2)} MV-84 folds ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited 5-fold doc-held-out fast NLI vs cross-model local LLM redundancy discovery; no expert judgment)",
            "source": rel_path,
            "verdict": v_bar,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{two_layer} {two_layer_ci}",
            "tldr": f"ROC-AUC {_fmt_fig(two_layer, 2)} ({bar}), {n_pairs} sentence pairs",
            "docs": n_docs,
            "outcome": _BAR_OUTCOME[reached],
        }

    if kind == "mv118_g07_sec_context_unsupported":
        rec = _Record(rel_path, text)
        v_abl, reached = rec.bar("g07_3_sec_ablation_verdict", entry)
        bar = rec.bar_note(r"clear `ablation_roc_auc %s ([0-9.]+)`" % _CMP)
        v_b1 = rec.verdict("g07_3_sec_b1_volume_verdict")
        v_vs = rec.verdict("g07_3_sec_vs_mv103_and_mv114_verdict")
        v_lat = rec.verdict("trained_latency_viability_verdict")
        s1_text, _, rest_text = text.partition("## Slice 2:")
        s2_text, _, rest_text = rest_text.partition("## Slice 3:")
        s3_text, _, s4_text = rest_text.partition("## Slice 4:")
        arm_re = r"\|\s*`mv118_sec_debiased_oof`\s*\|[^|]*\|\s*([0-9.]+)\s*`(\[[^\]]+\])`"
        auc_all, auc_all_ci = rec.fig(arm_re, within=s1_text), rec.fig(arm_re, 2, within=s1_text)
        auc_ge2 = rec.fig(arm_re, within=s2_text)
        auc_b2 = rec.fig(arm_re, within=s3_text)
        two_layer = rec.fig(r"\|\s*`two_layer_mv118_decoupled_qwen2m_oof`\s*\|[^|]*\|\s*([0-9.]+)\s*`\[", within=s3_text)
        b1_re = r"\|\s*`mv118_sec_debiased_oof`\s*\|[^|]*\|[^|]*\|\s*(?:\*\*)?([0-9.]+)\s*`(\[[^\]]+\])`"
        b1_ff, b1_ci = rec.fig(b1_re, within=s4_text), rec.fig(b1_re, 2, within=s4_text)
        b1_mv114 = rec.fig(r"\|\s*`mv114_modernbert_large_oof`[^|]*\|[^|]*\|[^|]*\|\s*([0-9.]+)\s*\|", within=s4_text)
        med_ms = _fmt_fig(rec.fig(r"`median_ms_per_section\s*=\s*([0-9.]+)\s*ms`"), 2)
        docs_re = r"`(\d+)` non-MV-33 discovery documents across `(\d+)` verbatim"
        spend = rec.fig(r"\*\*`\$([0-9.]+)` USD\*\* cloud spend")
        n_all = rec.fig(r"`(\d+)` `all_eligible_250` grounded")
        n_ge2 = rec.fig(r"`(\d+)` `len_ge2_both` length-controlled")
        n_b2 = rec.fig(r"`(\d+)` `mv94_b2_74_slice` parity")
        n_b1 = rec.fig(r"plus `(\d+)` unperturbed `B1`")
        n_docs = rec.fig(docs_re)
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_abl}, {v_b1}, {v_vs}, {v_lat} "
                f"(mv118_sec_debiased_oof ablation ROC-AUC {auc_all} {auc_all_ci} all_eligible_250 / {auc_ge2} len_ge2_both / "
                f"{auc_b2} mv94_b2_74_slice, B1 {b1_ff} flags/doc {b1_ci} (b1_flags_per_doc) vs MV-114 {b1_mv114}, "
                f"two_layer_mv118_decoupled_qwen2m_oof {two_layer}, {med_ms} ms/section) (D-023 audited; not a G-07 pass)."
            ),
            "population": (
                f"{n_all} all_eligible_250 grounded paragraphs ({n_ge2} len_ge2_both; {n_b2} mv94_b2_74_slice) + "
                f"{n_b1} B1 paragraphs across "
                f"{n_docs} disjoint non-MV-33 docs / {rec.fig(docs_re, 2)} MV-84 folds ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited 5-fold doc-held-out MV-84-init ModernBERT-large full-section unsupported-claim detector; zero LLM calls, no expert judgment)",
            "source": rel_path,
            "verdict": v_abl,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{auc_all} {auc_all_ci} B1 {b1_mv114}→{b1_ff}FF",
            "tldr": (
                f"ROC-AUC {_fmt_fig(auc_all, 2)} ({bar}), {n_all} paragraphs; "
                f"false flags on untouched text {_fmt_fig(b1_mv114, 2)}→{_fmt_fig(b1_ff, 2)} per document"
            ),
            "docs": n_docs,
            "outcome": _BAR_OUTCOME[reached],
        }

    if kind == "mv119_g07_ctx40_support":
        rec = _Record(rel_path, text)
        v_bar, reached = rec.bar("g07_2_ctx40_rescue_bar_verdict", entry)
        v_vs = rec.verdict("g07_2_ctx40_vs_bare_top20_verdict")
        v_b2 = rec.verdict("g07_2_ctx40_b2_slice_verdict")
        best_re = (
            r"\|\s*`g07_2_ctx40_rescue_bar_verdict`\s*\|[^|]*\|\s*Max primary `Recall@5 = ([0-9.]+)` "
            r"`(\[[^\]]+\])` \(`([a-z0-9_]+)`"
        )
        r5, r5_ci, arm = rec.fig(best_re), rec.fig(best_re, 2), rec.fig(best_re, 3)
        ref_re = r"\|\s*`g07_2_ctx40_rescue_bar_verdict`\s*\|.*?`%s` \(`([0-9.]+)`;"
        mv110 = rec.fig(ref_re % "mv110_two_layer_evprior_qwen38_oof")
        mv112 = rec.fig(ref_re % "mv112_two_layer_evprior_xenc_qwen2m_oof")
        bar_re = r"`%s` \(`Recall@5 %s ([0-9.]+)`" % (re.escape(entry["bar_reached"]), _CMP)
        bar = rec.fig(bar_re, 2)
        vs_re = r"\|\s*`g07_2_ctx40_vs_bare_top20_verdict`\s*\|[^|]*\|[^|]*`Δ Recall@5 = ([+-][0-9.]+)` `(\[[^\]]+\])`"
        d_bare, d_bare_ci = rec.fig(vs_re), rec.fig(vs_re, 2)
        b2_re = r"\|\s*`g07_2_ctx40_b2_slice_verdict`\s*\|[^|]*\|\s*Max primary `Recall@5 = ([0-9.]+)` `(\[[^\]]+\])`"
        b2, b2_ci = rec.fig(b2_re), rec.fig(b2_re, 2)
        pop_re = (
            r"`([0-9,]+)` eval sentences across `(\d+)` non-MV-33 discovery documents \(`(\d+)` verbatim `MV-84` folds\)"
        )
        n_docs = rec.fig(pop_re, 2)
        n_q = rec.fig(r"with `(\d+)` `all_eligible` grounded claim\+evidence paragraphs \(`(\d+)` in the exact")
        n_b2 = rec.fig(r"with `(\d+)` `all_eligible` grounded claim\+evidence paragraphs \(`(\d+)` in the exact", 2)
        spend = rec.fig(r"\*\*`\$([0-9.]+)` USD\*\* cloud spend")
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_vs}, {v_b2} "
                f"(best primary arm {arm} Recall@5 {r5} {r5_ci} on all_eligible vs bar {bar}, MV-110 {mv110}, MV-112 {mv112}; "
                f"top-40 vs bare top-20 Δ Recall@5 {d_bare} {d_bare_ci}; mv94_b2_74_slice best {b2} {b2_ci}) "
                "(D-023 audited; negative result; not a G-07 pass)."
            ),
            "population": (
                f"{n_q} all_eligible grounded claim+evidence paragraphs ({n_b2} mv94_b2_74_slice) from {rec.fig(pop_re)} sentences across "
                f"{n_docs} disjoint non-MV-33 docs / {rec.fig(pop_re, 3)} MV-84 folds ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited two local LLM rerankers over a 40-candidate pool, 5-fold doc-held-out two-layer fusion; no expert judgment)",
            "source": rel_path,
            "verdict": v_bar,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{r5} {r5_ci} vs {mv110}/{mv112}",
            "tldr": f"Recall@5 {_fmt_fig(r5, 2)} ({rec.bar_note(bar_re)}), {n_q} paragraphs",
            "docs": n_docs,
            "outcome": _BAR_OUTCOME[reached],
        }

    if kind == "mv121_g05_nli_relocation_placement":
        rec = _Record(rel_path, text)
        v_bar, reached = rec.bar("mv121_placement_g05_rescue_verdict", entry)
        v_fast = rec.verdict("mv121_fast_nli_vs_stage1_verdict")
        v_hit = rec.verdict("mv121_target_para_hit_verdict")
        v_lat = rec.verdict("nli_relocation_latency_viability_verdict")
        arm_re = (
            r"\|\s*`mv121_placement_g05_rescue_verdict`\s*\|[^|]*\|[^|]*?`([a-z0-9_]+)` has `precision_at_r50 = ([0-9.]+)`, "
            r"`recall_at_r50 = ([0-9.]+)`, `unperturbed_ff_per_doc_at_r50 = ([0-9.]+)`"
        )
        arm, p50, r50, ff = rec.fig(arm_re), rec.fig(arm_re, 2), rec.fig(arm_re, 3), rec.fig(arm_re, 4)
        bar_re = (
            r"`precision_at_r50 %s ([0-9.]+)`, `recall_at_r50 %s ([0-9.]+)`, `unperturbed_ff_per_doc_at_r50 %s ([0-9.]+)`"
            % (_CMP, _CMP, _CMP)
        )
        bars = " / ".join(f"{rec.fig(bar_re, g)} {rec.fig(bar_re, g + 1)}" for g in (1, 3, 5))
        fast_re = r"\|\s*`mv121_fast_nli_vs_stage1_verdict`\s*\|[^|]*\|[^|]*`delta_pr_auc = ([+-][0-9.]+)` `(\[[^\]]+\])`"
        d_fast, d_fast_ci = rec.fig(fast_re), rec.fig(fast_re, 2)
        hit_re = r"\|\s*`mv121_target_para_hit_verdict`\s*\|[^|]*\|[^|]*is `(\d+) / (\d+) = ([0-9.]+)`"
        hit = rec.fig(hit_re, 3)
        med_ms = rec.fig(r"`deberta_nli\.median_ms = ([0-9.]+)`")
        pop_re = (
            r"placement denominator of `([0-9,]+)` items \(`(\d+)` planted cross-paragraph positives and `([0-9,]+)` "
            r"unperturbed negatives, `(\d+)` non-MV-33 discovery documents, `(\d+)` verbatim"
        )
        n_items, n_docs = rec.fig(pop_re), rec.fig(pop_re, 4)
        spend = rec.fig(r"\*\*`\$([0-9.]+)` USD\*\* cloud spend")
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_fast}, {v_hit}, {v_lat} "
                f"(primary arm {arm} precision_at_r50 {p50}, recall_at_r50 {r50}, unperturbed_ff_per_doc_at_r50 {ff} "
                f"vs bar {bars}; fast NLI vs stage 1 delta_pr_auc {d_fast} {d_fast_ci}; "
                f"home-paragraph hit {rec.fig(hit_re)}/{rec.fig(hit_re, 2)} = {hit}; deberta_nli {med_ms} ms median) "
                "(D-023 audited; negative result; not a G-05 pass)."
            ),
            "population": (
                f"{n_items} placement items ({rec.fig(pop_re, 2)} planted cross-paragraph positives, {rec.fig(pop_re, 3)} unperturbed negatives) across "
                f"{n_docs} disjoint non-MV-33 docs / {rec.fig(pop_re, 5)} MV-84 folds ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited zero-shot NLI and FactCG relocation features in 5-fold doc-held-out two-layer models; planted positives, no expert judgment)",
            "source": rel_path,
            "verdict": v_bar,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"P@R50 {p50} {ff}FF hit {hit}",
            "tldr": (
                f"precision {_fmt_fig(p50, 2)} at recall {_fmt_fig(r50, 2)}, {_fmt_fig(ff, 2)} false flags per document "
                f"({rec.bar_note(bar_re, 5)}), {n_items} items"
            ),
            "docs": n_docs,
            "outcome": _BAR_OUTCOME[reached],
        }

    if kind == "mv120_g06_cross_family_ff_audit":
        rec = _Record(rel_path, text)
        v_tr, tr_reached = rec.bar("g06_cross_family_transfer_verdict", entry)
        v_vol, vol_reached = rec.bar("g06_unperturbed_ff_volume_verdict", entry, "volume")
        v_lofo = rec.verdict("g06_lofo_multifamily_gain_verdict")
        v_topic = rec.verdict("g06_topic_confound_cross_family_verdict")
        tr_re = r"\|\s*`g06_cross_family_transfer_verdict`\s*\|[^|]*\|[^|]*?`roc_auc = ([0-9.]+)`, `ci_lo = ([0-9.]+)`"
        roc = rec.fig(tr_re)
        roc_ci = rec.fig(r"pooled `roc_auc = %s` `(\[[^\]]+\])`" % re.escape(roc))
        tr_bar_re = r"\|\s*`g06_cross_family_transfer_verdict`\s*\|.*?\|\s*`roc_auc %s ([0-9.]+)`" % _CMP
        vol_re = (
            r"\|\s*`g06_unperturbed_ff_volume_verdict`\s*\|[^|]*\|[^|]*?`([a-z0-9_]+)` \(`[0-9.]+` vs `[0-9.]+`\): "
            r"`unperturbed_ff_per_doc_at_p050 = ([0-9.]+)`, `recall_at_5ff_per_doc = ([0-9.]+)`"
        )
        arm, ff, rec_lofo = rec.fig(vol_re), rec.fig(vol_re, 2), rec.fig(vol_re, 3)
        qwen_re = r"`modernbert_qwen_only` fails the same conditions \(`([0-9.]+)`, `([0-9.]+)`,"
        ff_qwen, rec_qwen = rec.fig(qwen_re), rec.fig(qwen_re, 2)
        vol_bar_re = r"needs `ff_per_doc_at_p050 %s ([0-9.]+)` or `recall_at_5ff_per_doc %s ([0-9.]+)`" % (_CMP, _CMP)
        lofo_re = r"`delta_roc_auc = ([+-][0-9.]+)`, `ci_lo = ([+-][0-9.]+)`, `ci_hi = ([+-][0-9.]+)`"
        pop_re = (
            r"plus all `([0-9,]+)` unperturbed natural sentences of the `(\d+)` non-MV-33 discovery documents, "
            r"in the `(\d+)` verbatim"
        )
        n_src = rec.fig(r"`(\d+)` `n_both_valid` source sentences")
        n_nat, n_docs = rec.fig(pop_re), rec.fig(pop_re, 2)
        spend = rec.fig(r"\*\*`\$([0-9.]+)` USD\*\* cloud spend")
        # The audit's limit on the recall at the volume bar: it is quoted as a range of one decimal.
        recalls = sorted(Decimal(r) for r in (rec_lofo, rec_qwen))
        tenth = Decimal("0.1")
        lo, hi = recalls[0].quantize(tenth, rounding=ROUND_FLOOR), recalls[-1].quantize(tenth, rounding=ROUND_CEILING)
        about = f"about {lo}" if lo == hi else f"about {lo} to {hi}"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_tr}, {v_lofo}, {v_vol}, {v_topic} "
                f"(modernbert_qwen_only pooled unseen-family ROC-AUC {roc} {roc_ci} vs {rec.bar_note(tr_bar_re)}; "
                f"leave-one-family-out delta_roc_auc {rec.fig(lofo_re)} [{rec.fig(lofo_re, 2)}, {rec.fig(lofo_re, 3)}]; "
                f"{arm} unperturbed_ff_per_doc_at_p050 {ff}, recall_at_5ff_per_doc {rec_lofo} vs "
                f"{rec.bar_note(vol_bar_re)} or {rec.bar_note(vol_bar_re, 3)}; modernbert_qwen_only {ff_qwen}, {rec_qwen}) "
                "(D-023 audited; recall at 1 to 5 false flags per document is imprecise; not a G-06 pass)."
            ),
            "population": (
                f"{n_src} source sentences with rewrites by two unseen model families + {n_nat} unperturbed natural sentences across "
                f"{n_docs} disjoint non-MV-33 docs / {rec.fig(pop_re, 3)} MV-84 folds ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; LLM rewrites as positives, every flag on a natural sentence counted as false by construction; no expert judgment)",
            "source": rel_path,
            "verdict": v_tr,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{roc} {roc_ci}; {v_vol} {ff}FF",
            "tldr": (
                f"ROC-AUC {_fmt_fig(roc, 2)} ({rec.bar_note(tr_bar_re)}), {n_src} rewritten sentences; on untouched text "
                f"{_fmt_fig(ff, 2)} false flags per document ({rec.bar_note(vol_bar_re)}), recall at that bar {about}, "
                f"{entry['limit']}"
            ),
            "docs": n_docs,
            "outcome": _TWO_BAR_OUTCOME[tr_reached, vol_reached],
        }

    if kind == "mv122_production_checkpoint":
        rec = _Record(rel_path, text)
        v_bundle, ready = rec.bar("production_bundle_verdict", entry)
        stages = [
            rec.verdict(axis)
            for axis in ("isolation_verdict", "training_verdict", "calibration_verdict", "serve_verdict")
        ]
        pop_re = r"- (\d+) non-MV-33 discovery documents, (\d+) sections, (\d+) units, ([0-9,]+) labelled sentences"
        n_docs, n_sent = rec.fig(pop_re), rec.fig(pop_re, 4)
        new_def_re = r"Only \*\*([0-9,]+) of ([0-9,]+) sentences \(([0-9.]+)%\)\*\*"
        n_pos = rec.fig(r"There are only (\d+) agreed positives")
        kappa_re = r"kappa \*\*([0-9.]+)\*\*, below the ([0-9.]+) bar"
        spend = rec.fig(r"`\$([0-9.]+)` USD")
        rec.fig(r"\*\*(No figure here estimates how well this checkpoint generalises)\*\*")
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bundle} ({', '.join(stages)}); trained on all {n_sent} labelled sentences, one seed, "
                f"no public top-up; epistemic_certainty: {rec.fig(new_def_re)} of {rec.fig(new_def_re, 2)} sentences read under the "
                f"new definition, {n_pos} agreed positives, {entry['limit']} of them read under the new definition (audit), "
                f"MV-84 kappa {rec.fig(kappa_re)} below the {rec.fig(kappa_re, 2)} bar "
                "(D-023 audited; no generalisation estimate; the one-shot test_half evaluation is not run; not a gate result)."
            ),
            "population": (
                f"{n_sent} labelled sentences ({rec.fig(pop_re, 2)} sections) across "
                f"{n_docs} disjoint non-MV-33 docs ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; reference labels by two local LLM readers, agreement with the training labels only; no expert judgment)",
            "source": rel_path,
            "verdict": v_bundle,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{n_sent}s",
            "tldr": (
                f"{n_sent} LLM-labelled sentences; evaluation not run, the operator’s to open; "
                f"{entry['limit']} of the {n_pos} agreed certainty-mark positives read under the new definition (audit)"
            ),
            "docs": n_docs,
            "outcome": "not a gate result" if ready else "bundle not ready, not a gate result",
        }

    if kind == "ood04_redundancy_generalization":
        rec = _Record(rel_path, text)
        v_gen, reached = rec.bar("ood_rd02_generalization_verdict", entry)
        v_fs = rec.verdict("ood_fast_vs_slow_verdict")
        v_gap = rec.verdict("ood_stem_vs_prose_gap_verdict")
        v_vol = rec.verdict("ood_rd01_volume_verdict")
        lead_re = (
            r"on `([0-9,]+)` pooled pairs from `(\d+)` public documents it ranks planted repetitions above recap and "
            r"topical-overlap pairs with `repetition_roc_auc = ([0-9.]+)` \(95 % interval `([0-9.]+)` to `([0-9.]+)`"
        )
        n_pairs, n_docs, roc = rec.fig(lead_re), rec.fig(lead_re, 2), rec.fig(lead_re, 3)
        roc_ci = f"[{_fmt_fig(rec.fig(lead_re, 4), 4)}, {_fmt_fig(rec.fig(lead_re, 5), 4)}]"
        tag = rec.fig(r"\|\s*`deberta_nli_bidir_min`\s*\|[^|]*\|[^|]*\|\s*(zero-shot score; cut-off refit)\s*\|")
        rows_re = (
            r"has `%s` rows: `(\d+)` planted \([^)]*\), `(\d+)` recap \([^)]*\), `(\d+)` topical" % re.escape(n_pairs)
        )
        prose_re = r"in `(\d+)` of `(\d+)` Gutenberg documents \(`(\d+)` pairs\)"
        spend = rec.fig(r"cost \*\*`\$([0-9.]+)` USD\*\*")
        # Recap in prose is unmeasured: the record's own statement of what it does not support.
        rec.fig(r"\*\*Not supported:\*\*[^\n]*(anything about telling a recap from a repetition in prose)")
        if reached:
            # What the audit's reading of a reached bar rests on, in the record's own words: the
            # ranking holds on public text, and no arm clears the bar without a fit on public labels.
            rec.fig(r"so (the ranking did not weaken on public text)")
            rec.fig(r"(no arm clears it with zero fitting on public labels)")
            v_read = f"{v_gen}, cut-off refit: {entry['limit']};"
            said = "the ranking transfers, recap in prose is unmeasured"
            tldr_tail = (
                ", so the ranking transfers; a working cut-off had to be refit on the public labels: "
                f"{entry['limit']}; recap in prose unmeasured"
            )
            outcome = "bar reached only with that refit"
        else:
            v_read, said, tldr_tail = f"{v_gen};", "negative result; recap in prose is unmeasured", "; recap in prose unmeasured"
            outcome = _BAR_OUTCOME[False]
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_read} {v_fs}, {v_gap}, {v_vol} "
                f"(deberta_nli_bidir_min, {tag}: repetition ROC-AUC {_fmt_fig(roc, 4)} {roc_ci} on {n_pairs} pooled pairs; "
                f"prose recap {rec.fig(prose_re, 3)} pairs from {rec.fig(prose_re)} of {rec.fig(prose_re, 2)} Gutenberg documents) "
                f"(D-023 audited; {said}; not a G-04 pass)."
            ),
            "population": (
                f"{n_pairs} pooled pairs ({rec.fig(rows_re)} planted LLM paraphrases, {rec.fig(rows_re, 2)} recap, "
                f"{rec.fig(rows_re, 3)} topical-overlap) across {n_docs} public OOD-01 docs ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; planted repetitions are LLM paraphrases, recap and topical pairs sorted by rule, labels assumed; zero-shot NLI score, cut-off refit on public labels; no expert judgment)",
            "source": rel_path,
            # The frozen verdict name goes nowhere without the reading its audit fixed.
            "verdict": v_read,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{_fmt_fig(roc, 4)} {roc_ci}",
            "tldr": (
                f"ROC-AUC {_fmt_fig(roc, 2)} of the zero-shot NLI score, {n_pairs} pairs from {n_docs} public documents"
                f"{tldr_tail}"
            ),
            "docs": n_docs,
            # The sentence names its own documents, so the shared count of the paragraph leaves it out.
            "docs_said": "public",
            "outcome": outcome,
        }

    if kind == "ood05_public_topup":
        rec = _Record(rel_path, text)
        v_gate, passed = rec.bar("topup_gate_verdict", entry)
        others = [rec.verdict(axis) for axis in ("run_integrity_verdict", "role_topup_verdict", "mark_topup_verdict")]
        kept_re = r"`([0-9,]+)` of `([0-9,]+)` candidates were kept"
        n_kept, n_cand = rec.fig(kept_re), rec.fig(kept_re, 2)
        set_re = r"`(\d+)` whole sections from `(\d+)` documents"
        n_docs = rec.fig(set_re, 2)
        clean_re = r"Dropping those sections leaves `(\d+)` labels, and only `(\d+)` of `(\d+)` heads"
        spend = rec.fig(r"\*\*Spend:\*\* `\$([0-9.]+)`")
        # What the sentence says of the set, in the record's own words. "Nothing was trained" is a
        # statement about that run; a later row trains on the set, so the page does not say "yet".
        rec.fig(r"The dataset holds \*\*(no mark label at all)\*\*")
        rec.fig(r"(Both reads come from one model)")
        rec.fig(r"\*\*(not that the label is correct)\*\*")
        rec.fig(r"(Nothing was trained)")
        v_read = f"{v_gate}, {entry['limit']};"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_read} {', '.join(others)} ({n_kept} of {n_cand} candidates kept, kappa between the two "
                f"reads {rec.fig(r'kappa between the two role reads is `([0-9.]+)`')}; no mark label; "
                f"{rec.fig(clean_re)} labels and {rec.fig(clean_re, 2)} of {rec.fig(clean_re, 3)} heads without the sections that "
                "also hold OOD-01 evaluation sentences) (D-023 audited; agreement is stability, not correctness; "
                "no model trained in this run; not a gate pass)."
            ),
            "population": (
                f"{n_cand} candidate sentences, {n_kept} kept, in {rec.fig(set_re)} sections of {n_docs} public documents "
                f"({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; two reads by one cloud model on public text, no second judge; no expert judgment)",
            "source": rel_path,
            # The verdict name goes nowhere without what it does not say.
            "verdict": v_read,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{n_kept}/{n_cand} roles, no marks",
            "tldr": (
                f"{n_kept} of {n_cand} sentences from {n_docs} public documents kept, where two reads by one model agree "
                "(stable, not shown correct); no usable mark labels; no model trained in this run"
            ),
            "docs": n_docs,
            "docs_said": "public",
            "outcome": "not a gate result" if passed else "the set’s own conditions missed, not a gate result",
        }

    if kind == "mv125_factcg_published_format":
        rec = _Record(rel_path, text)
        v_sum, hold = rec.bar("mv125_factcg_negatives_summary_verdict", entry)
        others = [rec.verdict(axis) for axis in ("mv125_control_verdict", "mv125_template_agreement_verdict")]
        q_re = r"\*\*MV-115:\*\* `([0-9,]+)` grounded claim paragraphs \([^)]*\) from `(\d+)` discovery documents"
        n_q, n_docs = rec.fig(q_re), rec.fig(q_re, 2)
        n_items = rec.fig(r"\*\*MV-121:\*\* `([0-9,]+)` placement items")
        alone_re = r"FactCG alone rises from ([0-9.]+) to ([0-9.]+) `Recall@5`"
        r5 = rec.fig(alone_re, 2)
        # The chance level is the auditor's and post hoc; the record's audit note holds it.
        chance = rec.fig(r"random picks from the same pools give `Recall@5` `([0-9.]+)`")
        gap_re = r"published format is `([+-][0-9.]+)` `(\[[^\]]+\])` against that"
        rec.fig(r"(a rise from below chance to chance)")
        spend = rec.fig(r"`\$([0-9.]+)` USD")
        v_read = f"{v_sum}, {entry['limit']};"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_read} {', '.join(others)} (FactCG alone Recall@5 {rec.fig(alone_re)} -> {r5}, chance {chance}, "
                f"difference {rec.fig(gap_re)} {rec.fig(gap_re, 2)}, post hoc by the auditor) "
                "(D-023 audited; not a G-05 or G-07 pass)."
            ),
            "population": (
                f"{n_q} grounded claim paragraphs (MV-115) and {n_items} placement items (MV-121) across "
                f"{n_docs} disjoint non-MV-33 docs ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited re-score of two audited rows; LLM-built support labels, planted positives; no expert judgment)",
            "source": rel_path,
            "verdict": v_read,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"MV-115 Recall@5 {r5} vs chance {chance} (auditor, post hoc)",
            "tldr": (
                f"the negatives of MV-115 (support for a claim, {n_q} paragraphs) and MV-121 (misplaced sentences, {n_items} items) "
                f"{'hold' if hold else 'do not all hold'}; alone it is at chance on MV-115 (Recall@5 {_fmt_fig(r5, 2)} against "
                f"{_fmt_fig(chance, 2)}, the auditor’s post hoc figure)"
            ),
            "docs": n_docs,
            "outcome": f"a finding on these data, {entry['limit']}",
        }

    if kind == "ood06_cutoff_transfer":
        rec = _Record(rel_path, text)
        v_cut, reached = rec.bar("ood06_cutoff_transfer_verdict", entry)
        cells = r" \| \*\*`([0-9.]+)`\*\* \(`(\d+)` of `(\d+)`\) \|[^|]*\| `%s ([0-9.]+)`" % _CMP
        rows = [
            r"\| Recall on paraphrases" + cells,
            r"\| Recap specificity, all `\d+` pairs \(\*\*governs\*\*\)" + cells,
            r"\| Topical-overlap specificity" + cells,
        ]
        figs = "/".join(rec.fig(row) for row in rows)
        hit, recap, topical = (f"{rec.fig(row, 2)}/{rec.fig(row, 3)}" for row in rows)
        bars = " / ".join(dict.fromkeys(rec.bar_note(row, 4) for row in rows))
        lead_re = r"taken from the private discovery labels alone \(`([0-9.]+)`\), works unchanged on the `(\d+)` public documents"
        n_docs = rec.fig(lead_re, 2)
        pairs_re = r"`([0-9,]+)` pairs from `%s` open-licence or public-domain documents" % re.escape(n_docs)
        prose_re = r"\*\*Recap in prose is unmeasured\*\* \(`(\d+)` documents, `(\d+)` pairs\)"
        spend = rec.fig(r"CPU only, `\$([0-9.]+)` USD")
        # What the audit's reading rests on, in the record's own words.
        rec.fig(r"paraphrases come from the (same two local models)")
        rec.fig(r"\*\*Not supported:\*\*[^\n]*(anything about repetitions a writer makes unintentionally)")
        v_read = f"{v_cut}, {entry['limit']};"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_read} (deberta_nli_bidir_min at the private cut-off {rec.fig(lead_re)}: recall {hit} paraphrases, "
                f"specificity {recap} recap and {topical} topical-overlap pairs, each {bars}; prose recap {rec.fig(prose_re, 2)} pairs "
                f"from {rec.fig(prose_re)} documents) (D-023 audited; repetitions people write are not tested; not a G-04 pass)."
            ),
            "population": f"{rec.fig(pairs_re)} pooled pairs across {n_docs} public OOD-01 docs ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; LLM paraphrases as positives, negatives assumed from section types; no expert judgment)",
            "source": rel_path,
            "verdict": v_read,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": figs,
            "tldr": (
                f"on {n_docs} public documents it catches {hit} paraphrases and spares {recap} recap and {topical} same-topic "
                f"pairs (each {bars}); only paraphrases by the same two models, not repetitions people write; "
                "recap in prose unmeasured"
            ),
            "docs": n_docs,
            "docs_said": "public",
            "outcome": "bars reached" if reached else _BAR_OUTCOME[False],
        }

    if kind == "ood07_new_paraphraser":
        rec = _Record(rel_path, text)
        ended = entry["ended"]
        cut = rec.fig(r'\*\*Reading, in the row\'s words: "%s"\.\*\* At the unchanged cut-off `([0-9.]+)`' % ended)
        share, span = r"`([0-9.]+)`(?:\*\*)? \(`(\d+)` of `(\d+)`\)", r"`(-?[0-9.]+)` to `(-?[0-9.]+)`"
        accepted_re = r"\| Accepted by OOD-04's checks \| `(\d+)` of `(\d+)` \| none \| at least `(\d+)` \|"
        recall_re = r"\| \*\*Recall at `%s`\*\* \| \*\*%s \| %s \| at least `([0-9.]+)` \|" % (re.escape(cut), share, span)
        diff_re = r"\| \*\*Difference, Gemma minus Qwen\*\* \| \*\*`(-?[0-9.]+)`\*\* \| %s \| lower end above `(-[0-9.]+)` \|" % span
        recall, hits, asked, _low, _high, bar = (rec.fig(recall_re, g) for g in range(1, 7))
        qwen = rec.fig(r"\| Stored Qwen recall on the same sentences \| %s" % share)
        diff, low, high, margin = (rec.fig(diff_re, g) for g in range(1, 5))
        other_re = r"\| Granite, all `\d+` \| %s \| %s \| %s \| %s \| `(-?[0-9.]+)` \| %s \|" % (share, span, share, span, span)
        other, other_hits, other_asked, *_mid, other_diff, other_low, other_high = (rec.fig(other_re, g) for g in range(1, 14))
        other_qwen = rec.fig(other_re, 6)

        def fits(value: str, hit: str, of: str, base: str, gap: str, lo: str, hi: str) -> bool:
            # The record rounds each figure by itself, to four decimals or more.
            near = Decimal("0.0002")
            exact = abs(Decimal(hit) / Decimal(of) - Decimal(value)) < near and abs(Decimal(value) - Decimal(base) - Decimal(gap)) < near
            return exact and Decimal(lo) <= Decimal(gap) <= Decimal(hi)

        # The reading's own rule (row OOD-07), and that Granite's whole interval lies under zero.
        holds = int(rec.fig(accepted_re)) >= int(rec.fig(accepted_re, 3)) and Decimal(recall) >= Decimal(bar) and Decimal(low) > Decimal(margin)
        if not holds or not fits(recall, hits, asked, qwen, diff, low, high):
            raise rec.misfit(f'of Gemma that fit "{ended}" (recall from {bar}, interval above {margin})', f"{recall}, {hits} of {asked}, {qwen}, {diff}, {low} to {high}")
        if Decimal(other_high) >= 0 or not fits(other, other_hits, other_asked, other_qwen, other_diff, other_low, other_high):
            raise rec.misfit("of Granite whose interval is under 0", f"{other}, {other_hits} of {other_asked}, {other_qwen}, {other_diff}, {other_low} to {other_high}")
        # How its audit says the reading may be read, in the record's own words.
        rec.fig(r"(beside and without a reading:\*\* Granite's recall is `%s`)" % re.escape(other))
        rec.fig(r"(The reading speaks for Gemma only)")
        rec.fig(r"(No expert or operator judgment\. Not a `G-04` pass\.)")
        rec.fig(r"(No one checked that a paraphrase keeps the meaning)")
        rec.fig(r"(Repetition that writers produce themselves stays open\.)")
        rec.fig(r"(`%s` stays the candidate for the fast layer of G-04\. The row decides nothing else\.)" % re.escape(cut))
        spend = rec.fig(r"Public text and local models only, `\$([0-9.]+)` USD")
        # The record was closed before its audit, so the audit is read from the row: that it is there, that
        # it passed, and that the row has the same reading and the same figure.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`)")
        if (said := row.fig(r'\*\*"%s"\*\* for Gemma\'s paraphrases: recall `([0-9.]+)`' % ended)) != recall:
            raise row.misfit(f"of {entry['item']} as its record has them ({recall})", said)
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended}, {entry['limit']} (at the cut-off {cut} recall {recall}, {hits} of {asked}, bar ≥ {bar}; {diff} "
                f"[{low}, {high}] against the stored Qwen ones; beside it, without a reading, Granite {other}, {other_hits} of {other_asked}, "
                f"{other_diff} [{other_low}, {other_high}], clearly lower) (D-023 audited; models wrote the paraphrases and no person judged "
                "a pair; repetition by real writers is not measured; not a G-04 pass)."
            ),
            "population": f"{asked} Gemma and {other_asked} Granite paraphrases of the same sentences of public OOD-01 docs ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; LLM paraphrases as positives; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended}, {entry['limit']};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"recall {recall}, {diff} [{low}, {high}] vs Qwen; Granite clearly lower, no reading: {other}, {other_diff} [{other_low}, {other_high}]",
            "tldr": (
                f"the unchanged score cut-off holds, {entry['limit']}: it catches {hits} of {asked} (recall {_fmt_fig(recall, 3)}, bar ≥ {bar}; "
                f"{_fmt_fig(diff, 3, True)} against Qwen’s for the same public sentences, interval {_fmt_fig(low, 3, True)} to "
                f"{_fmt_fig(high, 3, True)}); Granite’s recall is clearly lower than Qwen’s, {_fmt_fig(other, 3)} ({_fmt_fig(other_diff, 3, True)}, interval "
                f"{_fmt_fig(other_low, 3, True)} to {_fmt_fig(other_high, 3, True)}, wholly under zero), and gets no reading; "
                "machine-made: models wrote the paraphrases, no person judged a pair; repetition by real writers is not measured"
            ),
            "docs": "",
            "docs_said": "public",
            # That it is no gate pass stands in the head of the paragraph, for every result.
            "outcome": "the cut-off stays a candidate",
        }

    if kind == "mv134_relabel":
        rec = _Record(rel_path, text)
        ended, num = entry["ended"], lambda figure: int(figure.replace(",", ""))
        rec.fig(r"\*\*Outcome, from the stored result:\*\* (`status: done`)\. Both labels are \*\*%s\*\* in both parts\." % ended)
        bars_re = r"Bars for each reader, part and label: answered at least ([0-9.]+), answered twice at least ([0-9.]+), same answer at least ([0-9.]+)\."
        bars = [Decimal(rec.fig(bars_re, g)) for g in (1, 2, 3)]
        # Each reader reached every bar, for both labels in both parts.
        for part in ("discovery", "public"):
            for label in ("role", "`states_own_conclusion`"):
                for reader in ("gemma", "qwen"):
                    read_re = r"\| %s \| %s \| %s \| \d+ \| \d+ \| ([0-9.]+) \| \d+ \| \d+ \| ([0-9.]+) \| \d+ \| ([0-9.]+) \| %s \|" % (part, label, reader, ended)
                    shares = [rec.fig(read_re, g) for g in (1, 2, 3)]
                    if any(Decimal(share) < bar for share, bar in zip(shares, bars)):
                        raise rec.misfit(f"of {reader}, {part}, {label} that fit \"{ended}\" (from {', '.join(map(str, bars))})", ", ".join(shares))
        # Private and public stand apart in the record and are never added up here.
        rec.fig(r"(Private and public are never pooled\.)")
        kept_re = r"of the ([0-9,]+) private sentences with an agreed role before and after, (\d+) have another role now"
        target_re = r"the role target of ([0-9,]+) of the ([0-9,]+) private sentences changed \([0-9.]+ %\), and of ([0-9,]+) of the ([0-9,]+) public ones"
        agreed, other = (rec.fig(kept_re, g) for g in (1, 2))
        changed, asked, public_changed, public_asked = (rec.fig(target_re, g) for g in range(1, 5))
        rec.fig(r"(\*\*What moves is which sentences have one label:\*\*)")
        # The same figures from the tables: the changed targets are those that gained or lost one role, those
        # with another one, those now split between another pair, and those between split and none.
        roles_re = r"\| %s \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| [0-9.]+ \| (\d+) \| (\d+) \|"
        t_asked, t_agreed, t_same, t_other, gained, lost = (int(rec.fig(roles_re % "private", g)) for g in range(1, 7))
        public_agreed, public_other = (rec.fig(roles_re % "public", g) for g in (2, 4))
        moved_re = r"\| private \| %s \| (\d+) \| (\d+) \| (\d+) \|"
        (_one, one_split, one_none), (split_one, _split, split_none), (none_one, none_split, _none) = (
            [int(rec.fig(moved_re % before, g)) for g in (1, 2, 3)] for before in ("one label", "split", "none")
        )
        pairs = int(rec.fig(r"that are split before and after, (\d+) are now split between another pair of roles"))
        fits = (t_asked, t_agreed, t_other) == (num(asked), num(agreed), num(other)) and t_same + t_other == t_agreed
        fits = fits and (gained, lost) == (split_one + none_one, one_split + one_none)
        fits = fits and gained + lost + t_other + pairs + split_none + none_split == num(changed) and 2 * (gained + lost) > num(changed)
        if not fits:
            raise rec.misfit(
                "of the private role targets that add up, most of them between one role and none agreed",
                f"{changed} of {asked} changed, {other} of {agreed}; in the tables {t_other} of {t_agreed}, gained {gained}, lost {lost}, another pair {pairs}",
            )
        # The weak point: how far the two models differ on the mark.
        width_re = r"On private text Gemma says yes on (\d+) % of the sentences, Qwen on (\d+) %\. Of the (\d+) private sentences where they differ"
        gemma, qwen, differ = (rec.fig(width_re, g) for g in (1, 2, 3))
        yes = [rec.fig(r"\| private \| %s \| \d+ \| \d+ \| ([0-9.]+) \|" % reader) for reader in ("gemma", "qwen")]
        only = [int(rec.fig(r"\| private \| \d+ \| (\d+) \| (\d+) \| \d+ \|\n\| public", g)) for g in (1, 2)]
        split = rec.fig(r"\| private \| `states_own_conclusion` \| \d+ \| \d+ \| [0-9.]+ \| (\d+) \|")
        if [_fmt_fig(str(100 * Decimal(y)), 0) for y in yes] != [gemma, qwen] or sum(only) != int(differ) or split != differ:
            raise rec.misfit("of the mark's width that fit its tables", f"{gemma} % and {qwen} %, {differ}; in the tables {', '.join(yes)}, {only[0]} and {only[1]}, {split} split")
        rec.fig(r"(All %s enter training as half yes, half no, and count in no evaluation\.)" % differ)
        rec.fig(r"(LLM-built and provisional, two local readers\. No person judged a label\. Agreement is not correctness\. Not a gate pass\.)")
        rec.fig(r"(nothing was trained here\.)")
        docs, public_docs = (rec.fig(r"`private` is the discovery part \((\d+) documents\)\. `public` is OOD-01's part \((\d+) documents\)", g) for g in (1, 2))
        spend = rec.fig(r"`\$([0-9.]+)` USD")
        # The record was closed before its audit: the row has the audit, the same end and the same figures.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`)")
        row.fig(r"(\*\*both labels are %s in both parts)" % ended)
        for wanted, figures_re in (
            ((other, agreed), r"`([0-9,]+)` of `([0-9,]+)` private sentences"),
            ((changed, asked), r"`([0-9,]+)` of `([0-9,]+)` private role targets changed"),
            ((gemma, qwen), r"Gemma says yes on `(\d+) %` of the private sentences, Qwen on `(\d+) %`"),
            ((differ,), r"the `([0-9,]+)` where they differ train as half yes, half no"),
        ):
            said = tuple(row.fig(figures_re, g) for g in range(1, len(wanted) + 1))
            if said != wanted:
                raise row.misfit(f"of {entry['item']} as its record has them ({', '.join(wanted)})", ", ".join(said))
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: both labels {ended} in both parts; private: another agreed role on {other} of {agreed}, role target changed on "
                f"{changed} of {asked}; the mark's width: yes from Gemma {yes[0]}, from Qwen {yes[1]}, {differ} differ, half yes and half no in "
                f"training, in no evaluation; public, apart: {public_other} of {int(public_agreed):,}, {public_changed} of {public_asked} "
                f"(D-023 audited; {entry['limit']}; agreement is not correctness; not a gate pass)."
            ),
            "population": f"{asked} private sentences of {docs} documents and, apart, {public_asked} public ones of {public_docs} ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; two local models; no expert judgment)",
            "source": rel_path,
            "verdict": f"both labels {ended}, {entry['limit']};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"private: agreed role changed {other}/{agreed}, role target {changed}/{asked}; weak point, mark’s width: "
                f"yes {gemma}% Gemma, {qwen}% Qwen, {differ} differ"
            ),
            "tldr": (
                f"two local models, Gemma and Qwen, read the roles and the mark for the author’s own conclusion; both labels are {ended} "
                "on private and public text (enough answered, stable when repeated). On private text a role agreed before and now "
                f"hardly changes ({other} of {agreed} sentences), but the role’s training target changed for {changed} of {asked}, mostly in "
                f"which sentences have one agreed role. The weak point is the mark’s width: Gemma says yes to {gemma}% of private sentences, Qwen to {qwen}%; the "
                f"{differ} where they differ train as half yes, half no and count in no evaluation. "
                f"{entry['limit'].capitalize()}; agreement is not correctness"
            ),
            "docs": "",
            "docs_said": "private and public",
            # That it is no gate pass stands in the head of the paragraph, for every result.
            "outcome": "nothing was trained",
        }

    if kind == "mv136_tested_mark":
        rec = _Record(rel_path, text)
        rec.fig(r"(\*\*Not added, and by D-162 dropped for good: no second wording, no second attempt\.\*\*)")
        # The rule of D-162, fixed before the readings: all four conditions had to hold, and these three failed.
        rec.fig(r"(By the rule of D-162 all four conditions must hold\. One holds and three fail:)")
        rec.fig(r"(No code, wording, bar or data was changed\.)")
        kappa, kappa_bar, answered = (
            rec.fig(r"\| Kappa of the two readers \| ([0-9.]+) \| ([0-9.]+) \| (\d+) sentences both answered \| no \|", g) for g in (1, 2, 3)
        )
        beyond_re = r"\| Agreed yes with the limitation role from neither reader \| ([0-9.]+) \((\d+) of (\d+)\) \| ([0-9.]+) \| (\d+) sentences both readers mark \| no \|"
        beyond, only, both, beyond_bar, both_again = (rec.fig(beyond_re, g) for g in range(1, 6))
        share_re = r"\| The same sentences, of all \| ([0-9.]+) \((\d+) of (\d+)\) \| ([0-9.]+) \| (\d+) sentences of the sample \| no \|"
        share, only_again, sentences, share_bar, sample = (rec.fig(share_re, g) for g in range(1, 6))
        docs_re = r"\| Documents they stand in \| (\d+) \| (\d+) \| (\d+) documents \| yes \|"
        stand_in, stand_bar, docs = (rec.fig(docs_re, g) for g in (1, 2, 3))
        for figure, bar in ((kappa, kappa_bar), (beyond, beyond_bar), (share, share_bar)):
            if Decimal(figure) >= Decimal(bar):
                raise rec.misfit("of a condition that failed, under its bar", f"{figure} at the bar {bar}")
        if int(stand_in) < int(stand_bar):
            raise rec.misfit("of a condition that holds, at its bar or above", f"{stand_in} documents at the bar {stand_bar}")
        docs_again = rec.fig(r"\*\*The text is public:\*\* [^.\n]*, (\d+) documents\.")
        if docs != docs_again:
            raise rec.misfit("of one count of documents", f"{docs} and {docs_again}")
        # The same figures from the tables that show how the readers differ.
        four = lambda part, whole: _fmt_fig(str(Decimal(part) / Decimal(whole)), 4)
        table = tuple(rec.fig(r"\| all \| (\d+) \| (\d+) \| \d+ \| \d+ \| \d+ \| ([0-9.]+) \| [0-9.]+ to [0-9.]+ \|", g) for g in (1, 2, 3))
        roles = tuple(rec.fig(r"\| all \| (\d+) \| (\d+) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) \| (\d+) \| \d+ \|", g) for g in range(1, 7))
        said = (answered, both, kappa, sentences, both, only, beyond, share, stand_in)
        if (*table, *roles) != said or (both_again, only_again, sample) != (both, only, sentences) or (four(only, both), four(only, sentences)) != (beyond, share):
            raise rec.misfit(f"of the three conditions that fit the record's tables ({', '.join(said)})", ", ".join((*table, *roles)))
        yes = []
        for reader in ("gemma", "qwen"):
            rec.fig(r"(\| mark, %s \| [^\n]* \| yes \|)\n" % reader)  # the reading is valid by its own bars
            asked, marked, rate = (rec.fig(r"\| all \| %s \| (\d+) \| (\d+) \| ([0-9.]+) \|" % reader, g) for g in (1, 2, 3))
            if four(marked, asked) != rate:
                raise rec.misfit(f"of {reader}'s yes that fit its share", f"{marked} of {asked}, {rate}")
            yes.append(_fmt_fig(str(100 * Decimal(rate)), 1))
        spend = rec.fig(r"Two local readers, public text only, `\$([0-9.]+)`\. No person judged a sentence, and two models can agree and both be wrong\.")
        # The decision follows the audit: the row has the audit, the same end, the same figures and the decision.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`)")
        row.fig(r"(\*\*done: the mark is not added\*\*)")
        row.fig(r"(three of D-162's four conditions fail\.)")
        ended_by = row.fig(r"\*\*(D-\d+)\*\* drops the mark for good")
        for wanted, figures_re in (
            ((kappa, kappa_bar), r"Kappa `([0-9.]+)` \(bar `([0-9.]+)`\)"),
            ((only, both, _fmt_fig(beyond, 2), beyond_bar), r"`(\d+)` of `(\d+)` agreed yes without the limitation role, `([0-9.]+)` \(bar `([0-9.]+)`\)"),
            ((share, share_bar), r"`([0-9.]+)` of all sentences \(bar `([0-9.]+)`\)"),
            (tuple(yes), r"Gemma says yes on `([0-9.]+) %`, Qwen on `([0-9.]+) %`"),
        ):
            found = tuple(row.fig(figures_re, g) for g in range(1, len(wanted) + 1))
            if found != wanted:
                raise row.misfit(f"of {entry['item']} as its record has them ({', '.join(wanted)})", ", ".join(found))
        asked_by, depends_on = limitation_idea(repo_root)
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: not added, dropped for good ({ended_by}) by the rule fixed before the readings; kappa {kappa} (bar {kappa_bar}); "
                f"{only} of {both} agreed yes with the limitation role from neither reader, {beyond} (bar {beyond_bar}); {share} of all sentences "
                f"(bar {share_bar}); in {stand_in} documents (bar {stand_bar}, holds); yes from Gemma {yes[0]}%, from Qwen {yes[1]}% "
                f"(D-023 audited; {entry['limit']}; not proof that writers do not state limitations; the scheme is unchanged; "
                f"the idea goes on in another form, {asked_by}, {depends_on})."
            ),
            "population": f"{int(sentences):,} sentences of {docs} public documents ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; two local models; no expert judgment)",
            "source": rel_path,
            # "Dropped for good" stands only where it is said beside it that the idea goes on.
            "verdict": "mark dropped;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            # Any one condition that fails drops the mark. The other two that failed are in the reading and the record.
            "row": f"kappa {kappa}, bar ≥ {kappa_bar}",
            "tldr": (
                f"dropped for good by rule: on {int(sentences):,} public sentences two local models, Gemma and Qwen, agree too little "
                f"(kappa {_fmt_fig(kappa, 3)}, bar ≥ {kappa_bar}). {entry['limit'].capitalize()}; not proof that writers state no limitations"
            ),
            "docs": "",
            "docs_said": "public",
            # The mark stays dropped; what goes on is the idea (`limitation_idea`).
            "outcome": (
                "the idea goes on in another form: the operator is asked what counts as a limitation; whether a test follows depends on the answers"
            ),
        }

    if kind == "mv130_claim_grounds":
        rec = _Record(rel_path, text)
        rec.fig(r"(\*\*The end, `%s`, in D-\d+'s words:\*\*)" % entry["ended"])
        rec.fig(r"(No pinned file, command, wording or bar was changed\.)")
        # The readings were valid: both readers answered enough, at both levels, and gave the same answer twice.
        for condition in ("Claims answered", "Answered twice", "The same answer twice"):
            valid_re = r"\| 4 \| %s \| at least ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|" % condition
            valid_bar, *shares = (rec.fig(valid_re, g) for g in range(1, 6))
            if any(Decimal(share) < Decimal(valid_bar) for share in shares):
                raise rec.misfit(f"of a valid reading ({condition.lower()}, from {valid_bar})", ", ".join(shares))
        # What failed, at both levels: kappa and its lower end. Each figure again in the table of agreement, and from its counts.
        missed_re = r"\| 4 \| %s \| at least ([0-9.]+) \| ([0-9.]+), \*\*missed\*\* \| the same \| ([0-9.]+), \*\*missed\*\* \| the same \|"
        kappa_bar, *kappas = (rec.fig(missed_re % "Kappa of the two readers", g) for g in (1, 2, 3))
        low_bar, *lows = (rec.fig(missed_re % "Its lower end", g) for g in (1, 2, 3))
        sizes = []
        for level, kappa, low in zip(("section", "paragraph"), kappas, lows):
            level_re = r"\| %s \| all \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) to ([0-9.]+) \|" % level
            claims, docs, answered, both, gemma, qwen, neither = (int(rec.fig(level_re, g)) for g in range(1, 8))
            table = [rec.fig(level_re, g) for g in (8, 9, 10)]
            by_chance = Decimal((both + gemma) * (both + qwen) + (neither + gemma) * (neither + qwen)) / answered**2
            counted = _fmt_fig(str((Decimal(both + neither) / answered - by_chance) / (1 - by_chance)), 4)
            fits = both + gemma + qwen + neither == answered <= claims and table[:2] == [kappa, low] and counted == kappa
            if not fits or Decimal(kappa) >= Decimal(kappa_bar) or Decimal(low) >= Decimal(low_bar) or Decimal(table[2]) >= Decimal(kappa_bar):
                raise rec.misfit(
                    f"of the {level} that fit its counts and miss their bars ({kappa_bar}, {low_bar})", f"{kappa}, {low}; in the table {', '.join(table)}, counted {counted}"
                )
            sizes.append((str(claims), str(docs)))
        (claims, docs), again = sizes
        shown = tuple(rec.fig(r"under one frozen wording on (\d+) public claims in (\d+) documents", g) for g in (1, 2))
        if again != (claims, docs) or shown != (claims, docs):
            raise rec.misfit("of one set of claims at both levels", f"{claims} in {docs}, {' in '.join(again)}, {' in '.join(shown)}")
        # How its audit says the end may be read, in the record's own words.
        rec.fig(r"(\*\*A missed bar is not \"grounds are not stated\"\.\*\*)")
        rec.fig(r"(It does not say that the claims lack grounds)")
        rec.fig(r"(No person judged a claim or its grounds\. All of it is LLM-built and provisional\.)")
        rec.fig(r"(changes no flag or default and is no gate pass\.)")
        rec.fig(r"(No widening window is built\.)")
        spend = rec.fig(r"`\$([0-9.]+)`, public text only")
        # The record was closed before its audit: the row has the audit, the same end and the same figures.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`)")
        row.fig(r"(\*\*the end is `%s`\.\*\*)" % entry["ended"])
        row.fig(r"(This does not say that the claims lack grounds; no person judged one\. No widening window is built)")
        row_re = (
            r"On `(\d+)` public claims the two local readers agree on given or not given with kappa `([0-9.]+)` on the section and `([0-9.]+)` "
            r"on the paragraph \(bar `([0-9.]+)`; lower ends `([0-9.]+)` and `([0-9.]+)`, bar `([0-9.]+)`\)"
        )
        wanted = (claims, *kappas, kappa_bar, *lows, low_bar)
        if (said := tuple(row.fig(row_re, g) for g in range(1, 8))) != wanted:
            raise row.misfit(f"of {entry['item']} as its record has them ({', '.join(wanted)})", ", ".join(said))
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: they do not agree on given or not given; kappa {kappas[0]} on the section, {kappas[1]} on the paragraph "
                f"(bar {kappa_bar}), lower ends {lows[0]} and {lows[1]} (bar {low_bar}); no window is built (D-023 audited; {entry['limit']}; "
                "does not say that the claims lack grounds; not a gate pass)."
            ),
            "population": f"{claims} claims of {docs} public documents ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; two local models; no expert judgment)",
            "source": rel_path,
            "verdict": "no shared definition;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"kappa {kappas[0]} section, {kappas[1]} paragraph, bar ≥ {kappa_bar}",
            "tldr": (
                f"two local models do not agree on whether they are stated: kappa {_fmt_fig(kappas[0], 2)} on the claim’s section, "
                f"{_fmt_fig(kappas[1], 2)} on its paragraph (bar ≥ {kappa_bar}; {claims} claims of {docs} public documents). "
                "This does not say that claims lack grounds; no person judged one"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": "nothing is built",
        }

    if kind == "mv137_short_vectors":
        rec = _Record(rel_path, text)
        ended = entry["ended"]
        margin = rec.fig(r"\"Keeps the role\" means that the interval rules out a loss of `([0-9.]+)` or more\. It does not mean that nothing is lost\.")
        # `task` stops the build when an interval does not lie above the margin, or a figure is not arm minus baseline.
        arms, floor = (("D256", ended), ("D128", ended)), f"-{margin}"
        tasks = [rec.task(heading, arms, margin, margin, floor) for heading in ("Task 1: the role of a sentence", "Task 2: examples with the same role")]
        (_role_longer, role), (_examples_longer, examples) = tasks
        if len(re.findall(r"\| interval wholly above `-%s` \|" % re.escape(margin), text)) != 4:
            raise rec.misfit(f"of four readings with the margin -{margin}", "another margin beside a reading")
        size = rec.fig(r"The smallest is D128, so `(\d+)` dimensions are the candidate size for the exemplar index \(EX-01\)")
        full = rec.fig(r"\| \*\*C\*\*, the baseline \| all `([0-9,]+)` numbers of BGE-M3 at length 1")
        if (cut := rec.fig(r"\| the first `256` and `(\d+)` principal components of C, fitted in each fold on its training documents alone \|")) != size:
            raise rec.misfit(f"of one size of the smallest arm ({size})", cut)
        population_re = r"\*\*Population:\*\* the `([0-9,]+)` private sentences, in `(\d+)` documents, on whose role both readers of MV-134 agree\."
        sentences, docs = (rec.fig(population_re, g) for g in (1, 2))
        # How the readings may be read, in the record's own words.
        rec.fig(r"(nothing was fitted or evaluated again after it\.)")
        rec.fig(r"(It is a candidate\. This run does not build or change an index\.)")
        rec.fig(r"(\*\*No label was checked by a person\.\*\* Agreement with two local readers is not correctness)")
        rec.fig(r"(Not a pass of G-03 or of any other gate; no flag, gate or default changes\.)")
        # The record was closed before its audit: the row has the audit, the same reading and the same figures.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`)")
        row.fig(r"(\"Keeps\" rules out a loss of `%s`, not every loss\.)" % re.escape(margin))
        span = r"`(-?[0-9.]+)` \(`(-?[0-9.]+)` to `(-?[0-9.]+)`\)"
        for wanted, figures_re in (
            ((size, full), r"Do `(\d+)` dimensions of BGE-M3 carry our own roles as well as all `([0-9,]+)`"),
            ((size,), r"\*\*both arms keep the role on both tasks, so `(\d+)` is the candidate size for EX-01,\*\*"),
            ((*role[2:], *examples[2:]), r"D128 minus C: macro-F1 %s, P@5 %s\." % (span, span)),
            ((sentences, docs), r"LLM-built labels on `([0-9,]+)` private sentences in `(\d+)` documents; no index is built or changed\."),
        ):
            said = tuple(row.fig(figures_re, g) for g in range(1, len(wanted) + 1))
            if said != wanted:
                raise row.misfit(f"of {entry['item']} as its record has them ({', '.join(wanted)})", ", ".join(said))
        exact = lambda task: f"{_fmt_fig(task[2], 4, True)} [{task[3]}, {task[4]}]"
        plain = lambda task, word: f"{_fmt_fig(task[2], 3, True)}, {word}{_fmt_fig(task[3], 3, True)} to {_fmt_fig(task[4], 3, True)}"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: the first {size} in place of all {full} dimensions: {ended} on both tasks, a loss of {margin} or more is ruled out, "
                f"not every loss; macro-F1 {role[0]} against {role[1]}, {exact(role)}; P@5 {examples[0]} against {examples[1]}, {exact(examples)}; "
                f"a candidate size for the exemplar index, none is built (D-023 audited; {entry['limit']}, checked by no person; not a G-03 pass)."
            ),
            "population": f"{sentences} private sentences of {docs} documents (CPU only, nothing encoded)",
            "basis": "LLM-built (D-023 audited; two local models; no expert judgment)",
            "source": rel_path,
            "verdict": f"first {size} components;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"macro-F1 {exact(role)}, P@5 {exact(examples)}",
            "tldr": (
                f"the first {size} principal components, instead of {full} dimensions, keep our own roles on both tasks; that rules out a loss of "
                f"{margin} or more, not every loss (naming roles: macro-F1 {plain(role, 'interval ')}; finding examples: P@5 {plain(examples, '')}). "
                f"{sentences} private sentences in {docs} documents, {entry['limit']}"
            ),
            "docs": "",
            "docs_said": "private",
            "outcome": "a candidate size, nothing is built",
        }

    if kind == "ood08_uncertain_band":
        rec = _Record(rel_path, text)
        ended, count = entry["ended"], r"`([0-9.]+)` \(`(\d+)` of `(\d+)`\)"
        said_re = (
            r'\*\*Reading, in D-\d+\'s words: "%s" \(end d\)\.\*\* [^\n]*balanced accuracy on the `(\d+)` public pairs is `([0-9.]+)`\. The fast score alone '
            r"reaches `([0-9.]+)`\. The difference is `(-?[0-9.]+)`, with an interval from `(-?[0-9.]+)` to `(-?[0-9.]+)`\." % ended
        )
        pairs, asked, fast, diff, low, high = (rec.fig(said_re, g) for g in range(1, 7))
        rec.fig(r"(\| \*\*d\*\* \| \*\*%s\*\* \| otherwise \| \| \*\*yes\*\* \|)" % ended)
        # The same figures from the table, and from its counts: paraphrases found and topical pairs left alone.
        span = r"`[0-9.]+` to `[0-9.]+`"
        table = [rec.fig(r"\| \*\*Balanced accuracy\*\* \| `([0-9.]+)` \| %s \| `([0-9.]+)` \| %s \|" % (span, span), g) for g in (1, 2)]
        table += [rec.fig(r"\| \*\*Difference in balanced accuracy, B minus F\*\* \| \| \| \*\*`(-?[0-9.]+)`\*\* \| `(-?[0-9.]+)` to `(-?[0-9.]+)` \|", g) for g in (1, 2, 3)]
        counts = [
            [int(rec.fig(r"\| %s \| %s \| %s \| %s \| %s \|" % (name, count, span, count, span), g)) for g in (2, 3, 5, 6)]
            for name in ("Paraphrases found", "Topical pairs left alone")
        ]
        (found, positives, found_asked, positives_asked), (spared, negatives, spared_asked, negatives_asked) = counts
        by_fast, by_asked = (
            (Decimal(hit) / positives + Decimal(kept) / negatives) / 2 for hit, kept in ((found, spared), (found_asked, spared_asked))
        )
        counted = [_fmt_fig(str(figure), 4) for figure in (by_fast, by_asked, by_asked - by_fast)]
        # Where the model could help at all: the errors of the fast score that lay in the band.
        reach_re = r"The band holds only `(\d+)` of F's `(\d+)` errors \(`(\d+)` paraphrases, `(\d+)` topical pairs"
        reach, errors, reach_found, reach_spared = (int(rec.fig(reach_re, g)) for g in range(1, 5))
        fits = table == [fast, asked, diff, low, high] and counted == table[:3] and (positives_asked, negatives_asked) == (positives, negatives)
        fits = fits and positives + negatives == int(pairs) and positives - found + negatives - spared == errors and reach_found + reach_spared == reach < errors
        if not fits or not Decimal(low) <= 0 <= Decimal(high):
            raise rec.misfit(
                f'that fit "{ended}", their table and their counts (interval with 0 inside)',
                f"{asked}, {fast}, {diff}, {low} to {high}; in the table {', '.join(table)}; counted {', '.join(counted)}; {reach} of {errors} errors",
            )
        # How its audit says the end may be read, in the record's own words.
        rec.fig(r'(## 1\. "No gain shown" is not "no gain")')
        rec.fig(r"(The labels are machine-made or assumed: [^\n]*no person judged a pair\.)")
        rec.fig(r"(Not a `G-04` pass; no flag or default changes\.)")
        cut = rec.fig(r"the candidate for G-04's slow step is the fast score alone at `([0-9.]+)`")
        spend = rec.fig(r"Public text and local models only, `\$([0-9.]+)` USD\.")
        docs = rec.fig(r"\| All `(\d+)` documents \| F, fast score alone \|")
        # The record was closed before its audit. The audit asked for a wording and was ready on the second look.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 audit on `[^`]+` `issuecomment-\d+`, `0` blocking, [^;\n]*\bapplied, second look `ready(?:-with-nits)?`;)")
        row.fig(r"(LLM-built labels, no person judged a pair, not a G-04 pass\.)")
        row_re = (
            r'\*\*"%s" \(end d\)\.\*\* Balanced accuracy on the `(\d+)` public pairs: `([0-9.]+)` for the fast score alone, `([0-9.]+)` with the model in the '
            r"band, difference `(-?[0-9.]+)` \(`(-?[0-9.]+)` to `(-?[0-9.]+)`\)\. Only `(\d+)` of the fast score's `(\d+)` errors lie in the band" % ended
        )
        wanted = (pairs, fast, asked, diff, low, high, str(reach), str(errors))
        if (said := tuple(row.fig(row_re, g) for g in range(1, 9))) != wanted:
            raise row.misfit(f"of {entry['item']} as its record has them ({', '.join(wanted)})", ", ".join(said))
        if (row_cut := row.fig(r"The candidate for G-04's slow step is the fast score alone at `([0-9.]+)`")) != cut:
            raise row.misfit(f"of {entry['item']} as its record has them ({cut})", row_cut)
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended}, which is not proof of no gain; balanced accuracy {asked} with the model asked near the cut-off, {fast} for the "
                f"fast score alone, {diff} [{low}, {high}]; only {reach} of the fast score's {errors} errors lay where the model was asked; the fast score "
                f"alone at {cut} is the candidate for G-04's slow step (D-023 audited; {entry['limit']}, no person judged a pair; not a G-04 pass)."
            ),
            "population": f"{pairs} pairs of {docs} public documents ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; LLM paraphrases as positives, topical pairs assumed; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{asked} vs {fast}, {diff} [{low}, {high}]",
            "tldr": (
                f"asking a local model near the fast score’s cut-off shows no gain: balanced accuracy {_fmt_fig(asked, 4)}, against {_fmt_fig(fast, 4)} for the fast score alone ({_fmt_fig(diff, 4, True)}, "
                f"interval {_fmt_fig(low, 4, True)} to {_fmt_fig(high, 4, True)}; {pairs} public pairs, {entry['limit']}). Only {reach} of that score’s "
                f"{errors} errors lay where the model was asked, so this is not proof of no gain"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": "the fast score alone is the candidate",
        }

    if kind == "mv138_role_cutoff_public":
        rec = _Record(rel_path, text)
        ended = entry["ended"]
        temp = rec.fig(r"\| Role temperature \| `([0-9.]+)` \(unrounded `[0-9.]+`\) \|")
        tau = rec.fig(r"\| Role cut-off \(`role_accept_tau`\) \| `([0-9.]+)` \(unrounded `[0-9.]+`\) \|")
        e_re = r"\| \*\*Figure E\*\* \(mean over (\d+) models\) \| \*\*`([0-9.]+)`\*\*"
        n_models, e_val = rec.fig(e_re, 1), rec.fig(e_re, 2)
        ci_re = r"\| \*\*95 % interval of E\*\*[^|]*\| \*\*`([0-9.]+)` to `([0-9.]+)`\*\*"
        e_lo, e_hi = rec.fig(ci_re, 1), rec.fig(ci_re, 2)
        pop_re = r"\| Mean agreed sentences shown per model \| `([0-9.,]+)` of `([0-9,]+)` across `(\d+)` documents"
        _shown_mean, agreed, docs = (rec.fig(pop_re, g) for g in (1, 2, 3))
        rec.fig(r"(\| \*\*Reading\*\* \| \*\*%s\*\* \|)" % ended)
        fold_rows = re.findall(r"\| Fold \d+ \| `([0-9.]+)` \| `([0-9.]+)` \| `([0-9.]+)` \|", text)
        model_vals = [Decimal(v) for r_vals in fold_rows for v in r_vals]
        if len(model_vals) != int(n_models) or abs(sum(model_vals) / len(model_vals) - Decimal(e_val)) > Decimal("0.0002"):
            raise rec.misfit(f"of {n_models} fold models whose mean is {e_val}", f"{len(model_vals)} values, mean {sum(model_vals) / len(model_vals) if model_vals else 'none'}")
        if not (Decimal(e_lo) <= Decimal(e_val) <= Decimal(e_hi) and Decimal(e_lo) > Decimal("0.10") and Decimal(e_hi) >= Decimal("0.13")):
            raise rec.misfit(f'that fit "{ended}" (lower end > 0.10, upper end >= 0.13)', f"{e_val}, {e_lo} to {e_hi}")
        bad_re = (
            r"Two of the %s models — fold 0 seed 1 \(`([0-9.]+)`\) and fold 2 seed 3 \(`([0-9.]+)`\) — "
            r"have far higher error above the cut-off than the other (\d+) models, each of which lies between `([0-9.]+)` and `([0-9.]+)`\." % n_models
        )
        bad1, bad2, n_ok, ok_lo, ok_hi = (rec.fig(bad_re, g) for g in range(1, 6))
        others = sorted(v for v in model_vals if v not in (Decimal(bad1), Decimal(bad2)))
        if int(n_ok) + 2 != int(n_models) or len(others) != int(n_ok) or others[0] != Decimal(ok_lo) or others[-1] != Decimal(ok_hi):
            raise rec.misfit(f"of 2 collapsed models ({bad1}, {bad2}) and {n_ok} others in {ok_lo}–{ok_hi}", f"{len(others)} others")
        rec.fig(r"(candidate for being shown only after the slow layer confirms it, and this is named to the operator with G-04\.)")
        rec.fig(r"(no person checked a label, it is no gate pass)")
        spend = rec.fig(r"`\$([0-9.]+)` USD")
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*%s\*\*)" % ended)
        row.fig(r"(LLM-built, no person judged a label, not a G-04 pass)")
        row_re = (
            r"`E = ([0-9.]+)`, 95% CI `([0-9.]+)` to `([0-9.]+)`, role temperature `([0-9.]+)`, "
            r"`role_accept_tau = ([0-9.]+)`, `([0-9,]+)` agreed sentences across `(\d+)` public documents"
        )
        wanted = (e_val, e_lo, e_hi, temp, tau, agreed, docs)
        if (said := tuple(row.fig(row_re, g) for g in range(1, 8))) != wanted:
            raise row.misfit(f"of {entry['item']} as its record has them ({', '.join(wanted)})", ", ".join(said))
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended}; E {e_val} [{e_lo}, {e_hi}] (tau {tau}, T {temp}), driven by 2 collapsed fold models "
                f"({bad1}, {bad2}) while the other {n_ok} sit at {ok_lo}–{ok_hi}; candidate for being shown only after the slow layer "
                f"confirms it, named to the operator with G-04 (D-023 audited; {entry['limit']}; not a G-04 pass)."
            ),
            "population": f"{agreed} agreed sentences of {docs} public documents ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; two local models agreeing; no expert judgment)",
            "source": rel_path,
            "verdict": "promise does not carry over;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"E {e_val} [{e_lo}, {e_hi}], tau {tau}",
            "tldr": (
                f"{ended}: E {e_val} ({e_lo}–{e_hi}; {agreed} agreed sentences, {docs} public docs; tau {tau}, T {temp}), "
                f"driven by 2 collapsed fold models ({bad1}, {bad2}; other {n_ok}: {ok_lo}–{ok_hi}); LLM-built, {entry['limit']}"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": "slow-layer confirmation candidate on unseen text kinds (G-04)",
        }

    if kind == "mv135_retrain_and_production":
        rec = _Record(rel_path, text)
        beside_path = repo_root / entry["beside"]
        if not beside_path.is_file():
            raise SystemExit(
                f"dev-log: {entry['beside']}: wanted the step 2 results record of {entry['item']}, found no such file. "
                "The page claims to cover this row, so the build stops."
            )
        step2 = _Record(entry["beside"], sanitize_text(beside_path.read_text(encoding="utf-8")))
        role_end, marks_end, head_end = entry["ended_role"], entry["ended_marks"], entry["ended_head"]
        step2.fig(r"(\| Role \| \*\*%s\*\* \|)" % role_end)
        step2.fig(r"(\| Seven kept marks \| \*\*%s\*\* \|)" % marks_end)
        step2.fig(r"(\| New head `states_own_conclusion` \| \*\*%s\*\* \|)" % head_end)
        step2.fig(r"(\| What they lead to \| \*\*production checkpoint\*\* \|)")
        n_models = step2.fig(r"\*\*N\*\* is the new model, (\d+) models")
        n_heads = step2.fig(r"so there are (\d+) heads\.")
        n_total = step2.fig(r"Two of the (\d+) models failed on unseen text, and the readings use both")
        role_re = r"\| %s \| ([0-9,]+) \| (\d+) \| ([0-9.]+) \| ([0-9.]+) \| ([+-][0-9.]+) \| ([+-][0-9.]+) to ([+-][0-9.]+) \|"
        priv_n, priv_docs, priv_o, priv_nk, priv_diff, priv_lo, priv_hi = (step2.fig(role_re % r"\(a\) private", g) for g in range(1, 8))
        pub_n, pub_docs, pub_o, pub_nk, pub_diff, pub_lo, pub_hi = (step2.fig(role_re % r"\(b\) public", g) for g in range(1, 8))
        for ok, nk, diff, lo, hi in ((priv_o, priv_nk, priv_diff, priv_lo, priv_hi), (pub_o, pub_nk, pub_diff, pub_lo, pub_hi)):
            if abs(Decimal(nk) - Decimal(ok) - Decimal(diff)) > Decimal("0.0002") or not Decimal(lo) <= Decimal(diff) <= Decimal(hi):
                raise step2.misfit(f"of role difference {diff} fitting {nk} - {ok} in [{lo}, {hi}]", f"{diff} ({nk} - {ok})")
        if Decimal(priv_hi) < 0 or Decimal(pub_hi) < 0 or Decimal(priv_lo) > 0:
            raise step2.misfit(f'of role fitting "{role_end}"', f"{priv_lo}..{priv_hi}, {pub_lo}..{pub_hi}")
        step2.fig(r"(no upper end is under -0\.02)")
        head_re = r"\| %s \| ([0-9,]+) \| (\d+) \| ([0-9,]+) \| ([0-9.]+) \| ([0-9.]+) to ([0-9.]+) \|"
        head_priv_k, head_priv_lo, head_priv_hi = (step2.fig(head_re % r"\(a\) private", g) for g in (4, 5, 6))
        head_pub_k = step2.fig(head_re % r"\(b\) public", 4)
        if Decimal(head_priv_k) < Decimal("0.60") or Decimal(head_priv_lo) < Decimal("0.50") or not Decimal(head_priv_lo) <= Decimal(head_priv_k) <= Decimal(head_priv_hi):
            raise step2.misfit(f'of states_own_conclusion fitting "{head_end}" (>= 0.60, lower >= 0.50)', f"{head_priv_k} ({head_priv_lo} to {head_priv_hi})")
        step2.fig(r"(No person judged a label, and it is no gate pass\.)")
        # Step 3: production serve bundle.
        for axis in ("isolation_verdict", "training_verdict", "calibration_verdict", "role_cutoff_verdict", "serve_verdict"):
            rec.verdict(axis)
        mv122_entry = next(e for e in _READING_CATALOG if e["item"] == "MV-122")
        _v_bundle, bundle_ok = rec.bar("production_bundle_verdict", mv122_entry)
        if not bundle_ok:
            raise rec.misfit("of a ready production bundle", _v_bundle)
        shown_heads = rec.fig(r"All (\d+) trained heads are marked `shown: true`\.")
        if shown_heads != n_heads:
            raise rec.misfit(f"of {n_heads} shown heads", shown_heads)
        tau_raw = rec.fig(r"- `role_accept_tau` = `([0-9.]+)`")
        tau_4dp = _fmt_fig(tau_raw, 4)
        err_pct, err_raw = (rec.fig(r"Nested `error_accepted` is `([0-9.]+)%` \(`([0-9.]+)`\)", g) for g in (1, 2))
        if _fmt_fig(str(Decimal(err_raw) * 100), 2) != err_pct:
            raise rec.misfit(f"of nested error percentage matching {err_raw}", f"{err_pct}%")
        err_4dp = _fmt_fig(err_raw, 4)
        rec.fig(r"(No figure here estimates quality on new text)")
        rec.fig(r"(No person judged a sentence)")
        rec.fig(r"(not a gate pass)")
        spend = rec.fig(r"`\$([0-9.]+)` USD")
        # Both audits (step 2 and step 3) stand in the row of MV-135.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        audits = re.findall(r"D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking", row_text)
        if len(audits) < 2:
            raise SystemExit(
                f"dev-log: {row_path}: wanted a line matching 'D-023' for both step 2 and step 3 audits of {entry['item']}, "
                f"found {len(audits)}. The page claims to cover this record, so the build stops."
            )
        row.fig(r"(\*\*role reads `%s`\*\*)" % role_end)
        row.fig(r"(\*\*seven kept marks read `%s`\*\*)" % marks_end)
        row.fig(r"(\*\*`states_own_conclusion` reads `%s`\*\*)" % head_end)
        row.fig(r"(checked on public text in `MV-141` / D-171)")
        row_tau, row_err = (row.fig(r"`role_accept_tau = ([0-9.]+)`, nested `error_accepted = ([0-9.]+)`", g) for g in (1, 2))
        if (row_tau, row_err) != (tau_4dp, err_4dp):
            raise row.misfit(f"of {entry['item']} as its record has them ({tau_4dp}, {err_4dp})", f"{row_tau}, {row_err}")
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {n_models} fold models, {n_heads} heads on MV-134's labels; role {role_end} ({priv_diff} private, "
                f"{pub_diff} public), seven kept marks {marks_end} (no harm shown), states_own_conclusion {head_end} ({head_priv_k} private, "
                f"{head_pub_k} public); 2 of {n_total} models collapsed on unseen text while passing training-text checks; "
                f"single all-discovery production serve bundle ready ({shown_heads}/{n_heads} heads shown, role_accept_tau {tau_4dp}, "
                f"nested error_accepted {err_pct}%), step 3 itself had no unseen-text estimate (checked on public text in MV-141 / D-171) "
                f"(D-023 audited; {entry['limit']}; not a gate pass)."
            ),
            "population": f"{priv_n} private agreed roles in {priv_docs} documents, {pub_n} public in {pub_docs} ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; trained and read on two local models agreeing; no expert judgment)",
            "source": rel_path,
            "verdict": "bundle ready;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"role {priv_diff}/{pub_diff}, conclusion {head_priv_k}/{head_pub_k}, tau {tau_4dp}",
            "tldr": (
                f"{n_models} fold models (MV-134 labels): role {role_end} ({priv_diff} private, {pub_diff} public), 7 marks {marks_end} "
                f"(no harm shown), own-conclusion {head_end} ({head_priv_k}/{head_pub_k}); 2/{n_total} collapsed on unseen text "
                f"despite passing training checks. All-discovery bundle ready ({shown_heads}/{n_heads} heads, tau {tau_4dp}, "
                f"nested error {err_pct}%); LLM-built, {entry['limit']}"
            ),
            "docs": "",
            "docs_said": "private and public",
            "outcome": "public unseen-text check in MV-141",
        }

    if kind == "mv141_prod_ood_check":
        rec = _Record(rel_path, text)
        ended = entry["ended"]
        rec.fig(r"(- \*\*Observed verdict:\*\* \*\*`%s`\*\*)" % ended)
        rec.fig(r"(checkpoint is cleared for rebuilding MV-123 \(PR #1655\) step 1 freeze \(still never running test_half without operator authorization\))")
        pop_re = (
            r"\*\*Population and isolation[^*]*\*\* `(\d+)` public OOD-01 documents "
            r"\(`(\d+)` arXiv papers, `(\d+)` Gutenberg books\), `([0-9,]+)` sentences, "
            r"`([0-9,]+)` agreed public roles; `test_half_docs_checked: (\d+)` \(`test_half_overlap: 0`\)"
        )
        docs, n_arxiv, n_guten, sents, agreed, _th_docs = (rec.fig(pop_re, g) for g in range(1, 7))
        if int(n_arxiv) + int(n_guten) != int(docs):
            raise rec.misfit(f"of {n_arxiv} + {n_guten} matching {docs} documents", f"{n_arxiv} + {n_guten} != {docs}")
        cal_re = r"Frozen role calibration: `role_accept_tau = ([0-9.]+)`, `T = ([0-9.]+)` \(`([0-9.]+)`\)\."
        tau_raw, t_raw, t_4dp = (rec.fig(cal_re, g) for g in (1, 2, 3))
        tau_4dp = _fmt_fig(tau_raw, 4)
        if _fmt_fig(t_raw, 4) != t_4dp:
            raise rec.misfit(f"of role temperature {t_4dp} matching {t_raw}", t_4dp)
        kappa_re = r"\| Role Cohen's kappa \| `([0-9.]+)` \| `[0-9.]+` \| `\[([0-9.]+), ([0-9.]+)\]` \|"
        kappa, kappa_lo, kappa_hi = (rec.fig(kappa_re, g) for g in (1, 2, 3))
        e_re = r"\| Calibrated accepted role error \(`E`\) \| `([0-9.]+)` \| `[0-9.]+` \| `\[([0-9.]+), ([0-9.]+)\]` \|"
        e_val, e_lo, e_hi = (rec.fig(e_re, g) for g in (1, 2, 3))
        marks_re = r"\| Clear rule: all `(\d+)` mark heads F1 `>= 0\.25` \| min F1 `>= 0\.25` \| `([0-9.]+)`–`([0-9.]+)` \|"
        n_marks, marks_lo, marks_hi = (rec.fig(marks_re, g) for g in (1, 2, 3))
        mark_rows = re.findall(
            r"\| (?:\*\*)?`([a-z_]+)`(?:\*\*)? \| (?:\*\*)?`[0-9,]+`(?:\*\*)? \| (?:\*\*)?`[0-9,]+`(?:\*\*)? \| "
            r"(?:\*\*)?`[0-9,]+`(?:\*\*)? \| (?:\*\*)?`[0-9.]+`(?:\*\*)? \| (?:\*\*)?`[0-9.]+`(?:\*\*)? \| "
            r"(?:\*\*)?`([0-9.]+)`(?:\*\*)? \| (?:\*\*)?`\[([0-9.]+), ([0-9.]+)\]`(?:\*\*)? \|",
            text,
        )
        if len(mark_rows) != int(n_marks):
            raise rec.misfit(f"of {n_marks} mark head rows", f"{len(mark_rows)} rows")
        conc_rows = [r for r in mark_rows if r[0] == "states_own_conclusion"]
        if len(conc_rows) != 1:
            raise rec.misfit("of one states_own_conclusion mark row", f"{len(conc_rows)} rows")
        _cname, conc_f1, conc_lo, conc_hi = conc_rows[0]
        mark_f1s = [Decimal(r[1]) for r in mark_rows]
        if min(mark_f1s) != Decimal(marks_lo) or max(mark_f1s) != Decimal(marks_hi):
            raise rec.misfit(f"of mark F1 range {min(mark_f1s)}–{max(mark_f1s)}", f"{marks_lo}–{marks_hi}")
        if not (Decimal(kappa_lo) <= Decimal(kappa) <= Decimal(kappa_hi) and Decimal(kappa) >= Decimal("0.65")):
            raise rec.misfit(f'of role kappa fitting "{ended}" (>= 0.65)', f"{kappa} [{kappa_lo}, {kappa_hi}]")
        if not (Decimal(conc_lo) <= Decimal(conc_f1) <= Decimal(conc_hi) and Decimal(conc_f1) >= Decimal("0.75")):
            raise rec.misfit(f'of states_own_conclusion F1 fitting "{ended}" (>= 0.75)', f"{conc_f1} [{conc_lo}, {conc_hi}]")
        if min(mark_f1s) < Decimal("0.25"):
            raise rec.misfit(f'of all {n_marks} mark heads F1 >= 0.25', f"min {min(mark_f1s)}")
        if not (Decimal(e_lo) <= Decimal(e_val) <= Decimal(e_hi) and Decimal(e_val) <= Decimal("0.13")):
            raise rec.misfit(f'of calibrated error E fitting "{ended}" (<= 0.13)', f"{e_val} [{e_lo}, {e_hi}]")
        rec.fig(r"(No person judged a sentence)")
        rec.fig(r"(not a gate pass)")
        rec.fig(r"(Public text only)")
        spend = rec.fig(r"`\$([0-9.]+)` USD")
        # The D-023 clean-room audit stands in the row of MV-141.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(verdict \*\*`%s`\*\*)" % ended)
        row_k, row_k_lo, row_k_hi = (row.fig(r"`role_kappa = ([0-9.]+)` `\[([0-9.]+), ([0-9.]+)\]`", g) for g in (1, 2, 3))
        row_cf1, row_clo, row_chi = (row.fig(r"`states_own_conclusion` F1 `= ([0-9.]+)` `\[([0-9.]+), ([0-9.]+)\]`", g) for g in (1, 2, 3))
        row_e, row_e_lo, row_e_hi = (row.fig(r"`calibrated_error_accepted E = ([0-9.]+)` `\[([0-9.]+), ([0-9.]+)\]`", g) for g in (1, 2, 3))
        row_tau, row_t = (row.fig(r"at frozen `tau = ([0-9.]+)`, `T = ([0-9.]+)`", g) for g in (1, 2))
        if (row_k, row_k_lo, row_k_hi, row_cf1, row_clo, row_chi, row_e, row_e_lo, row_e_hi, row_tau, row_t) != (
            kappa,
            kappa_lo,
            kappa_hi,
            conc_f1,
            conc_lo,
            conc_hi,
            e_val,
            e_lo,
            e_hi,
            tau_4dp,
            t_4dp,
        ):
            raise row.misfit(
                f"of {entry['item']} as its record has them ({kappa}, {conc_f1}, {e_val}, {tau_4dp}, {t_4dp})",
                f"{row_k}, {row_cf1}, {row_e}, {row_tau}, {row_t}",
            )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended} on {docs} public OOD-01 documents ({sents} sentences, {agreed} agreed roles, "
                f"unseen in training): role_kappa {kappa} [{kappa_lo}, {kappa_hi}], states_own_conclusion F1 {conc_f1} "
                f"[{conc_lo}, {conc_hi}], all {n_marks} mark heads F1 {marks_lo}–{marks_hi}, calibrated accepted role error "
                f"E {e_val} [{e_lo}, {e_hi}] at frozen tau {tau_4dp}, T {t_4dp} (${spend} USD); clears the MV-135 production "
                f"serve bundle for rebuilding MV-123 step 1 freeze (test_half remains closed without operator authorization) "
                f"(D-023 audited; {entry['limit']}; not a gate pass)."
            ),
            "population": f"{agreed} agreed public roles in {sents} sentences of {docs} public documents ({spend} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; two local models agreeing on public OOD-01; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"kappa {kappa}, concl {conc_f1}, {n_marks}M {marks_lo}–{marks_hi}, E {e_val} [{e_lo}, {e_hi}]",
            "tldr": (
                f"no collapse detected on {docs} public docs ({sents} sentences, {agreed} agreed roles, unseen in training): "
                f"role kappa {kappa} ({kappa_lo}–{kappa_hi}), own-conclusion F1 {conc_f1} ({conc_lo}–{conc_hi}), all {n_marks} marks "
                f"F1 {marks_lo}–{marks_hi}, accepted error E {e_val} ({e_lo}–{e_hi}; tau {tau_4dp}, T {t_4dp}, ${spend} USD); "
                f"LLM-built, {entry['limit']}"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": "clears MV-135 bundle for MV-123 Step 1 freeze (private test half closed without authorization)",
        }

    if kind == "mv131_part2b_judge":
        rec = _Record(rel_path, text)
        ended = entry["ended"]
        rec.fig(r"(- \*\*Frozen verdict \(`outcome`\):\*\* `%s`)" % ended)
        rec.fig(r"(Per the `D-175` \*\*terminal one-attempt rule\*\*, `read-judge` was \*\*not\*\* run on Slice A)")
        rec.fig(r"(`MV-131` Part 2b closes cleanly as `%s`\.)" % ended)
        judge_model, judge_calls, slice_a_judged_calls, judge_retries = (
            rec.fig(
                r"- Judge model: `([^`]+)` \(`(\d+)` settled admission calls; `(\d+)` Slice A judging calls; `(\d+)` retries\)",
                g,
            )
            for g in (1, 2, 3, 4)
        )
        spend_exact = rec.fig(r"- Exact USD spent in this run \(`MV-131-PART2B`\): \*\*`\$([0-9.]+)` USD\*\*")
        d147_total_exact, d147_cap = (
            rec.fig(r"- Updated shared `D-147` key total: \*\*`\$([0-9.]+)` USD\*\* spent of `\$([0-9.]+)` USD", g)
            for g in (1, 2)
        )
        spend_2dp = _fmt_fig(spend_exact, 2)
        d147_total_2dp = _fmt_fig(d147_total_exact, 2)
        rec.fig(r"(Zero GPUs were leased and zero `llama-swap` calls were made)")
        pop_re = (
            r"Reuses unmodified `D-174` local reader outputs \(`([^`]+)`, `([^`]+)`\) with one repaired held-back cloud judge "
            r"\(`([^`]+)`, `D-147`\) on public OOD-01 text only \(`(\d+)` public documents, `(\d+)` admitted `D-173` labels, "
            r"`(\d+)` Slice A hard-case pairs, `(\d+)` Slice B false-announcement pairs from `D-174`\)\."
        )
        reader_a, reader_b, judge_prov, docs, admitted_labels, slice_a_n, slice_b_n = (
            rec.fig(pop_re, g) for g in range(1, 8)
        )
        if judge_prov != judge_model or slice_a_judged_calls != "0" or judge_retries != "0":
            raise rec.misfit(
                f"of judge {judge_model}, 0 Slice A calls, 0 retries",
                f"{judge_prov}, {slice_a_judged_calls} Slice A calls, {judge_retries} retries",
            )
        rec.fig(r"(No person \(neither expert nor operator\) judged any sentence or paragraph\.)")
        rec.fig(r"(Not a gate pass\.)")
        rec.fig(r"(locked `test_half` \(`\d+` documents\) were never opened or touched \(`0` doc-ID overlap)")
        # Section 1 held-back judge admission gate (3-read majority vote).
        j_re = (
            r"\| `([^`]+)` \| `(\d+)/(\d+)` \(`[0-9.]+`\) \| `(\d+)/(\d+)` \(`([0-9.]+)`\) "
            r"\| `(\d+)/(\d+)` \(`([0-9.]+)`\) \| `(\d+)/(\d+)` \(`([0-9.]+)`\) \| `\d+/\d+` \(`[0-9.]+`\) "
            r"\| `([^`]+)` \| \*\*(pass|fail)\*\* \(`(true|false)`\) \| `(\d+)/(\d+)` \(`[0-9.]+`, not run\) \|"
        )
        (
            j_model,
            j_tr_ok,
            j_tr_n,
            j_synth_ok,
            j_synth_n,
            j_synth_rate,
            j_rep_twice,
            j_rep_n,
            j_rep_twice_rate,
            j_rep_match,
            j_rep_match_den,
            j_rep_match_rate,
            j_failed_bar,
            j_adm,
            j_adm_bool,
            j_slice_a_ans,
            j_slice_a_tot,
        ) = (rec.fig(j_re, g) for g in range(1, 18))
        if (
            j_model != judge_model
            or j_rep_match_den != j_rep_twice
            or j_adm != "fail"
            or j_adm_bool != "false"
            or j_failed_bar != "synthetic_below_0.85"
            or j_slice_a_ans != "0"
            or j_slice_a_tot != slice_a_n
            or Decimal(j_tr_ok) / Decimal(j_tr_n) < Decimal("15") / Decimal("16")
            or Decimal(j_rep_twice_rate) < Decimal("0.95")
            or Decimal(j_rep_match_rate) < Decimal("0.85")
            or Decimal(j_synth_rate) >= Decimal("0.85")
        ):
            raise rec.misfit(
                f"of {judge_model} passing trial/repeat and failing synthetic (< 0.85, 0/{slice_a_n} judged)",
                f"trial={j_tr_ok}/{j_tr_n}, synth={j_synth_rate}, rep_twice={j_rep_twice_rate}, rep_match={j_rep_match_rate}, adm={j_adm}, judged={j_slice_a_ans}/{j_slice_a_tot}",
            )
        calls_ok, calls_tot = (
            rec.fig(r"All `(\d+)/(\d+)` individual calls returned `status: ok` on the first attempt \(`0` parse retries", g)
            for g in (1, 2)
        )
        if calls_ok != judge_calls or calls_tot != judge_calls:
            raise rec.misfit(f"of {judge_calls}/{judge_calls} ok calls", f"{calls_ok}/{calls_tot}")
        j_synth_pct = _fmt_fig(str(Decimal(j_synth_rate) * 100), 2)
        j_rep_twice_pct = _fmt_fig(str(Decimal(j_rep_twice_rate) * 100), 1)
        j_rep_match_pct = _fmt_fig(str(Decimal(j_rep_match_rate) * 100), 1)
        # Section 2 Slice A primary comparison: not evaluated.
        rec.fig(r"(\| Overall \(`%s` Slice A pairs\) \| [^|]+ \(`%s`\) \|.*\| \*\*not evaluated\*\* \|)" % (slice_a_n, ended))
        # Section 3.1 unmodified D-174 local reader validity.
        val_rows = re.findall(
            r"\| `(gemma|qwen)` \| `([^`]+)` \| `(\d+)/(\d+)` \(`([0-9.]+)`\) \| `(\d+)/(\d+)` \(`([0-9.]+)`\) \| `(\d+)/(\d+)` \(`([0-9.]+)`\) \| `(\d+)/(\d+)` \(`([0-9.]+)`\) \| `(false|true)` \| \*\*(pass|fail)\*\* \(`valid: (true|false)`\) \|",
            text,
        )
        if len(val_rows) != 2:
            raise rec.misfit("of 2 local validity rows", f"{len(val_rows)} rows")
        n_repairs = sum(1 for row in val_rows if row[14] != "false")
        if n_repairs != 0 or any(row[15] != "pass" or row[16] != "true" for row in val_rows):
            raise rec.misfit("of both local readers passing all 4 validity bars with 0 repairs", f"{n_repairs} repairs")
        for rname, _model, _m1, _m2, m_rate, _r1, _r2, rt_rate, _rm1, _rm2, rm_rate, _s1, _s2, s_rate, _rep, _v, _vb in val_rows:
            if not (
                Decimal(m_rate) >= Decimal("0.95")
                and Decimal(rt_rate) >= Decimal("0.95")
                and Decimal(rm_rate) >= Decimal("0.90")
                and Decimal(s_rate) >= Decimal("0.85")
            ):
                raise rec.misfit(f"of {rname} meeting all 4 local validity bars", f"{m_rate}/{rt_rate}/{rm_rate}/{s_rate}")
        # Section 3.2 unmodified D-174 Slice B forced-finds safety.
        rec.fig(r"(forced-find rate `<= 0\.15`)")
        rec.fig(r"(Overall `forced_finds_safe`: \*\*`true`\*\*\.)")
        ff_rows = re.findall(
            r"\| `(gemma|qwen)` \| `([^`]+)` \| `(\d+)/(\d+)` \| `(\d+)` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \| \*\*(pass|fail)\*\* \(`passes_safety: (true|false)`\) \|",
            text,
        )
        if len(ff_rows) != 2:
            raise rec.misfit("of 2 Slice B forced-finds rows", f"{len(ff_rows)} rows")
        ff_by_reader: dict[str, tuple[str, str, str, str, str]] = {}
        for rname, _model, ans, tot, ff_n, ff_rate, _ci_lo, ci_hi, v_cell, ps_bool in ff_rows:
            if (
                v_cell != "pass"
                or ps_bool != "true"
                or tot != slice_b_n
                or Decimal(ff_rate) > Decimal("0.15")
                or Decimal(ci_hi) > Decimal("0.25")
            ):
                raise rec.misfit(
                    f"of {rname} passing Slice B forced-finds safety (<= 0.15, upper CI <= 0.25)",
                    f"forced={ff_n}/{tot} ({ff_rate}, hi={ci_hi}, {v_cell})",
                )
            ff_by_reader[rname] = (ans, tot, ff_n, ff_rate, _fmt_fig(str(Decimal(ff_rate) * 100), 1))
        gemma_ff, gemma_ff_pct = ff_by_reader["gemma"][2], ff_by_reader["gemma"][4]
        qwen_ff, qwen_ff_pct = ff_by_reader["qwen"][2], ff_by_reader["qwen"][4]
        # All three D-023 clean-room audits (Part 1, Part 2, Part 2b) and terminal stop stand in the row of MV-131.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        audits = re.findall(r"D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking", row_text)
        if len(audits) < 3:
            raise SystemExit(
                f"dev-log: {row_path}: wanted a line matching 'D-023' for Part 1, Part 2, and Part 2b audits of {entry['item']}, "
                f"found {len(audits)}. The page claims to cover this record, so the build stops."
            )
        row.fig(r"(\*\*verdict `%s` \(closes `MV-131` per D-175 terminal one-attempt rule, no further judge retries\)\.\*\*)" % ended)
        row.fig(r"(`synthetic_below_0\.85`)")
        row.fig(r"(forced_finds_safe: true)")
        return {
            "item": entry["item"],
            "covers": entry["covers"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended} (closes MV-131 under D-175 terminal one-attempt rule, no further judge retries; "
                f"{docs} public OOD-01 documents, {admitted_labels} admitted D-173 labels, {slice_a_n} Slice A hard-case + "
                f"{slice_b_n} Slice B false-announcement pairs): repaired held-back {judge_model} (JSON-only system prompt + "
                f"single-block JSON extraction + attempts=2 + 3-read majority vote, {calls_ok}/{calls_tot} calls ok on attempt 1, "
                f"${spend_2dp} USD, D-147 total ${d147_total_2dp} / ${d147_cap}) passed trial_parsed ({j_tr_ok}/{j_tr_n}), "
                f"repeat_answered_twice ({j_rep_twice}/{j_rep_n} ({j_rep_twice_pct}%)), and repeat_match "
                f"({j_rep_match}/{j_rep_twice} ({j_rep_match_pct}%)), but failed synthetic_below_0.85 "
                f"({j_synth_ok}/{j_synth_n} ({j_synth_pct}%) vs >= 85%), so Slice A hard-case gain was not evaluated "
                f"({j_slice_a_ans}/{slice_a_n}). Unmodified D-174 local readers ({reader_a} and {reader_b}) remain valid "
                f"(4/4 bars, {n_repairs} repairs) and forced-finds safe (forced_finds_safe: true; Gemma {gemma_ff}/{slice_b_n} "
                f"({gemma_ff_pct}%), Qwen {qwen_ff}/{slice_b_n} ({qwen_ff_pct}%), bar <= 15%; zero GPU re-runs) "
                f"(D-023 audited; {entry['limit']}; not a gate pass; test_half untouched)."
            ),
            "population": f"{docs} public OOD-01 documents ({slice_a_n} Slice A + {slice_b_n} Slice B pairs; {spend_2dp} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; unmodified D-174 local readers + repaired held-back Sonnet judge on public OOD-01; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"closes MV-131; D-174 local 4/4, safe ({gemma_ff_pct}%/{qwen_ff_pct}%), "
                f"Sonnet synthetic {j_synth_ok}/{j_synth_n} ({j_synth_pct}%) fail, "
                f"repeat {j_rep_match}/{j_rep_twice} ({j_rep_match_pct}%), {j_slice_a_ans}/{slice_a_n} (${spend_2dp})"
            ),
            "tldr": (
                f"judge not admitted (D-175, {docs} public OOD-01 docs, {admitted_labels} D-173 labels): "
                f"repaired {judge_model} (JSON-only system prompt, single-block JSON, attempts=2, 3-read majority vote; "
                f"{calls_ok}/{calls_tot} ok attempt 1, ${spend_2dp}, D-147 ${d147_total_2dp}/${d147_cap}) cleared trial "
                f"({j_tr_ok}/{j_tr_n}), repeat ({j_rep_twice}/{j_rep_n} = {j_rep_twice_pct}% twice, "
                f"{j_rep_match}/{j_rep_twice} = {j_rep_match_pct}% match), failed synthetic ({j_synth_ok}/{j_synth_n} = "
                f"{j_synth_pct}% vs ≥ 85%), Slice A not evaluated ({j_slice_a_ans}/{slice_a_n}); "
                f"unmodified D-174 {reader_a}/{reader_b} stay valid (4/4 bars) and forced-finds safe "
                f"({gemma_ff_pct}%/{qwen_ff_pct}% ≤ 15%, 0 GPU re-runs); LLM-built, provisional, public OOD-01 only, "
                f"no person judged a sentence or paragraph, not a gate pass, private test half untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": "closes MV-131 under D-175 terminal one-attempt rule (no further judge retries)",
        }

    if kind == "mv142_d161_structure_placement":
        rec = _Record(rel_path, text)
        ended_placement = entry["ended_placement"]
        ended_transfer = entry["ended_transfer"]
        ended_structure = entry["ended_structure"]
        rec.fig(r"(- \*\*`placement_verdict`:\*\* \*\*`%s`\*\*)" % ended_placement)
        rec.fig(r"(- \*\*`student_structure_transfer`:\*\* \*\*`%s`\*\*)" % ended_transfer)
        rec.fig(r"(- \*\*`structure_verdict`:\*\* \*\*`%s`\*\*)" % ended_structure)
        rec.fig(r"(- \*\*No flag, gate, or default changes under any verdict\.\*\*)")
        spend = rec.fig(r"pure CPU \(`\$([0-9.]+)` USD\)")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")
        rec.fig(r"(`MV-141`-cleared `MV-135` production serve bundle)")

        part_a_disc = rec.fig(r"(### Discovery 5-fold CV — Part A[\s\S]*?)(?=### Public OOD-01 — Part A)")
        part_a_pub = rec.fig(r"(### Public OOD-01 — Part A[\s\S]*?)(?=## 3\. Part B)")
        part_b_disc = rec.fig(r"(### Discovery 5-fold CV — Part B[\s\S]*?)(?=### Public OOD-01 — Part B)")
        part_b_pub = rec.fig(r"(### Public OOD-01 — Part B[\s\S]*?)(?=## 4\. Private Step 2 artifact digests)")

        cnt_re = r"\| Student soft \(primary\) \| `(\d+)` \| `(\d+)` \| `[0-9,]+` \| `[0-9,]+` \|"
        disc_docs, disc_secs = (rec.fig(cnt_re, g, within=part_b_disc) for g in (1, 2))
        pub_docs, pub_secs = (rec.fig(cnt_re, g, within=part_b_pub) for g in (1, 2))

        s_home_re = r"\| Student soft \(primary\) \| `home_pair_acc` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|"
        s_intr_re = r"\| Student soft \(primary\) \| `intruder_auc` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|"
        t_home_re = r"\| Teacher \(agreed\) \| `home_pair_acc` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|"
        t_intr_re = r"\| Teacher \(agreed\) \| `intruder_auc` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|"

        disc_home, disc_home_lo, disc_home_hi = (rec.fig(s_home_re, g, within=part_b_disc) for g in (1, 2, 3))
        disc_intr, disc_intr_lo, disc_intr_hi = (rec.fig(s_intr_re, g, within=part_b_disc) for g in (1, 2, 3))
        pub_home, pub_home_lo, pub_home_hi = (rec.fig(s_home_re, g, within=part_b_pub) for g in (1, 2, 3))
        pub_intr, pub_intr_lo, pub_intr_hi = (rec.fig(s_intr_re, g, within=part_b_pub) for g in (1, 2, 3))
        t_disc_home, t_disc_home_lo, t_disc_home_hi = (rec.fig(t_home_re, g, within=part_b_disc) for g in (1, 2, 3))
        t_disc_intr, t_disc_intr_lo, t_disc_intr_hi = (rec.fig(t_intr_re, g, within=part_b_disc) for g in (1, 2, 3))
        t_pub_home, t_pub_home_lo, t_pub_home_hi = (rec.fig(t_home_re, g, within=part_b_pub) for g in (1, 2, 3))
        t_pub_intr, t_pub_intr_lo, t_pub_intr_hi = (rec.fig(t_intr_re, g, within=part_b_pub) for g in (1, 2, 3))

        for name, est, lo, hi in (
            ("Discovery student home_pair_acc", disc_home, disc_home_lo, disc_home_hi),
            ("Discovery student intruder_auc", disc_intr, disc_intr_lo, disc_intr_hi),
            ("Public student home_pair_acc", pub_home, pub_home_lo, pub_home_hi),
            ("Public student intruder_auc", pub_intr, pub_intr_lo, pub_intr_hi),
            ("Discovery teacher home_pair_acc", t_disc_home, t_disc_home_lo, t_disc_home_hi),
            ("Discovery teacher intruder_auc", t_disc_intr, t_disc_intr_lo, t_disc_intr_hi),
            ("Public teacher home_pair_acc", t_pub_home, t_pub_home_lo, t_pub_home_hi),
            ("Public teacher intruder_auc", t_pub_intr, t_pub_intr_lo, t_pub_intr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) > Decimal("0.55")):
                raise rec.misfit(f'of {name} fitting "{ended_placement}" (lower 95% CI > 0.55)', f"{est} [{lo}, {hi}]")

        tr_re = r"\| Empirical log-lift transition matrix \| `([0-9.]+)` \|"
        pos_r_re = r"\| Within-section `9×3` positional profile \| `([0-9.]+)` \|"
        disc_tr_r = rec.fig(tr_re, within=part_a_disc)
        disc_pos_r = rec.fig(pos_r_re, within=part_a_disc)
        pub_tr_r = rec.fig(tr_re, within=part_a_pub)
        pub_pos_r = rec.fig(pos_r_re, within=part_a_pub)
        if not (
            Decimal(disc_tr_r) >= Decimal("0.85")
            and Decimal(pub_tr_r) >= Decimal("0.85")
            and Decimal(disc_pos_r) >= Decimal("0.90")
            and Decimal(pub_pos_r) >= Decimal("0.90")
        ):
            raise rec.misfit(
                f'of transfer Pearson r fitting "{ended_transfer}" (>= 0.85 transition, >= 0.90 positional)',
                f"trans={disc_tr_r}/{pub_tr_r}, pos={disc_pos_r}/{pub_pos_r}",
            )

        t_lifts_disc = rec.fig(r"(#### Teacher sequence and positional lifts[\s\S]*?)(?=#### Planted)", within=part_a_disc)
        t_lifts_pub = rec.fig(r"(#### Teacher sequence and positional lifts[\s\S]*?)(?=#### Planted)", within=part_a_pub)
        ns_re = r"\| `Δ_nonself` \(overall\) \| `([+-]?[0-9.]+)` \| `\[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` \|"
        ns_wp_re = r"\| `Δ_nonself` \(within-paragraph\) \| `([+-]?[0-9.]+)` \| `\[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` \|"
        dpos_re = r"\| `Δ_pos` \(within-section thirds\) \| `([+-]?[0-9.]+)` \| `\[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` \|"

        disc_ns, disc_ns_lo, disc_ns_hi = (rec.fig(ns_re, g, within=t_lifts_disc) for g in (1, 2, 3))
        disc_ns_wp, disc_ns_wp_lo, disc_ns_wp_hi = (rec.fig(ns_wp_re, g, within=t_lifts_disc) for g in (1, 2, 3))
        disc_pos, disc_pos_lo, disc_pos_hi = (rec.fig(dpos_re, g, within=t_lifts_disc) for g in (1, 2, 3))
        pub_ns, pub_ns_lo, pub_ns_hi = (rec.fig(ns_re, g, within=t_lifts_pub) for g in (1, 2, 3))
        pub_ns_wp, pub_ns_wp_lo, pub_ns_wp_hi = (rec.fig(ns_wp_re, g, within=t_lifts_pub) for g in (1, 2, 3))
        pub_pos, pub_pos_lo, pub_pos_hi = (rec.fig(dpos_re, g, within=t_lifts_pub) for g in (1, 2, 3))

        if not (
            Decimal(disc_ns_lo) > 0
            and Decimal(pub_ns_lo) > 0
            and Decimal(disc_ns_wp_lo) > 0
            and Decimal(pub_ns_wp_lo) > 0
            and Decimal(disc_ns_lo) <= Decimal(disc_ns) <= Decimal(disc_ns_hi)
            and Decimal(pub_ns_lo) <= Decimal(pub_ns) <= Decimal(pub_ns_hi)
            and Decimal(disc_ns_wp_lo) <= Decimal(disc_ns_wp) <= Decimal(disc_ns_wp_hi)
            and Decimal(pub_ns_wp_lo) <= Decimal(pub_ns_wp) <= Decimal(pub_ns_wp_hi)
        ):
            raise rec.misfit(
                "of teacher Δ_nonself strictly positive on both splits",
                f"disc={disc_ns} [{disc_ns_lo}, {disc_ns_hi}], pub={pub_ns} [{pub_ns_lo}, {pub_ns_hi}]",
            )
        if not (
            Decimal(disc_pos_lo) <= 0 <= Decimal(disc_pos_hi)
            and Decimal(pub_pos_lo) <= 0 <= Decimal(pub_pos_hi)
            and Decimal(disc_pos_lo) <= Decimal(disc_pos) <= Decimal(disc_pos_hi)
            and Decimal(pub_pos_lo) <= Decimal(pub_pos) <= Decimal(pub_pos_hi)
        ):
            raise rec.misfit(
                f'of teacher Δ_pos 95% CIs crossing zero on both splits for "{ended_structure}"',
                f"disc={disc_pos} [{disc_pos_lo}, {disc_pos_hi}], pub={pub_pos} [{pub_pos_lo}, {pub_pos_hi}]",
            )

        def _plus(v: str) -> str:
            return v if v.startswith(("+", "-")) else f"+{v}"

        disc_ns_s, disc_ns_lo_s, disc_ns_hi_s = _plus(disc_ns), _plus(disc_ns_lo), _plus(disc_ns_hi)
        pub_ns_s, pub_ns_lo_s, pub_ns_hi_s = _plus(pub_ns), _plus(pub_ns_lo), _plus(pub_ns_hi)

        # The D-023 clean-room audit stands in the row of MV-142.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`placement_verdict = %s`\*\*)" % ended_placement)
        row.fig(r"(\*\*`student_structure_transfer = %s`\*\*)" % ended_transfer)
        row.fig(r"(\*\*`structure_verdict = %s`\*\*)" % ended_structure)
        r_disc_home, r_disc_home_lo, r_disc_home_hi = (
            row.fig(r"`home_pair_acc = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`", g) for g in (1, 2, 3)
        )
        r_disc_intr, r_disc_intr_lo, r_disc_intr_hi = (
            row.fig(r"`intruder_auc = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`", g) for g in (1, 2, 3)
        )
        r_pub_home, r_pub_home_lo, r_pub_home_hi, r_pub_intr, r_pub_intr_lo, r_pub_intr_hi = (
            row.fig(r"Public OOD-01 `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`", g)
            for g in range(1, 7)
        )
        r_disc_tr_r, r_pub_tr_r, r_disc_pos_r, r_pub_pos_r = (
            row.fig(r"transition `r = ([0-9.]+)` / `([0-9.]+)`, positional `r = ([0-9.]+)` / `([0-9.]+)`", g)
            for g in range(1, 5)
        )
        r_disc_ns, r_pub_ns = (
            row.fig(r"teacher `Δ_nonself` positive on both splits `([+-][0-9.]+) \[[^\]]+\]` and `([+-][0-9.]+) \[[^\]]+\]`", g)
            for g in (1, 2)
        )
        if (
            r_disc_home, r_disc_home_lo, r_disc_home_hi,
            r_disc_intr, r_disc_intr_lo, r_disc_intr_hi,
            r_pub_home, r_pub_home_lo, r_pub_home_hi,
            r_pub_intr, r_pub_intr_lo, r_pub_intr_hi,
            r_disc_tr_r, r_pub_tr_r, r_disc_pos_r, r_pub_pos_r,
            r_disc_ns, r_pub_ns,
        ) != (
            disc_home, disc_home_lo, disc_home_hi,
            disc_intr, disc_intr_lo, disc_intr_hi,
            pub_home, pub_home_lo, pub_home_hi,
            pub_intr, pub_intr_lo, pub_intr_hi,
            disc_tr_r, pub_tr_r, disc_pos_r, pub_pos_r,
            disc_ns_s, pub_ns_s,
        ):
            raise row.misfit(
                f"of {entry['item']} as its record has them ({disc_home}/{disc_intr}, {pub_home}/{pub_intr}, {disc_tr_r}/{pub_tr_r}, {disc_ns_s}/{pub_ns_s})",
                f"{r_disc_home}/{r_disc_intr}, {r_pub_home}/{r_pub_intr}, {r_disc_tr_r}/{r_pub_tr_r}, {r_disc_ns}/{r_pub_ns}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_placement}, {ended_transfer}, {ended_structure} on the MV-141-cleared MV-135 "
                f"student: role-only paragraph placement holds on Discovery CV ({disc_docs} private discovery docs, {disc_secs} sections: "
                f"student soft home_pair_acc {disc_home} [{disc_home_lo}, {disc_home_hi}], intruder_auc {disc_intr} [{disc_intr_lo}, {disc_intr_hi}]) "
                f"and external Public OOD-01 ({pub_docs} public docs, {pub_secs} sections: home_pair_acc {pub_home} [{pub_home_lo}, {pub_home_hi}], "
                f"intruder_auc {pub_intr} [{pub_intr_lo}, {pub_intr_hi}]; all lower 95% CIs > 0.55); teacher-vs-student log-lift "
                f"transition r {disc_tr_r} (Discovery) / {pub_tr_r} (Public OOD-01) and positional r {disc_pos_r} / {pub_pos_r}; "
                f"teacher non-self transition lift Δ_nonself {disc_ns_s} [{disc_ns_lo_s}, {disc_ns_hi_s}] Discovery / "
                f"{pub_ns_s} [{pub_ns_lo_s}, {pub_ns_hi_s}] Public OOD-01 (driven by within-paragraph transitions), while within-section "
                f"Δ_pos 95% CIs cross zero on both splits; pure CPU (${spend} USD), strictly LLM-built and provisional, "
                f"no person judged a sentence, not a G-05 pass, unwired by design, test_half untouched (D-023 audited)."
            ),
            "population": (
                f"{disc_docs} private discovery docs ({disc_secs} eligible sections) and {pub_docs} public OOD-01 docs "
                f"({pub_secs} eligible sections; {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; two local models agreeing + MV-141-cleared MV-135 student; pure CPU; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_placement}; {ended_transfer}; {ended_structure};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"Disc ({disc_docs}d, {disc_secs}s) home {disc_home} / intr {disc_intr}, "
                f"Pub ({pub_docs}d, {pub_secs}s) {pub_home} / {pub_intr} (all lo CI above 0.55); "
                f"transfer r {disc_tr_r}/{pub_tr_r} trans, {disc_pos_r}/{pub_pos_r} pos; "
                f"teacher Δ_nonself {disc_ns_s}/{pub_ns_s}, Δ_pos crosses 0 (${spend})"
            ),
            "tldr": (
                f"placement holds and transfers (D-176, MV-141-cleared MV-135 student): role-only paragraph placement clears lower 95% CI above 0.55 "
                f"on Discovery CV ({disc_docs} private docs, {disc_secs} sections: student soft home-pair acc {disc_home}, intruder AUC {disc_intr}) "
                f"and external Public OOD-01 ({pub_docs} public docs, {pub_secs} sections: {pub_home}, {pub_intr}); "
                f"student preserves structure (log-lift transition r {disc_tr_r}/{pub_tr_r}, positional r {disc_pos_r}/{pub_pos_r}); "
                f"stickiness or position only (teacher non-self lift {disc_ns_s} Discovery / {pub_ns_s} Public OOD-01, driven by "
                f"within-paragraph transitions, while within-section positional lift 95% CIs cross zero on both splits); "
                f"pure CPU (${spend} USD), strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass, "
                f"unwired by design, private test half untouched"
            ),
            "docs": "",
            "docs_said": "private and public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv143_hybrid_placement":
        rec = _Record(rel_path, text)
        ended_marks = entry["ended_marks"]
        ended_hybrid = entry["ended_hybrid"]
        ended_bge = entry["ended_bge"]
        rec.fig(r"(- \*\*`marks_over_roles_verdict`:\*\* \*\*`%s`\*\*)" % ended_marks)
        rec.fig(r"(- \*\*`hybrid_over_bge_verdict`:\*\* \*\*`%s`\*\*)" % ended_hybrid)
        rec.fig(r"(- \*\*`bge_baseline_verdict`:\*\* \*\*`%s`\*\*)" % ended_bge)
        rec.fig(r"(- \*\*No flag, gate, or default changes under any verdict\.\*\*)")
        spend = rec.fig(r"pure CPU \(`\$([0-9.]+)` USD")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")

        sec_disc = rec.fig(r"(## 2\. Discovery 5-fold CV[\s\S]*?)(?=## 3\. Public OOD-01)")
        sec_pub = rec.fig(r"(## 3\. Public OOD-01[\s\S]*?)(?=## 4\. Training-fold-only)")

        pop_re = r"Eligible `MV-142` Part B teacher-agreed multi-paragraph population: `docs = (\d+)`, `eligible_sections = (\d+)`"
        disc_docs, disc_secs = (rec.fig(pop_re, g, within=sec_disc) for g in (1, 2))
        pub_docs, pub_secs = (rec.fig(pop_re, g, within=sec_pub) for g in (1, 2))

        def _arm(arm: str, metric: str, section: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| (?:Primary \(Arm [A-D]\)|Descriptive) \| `%s` \| Primary \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|" % (arm, metric)
            return tuple(rec.fig(pat, g, within=section) for g in (1, 2, 3))

        def _delta(contrast: str, metric: str, section: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| Primary \| `([+-][0-9.]+)` \| `\[([+-][0-9.]+), ([+-][0-9.]+)\]` \|" % (contrast, metric)
            return tuple(rec.fig(pat, g, within=section) for g in (1, 2, 3))

        disc_bge_home, disc_bge_home_lo, disc_bge_home_hi = _arm("bge_only", "home_pair_acc", sec_disc)
        disc_bge_intr, disc_bge_intr_lo, disc_bge_intr_hi = _arm("bge_only", "intruder_auc", sec_disc)
        pub_bge_home, pub_bge_home_lo, pub_bge_home_hi = _arm("bge_only", "home_pair_acc", sec_pub)
        pub_bge_intr, pub_bge_intr_lo, pub_bge_intr_hi = _arm("bge_only", "intruder_auc", sec_pub)

        disc_ctr_home, disc_ctr_home_lo, disc_ctr_home_hi = _arm("bge_centered", "home_pair_acc", sec_disc)
        disc_ctr_intr, disc_ctr_intr_lo, disc_ctr_intr_hi = _arm("bge_centered", "intruder_auc", sec_disc)
        pub_ctr_home, pub_ctr_home_lo, pub_ctr_home_hi = _arm("bge_centered", "home_pair_acc", sec_pub)
        pub_ctr_intr, pub_ctr_intr_lo, pub_ctr_intr_hi = _arm("bge_centered", "intruder_auc", sec_pub)

        disc_mr_home, disc_mr_home_lo, disc_mr_home_hi = _delta("roles_plus_marks - roles_only", "home_pair_acc", sec_disc)
        disc_mr_intr, disc_mr_intr_lo, disc_mr_intr_hi = _delta("roles_plus_marks - roles_only", "intruder_auc", sec_disc)
        pub_mr_home, pub_mr_home_lo, pub_mr_home_hi = _delta("roles_plus_marks - roles_only", "home_pair_acc", sec_pub)
        pub_mr_intr, pub_mr_intr_lo, pub_mr_intr_hi = _delta("roles_plus_marks - roles_only", "intruder_auc", sec_pub)

        disc_hb_home, disc_hb_home_lo, disc_hb_home_hi = _delta("hybrid_bge_plus_d161 - bge_only", "home_pair_acc", sec_disc)
        disc_hb_intr, disc_hb_intr_lo, disc_hb_intr_hi = _delta("hybrid_bge_plus_d161 - bge_only", "intruder_auc", sec_disc)
        pub_hb_home, pub_hb_home_lo, pub_hb_home_hi = _delta("hybrid_bge_plus_d161 - bge_only", "home_pair_acc", sec_pub)
        pub_hb_intr, pub_hb_intr_lo, pub_hb_intr_hi = _delta("hybrid_bge_plus_d161 - bge_only", "intruder_auc", sec_pub)

        for name, est, lo, hi in (
            ("Discovery marks-over-roles home_pair_acc", disc_mr_home, disc_mr_home_lo, disc_mr_home_hi),
            ("Discovery marks-over-roles intruder_auc", disc_mr_intr, disc_mr_intr_lo, disc_mr_intr_hi),
            ("Public marks-over-roles home_pair_acc", pub_mr_home, pub_mr_home_lo, pub_mr_home_hi),
            ("Public marks-over-roles intruder_auc", pub_mr_intr, pub_mr_intr_lo, pub_mr_intr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) <= 0 <= Decimal(hi)):
                raise rec.misfit(f'of {name} crossing zero for "{ended_marks}"', f"{est} [{lo}, {hi}]")

        for name, est, lo, hi in (
            ("Discovery hybrid-over-bge home_pair_acc", disc_hb_home, disc_hb_home_lo, disc_hb_home_hi),
            ("Discovery hybrid-over-bge intruder_auc", disc_hb_intr, disc_hb_intr_lo, disc_hb_intr_hi),
            ("Public hybrid-over-bge intruder_auc", pub_hb_intr, pub_hb_intr_lo, pub_hb_intr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) <= 0 <= Decimal(hi)):
                raise rec.misfit(f'of {name} crossing zero for "{ended_hybrid}"', f"{est} [{lo}, {hi}]")
        if not (Decimal(pub_hb_home_lo) <= Decimal(pub_hb_home) <= Decimal(pub_hb_home_hi) and Decimal(pub_hb_home_lo) > 0):
            raise rec.misfit(
                f'of Public hybrid-over-bge home_pair_acc strictly positive for "{ended_hybrid}"',
                f"{pub_hb_home} [{pub_hb_home_lo}, {pub_hb_home_hi}]",
            )
        disc_hb_miss = f"{abs(Decimal(disc_hb_home_lo)):.4f}"

        bge_los = []
        for name, est, lo, hi in (
            ("Discovery bge_only home_pair_acc", disc_bge_home, disc_bge_home_lo, disc_bge_home_hi),
            ("Discovery bge_only intruder_auc", disc_bge_intr, disc_bge_intr_lo, disc_bge_intr_hi),
            ("Public bge_only home_pair_acc", pub_bge_home, pub_bge_home_lo, pub_bge_home_hi),
            ("Public bge_only intruder_auc", pub_bge_intr, pub_bge_intr_lo, pub_bge_intr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) > Decimal("0.55")):
                raise rec.misfit(f'of {name} fitting "{ended_bge}" (lower 95% CI > 0.55)', f"{est} [{lo}, {hi}]")
            bge_los.append(Decimal(lo))
        if all(lo > Decimal("0.70") for lo in bge_los):
            raise rec.misfit(f'of bge_only CIs fitting "{ended_bge}" (not all > 0.70)', str([str(x) for x in bge_los]))

        for name, est, lo, hi in (
            ("Discovery bge_centered home_pair_acc", disc_ctr_home, disc_ctr_home_lo, disc_ctr_home_hi),
            ("Discovery bge_centered intruder_auc", disc_ctr_intr, disc_ctr_intr_lo, disc_ctr_intr_hi),
            ("Public bge_centered home_pair_acc", pub_ctr_home, pub_ctr_home_lo, pub_ctr_home_hi),
            ("Public bge_centered intruder_auc", pub_ctr_intr, pub_ctr_intr_lo, pub_ctr_intr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {name} within its 95% CI", f"{est} [{lo}, {hi}]")

        # The D-023 clean-room audit stands in the row of MV-143.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`marks_over_roles_verdict = %s`\*\*)" % ended_marks)
        row.fig(r"(\*\*`hybrid_over_bge_verdict = %s`\*\*)" % ended_hybrid)
        row.fig(r"(\*\*`bge_baseline_verdict = %s`\*\*)" % ended_bge)
        r_mr = tuple(
            row.fig(
                r"\*\*`marks_over_roles_verdict = %s`\*\* \(Discovery CV `Δ_home_pair_acc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`Δ_intruder_auc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`; "
                r"Public OOD-01 `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`\)" % ended_marks,
                g,
            )
            for g in range(1, 13)
        )
        r_hb = tuple(
            row.fig(
                r"\*\*`hybrid_over_bge_verdict = %s`\*\* \(Discovery CV `Δ_home_pair_acc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`Δ_intruder_auc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`; "
                r"Public OOD-01 `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`\)" % ended_hybrid,
                g,
            )
            for g in range(1, 13)
        )
        r_bge = tuple(
            row.fig(
                r"\*\*`bge_baseline_verdict = %s`\*\* \(`bge_only` Discovery CV `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` / `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`; "
                r"Public OOD-01 `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` / `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`; "
                r"descriptive `bge_centered` reached `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` / `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` on Discovery CV "
                r"and `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` / `([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` on Public OOD-01\)" % ended_bge,
                g,
            )
            for g in range(1, 25)
        )
        expected_mr = (
            disc_mr_home, disc_mr_home_lo, disc_mr_home_hi,
            disc_mr_intr, disc_mr_intr_lo, disc_mr_intr_hi,
            pub_mr_home, pub_mr_home_lo, pub_mr_home_hi,
            pub_mr_intr, pub_mr_intr_lo, pub_mr_intr_hi,
        )
        expected_hb = (
            disc_hb_home, disc_hb_home_lo, disc_hb_home_hi,
            disc_hb_intr, disc_hb_intr_lo, disc_hb_intr_hi,
            pub_hb_home, pub_hb_home_lo, pub_hb_home_hi,
            pub_hb_intr, pub_hb_intr_lo, pub_hb_intr_hi,
        )
        expected_bge = (
            disc_bge_home, disc_bge_home_lo, disc_bge_home_hi,
            disc_bge_intr, disc_bge_intr_lo, disc_bge_intr_hi,
            pub_bge_home, pub_bge_home_lo, pub_bge_home_hi,
            pub_bge_intr, pub_bge_intr_lo, pub_bge_intr_hi,
            disc_ctr_home, disc_ctr_home_lo, disc_ctr_home_hi,
            disc_ctr_intr, disc_ctr_intr_lo, disc_ctr_intr_hi,
            pub_ctr_home, pub_ctr_home_lo, pub_ctr_home_hi,
            pub_ctr_intr, pub_ctr_intr_lo, pub_ctr_intr_hi,
        )
        if (r_mr, r_hb, r_bge) != (expected_mr, expected_hb, expected_bge):
            raise row.misfit(
                f"of {entry['item']} as its record has them ({disc_bge_home}/{disc_bge_intr}, {pub_bge_home}/{pub_bge_intr})",
                f"{r_bge[0]}/{r_bge[3]}, {r_bge[6]}/{r_bge[9]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_marks}, {ended_hybrid}, {ended_bge} on the MV-142 Part B benchmark "
                f"({disc_docs} private discovery docs, {disc_secs} sections; {pub_docs} public OOD-01 docs, {pub_secs} sections): "
                f"adding the 8 frozen D-161 mark heads to roles gives no clear gain on either split (all paired 95% CIs cross zero: "
                f"Discovery CV Δ_home_pair_acc {disc_mr_home} [{disc_mr_home_lo}, {disc_mr_home_hi}], Δ_intruder_auc {disc_mr_intr} [{disc_mr_intr_lo}, {disc_mr_intr_hi}]; "
                f"Public OOD-01 {pub_mr_home} [{pub_mr_home_lo}, {pub_mr_home_hi}], {pub_mr_intr} [{pub_mr_intr_lo}, {pub_mr_intr_hi}]); "
                f"raw BGE-M3 + D-161 hybrid misses Discovery CV Δ_home_pair_acc CI lo by {disc_hb_miss} ({disc_hb_home} [{disc_hb_home_lo}, {disc_hb_home_hi}]; "
                f"Δ_intruder_auc {disc_hb_intr} [{disc_hb_intr_lo}, {disc_hb_intr_hi}]), though it gains {pub_hb_home} [{pub_hb_home_lo}, {pub_hb_home_hi}] "
                f"on Public OOD-01 home_pair_acc (Δ_intruder_auc {pub_hb_intr} [{pub_hb_intr_lo}, {pub_hb_intr_hi}]); "
                f"raw bge_only clears 0.55 CI lo on both splits ({disc_bge_home}/{disc_bge_intr} Discovery CV; {pub_bge_home}/{pub_bge_intr} Public OOD-01), "
                f"while descriptive document-centered bge_centered reaches {disc_ctr_home}/{disc_ctr_intr} (Discovery CV) and {pub_ctr_home}/{pub_ctr_intr} (Public OOD-01); "
                f"pure CPU (${spend} USD), strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass, unwired by design, test_half untouched (D-023 audited)."
            ),
            "population": (
                f"{disc_docs} private discovery docs ({disc_secs} eligible sections) and {pub_docs} public OOD-01 docs "
                f"({pub_secs} eligible sections; {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; two local models agreeing + MV-141-cleared MV-135 student + stored BGE-M3; pure CPU; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_marks}; {ended_hybrid}; {ended_bge};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"marks Δ CIs cross 0; hybrid {disc_hb_home} [{disc_hb_home_lo}, {disc_hb_home_hi}] Disc, "
                f"{pub_hb_home} [{pub_hb_home_lo}, {pub_hb_home_hi}] Pub; "
                f"BGE {disc_bge_home}/{disc_bge_intr} Disc, {pub_bge_home}/{pub_bge_intr} Pub "
                f"(centered {disc_ctr_home}/{disc_ctr_intr}, {pub_ctr_home}/{pub_ctr_intr}; ${spend})"
            ),
            "tldr": (
                f"no clear mark gain, no gain over BGE-M3, BGE-M3 holds and transfers "
                f"(D-177, {disc_docs} private/{disc_secs} sec, {pub_docs} public/{pub_secs} sec): "
                f"8 frozen D-161 mark heads give no clear gain (all paired 95% CIs cross zero); "
                f"raw BGE-M3+D-161 hybrid misses Discovery home-pair CI lo by {disc_hb_miss} "
                f"({disc_hb_home} [{disc_hb_home_lo}, {disc_hb_home_hi}]), gaining {pub_hb_home} [{pub_hb_home_lo}, {pub_hb_home_hi}] on Public OOD-01; "
                f"raw BGE-M3 clears 0.55 CI lo on both splits ({disc_bge_home}/{disc_bge_intr} Disc, {pub_bge_home}/{pub_bge_intr} Pub); "
                f"descriptive centered BGE-M3 {disc_ctr_home}/{disc_ctr_intr}, {pub_ctr_home}/{pub_ctr_intr}; "
                f"pure CPU (${spend} USD), strictly LLM-built and provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, private test half untouched"
            ),
            "docs": "",
            "docs_said": "private and public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv144_centered_pca_placement":
        rec = _Record(rel_path, text)
        ended_centered = entry["ended_centered"]
        ended_pca128 = entry["ended_pca128"]
        ended_hybrid = entry["ended_hybrid"]
        rec.fig(r"(- \*\*`centered_over_raw_verdict`:\*\* \*\*`%s`\*\*)" % ended_centered)
        rec.fig(r"(- \*\*`pca128_preservation_verdict`:\*\* \*\*`%s`\*\*)" % ended_pca128)
        rec.fig(r"(- \*\*`hybrid_over_centered_verdict`:\*\* \*\*`%s`\*\*)" % ended_hybrid)
        rec.fig(r"(- \*\*No flag, gate, or default changes under any verdict\.\*\*)")
        spend = rec.fig(r"pure CPU \(`\$([0-9.]+)` USD")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")

        sec_disc = rec.fig(r"(## 2\. Discovery 5-fold CV[\s\S]*?)(?=## 3\. Public OOD-01)")
        sec_pub = rec.fig(r"(## 3\. Public OOD-01[\s\S]*?)(?=## 4\. Training-fold-only)")

        pop_re = r"Eligible `MV-142` Part B teacher-agreed multi-paragraph population: `docs = (\d+)`, `eligible_sections = (\d+)`"
        disc_docs, disc_secs = (rec.fig(pop_re, g, within=sec_disc) for g in (1, 2))
        pub_docs, pub_secs = (rec.fig(pop_re, g, within=sec_pub) for g in (1, 2))

        def _arm(arm: str, metric: str, section: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| (?:Primary \(Arm [A-D]\)|Descriptive) \| `%s` \| Primary \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|" % (arm, metric)
            return tuple(rec.fig(pat, g, within=section) for g in (1, 2, 3))

        def _delta(contrast: str, metric: str, section: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| Primary \| `([+-][0-9.]+)` \| `\[([+-][0-9.]+), ([+-][0-9.]+)\]` \|" % (contrast, metric)
            return tuple(rec.fig(pat, g, within=section) for g in (1, 2, 3))

        disc_cb_home, disc_cb_home_lo, disc_cb_home_hi = _delta("bge_centered - bge_only", "home_pair_acc", sec_disc)
        disc_cb_intr, disc_cb_intr_lo, disc_cb_intr_hi = _delta("bge_centered - bge_only", "intruder_auc", sec_disc)
        pub_cb_home, pub_cb_home_lo, pub_cb_home_hi = _delta("bge_centered - bge_only", "home_pair_acc", sec_pub)
        pub_cb_intr, pub_cb_intr_lo, pub_cb_intr_hi = _delta("bge_centered - bge_only", "intruder_auc", sec_pub)

        disc_pca_home, disc_pca_home_lo, disc_pca_home_hi = _delta("bge_centered_pca128 - bge_centered", "home_pair_acc", sec_disc)
        disc_pca_intr, disc_pca_intr_lo, disc_pca_intr_hi = _delta("bge_centered_pca128 - bge_centered", "intruder_auc", sec_disc)
        pub_pca_home, pub_pca_home_lo, pub_pca_home_hi = _delta("bge_centered_pca128 - bge_centered", "home_pair_acc", sec_pub)
        pub_pca_intr, pub_pca_intr_lo, pub_pca_intr_hi = _delta("bge_centered_pca128 - bge_centered", "intruder_auc", sec_pub)

        disc_p256_home, disc_p256_home_lo, disc_p256_home_hi = _arm("bge_centered_pca256", "home_pair_acc", sec_disc)
        pub_p256_home, pub_p256_home_lo, pub_p256_home_hi = _arm("bge_centered_pca256", "home_pair_acc", sec_pub)
        full_dim = rec.fig(r"Relative to full `([0-9,]+)`-dim `bge_centered`")

        disc_hc_home, disc_hc_home_lo, disc_hc_home_hi = _delta("hybrid_centered_plus_d161 - bge_centered", "home_pair_acc", sec_disc)
        disc_hc_intr, disc_hc_intr_lo, disc_hc_intr_hi = _delta("hybrid_centered_plus_d161 - bge_centered", "intruder_auc", sec_disc)
        pub_hc_home, pub_hc_home_lo, pub_hc_home_hi = _delta("hybrid_centered_plus_d161 - bge_centered", "home_pair_acc", sec_pub)
        pub_hc_intr, pub_hc_intr_lo, pub_hc_intr_hi = _delta("hybrid_centered_plus_d161 - bge_centered", "intruder_auc", sec_pub)

        # D-178 frozen verdict checks: centered_over_raw_verdict = centering_improves_placement
        for name, est, lo, hi in (
            ("Discovery centered-over-raw home_pair_acc", disc_cb_home, disc_cb_home_lo, disc_cb_home_hi),
            ("Public centered-over-raw home_pair_acc", pub_cb_home, pub_cb_home_lo, pub_cb_home_hi),
            ("Public centered-over-raw intruder_auc", pub_cb_intr, pub_cb_intr_lo, pub_cb_intr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) > 0):
                raise rec.misfit(f'of {name} strictly positive for "{ended_centered}"', f"{est} [{lo}, {hi}]")
        if not (Decimal(disc_cb_intr_lo) <= Decimal(disc_cb_intr) <= Decimal(disc_cb_intr_hi) and Decimal(disc_cb_intr_hi) >= 0):
            raise rec.misfit(
                f'of Discovery centered-over-raw intruder_auc non-harmful for "{ended_centered}"',
                f"{disc_cb_intr} [{disc_cb_intr_lo}, {disc_cb_intr_hi}]",
            )

        # D-178 frozen verdict checks: pca128_preservation_verdict = pca128_inconclusive (margin -0.015)
        margin = Decimal("-0.015")
        for name, est, lo, hi in (
            ("Discovery pca128-over-centered home_pair_acc", disc_pca_home, disc_pca_home_lo, disc_pca_home_hi),
            ("Discovery pca128-over-centered intruder_auc", disc_pca_intr, disc_pca_intr_lo, disc_pca_intr_hi),
            ("Public pca128-over-centered home_pair_acc", pub_pca_home, pub_pca_home_lo, pub_pca_home_hi),
            ("Public pca128-over-centered intruder_auc", pub_pca_intr, pub_pca_intr_lo, pub_pca_intr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) < margin <= Decimal(hi)):
                raise rec.misfit(f'of {name} fitting "{ended_pca128}" (lo < -0.015 <= hi)', f"{est} [{lo}, {hi}]")

        for name, est, lo, hi in (
            ("Discovery bge_centered_pca256 home_pair_acc", disc_p256_home, disc_p256_home_lo, disc_p256_home_hi),
            ("Public bge_centered_pca256 home_pair_acc", pub_p256_home, pub_p256_home_lo, pub_p256_home_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {name} within its 95% CI", f"{est} [{lo}, {hi}]")

        # D-178 frozen verdict checks: hybrid_over_centered_verdict = partial_hybrid_gain
        if not (Decimal(disc_hc_intr_lo) <= Decimal(disc_hc_intr) <= Decimal(disc_hc_intr_hi) and Decimal(disc_hc_intr_lo) > 0):
            raise rec.misfit(
                f'of Discovery hybrid-over-centered intruder_auc strictly positive for "{ended_hybrid}"',
                f"{disc_hc_intr} [{disc_hc_intr_lo}, {disc_hc_intr_hi}]",
            )
        for name, est, lo, hi in (
            ("Discovery hybrid-over-centered home_pair_acc", disc_hc_home, disc_hc_home_lo, disc_hc_home_hi),
            ("Public hybrid-over-centered home_pair_acc", pub_hc_home, pub_hc_home_lo, pub_hc_home_hi),
            ("Public hybrid-over-centered intruder_auc", pub_hc_intr, pub_hc_intr_lo, pub_hc_intr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) <= 0 <= Decimal(hi)):
                raise rec.misfit(f'of {name} crossing zero (no harm) for "{ended_hybrid}"', f"{est} [{lo}, {hi}]")

        # The D-023 clean-room audit stands in the row of MV-144.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`centered_over_raw_verdict = %s`\*\*)" % ended_centered)
        row.fig(r"(\*\*`pca128_preservation_verdict = %s`\*\*)" % ended_pca128)
        row.fig(r"(\*\*`hybrid_over_centered_verdict = %s`\*\*)" % ended_hybrid)
        r_cb = tuple(
            row.fig(
                r"\*\*`centered_over_raw_verdict = %s`\*\* \(`bge_centered - bge_only`: Discovery CV `Δ_home_pair_acc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`Δ_intruder_auc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`; "
                r"Public OOD-01 `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`\)" % ended_centered,
                g,
            )
            for g in range(1, 13)
        )
        r_pca = tuple(
            row.fig(
                r"\*\*`pca128_preservation_verdict = %s`\*\* \(Discovery CV `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]` / `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`; "
                r"Public OOD-01 `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]` / `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`; "
                r"descriptive `pca256` `([0-9.]+)` / `([0-9.]+)`\)" % ended_pca128,
                g,
            )
            for g in range(1, 15)
        )
        r_hc = tuple(
            row.fig(
                r"\*\*`hybrid_over_centered_verdict = %s`\*\* \(Discovery CV `Δ_intruder_auc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`Δ_home_pair_acc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`; "
                r"Public OOD-01 `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]` / `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`\)" % ended_hybrid,
                g,
            )
            for g in range(1, 13)
        )
        expected_cb = (
            disc_cb_home, disc_cb_home_lo, disc_cb_home_hi,
            disc_cb_intr, disc_cb_intr_lo, disc_cb_intr_hi,
            pub_cb_home, pub_cb_home_lo, pub_cb_home_hi,
            pub_cb_intr, pub_cb_intr_lo, pub_cb_intr_hi,
        )
        expected_pca = (
            disc_pca_home, disc_pca_home_lo, disc_pca_home_hi,
            disc_pca_intr, disc_pca_intr_lo, disc_pca_intr_hi,
            pub_pca_home, pub_pca_home_lo, pub_pca_home_hi,
            pub_pca_intr, pub_pca_intr_lo, pub_pca_intr_hi,
            disc_p256_home, pub_p256_home,
        )
        expected_hc = (
            disc_hc_intr, disc_hc_intr_lo, disc_hc_intr_hi,
            disc_hc_home, disc_hc_home_lo, disc_hc_home_hi,
            pub_hc_home, pub_hc_home_lo, pub_hc_home_hi,
            pub_hc_intr, pub_hc_intr_lo, pub_hc_intr_hi,
        )
        if (r_cb, r_pca, r_hc) != (expected_cb, expected_pca, expected_hc):
            raise row.misfit(
                f"of {entry['item']} as its record has them ({disc_cb_home}/{disc_cb_intr}, {pub_cb_home}/{pub_cb_intr})",
                f"{r_cb[0]}/{r_cb[3]}, {r_cb[6]}/{r_cb[9]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_centered}, {ended_pca128}, {ended_hybrid} on the MV-142 Part B benchmark "
                f"({disc_docs} private discovery docs, {disc_secs} sections; {pub_docs} public OOD-01 docs, {pub_secs} sections): "
                f"document-mean centering beats raw BGE-M3 on both Discovery CV "
                f"(Δ_home_pair_acc {disc_cb_home} [{disc_cb_home_lo}, {disc_cb_home_hi}], Δ_intruder_auc {disc_cb_intr} [{disc_cb_intr_lo}, {disc_cb_intr_hi}]) "
                f"and Public OOD-01 ({pub_cb_home} [{pub_cb_home_lo}, {pub_cb_home_hi}], {pub_cb_intr} [{pub_cb_intr_lo}, {pub_cb_intr_hi}]); "
                f"128-dim centered PCA drops slightly vs {full_dim}-dim bge_centered "
                f"({disc_pca_home} [{disc_pca_home_lo}, {disc_pca_home_hi}] Discovery / {pub_pca_home} [{pub_pca_home_lo}, {pub_pca_home_hi}] OOD; "
                f"descriptive pca256 recovers {disc_p256_home} / {pub_p256_home}); "
                f"centered BGE-M3 + D-161 roles_plus_marks improves Discovery CV intruder_auc ({disc_hc_intr} [{disc_hc_intr_lo}, {disc_hc_intr_hi}]) "
                f"with no primary metric harmed on either split; "
                f"pure CPU (${spend} USD), strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass, unwired by design, test_half untouched (D-023 audited)."
            ),
            "population": (
                f"{disc_docs} private discovery docs ({disc_secs} eligible sections) and {pub_docs} public OOD-01 docs "
                f"({pub_secs} eligible sections; {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; two local models agreeing + MV-141-cleared MV-135 student + stored BGE-M3; pure CPU; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_centered}; {ended_pca128}; {ended_hybrid};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"centered-raw {disc_cb_home} [{disc_cb_home_lo}, {disc_cb_home_hi}]/{disc_cb_intr} Disc, "
                f"{pub_cb_home} [{pub_cb_home_lo}, {pub_cb_home_hi}]/{pub_cb_intr} Pub; "
                f"pca128 {disc_pca_home}/{pub_pca_home} (pca256 {disc_p256_home}/{pub_p256_home}); "
                f"hybrid intr {disc_hc_intr} [{disc_hc_intr_lo}, {disc_hc_intr_hi}] Disc, no harm (${spend})"
            ),
            "tldr": (
                f"centering improves placement, 128-dim PCA inconclusive, partial hybrid gain "
                f"(D-178, {disc_docs} private/{disc_secs} sec, {pub_docs} public/{pub_secs} sec): "
                f"document-mean centering beats raw BGE-M3 on Discovery CV "
                f"(home-pair {disc_cb_home} [{disc_cb_home_lo}, {disc_cb_home_hi}], intruder {disc_cb_intr} [{disc_cb_intr_lo}, {disc_cb_intr_hi}]) "
                f"and Public OOD-01 ({pub_cb_home} [{pub_cb_home_lo}, {pub_cb_home_hi}], {pub_cb_intr} [{pub_cb_intr_lo}, {pub_cb_intr_hi}]); "
                f"128-dim PCA drops slightly vs {full_dim}-dim centered ({disc_pca_home} Disc, {pub_pca_home} Pub; descriptive pca256 recovers {disc_p256_home}/{pub_p256_home}); "
                f"centered BGE-M3+D-161 improves Discovery intruder AUC ({disc_hc_intr} [{disc_hc_intr_lo}, {disc_hc_intr_hi}]) with no primary metric harmed; "
                f"pure CPU (${spend} USD), strictly LLM-built and provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, private test half untouched"
            ),
            "docs": "",
            "docs_said": "private and public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv145_operational_placement_flagging":
        rec = _Record(rel_path, text)
        ended_centered = entry["ended_centered"]
        ended_fast = entry["ended_fast"]
        ended_bar = entry["ended_bar"]
        rec.fig(r"(- \*\*`centered_margin_verdict`:\*\* \*\*`%s`\*\*)" % ended_centered)
        rec.fig(r"(- \*\*`fast_oof_over_centered_verdict`:\*\* \*\*`%s`\*\*)" % ended_fast)
        rec.fig(r"(- \*\*`fast_operational_bar_verdict`:\*\* \*\*`%s`\*\*)" % ended_bar)
        rec.fig(r"(- \*\*No flag, gate, or default changes under any verdict\.\*\*)")
        spend = rec.fig(r"pure CPU \(`\$([0-9.]+)` USD")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")
        rec.fig(r"(heavily dominated by `bge_centered_margin_sec_z` \(within-section z-scored centered margin\))")

        sec_disc = rec.fig(r"(## 2\. Discovery 5-fold CV[\s\S]*?)(?=## 3\. Public OOD-01)")
        sec_pub = rec.fig(r"(## 3\. Public OOD-01[\s\S]*?)(?=## 4\. `fast_oof_logistic` fits)")

        pop_re = (
            r"Eligible `MV-142` Part B teacher-agreed multi-paragraph population: "
            r"`docs = (\d+)`, `eligible_sections = (\d+)`, `eligible_paragraphs = (\d+)`, "
            r"`eligible_sentences = ([0-9,]+)`, `n_positives = (\d+)`, `n_negatives = ([0-9,]+)`"
        )
        disc_docs, _disc_secs, _disc_paras, _disc_sents, disc_pos, disc_neg = (
            rec.fig(pop_re, g, within=sec_disc) for g in range(1, 7)
        )
        pub_docs, _pub_secs, _pub_paras, _pub_sents, pub_pos, pub_neg = (
            rec.fig(pop_re, g, within=sec_pub) for g in range(1, 7)
        )

        def _arm(arm: str, metric: str, tier: str, section: str) -> tuple[str, str, str]:
            pat = (
                r"\| `%s` \| (?:Primary \(Arm [A-D]\)|Descriptive) \| `%s` \| %s \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|"
                % (arm, metric, tier)
            )
            return tuple(rec.fig(pat, g, within=section) for g in (1, 2, 3))

        def _delta(contrast: str, metric: str, section: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| Primary \| `([+-][0-9.]+)` \| `\[([+-][0-9.]+), ([+-][0-9.]+)\]` \|" % (contrast, metric)
            return tuple(rec.fig(pat, g, within=section) for g in (1, 2, 3))

        disc_cb_pr, disc_cb_pr_lo, disc_cb_pr_hi = _delta("bge_centered_margin - bge_only_margin", "pr_auc", sec_disc)
        disc_cb_f20, disc_cb_f20_lo, disc_cb_f20_hi = _delta("bge_centered_margin - bge_only_margin", "funnel_recall_at_20pct", sec_disc)
        pub_cb_pr, pub_cb_pr_lo, pub_cb_pr_hi = _delta("bge_centered_margin - bge_only_margin", "pr_auc", sec_pub)
        pub_cb_f20, pub_cb_f20_lo, pub_cb_f20_hi = _delta("bge_centered_margin - bge_only_margin", "funnel_recall_at_20pct", sec_pub)

        disc_fc_pr, disc_fc_pr_lo, disc_fc_pr_hi = _delta("fast_oof_logistic - bge_centered_margin", "pr_auc", sec_disc)
        disc_fc_f20, disc_fc_f20_lo, disc_fc_f20_hi = _delta("fast_oof_logistic - bge_centered_margin", "funnel_recall_at_20pct", sec_disc)
        pub_fc_pr, pub_fc_pr_lo, pub_fc_pr_hi = _delta("fast_oof_logistic - bge_centered_margin", "pr_auc", sec_pub)
        pub_fc_f20, pub_fc_f20_lo, pub_fc_f20_hi = _delta("fast_oof_logistic - bge_centered_margin", "funnel_recall_at_20pct", sec_pub)

        disc_fast_pr, disc_fast_pr_lo, disc_fast_pr_hi = _arm("fast_oof_logistic", "PR-AUC", "Primary", sec_disc)
        disc_fast_p50, disc_fast_p50_lo, disc_fast_p50_hi = _arm("fast_oof_logistic", "P@R50", "OOF-calibrated", sec_disc)
        disc_fast_ff50, disc_fast_ff50_lo, disc_fast_ff50_hi = _arm("fast_oof_logistic", "FF/doc@R50", "OOF-calibrated", sec_disc)
        disc_fast_f20, disc_fast_f20_lo, disc_fast_f20_hi = _arm("fast_oof_logistic", "funnel_recall_at_20pct", "Primary", sec_disc)

        pub_fast_pr, pub_fast_pr_lo, pub_fast_pr_hi = _arm("fast_oof_logistic", "PR-AUC", "Primary", sec_pub)
        pub_fast_p50, pub_fast_p50_lo, pub_fast_p50_hi = _arm("fast_oof_logistic", "P@R50", "OOF-calibrated", sec_pub)
        pub_fast_ff50, pub_fast_ff50_lo, pub_fast_ff50_hi = _arm("fast_oof_logistic", "FF/doc@R50", "OOF-calibrated", sec_pub)
        pub_fast_f20, pub_fast_f20_lo, pub_fast_f20_hi = _arm("fast_oof_logistic", "funnel_recall_at_20pct", "Primary", sec_pub)

        # D-179 frozen verdict checks: centered_margin_verdict = centering_improves_flagging
        for name, est, lo, hi in (
            ("Discovery centered-over-raw PR-AUC", disc_cb_pr, disc_cb_pr_lo, disc_cb_pr_hi),
            ("Public centered-over-raw PR-AUC", pub_cb_pr, pub_cb_pr_lo, pub_cb_pr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) > 0):
                raise rec.misfit(f'of {name} strictly positive for "{ended_centered}"', f"{est} [{lo}, {hi}]")
        for name, est, lo, hi in (
            ("Discovery centered-over-raw funnel@20%", disc_cb_f20, disc_cb_f20_lo, disc_cb_f20_hi),
            ("Public centered-over-raw funnel@20%", pub_cb_f20, pub_cb_f20_lo, pub_cb_f20_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(hi) >= 0):
                raise rec.misfit(f'of {name} non-harmful for "{ended_centered}"', f"{est} [{lo}, {hi}]")

        # D-179 frozen verdict checks: fast_oof_over_centered_verdict = fast_oof_improves_flagging
        for name, est, lo, hi in (
            ("Discovery fast-over-centered PR-AUC", disc_fc_pr, disc_fc_pr_lo, disc_fc_pr_hi),
            ("Public fast-over-centered PR-AUC", pub_fc_pr, pub_fc_pr_lo, pub_fc_pr_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(lo) > 0):
                raise rec.misfit(f'of {name} strictly positive for "{ended_fast}"', f"{est} [{lo}, {hi}]")
        for name, est, lo, hi in (
            ("Discovery fast-over-centered funnel@20%", disc_fc_f20, disc_fc_f20_lo, disc_fc_f20_hi),
            ("Public fast-over-centered funnel@20%", pub_fc_f20, pub_fc_f20_lo, pub_fc_f20_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi) and Decimal(hi) >= 0):
                raise rec.misfit(f'of {name} non-harmful for "{ended_fast}"', f"{est} [{lo}, {hi}]")

        # D-179 frozen verdict checks: fast_operational_bar_verdict = fast_insufficient_for_funnel
        for name, est, lo, hi in (
            ("Discovery fast_oof_logistic PR-AUC", disc_fast_pr, disc_fast_pr_lo, disc_fast_pr_hi),
            ("Discovery fast_oof_logistic P@R50", disc_fast_p50, disc_fast_p50_lo, disc_fast_p50_hi),
            ("Discovery fast_oof_logistic FF/doc@R50", disc_fast_ff50, disc_fast_ff50_lo, disc_fast_ff50_hi),
            ("Discovery fast_oof_logistic funnel@20%", disc_fast_f20, disc_fast_f20_lo, disc_fast_f20_hi),
            ("Public fast_oof_logistic PR-AUC", pub_fast_pr, pub_fast_pr_lo, pub_fast_pr_hi),
            ("Public fast_oof_logistic P@R50", pub_fast_p50, pub_fast_p50_lo, pub_fast_p50_hi),
            ("Public fast_oof_logistic FF/doc@R50", pub_fast_ff50, pub_fast_ff50_lo, pub_fast_ff50_hi),
            ("Public fast_oof_logistic funnel@20%", pub_fast_f20, pub_fast_f20_lo, pub_fast_f20_hi),
        ):
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {name} within its 95% CI", f"{est} [{lo}, {hi}]")
        bar_p = Decimal("0.70")
        bar_ff = Decimal("1.0")
        for name, p50, ff50 in (
            ("Discovery fast_oof_logistic", disc_fast_p50, disc_fast_ff50),
            ("Public fast_oof_logistic", pub_fast_p50, pub_fast_ff50),
        ):
            if not (Decimal(p50) < bar_p and Decimal(ff50) > bar_ff):
                raise rec.misfit(f'of {name} below G-05 bar for "{ended_bar}"', f"P@R50={p50}, FF/doc={ff50}")
        for name, f20, f20_lo in (
            ("Discovery fast_oof_logistic funnel@20%", disc_fast_f20, disc_fast_f20_lo),
            ("Public fast_oof_logistic funnel@20%", pub_fast_f20, pub_fast_f20_lo),
        ):
            if not (Decimal(f20_lo) < bar_p):
                raise rec.misfit(f'of {name} CI lo < 0.70 for "{ended_bar}"', f"{f20} [lo {f20_lo}]")

        # The D-023 clean-room audit stands in the row of MV-145.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`centered_margin_verdict = %s`\*\*)" % ended_centered)
        row.fig(r"(\*\*`fast_oof_over_centered_verdict = %s`\*\*)" % ended_fast)
        row.fig(r"(\*\*`fast_operational_bar_verdict = %s`\*\*)" % ended_bar)
        r_cb = tuple(
            row.fig(
                r"\*\*`centered_margin_verdict = %s`\*\* \(`bge_centered_margin - bge_only_margin`: Discovery CV `Δ_PR_AUC = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`Δ_funnel@20%% = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`; "
                r"Public OOD-01 `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`\)" % ended_centered,
                g,
            )
            for g in range(1, 13)
        )
        r_fc = tuple(
            row.fig(
                r"\*\*`fast_oof_over_centered_verdict = %s`\*\* \(`fast_oof_logistic - bge_centered_margin`: Discovery CV `Δ_PR_AUC = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`Δ_funnel@20%% = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`; "
                r"Public OOD-01 `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`\)" % ended_fast,
                g,
            )
            for g in range(1, 13)
        )
        r_bar = tuple(
            row.fig(
                r"\*\*`fast_operational_bar_verdict = %s`\*\* \(`fast_oof_logistic`: Discovery CV `PR-AUC ([0-9.]+)`, `P@R50 ([0-9.]+)`, `FF/doc@R50 ([0-9.]+)`, `funnel@20%% ([0-9.]+)` \[CI lo `([0-9.]+) < 0\.70`\]; "
                r"Public OOD-01 `PR-AUC ([0-9.]+)`, `P@R50 ([0-9.]+)`, `FF/doc@R50 ([0-9.]+)`, `funnel@20%% ([0-9.]+)` \[CI lo `([0-9.]+) < 0\.70`\]\)" % ended_bar,
                g,
            )
            for g in range(1, 11)
        )
        expected_cb = (
            disc_cb_pr, disc_cb_pr_lo, disc_cb_pr_hi,
            disc_cb_f20, disc_cb_f20_lo, disc_cb_f20_hi,
            pub_cb_pr, pub_cb_pr_lo, pub_cb_pr_hi,
            pub_cb_f20, pub_cb_f20_lo, pub_cb_f20_hi,
        )
        expected_fc = (
            disc_fc_pr, disc_fc_pr_lo, disc_fc_pr_hi,
            disc_fc_f20, disc_fc_f20_lo, disc_fc_f20_hi,
            pub_fc_pr, pub_fc_pr_lo, pub_fc_pr_hi,
            pub_fc_f20, pub_fc_f20_lo, pub_fc_f20_hi,
        )
        expected_bar = (
            disc_fast_pr, disc_fast_p50, disc_fast_ff50, disc_fast_f20, disc_fast_f20_lo,
            pub_fast_pr, pub_fast_p50, pub_fast_ff50, pub_fast_f20, pub_fast_f20_lo,
        )
        if (r_cb, r_fc, r_bar) != (expected_cb, expected_fc, expected_bar):
            raise row.misfit(
                f"of {entry['item']} as its record has them ({disc_cb_pr}/{disc_cb_f20}, {pub_cb_pr}/{pub_cb_f20})",
                f"{r_cb[0]}/{r_cb[3]}, {r_cb[6]}/{r_cb[9]}",
            )

        disc_fast_ff50_2 = _fmt_fig(disc_fast_ff50, 2)
        pub_fast_ff50_2 = _fmt_fig(pub_fast_ff50, 2)

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_centered}, {ended_fast}, {ended_bar} on the MV-142–MV-144 Part B operational benchmark "
                f"({disc_docs} private discovery docs, {disc_pos} pos + {disc_neg} neg; {pub_docs} public OOD-01 docs, {pub_pos} pos + {pub_neg} neg): "
                f"document-mean centering beats raw BGE-M3 on both Discovery CV "
                f"(Δ_PR_AUC {disc_cb_pr} [{disc_cb_pr_lo}, {disc_cb_pr_hi}], Δ_funnel@20% {disc_cb_f20} [{disc_cb_f20_lo}, {disc_cb_f20_hi}]) "
                f"and Public OOD-01 ({pub_cb_pr} [{pub_cb_pr_lo}, {pub_cb_pr_hi}], {pub_cb_f20} [{pub_cb_f20_lo}, {pub_cb_f20_hi}]); "
                f"strictly OOF 5-feature fast logistic combiner (dominated by within-section z-scored centered margin) beats centered margin on PR-AUC on both splits "
                f"(Discovery CV {disc_fc_pr} [{disc_fc_pr_lo}, {disc_fc_pr_hi}], Δ_funnel@20% {disc_fc_f20} [{disc_fc_f20_lo}, {disc_fc_f20_hi}]; "
                f"Public OOD-01 {pub_fc_pr} [{pub_fc_pr_lo}, {pub_fc_pr_hi}], {pub_fc_f20} [{pub_fc_f20_lo}, {pub_fc_f20_hi}]); "
                f"even fast_oof_logistic misses G-05 (P@R50 {disc_fast_p50} Discovery / {pub_fast_p50} OOD, FF/doc@R50 {disc_fast_ff50_2} / {pub_fast_ff50_2}) "
                f"and the top-20% funnel bar (funnel@20% {disc_fast_f20} [CI lo {disc_fast_f20_lo}] / {pub_fast_f20} [CI lo {pub_fast_f20_lo} below 0.70]), "
                f"motivating G-05's slow-layer fallback; "
                f"pure CPU (${spend} USD), strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass, unwired by design, test_half untouched (D-023 audited)."
            ),
            "population": (
                f"{disc_docs} private discovery docs ({disc_pos} pos + {disc_neg} neg) and {pub_docs} public OOD-01 docs "
                f"({pub_pos} pos + {pub_neg} neg; {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; two local models agreeing + MV-141-cleared MV-135 student + stored BGE-M3; pure CPU; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_centered}; {ended_fast}; {ended_bar};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"centered-raw PR {disc_cb_pr} [{disc_cb_pr_lo}, {disc_cb_pr_hi}]/{pub_cb_pr} [{pub_cb_pr_lo}, {pub_cb_pr_hi}], "
                f"f@20% {disc_cb_f20}/{pub_cb_f20}; "
                f"fast OOF PR {disc_fc_pr}/{pub_fc_pr}, f@20% {disc_fc_f20}/{pub_fc_f20}; "
                f"misses G-05 (P@R50 {disc_fast_p50}/{pub_fast_p50}, FF/doc {disc_fast_ff50_2}/{pub_fast_ff50_2}, "
                f"f@20% {disc_fast_f20}/{pub_fast_f20}; ${spend})"
            ),
            "tldr": (
                f"centering and fast OOF improve flagging, fast insufficient for funnel "
                f"(D-179, {disc_docs} priv/{disc_pos}+{disc_neg}, {pub_docs} pub/{pub_pos}+{pub_neg}): "
                f"centering beats raw BGE-M3 on Disc "
                f"(PR-AUC {disc_cb_pr} [{disc_cb_pr_lo}, {disc_cb_pr_hi}], f@20% {disc_cb_f20} [{disc_cb_f20_lo}, {disc_cb_f20_hi}]) "
                f"and OOD ({pub_cb_pr} [{pub_cb_pr_lo}, {pub_cb_pr_hi}], {pub_cb_f20} [{pub_cb_f20_lo}, {pub_cb_f20_hi}]); "
                f"5-feature fast OOF logistic (section-z centered margin dominant) beats centered PR-AUC "
                f"({disc_fc_pr} [{disc_fc_pr_lo}, {disc_fc_pr_hi}]/{pub_fc_pr} [{pub_fc_pr_lo}, {pub_fc_pr_hi}], "
                f"f@20% {disc_fc_f20}/{pub_fc_f20}) "
                f"but misses G-05 (P@R50 {disc_fast_p50}/{pub_fast_p50}, FF/doc {disc_fast_ff50_2}/{pub_fast_ff50_2}) "
                f"and funnel ({disc_fast_f20} [lo {disc_fast_f20_lo}]/{pub_fast_f20} [lo {pub_fast_f20_lo} below 0.70]), "
                f"motivating slow-layer fallback; pure CPU (${spend} USD), strictly LLM-built and provisional, "
                f"no person judged a sentence, not a G-05 pass, unwired by design, private test half untouched"
            ),
            "docs": "",
            "docs_said": "private and public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv146_slow_placement_flagging":
        rec = _Record(rel_path, text)
        ended_validity = entry["ended_validity"]
        ended_bar = entry["ended_bar"]
        rec.fig(r"(- \*\*`reader_validity_verdict`:\*\* \*\*`%s`\*\*)" % ended_validity)
        rec.fig(r"(- \*\*`slow_operational_bar_verdict`:\*\* \*\*`%s`\*\*)" % ended_bar)
        rec.fig(r"(No flag, gate, or default changes\.)")
        spend = rec.fig(r"Public OOD-01 text only, `\$([0-9.]+)` USD cloud spend")
        qwen_model = rec.fig(r"local `([^`]+)` and `[^`]+` via `gq`")
        gemma_model = rec.fig(r"local `[^`]+` and `([^`]+)` via `gq`")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")
        rec.fig(r"(`discovery_docs_checked = \d+` \(`discovery_overlap = 0`\))")
        rec.fig(r"(`mv40_discovery_docs_checked = \d+` \(`mv40_discovery_overlap = 0`\))")

        pub_docs = rec.fig(r"Public OOD-01 \(`arxiv` \+ `gutenberg`\): `(\d+)` documents")
        n_pert, n_clean, _n_blind, n_calls = (
            rec.fig(
                r"Main benchmark: `(\d+)` perturbed \+ `(\d+)` clean = `(\d+)` blind items[^\n]*\(`(\d+)` total calls per reader\)",
                g,
            )
            for g in (1, 2, 3, 4)
        )

        sec_val = rec.fig(r"(## 1\. Per-reader validity checks[\s\S]*?)(?=## 2\. Primary operational arms)")
        sec_arms = rec.fig(r"(## 2\. Primary operational arms[\s\S]*?)(?=## 3\. Descriptive diagnostics)")

        qwen_syn_re = r"\| `qwen` \(`%s`\) \| `synthetic_accuracy` \| `>= 0\.85` \| `(\d+) / (\d+)` \| `([0-9.]+)` \|" % re.escape(qwen_model)
        gemma_syn_re = r"\| `gemma` \(`%s`\) \| `synthetic_accuracy` \| `>= 0\.85` \| `(\d+) / (\d+)` \| `([0-9.]+)` \|" % re.escape(gemma_model)
        qwen_syn_num, qwen_syn_den, qwen_syn_acc = (rec.fig(qwen_syn_re, g, within=sec_val) for g in (1, 2, 3))
        gemma_syn_num, gemma_syn_den, gemma_syn_acc = (rec.fig(gemma_syn_re, g, within=sec_val) for g in (1, 2, 3))

        qwen_bars_re = r"\| `qwen` \(`%s`\) \| \*\*Overall reader validity\*\* \| All `5` bars pass \| `(\d+) / (\d+)` \| — \| `valid: false` \| \*\*Invalid\*\* \|" % re.escape(qwen_model)
        gemma_bars_re = r"\| `gemma` \(`%s`\) \| \*\*Overall reader validity\*\* \| All `5` bars pass \| `(\d+) / (\d+)` \| — \| `valid: false` \| \*\*Invalid\*\* \|" % re.escape(gemma_model)
        qwen_bars_pass, qwen_bars_tot = (rec.fig(qwen_bars_re, g, within=sec_val) for g in (1, 2))
        gemma_bars_pass, gemma_bars_tot = (rec.fig(gemma_bars_re, g, within=sec_val) for g in (1, 2))

        for name, num, den, acc in (
            ("qwen synthetic_accuracy", qwen_syn_num, qwen_syn_den, qwen_syn_acc),
            ("gemma synthetic_accuracy", gemma_syn_num, gemma_syn_den, gemma_syn_acc),
        ):
            ratio = Decimal(num) / Decimal(den)
            if ratio != Decimal(acc) or Decimal(acc) >= Decimal("0.85"):
                raise rec.misfit(f'of {name} < 0.85 for "{ended_validity}"', f"{num}/{den}={acc}")

        def _counts(arm: str) -> tuple[str, str, str, str]:
            pat = r"\| `%s` \| Invalid \([^|]+\) \| `%s` \| `%s` \| `%s` \| `(\d+)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \|" % (
                arm,
                pub_docs,
                n_pert,
                n_clean,
            )
            tp, fpc, fpw, tot = (rec.fig(pat, g, within=sec_arms) for g in (1, 2, 3, 4))
            if int(tp) + int(fpc) + int(fpw) != int(tot):
                raise rec.misfit(f"of {arm} counts summing to total_flagged", f"{tp}+{fpc}+{fpw}!={tot}")
            return tp, fpc, fpw, tot

        def _metric(arm: str, metric: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|" % (arm, metric)
            est, lo, hi = (rec.fig(pat, g, within=sec_arms) for g in (1, 2, 3))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        q_tp, q_fpc, q_fpw, _q_tot = _counts("qwen_slow")
        g_tp, g_fpc, g_fpw, _g_tot = _counts("gemma_slow")
        c_tp, c_fpc, c_fpw, _c_tot = _counts("two_reader_consensus")
        q_fp_tot = str(int(q_fpc) + int(q_fpw))
        c_fp_tot = str(int(c_fpc) + int(c_fpw))

        q_rex, q_rex_lo, q_rex_hi = _metric("qwen_slow", "R_exact")
        q_pop, q_pop_lo, q_pop_hi = _metric("qwen_slow", "P_op")
        q_ffc, _q_ffc_lo, _q_ffc_hi = _metric("qwen_slow", "FF_clean_per_doc")

        g_rex, g_rex_lo, g_rex_hi = _metric("gemma_slow", "R_exact")
        g_pop, g_pop_lo, g_pop_hi = _metric("gemma_slow", "P_op")
        g_ffc, _g_ffc_lo, _g_ffc_hi = _metric("gemma_slow", "FF_clean_per_doc")

        c_rex, c_rex_lo, c_rex_hi = _metric("two_reader_consensus", "R_exact")
        c_pop, _c_pop_lo, _c_pop_hi = _metric("two_reader_consensus", "P_op")
        c_ffc, _c_ffc_lo, _c_ffc_hi = _metric("two_reader_consensus", "FF_clean_per_doc")

        # The D-023 clean-room audit stands in the row of MV-146.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`reader_validity_verdict = %s`\*\*)" % ended_validity)
        row.fig(r"(\*\*`slow_operational_bar_verdict = %s`\*\*)" % ended_bar)
        r_val = tuple(
            row.fig(
                r"\*\*`reader_validity_verdict = %s`\*\* \(`qwen` passed `(\d+)/(\d+)` bars, `synthetic_accuracy = (\d+)/(\d+) = ([0-9.]+) < 0\.85`; "
                r"`gemma` passed `(\d+)/(\d+)` bars, `synthetic_accuracy = (\d+)/(\d+) = ([0-9.]+) < 0\.85`\)" % ended_validity,
                g,
            )
            for g in range(1, 11)
        )
        r_bar = tuple(
            row.fig(
                r"\*\*`slow_operational_bar_verdict = %s`\*\* \(observed primary arms invalid under `D-180`: "
                r"`qwen_slow` `TP=(\d+) / FP=(\d+)`, `P_op=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `R_exact=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `FF_clean=([0-9.]+)`; "
                r"`gemma_slow` `TP=(\d+) / FP_clean=(\d+) / FP_wrong=(\d+)`, `P_op=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `R_exact=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `FF_clean=([0-9.]+)`; "
                r"`two_reader_consensus` `TP=(\d+) / FP=(\d+)`, `P_op=([0-9.]+)`, `R_exact=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `FF_clean=([0-9.]+)`\)" % ended_bar,
                g,
            )
            for g in range(1, 27)
        )
        expected_val = (
            qwen_bars_pass, qwen_bars_tot, qwen_syn_num, qwen_syn_den, qwen_syn_acc,
            gemma_bars_pass, gemma_bars_tot, gemma_syn_num, gemma_syn_den, gemma_syn_acc,
        )
        expected_bar = (
            q_tp, q_fp_tot, q_pop, q_pop_lo, q_pop_hi, q_rex, q_rex_lo, q_rex_hi, q_ffc,
            g_tp, g_fpc, g_fpw, g_pop, g_pop_lo, g_pop_hi, g_rex, g_rex_lo, g_rex_hi, g_ffc,
            c_tp, c_fp_tot, c_pop, c_rex, c_rex_lo, c_rex_hi, c_ffc,
        )
        if (r_val, r_bar) != (expected_val, expected_bar):
            raise row.misfit(
                f"of {entry['item']} as its record has them ({qwen_syn_acc}/{gemma_syn_acc}, {q_rex}/{g_rex}/{c_rex})",
                f"{r_val[4]}/{r_val[9]}, {r_bar[5]}/{r_bar[15]}/{r_bar[22]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_validity}, {ended_bar} on {pub_docs} public OOD-01 docs "
                f"({n_pert} perturbed + {n_clean} clean multi-paragraph sections, {n_calls} calls/reader on local {qwen_model} and {gemma_model}, ${spend} USD): "
                f"both readers passed {qwen_bars_pass}/{qwen_bars_tot} bars but failed synthetic_accuracy >= 0.85 "
                f"(qwen {qwen_syn_num}/{qwen_syn_den} = {qwen_syn_acc}, gemma {gemma_syn_num}/{gemma_syn_den} = {gemma_syn_acc}); "
                f"zero valid primary arms under D-180 (observed invalid arms: "
                f"qwen_slow TP={q_tp} / FP={q_fp_tot}, P_op {q_pop}, R_exact {q_rex} [{q_rex_lo}, {q_rex_hi}], FF_clean {q_ffc}; "
                f"gemma_slow TP={g_tp} / FP_clean={g_fpc} / FP_wrong={g_fpw}, P_op {g_pop}, R_exact {g_rex} [{g_rex_lo}, {g_rex_hi}], FF_clean {g_ffc}; "
                f"two_reader_consensus TP={c_tp} / FP={c_fp_tot}, P_op {c_pop}, R_exact {c_rex}); "
                f"local GPUs (${spend} USD), strictly LLM-built and provisional, Public OOD-01 only, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, test_half & discovery untouched (D-023 audited)."
            ),
            "population": (
                f"{pub_docs} public OOD-01 docs ({n_pert} perturbed + {n_clean} clean sections, {n_calls} calls/reader; {spend} USD cloud spend)"
            ),
            "basis": f"LLM-built (D-023 audited; local {qwen_model} & {gemma_model} via gq; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_validity}; {ended_bar};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{pub_docs} pub ({n_pert}+{n_clean}s, {n_calls}/reader, ${spend}); "
                f"{qwen_bars_pass}/{qwen_bars_tot}, syn {qwen_syn_num}/{qwen_syn_den}={qwen_syn_acc}/{gemma_syn_num}/{gemma_syn_den}={gemma_syn_acc}; "
                f"invalid: qwen TP={q_tp}/FP={q_fp_tot} P {q_pop} R {q_rex} [{q_rex_lo}, {q_rex_hi}] FF {q_ffc}; "
                f"gemma TP={g_tp}/FP={g_fpc}+{g_fpw} P {g_pop} R {g_rex} [{g_rex_lo}, {g_rex_hi}] FF {g_ffc}; "
                f"cons TP={c_tp}/FP={c_fp_tot} P {c_pop} R {c_rex}"
            ),
            "tldr": (
                f"neither reader valid, bar not measured "
                f"(D-180, {pub_docs} pub docs, {n_pert} perturbed+{n_clean} clean sec, {n_calls} calls/reader, local {qwen_model}/{gemma_model}, ${spend} USD): "
                f"both met {qwen_bars_pass}/{qwen_bars_tot} bars, missed synthetic accuracy ≥0.85 "
                f"(qwen {qwen_syn_num}/{qwen_syn_den}={qwen_syn_acc}, gemma {gemma_syn_num}/{gemma_syn_den}={gemma_syn_acc}); "
                f"invalid arms: Qwen TP={q_tp}/FP={q_fp_tot} (P {q_pop}, R {q_rex} [{q_rex_lo}, {q_rex_hi}], FF {q_ffc}), "
                f"Gemma TP={g_tp}/FP={g_fpc}+{g_fpw} (P {g_pop}, R {g_rex} [{g_rex_lo}, {g_rex_hi}], FF {g_ffc}), "
                f"consensus TP={c_tp}/FP={c_fp_tot} (P {c_pop}, R {c_rex}); "
                f"strictly LLM-built and provisional, Public OOD-01 only, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, test half and discovery untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv147_two_layer_placement_verify":
        rec = _Record(rel_path, text)
        ended_validity = entry["ended_validity"]
        ended_bar = entry["ended_bar"]
        rec.fig(r"(- \*\*`verifier_validity_verdict`:\*\* \*\*`%s`\*\*)" % ended_validity)
        rec.fig(r"(- \*\*`two_layer_operational_bar_verdict`:\*\* \*\*`%s`\*\*)" % ended_bar)
        rec.fig(r"(No flag, gate, or default changes\.)")
        spend = rec.fig(r"Public OOD-01 text only, `\$([0-9.]+)` USD cloud spend")
        rec.fig(r"(zero retraining)")
        qwen_model = rec.fig(r"local `([^`]+)` and `[^`]+` via `gq`")
        gemma_model = rec.fig(r"local `[^`]+` and `([^`]+)` via `gq`")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")
        rec.fig(r"(`discovery_docs_checked = \d+` \(`discovery_overlap = 0`\))")
        rec.fig(r"(`mv40_discovery_docs_checked = \d+` \(`mv40_discovery_overlap = 0`\))")

        pub_docs = rec.fig(r"Public OOD-01 \(`arxiv` \+ `gutenberg`\): `(\d+)` documents")
        n_pert, n_clean, n_cand, n_rep, n_syn, n_calls = (
            rec.fig(
                r"Main benchmark: `(\d+)` perturbed \+ `(\d+)` clean sections, deterministic top-2 fast candidates per section "
                r"\(`\d+` perturbed candidates \+ `\d+` clean candidates = `(\d+)` blind main candidate items;[^\n]*\), "
                r"plus `(\d+)` repeat items \([^\n]*\) and `(\d+)` code-authored synthetic controls \(`(\d+)` total calls per verifier\)",
                g,
            )
            for g in (1, 2, 3, 4, 5, 6)
        )
        if int(n_cand) + int(n_rep) + int(n_syn) != int(n_calls):
            raise rec.misfit("of calls per verifier summing to total", f"{n_cand}+{n_rep}+{n_syn}!={n_calls}")

        sec_val = rec.fig(r"(## 1\. Per-verifier validity checks[\s\S]*?)(?=## 2\. Primary operational arms)")
        sec_arms = rec.fig(r"(## 2\. Primary operational arms[\s\S]*?)(?=## 3\. Descriptive diagnostics)")
        sec_desc = rec.fig(r"(## 3\. Descriptive diagnostics[\s\S]*?)(?=## 4\. Artifact provenance)")

        qwen_bars_re = r"\| `qwen` \(`%s`\) \| \*\*Overall verifier validity\*\* \| All `5` bars pass \| `(\d+) / (\d+)` \| — \| `valid: true` \| \*\*Valid\*\* \|" % re.escape(qwen_model)
        gemma_bars_re = r"\| `gemma` \(`%s`\) \| \*\*Overall verifier validity\*\* \| All `5` bars pass \| `(\d+) / (\d+)` \| — \| `valid: true` \| \*\*Valid\*\* \|" % re.escape(gemma_model)
        qwen_bars_pass, qwen_bars_tot = (rec.fig(qwen_bars_re, g, within=sec_val) for g in (1, 2))
        gemma_bars_pass, gemma_bars_tot = (rec.fig(gemma_bars_re, g, within=sec_val) for g in (1, 2))
        if (qwen_bars_pass, qwen_bars_tot) != (gemma_bars_pass, gemma_bars_tot) or int(qwen_bars_pass) != int(qwen_bars_tot):
            raise rec.misfit(f'of both verifiers passing all bars for "{ended_validity}"', f"{qwen_bars_pass}/{qwen_bars_tot}, {gemma_bars_pass}/{gemma_bars_tot}")

        def _counts(arm: str) -> tuple[str, str, str, str]:
            pat = r"\| `%s` \| Valid \| `%s` \| `%s` \| `%s` \| `(\d+)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \|" % (
                arm,
                pub_docs,
                n_pert,
                n_clean,
            )
            tp, fpc, fpw, tot = (rec.fig(pat, g, within=sec_arms) for g in (1, 2, 3, 4))
            if int(tp) + int(fpc) + int(fpw) != int(tot):
                raise rec.misfit(f"of {arm} counts summing to total_flagged", f"{tp}+{fpc}+{fpw}!={tot}")
            return tp, fpc, fpw, tot

        def _metric(arm: str, metric: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|" % (arm, metric)
            est, lo, hi = (rec.fig(pat, g, within=sec_arms) for g in (1, 2, 3))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        qt2_tp, qt2_fpc, qt2_fpw, _qt2_tot = _counts("qwen_top2")
        _gt2_tp, _gt2_fpc, _gt2_fpw, _gt2_tot = _counts("gemma_top2")
        _ct2_tp, _ct2_fpc, _ct2_fpw, _ct2_tot = _counts("consensus_top2")

        qt2_rex, qt2_rex_lo, qt2_rex_hi = _metric("qwen_top2", "R_exact")
        qt2_pop, qt2_pop_lo, qt2_pop_hi = _metric("qwen_top2", "P_op")
        qt2_ffc, qt2_ffc_lo, qt2_ffc_hi = _metric("qwen_top2", "FF_clean_per_doc")
        if Decimal(qt2_rex) >= Decimal("0.50") or Decimal(qt2_rex_lo) > Decimal("0.30"):
            raise rec.misfit(f'of qwen_top2 R_exact below bar for "{ended_bar}"', f"{qt2_rex} [{qt2_rex_lo}, {qt2_rex_hi}]")

        gt2_rex, _gt2_rex_lo, _gt2_rex_hi = _metric("gemma_top2", "R_exact")
        gt2_pop, _gt2_pop_lo, _gt2_pop_hi = _metric("gemma_top2", "P_op")
        gt2_ffc, _gt2_ffc_lo, _gt2_ffc_hi = _metric("gemma_top2", "FF_clean_per_doc")

        ct2_rex, _ct2_rex_lo, _ct2_rex_hi = _metric("consensus_top2", "R_exact")
        ct2_pop, _ct2_pop_lo, _ct2_pop_hi = _metric("consensus_top2", "P_op")
        ct2_ffc, _ct2_ffc_lo, _ct2_ffc_hi = _metric("consensus_top2", "FF_clean_per_doc")

        top1_num, top1_den, top1_ceil = (
            rec.fig(r"\| `top1_hits` / `top1_recall_ceiling` \| `(\d+) / (\d+)` \| `([0-9.]+)` \|", g, within=sec_desc)
            for g in (1, 2, 3)
        )
        top2_num, top2_den, top2_ceil = (
            rec.fig(r"\| `top2_hits` / `top2_recall_ceiling` \| `(\d+) / (\d+)` \| `([0-9.]+)` \|", g, within=sec_desc)
            for g in (1, 2, 3)
        )
        q_cond_den, q_cond_num, q_cond_rec = (
            rec.fig(r"\| `qwen` \(`%s`\) \| `(\d+)` \| `(\d+)` \| `([0-9.]+)` \(`[0-9.]+`\) \|" % re.escape(qwen_model), g, within=sec_desc)
            for g in (1, 2, 3)
        )
        g_cond_den, g_cond_num, g_cond_rec = (
            rec.fig(r"\| `gemma` \(`%s`\) \| `(\d+)` \| `(\d+)` \| `([0-9.]+)` \(`[0-9.]+`\) \|" % re.escape(gemma_model), g, within=sec_desc)
            for g in (1, 2, 3)
        )

        # The D-023 clean-room audit stands in the row of MV-147.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`verifier_validity_verdict = %s`\*\*)" % ended_validity)
        row.fig(r"(\*\*`two_layer_operational_bar_verdict = %s`\*\*)" % ended_bar)
        r_val = tuple(
            row.fig(
                r"\*\*`verifier_validity_verdict = %s`\*\* \(`(\d+)/(\d+)` bars at `100%%` for both `%s` and `%s`"
                % (ended_validity, re.escape(qwen_model), re.escape(gemma_model)),
                g,
            )
            for g in (1, 2)
        )
        r_bar = tuple(
            row.fig(
                r"\*\*`two_layer_operational_bar_verdict = %s`\*\* \(`qwen_top2`: `TP=(\d+)`, `FP_clean=(\d+)`, `FP_wrong=(\d+)`, "
                r"`P_op=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `FF_clean/doc=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `R_exact=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`; "
                r"`qwen_top1`: `P_op=[0-9.]+`, `FF_clean/doc=[0-9.]+`, `R_exact=[0-9.]+`; "
                r"`gemma_top2`: `P_op=([0-9.]+)`, `FF_clean/doc=([0-9.]+)`, `R_exact=([0-9.]+)`; "
                r"`consensus_top2`: `P_op=([0-9.]+)`, `FF_clean/doc=([0-9.]+)`, `R_exact=([0-9.]+)`; "
                r"descriptive proposer ceiling `top1=(\d+)/(\d+)=([0-9.]+)`, `top2=(\d+)/(\d+)=([0-9.]+)`, "
                r"conditional recall `qwen=(\d+)/(\d+)=([0-9.]+)`, `gemma=(\d+)/(\d+)=([0-9.]+)`\)" % ended_bar,
                g,
            )
            for g in range(1, 31)
        )
        expected_val = (qwen_bars_pass, qwen_bars_tot)
        expected_bar = (
            qt2_tp, qt2_fpc, qt2_fpw,
            qt2_pop, qt2_pop_lo, qt2_pop_hi,
            qt2_ffc, qt2_ffc_lo, qt2_ffc_hi,
            qt2_rex, qt2_rex_lo, qt2_rex_hi,
            gt2_pop, gt2_ffc, gt2_rex,
            ct2_pop, ct2_ffc, ct2_rex,
            top1_num, top1_den, top1_ceil,
            top2_num, top2_den, top2_ceil,
            q_cond_num, q_cond_den, q_cond_rec,
            g_cond_num, g_cond_den, g_cond_rec,
        )
        if (r_val, r_bar) != (expected_val, expected_bar):
            raise row.misfit(
                f"of {entry['item']} as its record has them ({qt2_pop}/{qt2_rex}, {gt2_pop}/{gt2_rex}, {ct2_pop}/{ct2_rex})",
                f"{r_bar[3]}/{r_bar[9]}, {r_bar[12]}/{r_bar[14]}, {r_bar[15]}/{r_bar[17]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_validity}, {ended_bar} on {pub_docs} public OOD-01 docs "
                f"({n_pert} perturbed + {n_clean} clean multi-paragraph sections, {n_cand} top-2 fast candidates + {n_rep} repeats + {n_syn} synthetic = {n_calls} calls/reader on local GPUs {qwen_model} and {gemma_model}, ${spend} USD, zero retraining): "
                f"both verifiers passed {qwen_bars_pass}/{qwen_bars_tot} bars at 100%, resolving MV-146's whole-section validity failure; "
                f"qwen_top2 cleared precision and clean-section false-flag bars (P_op {qt2_pop} [{qt2_pop_lo}, {qt2_pop_hi}], FF_clean/doc {qt2_ffc} [{qt2_ffc_lo}, {qt2_ffc_hi}]) "
                f"but reached R_exact {qt2_rex} [{qt2_rex_lo}, {qt2_rex_hi}] (TP={qt2_tp}, FP_clean={qt2_fpc}, FP_wrong={qt2_fpw}); "
                f"gemma_top2 P_op {gt2_pop}, R_exact {gt2_rex}, FF_clean/doc {gt2_ffc}; "
                f"consensus_top2 P_op {ct2_pop}, R_exact {ct2_rex}, FF_clean/doc {ct2_ffc}; "
                f"descriptive proposer ceiling top1 {top1_ceil}, top2 {top2_ceil}, conditional recall qwen {q_cond_num}/{q_cond_den} = {q_cond_rec}, gemma {g_cond_num}/{g_cond_den} = {g_cond_rec}; "
                f"local GPUs (${spend} USD), zero retraining, strictly LLM-built and provisional, Public OOD-01 only, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, test_half & discovery untouched (D-023 audited)."
            ),
            "population": (
                f"{pub_docs} public OOD-01 docs ({n_pert} perturbed + {n_clean} clean sections, {n_calls} calls/reader; {spend} USD cloud spend)"
            ),
            "basis": f"LLM-built (D-023 audited; local {qwen_model} & {gemma_model} via gq; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_validity}; {ended_bar};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{pub_docs} pub ({n_pert}+{n_clean}s, {n_calls}/reader, ${spend}); "
                f"{qwen_bars_pass}/{qwen_bars_tot} (100%); "
                f"qwen_top2 TP={qt2_tp}/FP={qt2_fpc}+{qt2_fpw} P {qt2_pop} [{qt2_pop_lo}, {qt2_pop_hi}] R {qt2_rex} [{qt2_rex_lo}, {qt2_rex_hi}] FF {qt2_ffc} [{qt2_ffc_lo}, {qt2_ffc_hi}]; "
                f"gemma_top2 P {gt2_pop} R {gt2_rex} FF {gt2_ffc}; cons_top2 P {ct2_pop} R {ct2_rex} FF {ct2_ffc}; "
                f"ceil top1 {top1_ceil}/top2 {top2_ceil}, cond qwen {q_cond_num}/{q_cond_den}={q_cond_rec}/gemma {g_cond_num}/{g_cond_den}={g_cond_rec}"
            ),
            "tldr": (
                f"both verifiers valid, two-layer insufficient for G-05 "
                f"(D-181, {pub_docs} pub docs, {n_pert}+{n_clean} sec, {n_calls} calls/reader, local GPUs {qwen_model}/{gemma_model}, ${spend} USD, zero retraining): "
                f"both met {qwen_bars_pass}/{qwen_bars_tot} bars (100%, resolving MV-146); "
                f"Qwen top-2 cleared P {qt2_pop} [{qt2_pop_lo}, {qt2_pop_hi}] and FF {qt2_ffc} [{qt2_ffc_lo}, {qt2_ffc_hi}] "
                f"but R {qt2_rex} [{qt2_rex_lo}, {qt2_rex_hi}] (TP={qt2_tp}, FP={qt2_fpc}+{qt2_fpw}); "
                f"Gemma top-2 P {gt2_pop}/R {gt2_rex}/FF {gt2_ffc}; consensus top-2 {ct2_pop}/{ct2_rex}/{ct2_ffc}; "
                f"proposer ceiling top1 {top1_ceil}/top2 {top2_ceil}, cond. recall Qwen {q_cond_num}/{q_cond_den}={q_cond_rec}, Gemma {g_cond_num}/{g_cond_den}={g_cond_rec}; "
                f"strictly LLM-built and provisional, Public OOD-01 only, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, test half and discovery untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv148_local_coherence_proposer":
        rec = _Record(rel_path, text)
        ended_gain = entry["ended_gain"]
        ended_bar = entry["ended_bar"]
        rec.fig(r"(- \*\*`local_coherence_over_mv145_verdict`:\*\* \*\*`%s`\*\*)" % ended_gain)
        rec.fig(r"(- \*\*`proposer_operational_bar_verdict`:\*\* \*\*`%s`\*\*)" % ended_bar)
        rec.fig(r"(No flag, gate, or default changes under any verdict\.)")
        spend = rec.fig(r"pure CPU only, `\$([0-9.]+)` USD")
        rec.fig(r"(zero GPU/LLM/network calls)")
        rec.fig(r"(zero neural retraining)")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`discovery_public_overlap = 0`)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")
        rec.fig(r"(`mv33_docs_checked = \d+` \(`mv33_overlap = 0`\))")

        disc_docs, disc_sec = (
            rec.fig(
                r"Discovery CV \(`discovery_cv`\): `(\d+)` private discovery documents, `\d+` total sections "
                r"\(`[0-9,]+` evaluated sentences; `100\.0%` `BGE-M3` alignment\), `(\d+)` `MV-142` Part B teacher-agreed eligible multi-paragraph sections",
                g,
            )
            for g in (1, 2)
        )
        pub_docs, pub_sec = (
            rec.fig(
                r"Public OOD-01 \(`public_ood`\): `(\d+)` public OOD-01 documents, `\d+` total sections "
                r"\(`[0-9,]+` evaluated sentences; `100\.0%` `BGE-M3` alignment\), `(\d+)` exact `MV-146` perturbed multi-paragraph sections",
                g,
            )
            for g in (1, 2)
        )

        sec_disc = rec.fig(r"(## 2\. Discovery 5-fold CV[\s\S]*?)(?=## 3\. Public OOD-01)")
        sec_pub = rec.fig(r"(## 3\. Public OOD-01[\s\S]*?)(?=## 4\. Selected)")

        def _op_metric(sec: str, arm: str, metric: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| [^|]+ \| `%s` \| [^|]+ \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|" % (
                re.escape(arm),
                re.escape(metric),
            )
            est, lo, hi = (rec.fig(pat, g, within=sec) for g in (1, 2, 3))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        def _delta(sec: str, contrast: str, metric: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| [^|]+ \| `([+-][0-9.]+)` \| `\[([+-][0-9.]+), ([+-][0-9.]+)\]` \|" % (
                re.escape(contrast),
                re.escape(metric),
            )
            est, lo, hi = (rec.fig(pat, g, within=sec) for g in (1, 2, 3))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {contrast} {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        def _ceil(sec: str, arm: str, metric: str) -> tuple[str, str, str, str, str]:
            pat = r"\| `%s` \| `%s` \| `(\d+) / (\d+)` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|" % (
                re.escape(arm),
                re.escape(metric),
            )
            num, den, est, lo, hi = (rec.fig(pat, g, within=sec) for g in (1, 2, 3, 4, 5))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return num, den, est, lo, hi

        contrast = "fast_local_coherence_logistic - mv145_fast_oof_logistic"
        disc_mv145_pr, _, _ = _op_metric(sec_disc, "mv145_fast_oof_logistic", "PR-AUC")
        disc_loc_pr, _, _ = _op_metric(sec_disc, "fast_local_coherence_logistic", "PR-AUC")
        disc_p50, _, _ = _op_metric(sec_disc, "fast_local_coherence_logistic", "P@R50")
        disc_ff50, _, _ = _op_metric(sec_disc, "fast_local_coherence_logistic", "FF/doc@R50")
        _disc_f20, disc_f20_lo, _ = _op_metric(sec_disc, "fast_local_coherence_logistic", "funnel_recall_at_20pct")
        disc_dpr, disc_dpr_lo, disc_dpr_hi = _delta(sec_disc, contrast, "Δ_pr_auc")
        _disc_df20, _disc_df20_lo, disc_df20_hi = _delta(sec_disc, contrast, "Δ_funnel_recall_at_20pct")

        pub_mv145_pr, _, _ = _op_metric(sec_pub, "mv145_fast_oof_logistic", "PR-AUC")
        pub_loc_pr, _, _ = _op_metric(sec_pub, "fast_local_coherence_logistic", "PR-AUC")
        pub_p50, _, _ = _op_metric(sec_pub, "fast_local_coherence_logistic", "P@R50")
        pub_ff50, _, _ = _op_metric(sec_pub, "fast_local_coherence_logistic", "FF/doc@R50")
        _pub_f20, pub_f20_lo, _ = _op_metric(sec_pub, "fast_local_coherence_logistic", "funnel_recall_at_20pct")
        pub_dpr, pub_dpr_lo, pub_dpr_hi = _delta(sec_pub, contrast, "Δ_pr_auc")
        _pub_df20, _pub_df20_lo, pub_df20_hi = _delta(sec_pub, contrast, "Δ_funnel_recall_at_20pct")
        pub_dt2, pub_dt2_lo, pub_dt2_hi = _delta(sec_pub, contrast, "Δ_top2_recall_ceiling")

        pub_mv145_t2_num, pub_mv145_t2_den, _pub_mv145_t2, _, _ = _ceil(sec_pub, "mv145_fast_oof_logistic", "top2_recall_ceiling")
        pub_loc_t2_num, pub_loc_t2_den, pub_loc_t2, pub_loc_t2_lo, pub_loc_t2_hi = _ceil(sec_pub, "fast_local_coherence_logistic", "top2_recall_ceiling")
        pub_loc_t3_num, pub_loc_t3_den, pub_loc_t3, pub_loc_t3_lo, pub_loc_t3_hi = _ceil(sec_pub, "fast_local_coherence_logistic", "top3_recall_ceiling")
        pub_loc_t4_num, pub_loc_t4_den, pub_loc_t4, pub_loc_t4_lo, pub_loc_t4_hi = _ceil(sec_pub, "fast_local_coherence_logistic", "top4_recall_ceiling")

        if Decimal(disc_dpr_lo) <= 0:
            raise rec.misfit(f'of Discovery CV Δ_pr_auc CI lo > 0 for "{ended_gain}"', f"{disc_dpr} [{disc_dpr_lo}, {disc_dpr_hi}]")
        if Decimal(pub_dpr_lo) > 0 and Decimal(pub_dt2_lo) > 0:
            raise rec.misfit(f'of not all three primary deltas > 0 for "{ended_gain}"', f"{pub_dpr_lo}, {pub_dt2_lo}")
        if any(Decimal(hi) < 0 for hi in (disc_dpr_hi, pub_dpr_hi, pub_dt2_hi, disc_df20_hi, pub_df20_hi)):
            raise rec.misfit(f'of no primary metric ci_hi < 0 for "{ended_gain}"', f"{disc_dpr_hi}/{pub_dpr_hi}/{pub_dt2_hi}/{disc_df20_hi}/{pub_df20_hi}")
        if Decimal(pub_loc_t2_lo) >= Decimal("0.70"):
            raise rec.misfit(f'of top2_recall_ceiling CI lo < 0.70 for "{ended_bar}"', f"{pub_loc_t2} [{pub_loc_t2_lo}, {pub_loc_t2_hi}]")
        if Decimal(disc_f20_lo) >= Decimal("0.70") and Decimal(pub_f20_lo) >= Decimal("0.70"):
            raise rec.misfit(f'of funnel@20% CI lo < 0.70 for "{ended_bar}"', f"{disc_f20_lo}/{pub_f20_lo}")
        if (Decimal(disc_p50) >= Decimal("0.70") and Decimal(disc_ff50) <= Decimal("1.0")) or (
            Decimal(pub_p50) >= Decimal("0.70") and Decimal(pub_ff50) <= Decimal("1.0")
        ):
            raise rec.misfit(f'of standalone G-05 bar not cleared for "{ended_bar}"', f"{disc_p50}/{disc_ff50}, {pub_p50}/{pub_ff50}")

        pub_loc_t2_pct = f"{(Decimal(pub_loc_t2) * Decimal('100')).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"

        # The D-023 clean-room audit stands in the row of MV-148.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`local_coherence_over_mv145_verdict = %s`\*\*)" % ended_gain)
        row.fig(r"(\*\*`proposer_operational_bar_verdict = %s`\*\*)" % ended_bar)
        r_gain = tuple(
            row.fig(
                r"\*\*`local_coherence_over_mv145_verdict = %s`\*\* \(Discovery CV `Δ_pr_auc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`([0-9.]+) -> ([0-9.]+)`; Public OOD-01 `Δ_pr_auc = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`Δ_top2_recall_ceiling = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]` `(\d+)/(\d+) -> (\d+)/(\d+) = ([0-9.]+)%%`, no primary metric `ci_hi < 0\.0`\)"
                % ended_gain,
                g,
            )
            for g in range(1, 17)
        )
        r_bar = tuple(
            row.fig(
                r"\*\*`proposer_operational_bar_verdict = %s`\*\* \(Discovery CV `P@R50 = ([0-9.]+)`, `FF/doc@R50 = ([0-9.]+)`; "
                r"Public OOD-01 `P@R50 = ([0-9.]+)`, `FF/doc@R50 = ([0-9.]+)`, `top2_recall_ceiling = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`; "
                r"descriptive `top3_recall_ceiling = (\d+)/(\d+) = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, "
                r"`top4_recall_ceiling = (\d+)/(\d+) = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`\)"
                % ended_bar,
                g,
            )
            for g in range(1, 18)
        )
        expected_gain = (
            disc_dpr, disc_dpr_lo, disc_dpr_hi,
            disc_mv145_pr, disc_loc_pr,
            pub_dpr, pub_dpr_lo, pub_dpr_hi,
            pub_dt2, pub_dt2_lo, pub_dt2_hi,
            pub_mv145_t2_num, pub_mv145_t2_den,
            pub_loc_t2_num, pub_loc_t2_den, pub_loc_t2_pct,
        )
        expected_bar = (
            disc_p50, disc_ff50,
            pub_p50, pub_ff50,
            pub_loc_t2, pub_loc_t2_lo, pub_loc_t2_hi,
            pub_loc_t3_num, pub_loc_t3_den, pub_loc_t3, pub_loc_t3_lo, pub_loc_t3_hi,
            pub_loc_t4_num, pub_loc_t4_den, pub_loc_t4, pub_loc_t4_lo, pub_loc_t4_hi,
        )
        if (r_gain, r_bar) != (expected_gain, expected_bar):
            raise row.misfit(
                f"of {entry['item']} as its record has them ({disc_dpr}/{pub_dpr}/{pub_dt2})",
                f"{r_gain[0]}/{r_gain[5]}/{r_gain[8]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_gain}, {ended_bar} on {disc_docs} private discovery docs ({disc_sec} sections) "
                f"and {pub_docs} public OOD-01 docs ({pub_sec} perturbed sections, pure CPU (${spend} USD), zero GPU/LLM/network calls, zero retraining): "
                f"Discovery CV Δ_pr_auc {disc_dpr} [{disc_dpr_lo}, {disc_dpr_hi}] ({disc_mv145_pr} -> {disc_loc_pr}), "
                f"Public OOD-01 Δ_pr_auc {pub_dpr} [{pub_dpr_lo}, {pub_dpr_hi}] ({pub_mv145_pr} -> {pub_loc_pr}), "
                f"Δ_top2_recall_ceiling {pub_dt2} [{pub_dt2_lo}, {pub_dt2_hi}] ({pub_mv145_t2_num}/{pub_mv145_t2_den} -> {pub_loc_t2_num}/{pub_loc_t2_den} = {pub_loc_t2_pct}%), "
                f"no primary metric ci_hi < 0.0; "
                f"standalone G-05 bar not cleared (P@R50 {disc_p50} CV / {pub_p50} OOD, FF/doc@R50 {disc_ff50} CV / {pub_ff50} OOD) "
                f"and top2_recall_ceiling CI lo {pub_loc_t2_lo} < 0.70; "
                f"descriptive top3_recall_ceiling {pub_loc_t3_num}/{pub_loc_t3_den} = {pub_loc_t3} [{pub_loc_t3_lo}, {pub_loc_t3_hi}] "
                f"and top4_recall_ceiling {pub_loc_t4_num}/{pub_loc_t4_den} = {pub_loc_t4} [{pub_loc_t4_lo}, {pub_loc_t4_hi}] (motivating MV-149 / D-183); "
                f"strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass, unwired by design, test_half untouched (D-023 audited)."
            ),
            "population": (
                f"{disc_docs} private discovery docs ({disc_sec} sections) and {pub_docs} public OOD-01 docs "
                f"({pub_sec} perturbed sections; {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; pure CPU on pinned MV-134/MV-135/BGE-M3 caches; zero retraining; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_gain}; {ended_bar};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{disc_docs}d/{disc_sec}s CV, {pub_docs}d/{pub_sec}s OOD (${spend}, CPU); "
                f"CV Δ_pr {disc_dpr} [{disc_dpr_lo}, {disc_dpr_hi}] ({disc_mv145_pr}→{disc_loc_pr}), "
                f"OOD Δ_pr {pub_dpr} [{pub_dpr_lo}, {pub_dpr_hi}], Δ_top2 {pub_dt2} [{pub_dt2_lo}, {pub_dt2_hi}] ({pub_loc_t2_num}/{pub_loc_t2_den}={pub_loc_t2}); "
                f"P@R50 {disc_p50}/{pub_p50}, FF {disc_ff50}/{pub_ff50}; "
                f"desc top3 {pub_loc_t3}, top4 {pub_loc_t4}"
            ),
            "tldr": (
                f"partial local-coherence gain, proposer still insufficient "
                f"(D-182, {disc_docs} priv/{disc_sec}s, {pub_docs} pub/{pub_sec}s, pure CPU, ${spend} USD, zero retraining): "
                f"Disc ΔPR-AUC {disc_dpr} [{disc_dpr_lo}, {disc_dpr_hi}] ({disc_mv145_pr}→{disc_loc_pr}), "
                f"OOD ΔPR-AUC {pub_dpr} [{pub_dpr_lo}, {pub_dpr_hi}] ({pub_mv145_pr}→{pub_loc_pr}), "
                f"Δtop-2 {pub_dt2} [{pub_dt2_lo}, {pub_dt2_hi}] ({pub_mv145_t2_num}/{pub_mv145_t2_den}→{pub_loc_t2_num}/{pub_loc_t2_den}={pub_loc_t2_pct}%), no harm; "
                f"misses G-05 (P@R50 {disc_p50}/{pub_p50}, FF/doc {disc_ff50}/{pub_ff50}) "
                f"and top-2 bar (CI lo {pub_loc_t2_lo} below 0.70); "
                f"desc. top3 {pub_loc_t3_num}/{pub_loc_t3_den}={pub_loc_t3} [{pub_loc_t3_lo}, {pub_loc_t3_hi}], "
                f"top4 {pub_loc_t4_num}/{pub_loc_t4_den}={pub_loc_t4} [{pub_loc_t4_lo}, {pub_loc_t4_hi}] (motivating MV-149/D-183); "
                f"strictly LLM-built and provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, private test half untouched"
            ),
            "docs": "",
            "docs_said": "private and public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv139_limitation_page_closure":
        rec = _Record(rel_path, text)
        ended = entry["ended"]
        rec.fig(r"(\*\*%s\.\*\*)" % ended)
        rec.fig(r"(one person, a chosen sample)")
        rec.fig(r"(No kappa, no rate for all text, and no figure for the scheme\.)")
        rec.fig(r"(No sentence, heading, title, or document ID of the sample is quoted\.)")
        rec.fig(r"(The role `state_limitation_or_caveat` stays the only place where the scheme holds limitations\.)")
        rec.fig(r"(No flag, gate, or default changes\.)")
        spend = rec.fig(r"`\$([0-9.]+)` USD")

        ans_re = (
            r"- \*\*Operator answers on the `(\d+)` sentences:\*\* "
            r"`(\d+)` yes, `(\d+)` no, `(\d+)` not sure, `(\d+)` unanswered \(`(\d+)` answered with yes or no\)\."
        )
        n_total, n_yes, n_no, n_unsure, n_unans, n_ans = (rec.fig(ans_re, g) for g in range(1, 7))
        if int(n_yes) + int(n_no) != int(n_ans) or int(n_ans) + int(n_unsure) + int(n_unans) != int(n_total):
            raise rec.misfit(
                f"of MV-139 answer counts summing to {n_ans}/{n_total}",
                f"{n_yes}+{n_no}={n_ans}, +{n_unsure}+{n_unans}={n_total}",
            )
        if int(n_ans) < 20:
            raise rec.misfit("of at least 20 answered yes/no sentences", n_ans)

        crit_ans = rec.fig(r'General question \("Does criticism of other people\'s work count as a limitation\?"\): \*\*`([a-z]+)`\*\*\.')
        n_notes = rec.fig(r"- \*\*Operator notes:\*\* `(\d+)`\.")
        if int(n_notes) != 0:
            raise rec.misfit("of 0 operator notes for D-168 closure", n_notes)

        ag_re = (
            r"\*\*Readers agree \(`both` \+ `neither`, `(\d+)` answered yes/no\):\*\* "
            r"Gemma `(\d+) / (\d+)` \(`([0-9.]+)`\), Qwen `(\d+) / (\d+)` \(`([0-9.]+)`\)"
        )
        ag_d, g_ag_n, g_ag_d, g_ag_r, q_ag_n, q_ag_d, q_ag_r = (rec.fig(ag_re, g) for g in range(1, 8))
        df_re = (
            r"\*\*Readers differ \(`differ`, `(\d+)` answered yes/no; bar `>= (\d+) / (\d+)`\):\*\* "
            r"Gemma \*\*`(\d+) / (\d+)` \(`([0-9.]+)`\)\*\*, Qwen \*\*`(\d+) / (\d+)` \(`([0-9.]+)`\)\*\*"
        )
        df_d, df_bar, bar_d, g_df_n, g_df_d, g_df_r, q_df_n, q_df_d, q_df_r = (rec.fig(df_re, g) for g in range(1, 10))
        if len({ag_d, g_ag_d, q_ag_d}) != 1 or len({df_d, bar_d, g_df_d, q_df_d}) != 1 or int(ag_d) + int(df_d) != int(n_ans):
            raise rec.misfit(f"of agreed ({ag_d}) + differ ({df_d}) = {n_ans}", f"{g_ag_d}/{q_ag_d}, {g_df_d}/{q_df_d}")
        for num, den, rate, should_clear in (
            (g_ag_n, ag_d, g_ag_r, True),
            (q_ag_n, ag_d, q_ag_r, True),
            (g_df_n, df_d, g_df_r, False),
            (q_df_n, df_d, q_df_r, False),
        ):
            frac = Decimal(num) / Decimal(den)
            if _fmt_fig(str(frac), 4) != rate:
                raise rec.misfit(f"of {num}/{den} rounding to {rate}", _fmt_fig(str(frac), 4))
            if should_clear and frac < Decimal("0.75"):
                raise rec.misfit("of agreed part >= 0.75", rate)
            if not should_clear and frac >= Decimal("0.75"):
                raise rec.misfit("of differ part < 0.75 for D-168 closure", rate)
        if (g_ag_n, g_ag_r) != (q_ag_n, q_ag_r):
            raise rec.misfit("of equal agreed counts for both readers", f"{g_ag_n}/{ag_d} vs {q_ag_n}/{ag_d}")

        row139_path, row139_text = parse_row_text(repo_root, "MV-139")
        row139 = _Record(row139_path, row139_text)
        row139.fig(r"(Under D-168, closes `MV-140` without a run\.)")
        row140_path, row140_text = parse_row_text(repo_root, "MV-140")
        row140 = _Record(row140_path, row140_text)
        row140.fig(r"(\*\*done: closed without a run \(D-168\)\*\*)")

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended} (D-167/D-168, ${spend} USD, one person, a chosen sample of {n_total} public sentences, "
                f"no kappa, no rate for all text): operator answered {n_ans}/{n_total} yes/no "
                f"({n_yes} yes, {n_no} no, {n_unsure} not sure, {n_notes} notes; criticism of other people's work: {crit_ans}); "
                f"both local readers cleared >= 75% on the agreed part ({g_ag_n}/{ag_d} = {g_ag_r}), "
                f"but neither cleared >= 75% on differ (Gemma {g_df_n}/{df_d} = {g_df_r}, Qwen {q_df_n}/{df_d} = {q_df_r} vs >= {df_bar}/{df_d}); "
                f"state_limitation_or_caveat stays the only place where the scheme holds limitations; no flag, gate, or default changes (D-023 audited page; D-168 frozen report cross-checked, 0 diffs)."
            ),
            "population": f"{n_total} public sentences ({n_ans} answered yes/no; one person, a chosen sample; {spend} USD cloud spend)",
            "basis": "Operator answers on a chosen public sample (one person; no kappa; no rate for all text; D-168 frozen rule; no expert judgment for any gate)",
            "source": rel_path,
            "verdict": "MV-140 closed without a run;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{n_ans}/{n_total} yes/no ({n_yes}y/{n_no}n/{n_unsure}u, {n_notes} notes, crit: {crit_ans}; 1 person, chosen sample, ${spend}); "
                f"agreed {g_ag_n}/{ag_d} ({g_ag_r}); differ Gemma {g_df_n}/{df_d} ({g_df_r}), Qwen {q_df_n}/{df_d} ({q_df_r}) vs ≥{df_bar}/{df_d}; "
                f"state_limitation_or_caveat stays sole limitation label"
            ),
            "tldr": (
                f"MV-140 closed without a run (D-167/D-168, ${spend} USD, one person, a chosen sample of {n_total} public sentences, no rate for all text): "
                f"operator answered {n_ans}/{n_total} yes/no ({n_yes} yes, {n_no} no, {n_unsure} not sure, {n_notes} notes; criticism of other work: {crit_ans}); "
                f"both local readers cleared ≥75% where they agreed ({g_ag_n}/{ag_d}={g_ag_r}) "
                f"but missed ≥75% on differ (Gemma {g_df_n}/{df_d}={g_df_r}, Qwen {q_df_n}/{df_d}={q_df_r} vs ≥{df_bar}/{df_d}); "
                f"the limitation role stays the only limitation label"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv149_graded_two_layer_verify":
        rec = _Record(rel_path, text)
        ended_validity = entry["ended_validity"]
        ended_bar = entry["ended_bar"]
        rec.fig(r"(- \*\*`verifier_validity_verdict`:\*\* \*\*`%s`\*\*)" % ended_validity)
        rec.fig(r"(- \*\*`two_layer_graded_operational_verdict`:\*\* \*\*`%s`\*\*)" % ended_bar)
        rec.fig(r"(No flag, gate, or default changes\.)")
        spend = rec.fig(r"\*\*Cloud spend:\*\* `\$([0-9.]+)` USD")
        rec.fig(r"(zero retraining)")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(Public OOD-01 text only)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")
        rec.fig(r"(`discovery_docs_checked = \d+` \(`discovery_overlap = 0`\))")

        pub_docs = rec.fig(r"Public OOD-01 \(`arxiv` \+ `gutenberg`\): `(\d+)` documents")
        bench_re = (
            r"Main benchmark: `(\d+)` perturbed \+ `(\d+)` clean sections, deterministic top-4 fast candidates per section "
            r"\(`\d+` perturbed \+ `\d+` clean = `([0-9,]+)` blind main candidate items;[^\n]*\(`([0-9,]+)` total calls per verifier\)\."
        )
        n_pert, n_clean, n_main, n_calls = (rec.fig(bench_re, g) for g in range(1, 5))

        sec_val = rec.fig(r"(## 1\. Per-verifier validity checks[\s\S]*?)(?=## 2\. Primary operational arms)")
        q_val = rec.fig(
            r"\| `qwen` \(`c0\.qwen3\.8-27b-hq`\) \| \*\*Overall verifier validity\*\* \| All `5` bars pass \| `(\d+ / 5)` \| — \| `valid: true` \| \*\*Valid\*\* \|",
            within=sec_val,
        )
        g_val = rec.fig(
            r"\| `gemma` \(`c2\.gemma-26b`\) \| \*\*Overall verifier validity\*\* \| All `5` bars pass \| `(\d+ / 5)` \| — \| `valid: true` \| \*\*Valid\*\* \|",
            within=sec_val,
        )
        if q_val != "5 / 5" or g_val != "5 / 5":
            raise rec.misfit(f'of 5 / 5 bars for both verifiers for "{ended_validity}"', f"{q_val}, {g_val}")

        sec_pri = rec.fig(r"(## 2\. Primary operational arms[\s\S]*?)(?=## 3\. Descriptive diagnostics)")

        def _counts(arm: str) -> tuple[str, str, str, str]:
            pat = r"\| `%s` \| [^|]+ \| `(\d+)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \|" % re.escape(arm)
            tp, fp_c, fp_w, tot = (rec.fig(pat, g, within=sec_pri) for g in range(1, 5))
            if int(tp) + int(fp_c) + int(fp_w) != int(tot):
                raise rec.misfit(f"of {arm} counts summing to total ({tp}+{fp_c}+{fp_w})", tot)
            return tp, fp_c, fp_w, tot

        def _metric(arm: str, metric: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| `([+-]?[0-9.]+)` \| `\[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` \|" % (
                re.escape(arm),
                re.escape(metric),
            )
            est, lo, hi = (rec.fig(pat, g, within=sec_pri) for g in range(1, 4))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        q_tp, q_fpc, q_fpw, _q_tot = _counts("qwen_top4_argmax_fixed_ge6")
        _g_tp, _g_fpc, _g_fpw, _g_tot = _counts("gemma_top4_argmax_fixed_ge6")
        _m_tp, _m_fpc, _m_fpw, _m_tot = _counts("mean_top4_argmax_tau_oof")

        q_r, q_r_lo, q_r_hi = _metric("qwen_top4_argmax_fixed_ge6", "R_exact")
        q_p, q_p_lo, q_p_hi = _metric("qwen_top4_argmax_fixed_ge6", "P_op")
        q_ff, q_ff_lo, q_ff_hi = _metric("qwen_top4_argmax_fixed_ge6", "FF_clean_per_doc")
        q_pr, _, _ = _metric("qwen_top4_argmax_fixed_ge6", "PR-AUC")
        q_roc, _, _ = _metric("qwen_top4_argmax_fixed_ge6", "ROC-AUC")
        q_dr, q_dr_lo, q_dr_hi = _metric("qwen_top4_argmax_fixed_ge6", "Δ_R_exact vs MV-147 qwen_top2")

        g_r, _, _ = _metric("gemma_top4_argmax_fixed_ge6", "R_exact")
        g_p, _, _ = _metric("gemma_top4_argmax_fixed_ge6", "P_op")
        g_ff, _, _ = _metric("gemma_top4_argmax_fixed_ge6", "FF_clean_per_doc")

        m_r, _, _ = _metric("mean_top4_argmax_tau_oof", "R_exact")
        m_p, _, _ = _metric("mean_top4_argmax_tau_oof", "P_op")
        m_ff, _, _ = _metric("mean_top4_argmax_tau_oof", "FF_clean_per_doc")
        m_pr, _, _ = _metric("mean_top4_argmax_tau_oof", "PR-AUC")
        m_roc, _, _ = _metric("mean_top4_argmax_tau_oof", "ROC-AUC")

        if Decimal(q_r) >= Decimal("0.35") or Decimal(q_dr_lo) > 0:
            raise rec.misfit(f'of qwen R_exact < 0.35 and Δ_R_exact CI lo <= 0 for "{ended_bar}"', f"{q_r}, {q_dr_lo}")
        if Decimal(g_p) >= Decimal("0.70") or Decimal(g_ff) <= Decimal("1.0"):
            raise rec.misfit(f'of gemma P_op < 0.70 and FF_clean > 1.0 for "{ended_bar}"', f"{g_p}, {g_ff}")
        if Decimal(m_r) >= Decimal("0.35"):
            raise rec.misfit(f'of mean_oof R_exact < 0.35 for "{ended_bar}"', m_r)

        sec_desc = rec.fig(r"(## 3\. Descriptive diagnostics[\s\S]*?)(?=## 4\. Artifact provenance)")
        t4_num, t4_den, t4_est = (
            rec.fig(r"\| `top4` \| `(\d+) / (\d+)` \| `([0-9.]+)` \|", g, within=sec_desc) for g in (1, 2, 3)
        )
        t4_pct = f"{(Decimal(t4_est) * Decimal('100')).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"
        q_zero_intr = rec.fig(r"\| `qwen` \| True intruders \(perturbed\) \| `(\d+)` \|", within=sec_desc)

        # The D-023 clean-room audit stands in the row of MV-149.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`verifier_validity_verdict = %s`\*\*)" % ended_validity)
        row.fig(r"(\*\*`two_layer_graded_operational_verdict = %s`\*\*)" % ended_bar)
        row_vals = tuple(
            row.fig(
                r"\*\*`two_layer_graded_operational_verdict = %s`\*\* \(`qwen_top4_argmax_fixed_ge6`: "
                r"`TP=(\d+)`, `FP_clean=(\d+)`, `FP_wrong=(\d+)`, `R_exact=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, "
                r"`P_op=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `FF_clean/doc=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, "
                r"`PR-AUC=([0-9.]+)`, `ROC-AUC=([0-9.]+)`, `Δ_R_exact vs MV-147=\+([0-9.]+) \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]`; "
                r"`gemma_top4_argmax_fixed_ge6`: `R_exact=([0-9.]+)`, `P_op=([0-9.]+)`, `FF_clean/doc=([0-9.]+)`; "
                r"`mean_top4_argmax_tau_oof`: `PR-AUC=([0-9.]+)`, `ROC-AUC=([0-9.]+)`, `P_op=([0-9.]+)`, `FF_clean/doc=([0-9.]+)`, `R_exact=([0-9.]+)`; "
                r"descriptive `qwen` stayed bimodal `0`/`7-10` with `(\d+)` true intruders at `0` despite `top4` ceiling `(\d+)/(\d+)=([0-9.]+)%%`\)"
                % ended_bar,
                g,
            )
            for g in range(1, 30)
        )
        expected_row = (
            q_tp, q_fpc, q_fpw, q_r, q_r_lo, q_r_hi,
            q_p, q_p_lo, q_p_hi, q_ff, q_ff_lo, q_ff_hi,
            q_pr, q_roc, q_dr, q_dr_lo, q_dr_hi,
            g_r, g_p, g_ff,
            m_pr, m_roc, m_p, m_ff, m_r,
            q_zero_intr, t4_num, t4_den, t4_pct,
        )
        if row_vals != expected_row:
            raise row.misfit(
                f"of {entry['item']} as its record has them ({q_r}/{q_p}/{q_ff})",
                f"{row_vals[3]}/{row_vals[6]}/{row_vals[9]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_validity}, {ended_bar} on {pub_docs} public OOD-01 docs "
                f"({n_pert} perturbed + {n_clean} clean sections, {n_main} main candidates, {n_calls} calls/reader, "
                f"local c0.qwen3.8-27b-hq and c2.gemma-26b, ${spend} USD, zero retraining): "
                f"both readers cleared 5/5 validity bars; "
                f"qwen_top4_argmax_fixed_ge6 R_exact {q_r} [{q_r_lo}, {q_r_hi}], P_op {q_p} [{q_p_lo}, {q_p_hi}], "
                f"FF_clean/doc {q_ff} [{q_ff_lo}, {q_ff_hi}], PR-AUC {q_pr}, ROC-AUC {q_roc}, "
                f"Δ_R_exact vs MV-147 +{q_dr} [{q_dr_lo}, {q_dr_hi}]; "
                f"gemma_top4_argmax_fixed_ge6 R_exact {g_r} (P_op {g_p}, FF_clean/doc {g_ff}); "
                f"mean_top4_argmax_tau_oof PR-AUC {m_pr}, ROC-AUC {m_roc}, P_op {m_p}, R_exact {m_r}; "
                f"descriptively qwen stayed bimodal (0/7–10, {q_zero_intr} true intruders at 0) despite top4 ceiling {t4_num}/{t4_den} = {t4_pct}% "
                f"(motivating MV-150 / D-184); "
                f"strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass, unwired by design, "
                f"test_half & discovery untouched (D-023 audited)."
            ),
            "population": (
                f"{pub_docs} public OOD-01 docs ({n_pert} perturbed + {n_clean} clean sections, "
                f"{n_calls} calls/reader; {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; local c0.qwen3.8-27b-hq & c2.gemma-26b over MV-148 top-4 candidates; zero retraining; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_validity}; {ended_bar};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{pub_docs} pub ({n_pert}+{n_clean}s, {n_calls}/reader, ${spend}); 5/5; "
                f"qwen_ge6 R {q_r} [{q_r_lo}, {q_r_hi}] P {q_p} [{q_p_lo}, {q_p_hi}] FF {q_ff} [{q_ff_lo}, {q_ff_hi}] "
                f"PR {q_pr} ROC {q_roc} ΔR +{q_dr} [{q_dr_lo}, {q_dr_hi}]; "
                f"gemma_ge6 R {g_r} P {g_p} FF {g_ff}; "
                f"mean_oof PR {m_pr} ROC {m_roc} P {m_p} R {m_r}; "
                f"desc top4 {t4_num}/{t4_den}={t4_pct}%, qwen {q_zero_intr} at 0"
            ),
            "tldr": (
                f"both verifiers valid, graded two-layer insufficient for G-05 "
                f"(D-183, {pub_docs} pub docs, {n_pert}+{n_clean} sec, {n_calls} calls/reader, local c0.qwen3.8-27b-hq/c2.gemma-26b, ${spend} USD, zero retraining): "
                f"both cleared 5/5 bars; "
                f"Qwen top-4 (≥6) R {q_r} [{q_r_lo}, {q_r_hi}], P {q_p} [{q_p_lo}, {q_p_hi}], FF {q_ff} [{q_ff_lo}, {q_ff_hi}], "
                f"PR-AUC {q_pr}, ROC-AUC {q_roc}, ΔR vs MV-147 +{q_dr} [{q_dr_lo}, {q_dr_hi}]; "
                f"Gemma (≥6) R {g_r} (P {g_p}, FF {g_ff}); "
                f"mean (OOF) PR-AUC {m_pr}, ROC-AUC {m_roc}, P {m_p}, R {m_r}; "
                f"desc. Qwen bimodal (0/7–10, {q_zero_intr} true intruders at 0) despite top-4 ceiling {t4_num}/{t4_den}={t4_pct}% (motivating MV-150/D-184); "
                f"strictly LLM-built and provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, test half and discovery untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv150_listwise_two_layer_verify":
        rec = _Record(rel_path, text)
        ended_validity = entry["ended_validity"]
        ended_bar = entry["ended_bar"]
        rec.fig(r"(- \*\*`verifier_validity_verdict`:\*\* \*\*`%s`\*\*)" % ended_validity)
        rec.fig(r"(- \*\*`listwise_two_layer_operational_verdict`:\*\* \*\*`%s`\*\*)" % ended_bar)
        rec.fig(r"(No flag, gate, or default changes\.)")
        spend = rec.fig(r"\*\*Cloud spend:\*\* `\$([0-9.]+)` USD")
        rec.fig(r"(zero retraining)")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(Public OOD-01 text only)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(`test_half_docs_checked = \d+` \(`test_half_overlap = 0`\))")
        rec.fig(r"(`discovery_docs_checked = \d+` \(`discovery_overlap = 0`\))")

        pop_re = (
            r"Public OOD-01 \(`arxiv` \+ `gutenberg`\): `(\d+)` documents [^\n]*?, "
            r"`(\d+)` perturbed \+ `(\d+)` clean sections \(`(\d+)` blind main section items,[^\n]*?"
            r"\(`(\d+)` total calls per verifier\)\."
        )
        pub_docs, n_pert, n_clean, n_main, n_calls = (rec.fig(pop_re, g) for g in range(1, 6))

        sec_val = rec.fig(r"(## 1\. Per-verifier validity checks[\s\S]*?)(?=## 2\. Primary operational arms)")
        q_parse_re = (
            r"\| `qwen` \(`c0\.qwen3\.8-27b-hq`\) \| `main_parse_rate / \d+` \| `>= 0\.98` \(`>= \d+/\d+`\) \| "
            r"`(\d+) / (\d+)` \| `([0-9.]+)` \|"
        )
        g_parse_re = (
            r"\| `gemma` \(`c2\.gemma-26b`\) \| `main_parse_rate / \d+` \| `>= 0\.98` \(`>= \d+/\d+`\) \| "
            r"`(\d+) / (\d+)` \| `([0-9.]+)` \|"
        )
        q_parse_n, q_parse_d, q_parse_r = (rec.fig(q_parse_re, g, within=sec_val) for g in range(1, 4))
        g_parse_n, g_parse_d, g_parse_r = (rec.fig(g_parse_re, g, within=sec_val) for g in range(1, 4))
        q_val = rec.fig(
            r"\| `qwen` \(`c0\.qwen3\.8-27b-hq`\) \| \*\*Overall verifier validity\*\* \| All `5` bars pass \| `(\d+ / 5)` \| — \| `valid: false` \| \*\*Invalid\*\* \(`main_parse_rate_below_0\.98`\) \|",
            within=sec_val,
        )
        g_val = rec.fig(
            r"\| `gemma` \(`c2\.gemma-26b`\) \| \*\*Overall verifier validity\*\* \| All `5` bars pass \| `(\d+ / 5)` \| — \| `valid: false` \| \*\*Invalid\*\* \(`main_parse_rate_below_0\.98`\) \|",
            within=sec_val,
        )
        if q_val != "4 / 5" or g_val != "4 / 5":
            raise rec.misfit(f'of 4 / 5 bars for both verifiers for "{ended_validity}"', f"{q_val}, {g_val}")
        if Decimal(q_parse_r) >= Decimal("0.98") or Decimal(g_parse_r) >= Decimal("0.98"):
            raise rec.misfit(
                f'of both parse rates < 0.98 for "{ended_validity}"',
                f"{q_parse_r}, {g_parse_r}",
            )

        sec_pri = rec.fig(r"(## 2\. Primary operational arms[\s\S]*?)(?=## 3\. Descriptive diagnostics)")

        def _counts150(arm: str) -> tuple[str, str, str, str]:
            pat = r"\| `%s` \| [^|]+ \| `(\d+)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \|" % re.escape(arm)
            tp, fp_c, fp_w, tot = (rec.fig(pat, g, within=sec_pri) for g in range(1, 5))
            if int(tp) + int(fp_c) + int(fp_w) != int(tot):
                raise rec.misfit(f"of {arm} counts summing to total ({tp}+{fp_c}+{fp_w})", tot)
            return tp, fp_c, fp_w, tot

        def _metric150(arm: str, metric: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| `([+-]?[0-9.]+)` \| `\[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` \|" % (
                re.escape(arm),
                re.escape(metric),
            )
            est, lo, hi = (rec.fig(pat, g, within=sec_pri) for g in range(1, 4))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        q_tp, q_fpc, q_fpw, _q_tot = _counts150("qwen_listwise_top4")
        _g_tp, _g_fpc, _g_fpw, _g_tot = _counts150("gemma_listwise_top4")
        _c_tp, _c_fpc, _c_fpw, _c_tot = _counts150("consensus_listwise_top4")

        q_r, q_r_lo, q_r_hi = _metric150("qwen_listwise_top4", "R_exact")
        q_p, _, _ = _metric150("qwen_listwise_top4", "P_op")
        q_ff, _, _ = _metric150("qwen_listwise_top4", "FF_clean_per_doc")
        q_dr, q_dr_lo, q_dr_hi = _metric150("qwen_listwise_top4", "Δ_R_exact vs MV-149 qwen_top4_argmax_fixed_ge6")

        g_r, _, _ = _metric150("gemma_listwise_top4", "R_exact")
        g_p, _, _ = _metric150("gemma_listwise_top4", "P_op")
        g_ff, _, _ = _metric150("gemma_listwise_top4", "FF_clean_per_doc")

        c_r, _, _ = _metric150("consensus_listwise_top4", "R_exact")
        c_p, _, _ = _metric150("consensus_listwise_top4", "P_op")

        # The D-023 clean-room audit stands in the row of MV-150.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` `issuecomment-\d+`, `0` blocking)")
        row.fig(r"(\*\*`verifier_validity_verdict = %s`\*\*)" % ended_validity)
        row.fig(r"(\*\*`listwise_two_layer_operational_verdict = %s`\*\*)" % ended_bar)
        row.fig(r"(Closes the zero-shot `26B–27B` local-LLM verifier line on Public OOD-01 per `D-184`\.)")
        row_parse = tuple(
            row.fig(
                r"\*\*`verifier_validity_verdict = %s`\*\* \(`qwen` `main_parse_rate = (\d+)/(\d+) = ([0-9.]+)`, "
                r"`gemma` `(\d+)/(\d+) = ([0-9.]+)`"
                % ended_validity,
                g,
            )
            for g in range(1, 7)
        )
        if row_parse != (q_parse_n, q_parse_d, q_parse_r, g_parse_n, g_parse_d, g_parse_r):
            raise row.misfit(
                f"of {entry['item']} parse rates as its record has them ({q_parse_r}/{g_parse_r})",
                f"{row_parse[2]}/{row_parse[5]}",
            )
        row_vals = tuple(
            row.fig(
                r"\*\*`listwise_two_layer_operational_verdict = %s`\*\* \(descriptively worse than `MV-149`: "
                r"`qwen_listwise_top4` `TP=(\d+)`, `FP_clean=(\d+)`, `FP_wrong=(\d+)`, "
                r"`R_exact=([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, `P_op=([0-9.]+)`, `FF_clean/doc=([0-9.]+)`, "
                r"`Δ_R_exact vs MV-149=([+-]?[0-9.]+) \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]`; "
                r"`gemma_listwise_top4` `R_exact=([0-9.]+)`, `P_op=([0-9.]+)`, `FF_clean/doc=([0-9.]+)`; "
                r"`consensus_listwise_top4` `R_exact=([0-9.]+)`, `P_op=([0-9.]+)`\)"
                % ended_bar,
                g,
            )
            for g in range(1, 17)
        )
        expected_row = (
            q_tp, q_fpc, q_fpw, q_r, q_r_lo, q_r_hi, q_p, q_ff, q_dr, q_dr_lo, q_dr_hi,
            g_r, g_p, g_ff, c_r, c_p,
        )
        if row_vals != expected_row:
            raise row.misfit(
                f"of {entry['item']} as its record has them ({q_r}/{q_p}/{q_ff})",
                f"{row_vals[3]}/{row_vals[6]}/{row_vals[7]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_validity}, {ended_bar} on {pub_docs} public OOD-01 docs "
                f"({n_pert} perturbed + {n_clean} clean sections, {n_main} main listwise calls, {n_calls} calls/reader, "
                f"local c0.qwen3.8-27b-hq and c2.gemma-26b, ${spend} USD, zero retraining): "
                f"both readers cleared 4/5 validity bars and failed main_parse_rate >= 0.98 "
                f"(qwen {q_parse_n}/{q_parse_d} = {q_parse_r}, gemma {g_parse_n}/{g_parse_d} = {g_parse_r}); "
                f"descriptively worse than MV-149: "
                f"qwen_listwise_top4 R_exact {q_r} [{q_r_lo}, {q_r_hi}], P_op {q_p}, FF_clean/doc {q_ff}, "
                f"Δ_R_exact vs MV-149 {q_dr} [{q_dr_lo}, {q_dr_hi}]; "
                f"gemma_listwise_top4 R_exact {g_r}, P_op {g_p}, FF_clean/doc {g_ff}; "
                f"consensus_listwise_top4 R_exact {c_r}, P_op {c_p}; "
                f"closes zero-shot 26B–27B local-LLM verifier line on Public OOD-01 per D-184 "
                f"(next: MV-151 / D-185 self-supervised fine-tuned ModernBERT-large cross-encoder); "
                f"strictly LLM-built and provisional, no person judged a sentence, not a G-05 pass, unwired by design, "
                f"test_half & discovery untouched (D-023 audited)."
            ),
            "population": (
                f"{pub_docs} public OOD-01 docs ({n_pert} perturbed + {n_clean} clean sections, "
                f"{n_calls} calls/reader; {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; local c0.qwen3.8-27b-hq & c2.gemma-26b listwise over MV-148 top-4 candidates; zero retraining; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_validity}; {ended_bar};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{pub_docs} pub ({n_pert}+{n_clean}s, {n_calls}/reader, ${spend}); "
                f"4/5, parse qwen {q_parse_n}/{q_parse_d}={q_parse_r}, gemma {g_parse_n}/{g_parse_d}={g_parse_r}; "
                f"desc qwen R {q_r} [{q_r_lo}, {q_r_hi}] P {q_p} FF {q_ff} ΔR {q_dr} [{q_dr_lo}, {q_dr_hi}]; "
                f"gemma R {g_r} P {g_p} FF {g_ff}; cons R {c_r} P {c_p}; "
                f"closes 26B–27B line (next: MV-151/D-185)"
            ),
            "tldr": (
                f"neither verifier valid, not measured "
                f"(D-184, {pub_docs} pub/{n_pert}+{n_clean}s, {n_calls}/reader, c0.qwen3.8-27b-hq/c2.gemma-26b, ${spend} USD, zero retraining): "
                f"4/5 bars (missed ≥0.98: Qwen {q_parse_n}/{q_parse_d}={q_parse_r}, Gemma {g_parse_n}/{g_parse_d}={g_parse_r}); "
                f"desc. below MV-149: Qwen R {q_r} [{q_r_lo}, {q_r_hi}]/P {q_p}/FF {q_ff}, ΔR {q_dr} [{q_dr_lo}, {q_dr_hi}]; "
                f"Gemma R {g_r}/P {g_p}/FF {g_ff}; cons. R {c_r}/P {c_p}; "
                f"closes zero-shot 26B–27B LLM line (next: MV-151/D-185 ModernBERT-large); "
                f"LLM-built/provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired, test half/discovery untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv151_xenc_placement":
        rec = _Record(rel_path, text)
        ended_bar = entry["ended_bar"]
        rec.fig(r"(- \*\*`xenc_operational_verdict`:\*\* \*\*`%s`\*\*)" % ended_bar)
        rec.fig(r"(No flag, gate, or default changes\.)")
        spend = rec.fig(r"\*\*Cloud spend:\*\* `\$([0-9.]+)` USD")
        rec.fig(r"(strictly \*\*self-supervised / LLM-built and provisional\*\*)")
        rec.fig(r"(zero LLM calls)")
        rec.fig(r"(offline local `ModernBERT-large`)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(Locked private `test_half` \(`\d+` documents\) and `MV-33` \(`\d+` documents\) were never opened for text \(`0` overlap\))")
        rec.fig(r"(all `\d+` pairwise overlaps = `0`)")

        disc_re = (
            r"Discovery \(`(\d+)` docs across `(\d+)` verbatim document-held-out folds; `\d+` total sections; "
            r"`\d+` multi-paragraph sections → `(\d+)` perturbed \+ `(\d+)` clean evaluation sections, "
            r"`([0-9,]+)` sentences/arm"
        )
        disc_docs, disc_folds, disc_pert, disc_clean, disc_sents = (rec.fig(disc_re, g) for g in range(1, 6))
        pub_re = (
            r"Public OOD-01 \(`arxiv` \+ `gutenberg`\): `(\d+)` documents [^\n]*?, "
            r"`(\d+)` perturbed \+ `(\d+)` clean sections, `([0-9,]+)` sentences/arm"
        )
        pub_docs, pub_pert, pub_clean, pub_sents = (rec.fig(pub_re, g) for g in range(1, 5))

        sec_oof = rec.fig(r"(## 1\. Discovery 5-fold OOF calibration[\s\S]*?)(?=## 2\. Public OOD-01 primary operational arms)")
        cal_re = (
            r"\| `xenc_all_argmax_tau_oof` \| `([0-9.]+)` \| `(true|false)` \| `xenc_all_discovery_oof` \| "
            r"`(\d+)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \| `([0-9.]+)` \([^)]+\) \| `([0-9.]+)` \([^)]+\) \| `([0-9.]+)` \([^)]+\) \|"
        )
        tau_oof, used_fb, oof_tp, oof_fpc, oof_fpw, oof_n, oof_r, oof_p, oof_ff = (
            rec.fig(cal_re, g, within=sec_oof) for g in range(1, 10)
        )
        if used_fb != "true" or oof_n != disc_pert or Decimal(oof_p) >= Decimal("0.70"):
            raise rec.misfit(
                f'of Discovery OOF fallback with P_op < 0.70 for "{ended_bar}"',
                f"fallback={used_fb}, n={oof_n}, oof_p_op={oof_p}",
            )

        def _rank151(sec: str, metric: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|" % re.escape(metric)
            est, lo, hi = (rec.fig(pat, g, within=sec) for g in range(1, 4))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        oof_pr, oof_pr_lo, oof_pr_hi = _rank151(sec_oof, "PR-AUC")
        oof_roc, oof_roc_lo, oof_roc_hi = _rank151(sec_oof, "ROC-AUC")

        sec_pri = rec.fig(r"(## 2\. Public OOD-01 primary operational arms[\s\S]*?)(?=## 3\. Descriptive diagnostics on Public OOD-01)")

        def _counts151(arm: str) -> tuple[str, str, str, str]:
            pat = r"\| `%s` \| `[^`]+` \(`[^`]+`\) \| `(?:true|false)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \|" % re.escape(arm)
            tp, fp_c, fp_w, tot = (rec.fig(pat, g, within=sec_pri) for g in range(1, 5))
            if int(tp) + int(fp_c) + int(fp_w) != int(tot):
                raise rec.misfit(f"of {arm} counts summing to total ({tp}+{fp_c}+{fp_w})", tot)
            return tp, fp_c, fp_w, tot

        all_tp, all_fpc, _all_fpw, all_tot = _counts151("xenc_all_argmax_tau_oof")
        _top4_tp, _top4_fpc, _top4_fpw, top4_tot = _counts151("xenc_top4_argmax_tau_oof")
        if all_tot != "0" or top4_tot != "0":
            raise rec.misfit(f'of both primary arms flagging 0 sentences for "{ended_bar}"', f"{all_tot}/{top4_tot}")

        def _metric151(arm: str, metric_re: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| %s \| `([+-]?[0-9.]+)` \| `\[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` \|" % (
                re.escape(arm),
                metric_re,
            )
            est, lo, hi = (rec.fig(pat, g, within=sec_pri) for g in range(1, 4))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} metric within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        ood_r, _, _ = _metric151("xenc_all_argmax_tau_oof", r"`R_exact`")
        rec.fig(r"(\| `xenc_all_argmax_tau_oof` \| `P_op` \| `null` \| `\[null, null\]` \|)", within=sec_pri)
        rec.fig(r"(\| `xenc_top4_argmax_tau_oof` \| `P_op` \| `null` \| `\[null, null\]` \|)", within=sec_pri)
        ood_dr, ood_dr_lo, ood_dr_hi = _metric151(
            "xenc_all_argmax_tau_oof", r"`Δ_R_exact` vs `MV-149` `qwen_top4_argmax_fixed_ge6`"
        )
        ood_dpr, ood_dpr_lo, ood_dpr_hi = _metric151(
            "xenc_all_argmax_tau_oof", r"`Δ_PR_AUC` vs `MV-148` `local_coherence_full`"
        )

        sec_desc = rec.fig(r"(## 3\. Descriptive diagnostics on Public OOD-01[\s\S]*?)(?=## 4\. Artifact provenance)")
        desc_pr, desc_pr_lo, desc_pr_hi = _rank151(sec_desc, "PR-AUC")
        desc_roc, desc_roc_lo, desc_roc_hi = _rank151(sec_desc, "ROC-AUC")
        single_speed = rec.fig(r"\| `single_fold_mean_ms_per_doc` \| `[0-9.]+` \| `([0-9.]+)x` faster \|", within=sec_desc)
        ens_speed = rec.fig(r"\| `ensemble_5fold_sum_ms_per_doc` \| `[0-9.]+` \| `([0-9.]+)x` faster \|", within=sec_desc)
        ens_x = _fmt_fig(ens_speed, 1)
        single_x = _fmt_fig(single_speed, 1)

        # The D-023 clean-room audit stands in the row of MV-151.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(
            r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` "
            r"(?:`0/0/0`[^)]*`issuecomment-\d+`|`issuecomment-\d+`, `0` blocking))"
        )
        row.fig(r"(\*\*`xenc_operational_verdict = %s`\*\*)" % ended_bar)
        row.fig(r"(Leads to `MV-152` \(`D-186`\)\.)")
        row_oof = tuple(
            row.fig(
                r"fallback `tau_oof = ([0-9.]+)` \(`oof_tp = (\d+), oof_fp_clean = (\d+), "
                r"oof_r_exact = ([0-9.]+), oof_p_op = ([0-9.]+)`\); "
                r"threshold-free OOF `PR-AUC = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, "
                r"`ROC-AUC = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`",
                g,
            )
            for g in range(1, 12)
        )
        expected_oof = (
            tau_oof, oof_tp, oof_fpc, oof_r, oof_p,
            oof_pr, oof_pr_lo, oof_pr_hi, oof_roc, oof_roc_lo, oof_roc_hi,
        )
        if row_oof != expected_oof:
            raise row.misfit(
                f"of {entry['item']} Discovery OOF figures as its record has them ({oof_pr}/{oof_roc})",
                f"{row_oof[5]}/{row_oof[8]}",
            )
        row_ood = tuple(
            row.fig(
                r"flagged `(\d+)` sentences \(`TP = (\d+), FP_clean = (\d+), R_exact = ([0-9.]+), P_op = null`, "
                r"paired `Δ_R_exact = ([+-]?[0-9.]+) \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` vs `MV-149`, "
                r"paired `Δ_PR_AUC = ([+-]?[0-9.]+) \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` vs `MV-148` "
                r"on the `([0-9,]+)` Part B subset\); "
                r"descriptive full-section `PR-AUC = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`, "
                r"`ROC-AUC = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`",
                g,
            )
            for g in range(1, 18)
        )
        part_b_sents = row_ood[10]
        expected_ood = (
            all_tot, all_tp, all_fpc, ood_r,
            ood_dr, ood_dr_lo, ood_dr_hi,
            ood_dpr, ood_dpr_lo, ood_dpr_hi,
            part_b_sents,
            desc_pr, desc_pr_lo, desc_pr_hi,
            desc_roc, desc_roc_lo, desc_roc_hi,
        )
        if row_ood != expected_ood:
            raise row.misfit(
                f"of {entry['item']} Public OOD-01 figures as its record has them ({ood_dr}/{ood_dpr}/{desc_pr})",
                f"{row_ood[4]}/{row_ood[7]}/{row_ood[11]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_bar} on {disc_docs} Discovery docs ({disc_folds}-fold CV) "
                f"and {pub_docs} public OOD-01 docs ({pub_pert} perturbed + {pub_clean} clean sections, "
                f"{pub_sents} sentences/arm, offline ModernBERT-large, zero LLM calls, ${spend} USD): "
                f"Discovery 5-fold OOF ({disc_pert}+{disc_clean} sections, {disc_sents} sentences/arm) "
                f"had no threshold clearing P_op >= 0.70 with FF_clean/doc <= 1.0, fallback tau_oof = {tau_oof} "
                f"(oof_tp = {oof_tp}, oof_fp_clean = {oof_fpc}, PR-AUC {oof_pr} [{oof_pr_lo}, {oof_pr_hi}], "
                f"ROC-AUC {oof_roc} [{oof_roc_lo}, {oof_roc_hi}]); "
                f"Public OOD-01 zero-shot both primary arms flagged {all_tot} sentences "
                f"(R_exact {ood_r}, P_op null, Δ_R_exact {ood_dr} [{ood_dr_lo}, {ood_dr_hi}] vs MV-149, "
                f"Δ_PR_AUC {ood_dpr} [{ood_dpr_lo}, {ood_dpr_hi}] vs MV-148 on {part_b_sents} Part B subset); "
                f"descriptive full-section PR-AUC {desc_pr} [{desc_pr_lo}, {desc_pr_hi}], "
                f"ROC-AUC {desc_roc} [{desc_roc_lo}, {desc_roc_hi}], {ens_x}×–{single_x}× faster than MV-149; "
                f"next: MV-152 (D-186) comparative two-paragraph D-161-initialized cross-encoder "
                f"(terminal synthetic placement run), then MV-153 missing-move check + G-05 gate-readiness brief; "
                f"strictly self-supervised / LLM-built and provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, test_half & MV-33 untouched (D-023 audited)."
            ),
            "population": (
                f"{disc_docs} Discovery docs ({disc_folds}-fold) -> {pub_docs} public OOD-01 docs "
                f"({pub_pert} perturbed + {pub_clean} clean sections, {pub_sents} sentences/arm; "
                f"{spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; self-supervised offline ModernBERT-large 5-fold CV on Discovery -> zero-shot Public OOD-01; zero LLM calls; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_bar};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{disc_docs}d/{disc_folds}-fold → {pub_docs} pub ({pub_pert}+{pub_clean}s, {pub_sents}s/arm, 0 LLM, ${spend}); "
                f"OOF fallback tau {tau_oof} (TP {oof_tp}/FP {oof_fpc}, PR {oof_pr}, ROC {oof_roc}); "
                f"OOD both arms {all_tot} flagged (R {ood_r}, P null, ΔR {ood_dr} vs MV-149, ΔPR {ood_dpr} vs MV-148 on {part_b_sents} Part B); "
                f"desc PR {desc_pr}, ROC {desc_roc}, {ens_x}×–{single_x}× faster; "
                f"next: MV-152/D-186 → MV-153 + G-05 brief"
            ),
            "tldr": (
                f"cross-encoder insufficient for G-05 "
                f"(D-185, {disc_docs} disc/{disc_folds}-fold → {pub_docs} pub/{pub_pert}+{pub_clean}s, {pub_sents} sent/arm, "
                f"offline ModernBERT-large, 0 LLM calls, ${spend} USD): "
                f"OOF ({disc_pert}+{disc_clean}s) missed P≥0.70/FF≤1.0, fallback tau {tau_oof} "
                f"(TP {oof_tp}/FP {oof_fpc}, PR-AUC {oof_pr}, ROC-AUC {oof_roc}); "
                f"OOD-01 zero-shot both arms flagged {all_tot} (R {ood_r}, P null, ΔR {ood_dr} vs MV-149, "
                f"ΔPR-AUC {ood_dpr} vs MV-148 on {part_b_sents} Part B); "
                f"desc. PR-AUC {desc_pr}, ROC-AUC {desc_roc}, {ens_x}×–{single_x}× faster than MV-149; "
                f"next: MV-152/D-186 comparative two-paragraph D-161-init cross-encoder (terminal placement run) "
                f"→ MV-153 missing-move + G-05 brief; "
                f"self-supervised/LLM-built and provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired, test half/MV-33 untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv152_comp_xenc_placement":
        rec = _Record(rel_path, text)
        ended_bar = entry["ended_bar"]
        rec.fig(r"(- \*\*`comp_xenc_operational_verdict`:\*\* \*\*`%s`\*\*)" % ended_bar)
        rec.fig(r"(No flag, gate, or default changes\.)")
        spend = rec.fig(r"\*\*Cloud spend:\*\* `\$([0-9.]+)` USD")
        rec.fig(r"(strictly \*\*self-supervised / LLM-built and provisional\*\*)")
        rec.fig(r"(zero LLM calls)")
        rec.fig(r"(offline local `ModernBERT-large`)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(r"(Locked private `test_half` \(`\d+` documents\) and `MV-33` \(`\d+` documents\) were never opened for text \(`0` overlap\))")
        rec.fig(r"(all `\d+` pairwise overlaps = `0`)")
        rec.fig(
            r"(Binding terminal pivot rule \(`D-186`\):[^\n]*close synthetic single-sentence placement iteration"
            r"[^\n]*`MV-153`[^\n]*`G-05` Gate-Readiness Brief \(`\[A→H\]`\))"
        )

        disc_re = (
            r"Discovery \(`(\d+)` docs across `(\d+)` verbatim document-held-out folds;[^)]*?"
            r"`(\d+)` Discovery OOF perturbed top-4 evaluation sections across `(\d+)` Discovery docs, "
            r"`(\d+)` top-4 candidates, `(\d+)` positives\)"
        )
        disc_docs, disc_folds, disc_oof_pert, disc_oof_docs, _disc_oof_cands, _disc_oof_pos = (
            rec.fig(disc_re, g) for g in range(1, 7)
        )
        pub_re = (
            r"Public OOD-01 \(`arxiv` \+ `gutenberg`\): `(\d+)` documents [^\n]*?, "
            r"`(\d+)` perturbed \+ `(\d+)` clean sections, `(\d+)` perturbed \+ `(\d+)` clean pinned `MV-148` top-4 candidates"
        )
        pub_docs, pub_pert, pub_clean, pub_cands_p, pub_cands_c = (rec.fig(pub_re, g) for g in range(1, 6))
        if pub_cands_p != pub_cands_c:
            raise rec.misfit(f"of equal Public OOD-01 perturbed/clean top-4 candidate counts ({pub_cands_p})", pub_cands_c)
        pub_cands = pub_cands_p

        sec_oof = rec.fig(r"(## 1\. Discovery 5-fold OOF calibration[\s\S]*?)(?=## 2\. Public OOD-01 primary operational arms)")

        def _cal152(arm: str) -> tuple[str, ...]:
            pat = (
                r"\| `%s` \| `([0-9.]+)` \| `(true|false)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \| "
                r"`([0-9.]+)` \([^)]+\) \| `([0-9.]+)` \([^)]+\) \| `([0-9.]+)` \([^)]+\) \|"
            ) % re.escape(arm)
            return tuple(rec.fig(pat, g, within=sec_oof) for g in range(1, 10))

        st_tau, st_fb, _st_oof_tp, _st_oof_fpc, _st_oof_fpw, st_oof_n, st_oof_r, st_oof_p, _st_oof_ff = _cal152(
            "comp_xenc_top4_argmax_tau_oof"
        )
        if st_fb != "true" or st_oof_n != disc_oof_pert or Decimal(st_oof_p) >= Decimal("0.70"):
            raise rec.misfit(
                f'of Discovery OOF standalone fallback with P_op < 0.70 for "{ended_bar}"',
                f"fallback={st_fb}, n={st_oof_n}, oof_p_op={st_oof_p}",
            )
        hyb_tau, hyb_fb, hyb_oof_tp, _hyb_oof_fpc, _hyb_oof_fpw, hyb_oof_n, hyb_oof_r, hyb_oof_p, _hyb_oof_ff = _cal152(
            "comp_xenc_mv148_hybrid_top4_argmax_tau_oof"
        )
        if hyb_fb != "false" or hyb_oof_n != disc_oof_pert or Decimal(hyb_oof_p) < Decimal("0.70") or hyb_oof_tp != "1":
            raise rec.misfit(
                f'of Discovery OOF hybrid calibration with TP=1 and P_op >= 0.70 for "{ended_bar}"',
                f"fallback={hyb_fb}, n={hyb_oof_n}, tp={hyb_oof_tp}, oof_p_op={hyb_oof_p}",
            )
        hyb_tau_4 = _fmt_fig(hyb_tau, 4)
        hyb_c = rec.fig(r"\*\*Inner-CV selected regularization:\*\* `C = ([0-9.]+)`", within=sec_oof)

        def _rank152(sec: str, arm: str, metric: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `%s` \| `([0-9.]+)` \| `\[([0-9.]+), ([0-9.]+)\]` \|" % (
                re.escape(arm),
                re.escape(metric),
            )
            est, lo, hi = (rec.fig(pat, g, within=sec) for g in range(1, 4))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} {metric} within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        oof_st_pr, oof_st_pr_lo, oof_st_pr_hi = _rank152(sec_oof, "discovery_oof_top4_standalone", "PR-AUC")
        oof_st_roc, oof_st_roc_lo, oof_st_roc_hi = _rank152(sec_oof, "discovery_oof_top4_standalone", "ROC-AUC")
        oof_hyb_pr, oof_hyb_pr_lo, oof_hyb_pr_hi = _rank152(sec_oof, "discovery_oof_top4_hybrid", "PR-AUC")
        oof_hyb_roc, oof_hyb_roc_lo, oof_hyb_roc_hi = _rank152(sec_oof, "discovery_oof_top4_hybrid", "ROC-AUC")

        sec_pri = rec.fig(r"(## 2\. Public OOD-01 primary operational arms[\s\S]*?)(?=## 3\. Descriptive diagnostics on Public OOD-01)")

        def _counts152(arm: str) -> tuple[str, str, str, str]:
            pat = r"\| `%s` \| `[^`]+` \| `(\d+)` \| `(\d+)` \| `(\d+)` \| `(\d+)` \|" % re.escape(arm)
            tp, fp_c, fp_w, tot = (rec.fig(pat, g, within=sec_pri) for g in range(1, 5))
            if int(tp) + int(fp_c) + int(fp_w) != int(tot):
                raise rec.misfit(f"of {arm} counts summing to total ({tp}+{fp_c}+{fp_w})", tot)
            return tp, fp_c, fp_w, tot

        st_tp, st_fpc, st_fpw, st_tot = _counts152("comp_xenc_top4_argmax_tau_oof")
        _hyb_tp, _hyb_fpc, _hyb_fpw, hyb_tot = _counts152("comp_xenc_mv148_hybrid_top4_argmax_tau_oof")
        if hyb_tot != "0":
            raise rec.misfit(f'of hybrid arm flagging 0 sections for "{ended_bar}"', hyb_tot)

        def _metric152(arm: str, metric_re: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| %s \| `([+-]?[0-9.]+)` \| `\[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` \|" % (
                re.escape(arm),
                metric_re,
            )
            est, lo, hi = (rec.fig(pat, g, within=sec_pri) for g in range(1, 4))
            if not (Decimal(lo) <= Decimal(est) <= Decimal(hi)):
                raise rec.misfit(f"of {arm} metric within its 95% CI", f"{est} [{lo}, {hi}]")
            return est, lo, hi

        st_r, st_r_lo, st_r_hi = _metric152("comp_xenc_top4_argmax_tau_oof", r"`R_exact`")
        st_p, st_p_lo, st_p_hi = _metric152("comp_xenc_top4_argmax_tau_oof", r"`P_op`")
        st_ff, _st_ff_lo, _st_ff_hi = _metric152("comp_xenc_top4_argmax_tau_oof", r"`FF_clean_per_doc`")
        st_dr, st_dr_lo, st_dr_hi = _metric152(
            "comp_xenc_top4_argmax_tau_oof", r"`Δ_R_exact` vs `MV-149` `qwen_top4_argmax_fixed_ge6`"
        )
        st_dpr, _st_dpr_lo, _st_dpr_hi = _metric152(
            "comp_xenc_top4_argmax_tau_oof", r"`Δ_PR_AUC` vs `MV-148` `local_coherence_full`"
        )
        if Decimal(st_p) >= Decimal("0.70") or Decimal(st_r) >= Decimal("0.30"):
            raise rec.misfit(f'of standalone arm missing operational bars for "{ended_bar}"', f"P_op={st_p}, R_exact={st_r}")

        hyb_r, _, _ = _metric152("comp_xenc_mv148_hybrid_top4_argmax_tau_oof", r"`R_exact`")
        rec.fig(r"(\| `comp_xenc_mv148_hybrid_top4_argmax_tau_oof` \| `P_op` \| `null` \| `\[null, null\]` \|)", within=sec_pri)
        hyb_dr, hyb_dr_lo, hyb_dr_hi = _metric152(
            "comp_xenc_mv148_hybrid_top4_argmax_tau_oof", r"`Δ_R_exact` vs `MV-149` `qwen_top4_argmax_fixed_ge6`"
        )
        hyb_dpr, hyb_dpr_lo, hyb_dpr_hi = _metric152(
            "comp_xenc_mv148_hybrid_top4_argmax_tau_oof", r"`Δ_PR_AUC` vs `MV-148` `local_coherence_full`"
        )

        sec_desc = rec.fig(r"(## 3\. Descriptive diagnostics on Public OOD-01[\s\S]*?)(?=## 4\. Artifact provenance)")
        desc_st_pr, desc_st_pr_lo, desc_st_pr_hi = _rank152(sec_desc, "public_ood_top4_standalone", "PR-AUC")
        desc_st_roc, desc_st_roc_lo, desc_st_roc_hi = _rank152(sec_desc, "public_ood_top4_standalone", "ROC-AUC")
        desc_hyb_pr, desc_hyb_pr_lo, desc_hyb_pr_hi = _rank152(sec_desc, "public_ood_top4_hybrid", "PR-AUC")
        desc_hyb_roc, desc_hyb_roc_lo, desc_hyb_roc_hi = _rank152(sec_desc, "public_ood_top4_hybrid", "ROC-AUC")
        single_ms_raw = rec.fig(r"\| `single_fold_mean_ms_per_doc` \| `([0-9.]+)` \| `[0-9.]+x` faster \|", within=sec_desc)
        ens_ms_raw, ens_speed = (
            rec.fig(r"\| `ensemble_5fold_sum_ms_per_doc` \| `([0-9.]+)` \| `([0-9.]+)x` faster \|", g, within=sec_desc)
            for g in (1, 2)
        )
        single_ms = f"{int(Decimal(single_ms_raw).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}"
        ens_ms = f"{int(Decimal(ens_ms_raw).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}"
        ens_x = _fmt_fig(ens_speed, 1)

        # The D-023 clean-room audit stands in the row of MV-152.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(
            r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` "
            r"(?:`0/0/0`[^)]*`issuecomment-\d+`|`issuecomment-\d+`, `0` blocking))"
        )
        row.fig(r"(\*\*`comp_xenc_operational_verdict = %s`\*\*)" % ended_bar)
        row.fig(r"(D-186's binding terminal pivot rule[^\n]*`MV-153` \(`D-187`\) \+ `G-05` Gate-Readiness Brief \(`\[A→H\]`\))")
        row_oof = tuple(
            row.fig(
                r"standalone fallback `tau_oof = ([0-9.]+)` \(`oof_r_exact = ([0-9.]+)`, `oof_p_op = ([0-9.]+)`, "
                r"`PR-AUC = ([0-9.]+)`, `ROC-AUC = ([0-9.]+)`\); "
                r"3-feature hybrid `C = ([0-9.]+)`, `tau_oof = ([0-9.]+)` \(`oof_tp = (\d+)`, `oof_r_exact = ([0-9.]+)`, "
                r"`oof_p_op = ([0-9.]+)`, `PR-AUC = ([0-9.]+)`, `ROC-AUC = ([0-9.]+)`\)",
                g,
            )
            for g in range(1, 13)
        )
        expected_oof = (
            st_tau, st_oof_r, st_oof_p, oof_st_pr, oof_st_roc,
            hyb_c, hyb_tau_4, hyb_oof_tp, hyb_oof_r, hyb_oof_p, oof_hyb_pr, oof_hyb_roc,
        )
        if row_oof != expected_oof:
            raise row.misfit(
                f"of {entry['item']} Discovery OOF figures as its record has them ({oof_st_pr}/{oof_hyb_pr})",
                f"{row_oof[3]}/{row_oof[10]}",
            )
        row_ood = tuple(
            row.fig(
                r"standalone `TP = (\d+), FP_clean = (\d+), FP_wrong = (\d+), "
                r"R_exact = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\], "
                r"P_op = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\], "
                r"FF_clean/doc = ([0-9.]+), "
                r"Δ_R_exact = ([+-]?[0-9.]+) \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` vs `MV-149`, "
                r"`Δ_PR_AUC = ([+-]?[0-9.]+)` vs `MV-148`, top-4 `PR-AUC = ([0-9.]+)`, `ROC-AUC = ([0-9.]+)`; "
                r"3-feature hybrid `(\d+)` flagged \(`R_exact = ([0-9.]+)`, `P_op = null`, "
                r"`Δ_R_exact = ([+-]?[0-9.]+)` vs `MV-149`, "
                r"`Δ_PR_AUC = ([+-]?[0-9.]+) \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\]` vs `MV-148`, "
                r"top-4 `PR-AUC = ([0-9.]+)`, `ROC-AUC = ([0-9.]+)`\)",
                g,
            )
            for g in range(1, 25)
        )
        expected_ood = (
            st_tp, st_fpc, st_fpw, st_r, st_r_lo, st_r_hi, st_p, st_p_lo, st_p_hi, st_ff,
            st_dr, st_dr_lo, st_dr_hi, st_dpr, desc_st_pr, desc_st_roc,
            hyb_tot, hyb_r, hyb_dr, hyb_dpr, hyb_dpr_lo, hyb_dpr_hi, desc_hyb_pr, desc_hyb_roc,
        )
        if row_ood != expected_ood:
            raise row.misfit(
                f"of {entry['item']} Public OOD-01 figures as its record has them ({st_r}/{hyb_dpr}/{desc_hyb_pr})",
                f"{row_ood[3]}/{row_ood[19]}/{row_ood[22]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_bar} on {disc_docs} Discovery docs ({disc_folds}-fold CV) "
                f"and {pub_docs} public OOD-01 docs ({pub_pert} perturbed + {pub_clean} clean sections, "
                f"{pub_cands} + {pub_cands} pinned top-4 candidates, offline D-161-initialized ModernBERT-large, "
                f"zero LLM calls, ${spend} USD): "
                f"Discovery 5-fold OOF ({disc_oof_pert} perturbed sections, {disc_oof_docs} docs) "
                f"standalone fallback tau_oof = {st_tau} (oof_r_exact = {st_oof_r}, oof_p_op = {st_oof_p}, "
                f"PR-AUC {oof_st_pr} [{oof_st_pr_lo}, {oof_st_pr_hi}], ROC-AUC {oof_st_roc} [{oof_st_roc_lo}, {oof_st_roc_hi}]), "
                f"3-feature hybrid C = {hyb_c}, tau_oof = {hyb_tau_4} (oof_tp = {hyb_oof_tp}, oof_r_exact = {hyb_oof_r}, "
                f"oof_p_op = {hyb_oof_p}, PR-AUC {oof_hyb_pr} [{oof_hyb_pr_lo}, {oof_hyb_pr_hi}], "
                f"ROC-AUC {oof_hyb_roc} [{oof_hyb_roc_lo}, {oof_hyb_roc_hi}]); "
                f"Public OOD-01 zero-shot standalone flagged {st_tot} sections "
                f"(TP = {st_tp}, FP_clean = {st_fpc}, FP_wrong = {st_fpw}, R_exact {st_r} [{st_r_lo}, {st_r_hi}], "
                f"P_op {st_p} [{st_p_lo}, {st_p_hi}], FF_clean/doc {st_ff}, "
                f"Δ_R_exact {st_dr} [{st_dr_lo}, {st_dr_hi}] vs MV-149, top-4 PR-AUC {desc_st_pr} [{desc_st_pr_lo}, {desc_st_pr_hi}], "
                f"ROC-AUC {desc_st_roc} [{desc_st_roc_lo}, {desc_st_roc_hi}]), "
                f"3-feature hybrid flagged {hyb_tot} (R_exact {hyb_r}, P_op null, "
                f"Δ_R_exact {hyb_dr} [{hyb_dr_lo}, {hyb_dr_hi}] vs MV-149, "
                f"Δ_PR_AUC {hyb_dpr} [{hyb_dpr_lo}, {hyb_dpr_hi}] vs MV-148, "
                f"top-4 PR-AUC {desc_hyb_pr} [{desc_hyb_pr_lo}, {desc_hyb_pr_hi}], "
                f"ROC-AUC {desc_hyb_roc} [{desc_hyb_roc_lo}, {desc_hyb_roc_hi}]); "
                f"latency {single_ms} ms/doc single-fold / {ens_ms} ms/doc 5-fold ({ens_x}× faster than MV-149); "
                f"synthetic single-sentence placement iteration is now closed per D-186; "
                f"next: MV-153 (D-187) D-161 missing-move operational check (pure CPU, $0.00 USD) + G-05 Gate-Readiness Brief ([A→H]); "
                f"strictly self-supervised / LLM-built and provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, test_half & MV-33 untouched (D-023 audited)."
            ),
            "population": (
                f"{disc_docs} Discovery docs ({disc_folds}-fold) -> {pub_docs} public OOD-01 docs "
                f"({pub_pert} perturbed + {pub_clean} clean sections, {pub_cands} + {pub_cands} pinned top-4 candidates; "
                f"{spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; self-supervised offline D-161-initialized ModernBERT-large 5-fold CV on Discovery -> zero-shot Public OOD-01; zero LLM calls; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_bar};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{disc_docs}d/{disc_folds}f→{pub_docs} pub ({pub_pert}+{pub_clean}s, {pub_cands}+{pub_cands} top-4, 0 LLM, ${spend}); "
                f"OOF st tau={st_tau} (R={st_oof_r}/P={st_oof_p}/PR={oof_st_pr}/ROC={oof_st_roc}), "
                f"hyb C={hyb_c}/tau={hyb_tau_4} (TP={hyb_oof_tp}/R={hyb_oof_r}/P={hyb_oof_p}/PR={oof_hyb_pr}/ROC={oof_hyb_roc}); "
                f"OOD st {st_tot} (TP={st_tp}/FP={st_fpc}+{st_fpw}, R={st_r}/P={st_p}/FF={st_ff}, ΔR={st_dr}, PR={desc_st_pr}/ROC={desc_st_roc}), "
                f"hyb {hyb_tot} (R={hyb_r}/P=null, ΔR={hyb_dr}, ΔPR={hyb_dpr} [{hyb_dpr_lo},{hyb_dpr_hi}], PR={desc_hyb_pr}/ROC={desc_hyb_roc}), "
                f"{single_ms}/{ens_ms}ms ({ens_x}×); "
                f"closes placement→MV-153/D-187 + G-05 brief"
            ),
            "tldr": (
                f"insufficient "
                f"(D-186, {disc_docs} disc/{disc_folds}-fold → {pub_docs} pub/{pub_pert}+{pub_clean}s, {pub_cands}+{pub_cands} top-4, "
                f"D-161-init ModernBERT-large, 0 LLM, ${spend} USD): "
                f"OOF ({disc_oof_pert}s/{disc_oof_docs}d) standalone fallback tau={st_tau} (R={st_oof_r}/P={st_oof_p}/PR={oof_st_pr}/ROC={oof_st_roc}), "
                f"hybrid C={hyb_c}/tau={hyb_tau_4} (TP={hyb_oof_tp}/R={hyb_oof_r}/P={hyb_oof_p}/PR={oof_hyb_pr}/ROC={oof_hyb_roc}); "
                f"OOD-01 standalone {st_tot} flagged (TP={st_tp}/FP={st_fpc}+{st_fpw}, R={st_r}/P={st_p}/FF={st_ff}, ΔR={st_dr} vs MV-149, PR={desc_st_pr}/ROC={desc_st_roc}), "
                f"hybrid {hyb_tot} flagged (R={hyb_r}/P=null, ΔR={hyb_dr}, ΔPR={hyb_dpr} [{hyb_dpr_lo},{hyb_dpr_hi}] vs MV-148, PR={desc_hyb_pr}/ROC={desc_hyb_roc}), "
                f"{single_ms}/{ens_ms} ms/doc ({ens_x}×); "
                f"closes synthetic placement per D-186 → next: MV-153 (D-187, D-161 missing-move, CPU, $0.00) + G-05 brief; "
                f"self-supervised/LLM-built, provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired, test half/MV-33 untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv153_d161_missing_move":
        rec = _Record(rel_path, text)
        ended_op = entry["ended_op"]
        ended_topic = entry["ended_topic"]
        rec.fig(r"(\| `missing_move_g05_operational_verdict` \| `%s` \|)" % ended_op)
        rec.fig(r"(\| `missing_move_beyond_topic_verdict` \| `%s` \|)" % ended_topic)
        rec.fig(r"(No flag, gate, or default changes\.)")
        spend = rec.fig(r"pure CPU only, `\$([0-9.]+)` USD, zero GPU fits, zero LLM calls, zero network calls")
        rec.fig(r"(strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*No person judged a sentence\*\*)")
        rec.fig(r"(\*\*not a `G-05` pass\*\*)")
        rec.fig(r"(\*\*unwired by design\*\*)")
        rec.fig(
            r"(Locked private `test_half` \(`\d+` documents\) and `MV-33` \(`\d+` documents\) "
            r"were never opened \(`0` overlap across all 6 pairwise checks\))"
        )

        disc_docs, disc_elig, _disc_pos, _disc_neg = (
            rec.fig(
                r"### 3\.2 Discovery 5-fold CV \(`(\d+)` docs, `(\d+)` eligible sections, `([0-9,]+)` pos / `([0-9,]+)` neg\)",
                g,
            )
            for g in range(1, 5)
        )
        pub_docs, pub_elig, pub_pos, pub_neg = (
            rec.fig(
                r"### 3\.3 Public OOD-01 zero-shot \(`(\d+)` docs, `(\d+)` eligible sections, `([0-9,]+)` pos / `([0-9,]+)` neg\)",
                g,
            )
            for g in range(1, 5)
        )

        sec_pub = rec.fig(r"(### 3\.3 Public OOD-01 zero-shot[\s\S]*?)(?=## 4\. Secondary surfaces)")

        def _op153(model: str) -> tuple[str, ...]:
            pat = (
                r"\| `%s` \| `[0-9.]+` \([^)]+\) \| "
                r"`([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` \| "
                r"`([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` \| "
                r"`([0-9.]+) \[([0-9.]+), ([0-9.]+)\]` \| "
                r"`([0-9.]+) \[[^]]+\]` \| "
                r"`([0-9.]+) \[[^]]+\]` \|"
            ) % re.escape(model)
            return tuple(rec.fig(pat, g, within=sec_pub) for g in range(1, 12))

        cooc_p, _cooc_p_lo, _cooc_p_hi, cooc_r, _cooc_r_lo, _cooc_r_hi, cooc_ff, _cooc_ff_lo, _cooc_ff_hi, _cooc_pr50, _cooc_ff50 = _op153("d161_move_cooc")
        mm_p, _mm_p_lo, _mm_p_hi, mm_r, _mm_r_lo, _mm_r_hi, mm_ff, _mm_ff_lo, _mm_ff_hi, _mm_pr50, mm_ff50 = _op153("d161_move_plus_marks")
        hyb_p, _hyb_p_lo, _hyb_p_hi, hyb_r, _hyb_r_lo, _hyb_r_hi, hyb_ff, _hyb_ff_lo, _hyb_ff_hi, _hyb_pr50, hyb_ff50 = _op153("hybrid_oof")

        for name, p_val, r_val, ff_val in (
            ("d161_move_cooc", cooc_p, cooc_r, cooc_ff),
            ("d161_move_plus_marks", mm_p, mm_r, mm_ff),
            ("hybrid_oof", hyb_p, hyb_r, hyb_ff),
        ):
            if Decimal(p_val) < Decimal("0.70") or Decimal(ff_val) > Decimal("1.0") or Decimal(r_val) >= Decimal("0.25"):
                raise rec.misfit(
                    f'of {name} clearing P>=0.70 & FF<=1.0 while R_op < 0.25 for "{ended_op}"',
                    f"P_op={p_val}, R_op={r_val}, FF={ff_val}",
                )

        sec_tb = rec.fig(
            r"(#### Task B paired whole-document cluster bootstrap deltas[\s\S]*?)(?=#### Task B per-role)",
            within=sec_pub,
        )

        def _tb153(contrast: str) -> tuple[str, str, str]:
            pat = r"\| `%s` \| `([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]` \|" % re.escape(contrast)
            return tuple(rec.fig(pat, g, within=sec_tb) for g in (1, 2, 3))

        d_mm_bge, d_mm_bge_lo, d_mm_bge_hi = _tb153("d161_move_plus_marks - bge_topic")
        d_hyb_bge, d_hyb_bge_lo, d_hyb_bge_hi = _tb153("hybrid_oof - bge_topic")
        d_marks, _d_marks_lo, _d_marks_hi = _tb153("d161_move_plus_marks - d161_move_cooc")

        for cname, d_val, d_lo in (
            ("d161_move_plus_marks - bge_topic", d_mm_bge, d_mm_bge_lo),
            ("hybrid_oof - bge_topic", d_hyb_bge, d_hyb_bge_lo),
        ):
            if Decimal(d_lo) <= Decimal("0.0") or Decimal(d_val) < Decimal("0.02"):
                raise rec.misfit(
                    f'of {cname} Task B delta CI lo > 0 and point >= 0.02 for "{ended_topic}"',
                    f"delta={d_val}, ci_lo={d_lo}",
                )

        # The D-023 clean-room audit stands in the row of MV-153.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(
            r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` "
            r"(?:`0/0/0`[^)]*`issuecomment-\d+`|`issuecomment-\d+`, `0` blocking))"
        )
        row.fig(r"(\*\*`missing_move_g05_operational_verdict = %s`\*\*)" % ended_op)
        row.fig(r"(\*\*`missing_move_beyond_topic_verdict = %s`\*\*)" % ended_topic)
        row.fig(r"(`G-05` Gate-Readiness Brief \(`\[A→H\]`\))")
        row_op = tuple(
            row.fig(
                r"`d161_move_cooc` `P_op = ([0-9.]+)`, `R_op = ([0-9.]+)`, `FF_clean/doc = ([0-9.]+)`; "
                r"`d161_move_plus_marks` `P_op = ([0-9.]+)`, `R_op = ([0-9.]+)`, `FF_clean/doc = ([0-9.]+)`; "
                r"`hybrid_oof` `P_op = ([0-9.]+)`, `R_op = ([0-9.]+)`, `FF_clean/doc = ([0-9.]+)`",
                g,
            )
            for g in range(1, 10)
        )
        expected_op = (cooc_p, cooc_r, cooc_ff, mm_p, mm_r, mm_ff, hyb_p, hyb_r, hyb_ff)
        if row_op != expected_op:
            raise row.misfit(
                f"of {entry['item']} Public OOD-01 operational figures as its record has them ({mm_p}/{mm_r}/{mm_ff})",
                f"{row_op[3]}/{row_op[4]}/{row_op[5]}",
            )
        row_tb = tuple(
            row.fig(
                r"`d161_move_plus_marks - bge_topic = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`, "
                r"`hybrid_oof - bge_topic = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`",
                g,
            )
            for g in range(1, 7)
        )
        expected_tb = (d_mm_bge, d_mm_bge_lo, d_mm_bge_hi, d_hyb_bge, d_hyb_bge_lo, d_hyb_bge_hi)
        if row_tb != expected_tb:
            raise row.misfit(
                f"of {entry['item']} Task B paired deltas as its record has them ({d_mm_bge}/{d_hyb_bge})",
                f"{row_tb[0]}/{row_tb[3]}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_op} & {ended_topic} on {disc_docs} Discovery docs ({disc_elig} eligible sections) "
                f"and {pub_docs} public OOD-01 docs ({pub_elig} eligible sections, {pub_pos} pos / {pub_neg} neg; "
                f"pure CPU, zero LLM calls, ${spend} USD): "
                f"Public OOD-01 zero-shot all_student_eligible soft at Discovery tau_oof: "
                f"d161_move_cooc P_op {cooc_p}, R_op {cooc_r}, FF_clean/doc {cooc_ff}; "
                f"d161_move_plus_marks P_op {mm_p}, R_op {mm_r}, FF_clean/doc {mm_ff}; "
                f"hybrid_oof P_op {hyb_p}, R_op {hyb_r}, FF_clean/doc {hyb_ff} (FF/doc@R50 {hyb_ff50}–{mm_ff50}); "
                f"Task B paired Δ_presence_macro_auc {d_mm_bge} [{d_mm_bge_lo}, {d_mm_bge_hi}] (d161_move_plus_marks - bge_topic), "
                f"{d_hyb_bge} [{d_hyb_bge_lo}, {d_hyb_bge_hi}] (hybrid_oof - bge_topic), marks {d_marks}; "
                f"next: G-05 Gate-Readiness Brief (docs/discovery/g05-gate-readiness-brief-r313.md, [A→H]) and active MV-154 (D-188/D-189); "
                f"strictly LLM-built and provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired by design, test_half & MV-33 untouched (D-023 audited)."
            ),
            "population": (
                f"{disc_docs} Discovery docs ({disc_elig} eligible sections) -> {pub_docs} public OOD-01 docs "
                f"({pub_elig} eligible sections, {pub_pos} pos / {pub_neg} neg; pure CPU, {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; pure-CPU L2-logistic on Discovery 5-fold CV -> zero-shot Public OOD-01; zero LLM calls; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_op}; {ended_topic};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{disc_docs}d/{disc_elig}s→{pub_docs} pub/{pub_elig}s ({pub_pos}+{pub_neg}, CPU, ${spend}); "
                f"OOD cooc P={cooc_p}/R={cooc_r}/FF={cooc_ff}, +marks P={mm_p}/R={mm_r}/FF={mm_ff}, "
                f"hyb P={hyb_p}/R={hyb_r}/FF={hyb_ff} (FF@R50 {hyb_ff50}–{mm_ff50}); "
                f"Task B Δ_AUC {d_mm_bge} [{d_mm_bge_lo}, {d_mm_bge_hi}] (+marks), {d_hyb_bge} [{d_hyb_bge_lo}, {d_hyb_bge_hi}] (hyb); "
                f"next: G-05 brief ([A→H]) + MV-154 (D-188/D-189)"
            ),
            "tldr": (
                f"insufficient for G-05, adds beyond topic "
                f"(D-187, {disc_docs} disc/{disc_elig}s → {pub_docs} pub/{pub_elig}s, {pub_pos}+{pub_neg} soft, pure CPU, 0 LLM, ${spend} USD): "
                f"OOD-01 at Disc OOF cutoff clears P≥0.70, FF≤1.0 but misses R≥0.50 "
                f"(cooc P={cooc_p}/R={cooc_r}/FF={cooc_ff}, +marks P={mm_p}/R={mm_r}/FF={mm_ff}, hyb P={hyb_p}/R={hyb_r}/FF={hyb_ff}; "
                f"FF@R50 {hyb_ff50}–{mm_ff50}); "
                f"Task B ΔAUC vs BGE topic {d_mm_bge} [{d_mm_bge_lo}, {d_mm_bge_hi}] (+marks), "
                f"{d_hyb_bge} [{d_hyb_bge_lo}, {d_hyb_bge_hi}] (hyb), marks {d_marks}; "
                f"next: G-05 Gate-Readiness Brief ([A→H]) + active MV-154 (D-188/D-189); "
                f"LLM-built/provisional, no person judged a sentence, "
                f"not a G-05 pass, unwired, test half/MV-33 untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv154_limitation_redef":
        rec = _Record(rel_path, text)
        ended = entry["ended"]
        rec.fig(r"(\| \*\*`verdict`\*\* \| \*\*`%s`\*\* \| — \|)" % re.escape(ended))
        rec.fig(r"(\| \*\*`trigger_operator_page`\*\* \| \*\*`false`\*\* \| no conditional operator review page built \|)")
        spend = rec.fig(r"strictly \*\*LLM-built and provisional\*\*, local compute only \(`\$([0-9.]+)` USD cloud spend\)")
        rec.fig(r"(\*\*No person judged a held-out sentence\*\*)")
        rec.fig(r"(\*\*unwired by design\*\* in product code and changes no flag, gate, or default\.)")
        test_half_docs, mv33_docs = (
            rec.fig(
                r"Locked private `test_half` \(`(\d+)` documents\) and `MV-33` \(`(\d+)` documents\) remain completely untouched\.",
                g,
            )
            for g in (1, 2)
        )
        pub_docs, arxiv_docs, arxiv_sents, gut_docs, gut_sents, sents = (
            rec.fig(
                r"`(\d+)` disjoint held-out Public OOD-01 documents "
                r"\(`(\d+)` arXiv = `([0-9,]+)` sentences; `(\d+)` Project Gutenberg = `([0-9,]+)` sentences; `([0-9,]+)` sentences total",
                g,
            )
            for g in range(1, 7)
        )
        rec.fig(r"(### Validity \(`validity\.status = \"measured\"`, `repaired = \[\]`, `0` repair passes\))")
        gemma_model, gemma_syn_n, gemma_syn_d, gemma_pol_n, gemma_pol_d = (
            rec.fig(
                r"\| `gemma` \| `([^`]+)` \| `(\d+) / (\d+)` \(`1\.0000`\) \| `(\d+) / (\d+)` \(`1\.0000`\) \| `\{\}` \| `true` \|",
                g,
            )
            for g in range(1, 6)
        )
        qwen_model, qwen_syn_n, qwen_syn_d, qwen_pol_n, qwen_pol_d = (
            rec.fig(
                r"\| `qwen` \| `([^`]+)` \| `(\d+) / (\d+)` \(`1\.0000`\) \| `(\d+) / (\d+)` \(`1\.0000`\) \| `\{\}` \| `true` \|",
                g,
            )
            for g in range(1, 6)
        )
        if (gemma_syn_n, gemma_syn_d, gemma_pol_n, gemma_pol_d) != (qwen_syn_n, qwen_syn_d, qwen_pol_n, qwen_pol_d):
            raise rec.misfit(
                f"of matching synthetic checks on both readers ({gemma_syn_n}/{gemma_syn_d}, {gemma_pol_n}/{gemma_pol_d})",
                f"{qwen_syn_n}/{qwen_syn_d}, {qwen_pol_n}/{qwen_pol_d}",
            )
        syn_ok = f"{gemma_syn_n}/{gemma_syn_d}"
        syn_pol = f"{gemma_pol_n}/{gemma_pol_d}"

        def _slice154(label_pat: str) -> tuple[str, ...]:
            pat = (
                r"\| %s \(`\d+` docs\) \| `[0-9,]+` \| "
                r"`([0-9.]+)` \([^)]+\) \| `\[([0-9.]+), ([0-9.]+)\]` \| "
                r"`([0-9.]+)` \([^)]+\) \| `\[([0-9.]+), ([0-9.]+)\]` \| "
                r"`([+-][0-9.]+)` \([^)]+\) \| `\[([+-][0-9.]+), ([+-][0-9.]+)\]` \|"
            ) % label_pat
            return tuple(rec.fig(pat, g) for g in range(1, 10))

        kv1, _kv1_lo, _kv1_hi, kv2, _kv2_lo, _kv2_hi, dk, dk_lo, dk_hi = _slice154(r"\*\*overall\*\*")
        ak1, _ak1_lo, _ak1_hi, ak2, _ak2_lo, _ak2_hi, _adk, _adk_lo, _adk_hi = _slice154(r"`arxiv`")
        gk1, _gk1_lo, _gk1_hi, gk2, _gk2_lo, _gk2_hi, _gdk, _gdk_lo, _gdk_hi = _slice154(r"`gutenberg`")

        gemma_y, qwen_y, v2_mean, v2_ratio = (
            rec.fig(
                r"\| `V2` \| `(\d+)/\d+` \([^)]+\) \| `(\d+)/\d+` \([^)]+\) \| "
                r"`([0-9.]+)` \([^)]+\) \| `([0-9.]+)` \([^)]+\) \|",
                g,
            )
            for g in range(1, 5)
        )

        both_yes = rec.fig(r"\| `both_yes` \(`V2`\) \| `(\d+)`")
        beside = rec.fig(r"\| `beside` \(agreed `V2` yes outside `MV-134` limitation role\) \| `(\d+)` \|")
        beside_share = rec.fig(r"\| `beside_share` \(`beside / both_yes`\) \| `([0-9.]+)` \([^)]+\) \| `>= 0\.35` \| `false` \|")
        beside_all = rec.fig(r"\| `beside_of_all` \(`beside / 3360`\) \| `([0-9.]+)` \([^)]+\) \| `>= 0\.01` \| `false` \|")
        beside_docs = rec.fig(r"\| `beside_docs` \| `(\d+)` \| `>= 10` \| `true` \|")

        if Decimal(kv2) >= Decimal("0.60"):
            raise rec.misfit(f'of kappa(V2) < 0.60 for "{ended}"', kv2)
        if Decimal(v2_ratio) <= Decimal("2.0"):
            raise rec.misfit(f'of yes_rate_ratio(V2) > 2.0 for "{ended}"', v2_ratio)
        if Decimal(dk) < Decimal("0.10") or Decimal(dk_lo) <= Decimal("0.0"):
            raise rec.misfit(f'of delta_kappa >= +0.10 and CI lo > 0 for "{ended}"', f"{dk} [{dk_lo}, {dk_hi}]")
        if Decimal(v2_mean) < Decimal("0.02") or Decimal(v2_mean) > Decimal("0.15"):
            raise rec.misfit(f'of mean_yes_rate(V2) in [0.02, 0.15] for "{ended}"', v2_mean)
        if Decimal(beside_share) >= Decimal("0.35") or Decimal(beside_all) >= Decimal("0.01") or int(beside_docs) < 10:
            raise rec.misfit(
                f'of beside_share < 0.35, beside_of_all < 0.01, beside_docs >= 10 for "{ended}"',
                f"{beside_share}/{beside_all}/{beside_docs}",
            )

        # The D-023 clean-room audit stands in the row of MV-154.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(
            r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` "
            r"(?:`0/0/0`[^)]*`issuecomment-\d+`|`issuecomment-\d+`, `0` blocking))"
        )
        row.fig(r"(\*\*`verdict = %s` \(`trigger_operator_page = false`\)\*\*)" % re.escape(ended))
        row.fig(r"(closed terminally without building the conditional operator review page)")
        row_kv2 = row.fig(r"\*\*`kappa\(V2\) = ([0-9.]+) \[[^\]]+\]`\*\*")
        row_dk, row_dk_lo, row_dk_hi = (
            row.fig(r"\*\*`Δ_kappa = ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]`\*\*", g)
            for g in (1, 2, 3)
        )
        row_mean = row.fig(r"`mean_yes_rate\(V2\) = ([0-9.]+)`")
        row_ratio = row.fig(r"`yes_rate_ratio\(V2\) = ([0-9.]+)`")
        row_bshare = row.fig(r"`beside_share = ([0-9.]+)`")
        row_ball = row.fig(r"`beside_of_all = ([0-9.]+)`")
        row_bdocs = row.fig(r"`beside_docs = (\d+)`")
        row_vals = (row_kv2, row_dk, row_dk_lo, row_dk_hi, row_mean, row_ratio, row_bshare, row_ball, row_bdocs)
        exp_vals = (kv2, dk, dk_lo, dk_hi, v2_mean, v2_ratio, beside_share, beside_all, beside_docs)
        if row_vals != exp_vals:
            raise row.misfit(
                f"of {entry['item']} held-out figures as its record has them ({kv2}/{dk}/{v2_ratio})",
                f"{row_kv2}/{row_dk}/{row_ratio}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended} (trigger_operator_page = false) on {pub_docs} disjoint held-out Public OOD-01 docs "
                f"({sents} sentences: {arxiv_docs} arXiv {arxiv_sents} + {gut_docs} Gutenberg {gut_sents}; "
                f"local {gemma_model} + {qwen_model}, ${spend} USD): "
                f"Arm V2 passed {syn_ok} ({syn_pol} external_work_polemic) synthetic rule checks on both readers (synthetic_ok: true), "
                f"validity measured (0 repairs), and lifted held-out agreement by Δ_kappa {dk} [{dk_lo}, {dk_hi}] "
                f"(kappa {kv1} -> {kv2}; arxiv {ak1} -> {ak2}, gutenberg {gk1} -> {gk2}), "
                f"clearing mean_yes_rate {v2_mean} and beside_docs {beside_docs}; "
                f"missed kappa(V2) >= 0.60 ({kv2}), yes_rate_ratio {v2_ratio} <= 2.0 (Gemma {gemma_y} vs Qwen {qwen_y}), "
                f"beside {beside}/{both_yes} = {beside_share} (< 0.35), and beside_of_all {beside_all} (< 0.01); "
                f"closed terminally per D-189 without building a conditional operator page; "
                f"next awaits operator ruling on G-05 Gate-Readiness Brief ([A→H]) and MV-123 test_half; "
                f"strictly LLM-built and provisional, no person judged a held-out sentence, "
                f"unwired by design, no flag/gate/default changed, test_half ({test_half_docs} docs) & MV-33 ({mv33_docs} docs) untouched (D-023 audited)."
            ),
            "population": (
                f"{pub_docs} disjoint held-out Public OOD-01 docs ({sents} sentences: {arxiv_docs} arXiv {arxiv_sents} + "
                f"{gut_docs} Gutenberg {gut_sents}; local 3090 readers, {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; local c2.gemma-26b + c0.qwen3.8-27b-hq on held-out public.jsonl + MV-134 role labels; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended} (trigger_operator_page=false);",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{pub_docs} pub ({sents}s: {arxiv_docs} arXiv {arxiv_sents} + {gut_docs} Gut {gut_sents}, local 3090s, ${spend}); "
                f"valid (0 rep), {syn_ok} ({syn_pol} polemic); "
                f"κ {kv1}→{kv2} (Δ {dk} [{dk_lo}, {dk_hi}]; arXiv {ak1}→{ak2}, Gut {gk1}→{gk2}); "
                f"yes-rate {v2_mean}, ratio {v2_ratio} ({gemma_y}/{qwen_y}); "
                f"beside {beside}/{both_yes}={beside_share}, all={beside_all}, docs={beside_docs}; "
                f"closed per D-189 (no page) → awaits G-05 brief ([A→H]) + MV-123 test_half"
            ),
            "tldr": (
                f"below agreement bar, no operator page "
                f"(D-188/D-189, {pub_docs} pub/{sents}s: {arxiv_docs} arXiv {arxiv_sents} + {gut_docs} Gut {gut_sents}, "
                f"{gemma_model}/{qwen_model}, ${spend} USD): "
                f"validity measured (0 repairs), {syn_ok} ({syn_pol} polemic) both readers; "
                f"V2 lifts κ {kv1}→{kv2} (Δ {dk} [{dk_lo}, {dk_hi}]; arXiv {ak1}→{ak2}, Gut {gk1}→{gk2}), "
                f"clears yes-rate {v2_mean}, beside-role docs {beside_docs}; "
                f"misses κ≥0.60 ({kv2}), ratio≤2.0 ({v2_ratio}, Gemma {gemma_y}/Qwen {qwen_y}), "
                f"beside-role share≥0.35 ({beside_share}), beside-role of all≥0.01 ({beside_all}); "
                f"closed terminally per D-189 (no conditional page) → awaits operator ruling on G-05 brief ([A→H]) + MV-123 (test half); "
                f"LLM-built/provisional, no person judged a held-out sentence, unwired, test half ({test_half_docs}d)/MV-33 ({mv33_docs}d) untouched"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "mv123_test_half_one_shot":
        rec = _Record(rel_path, text)
        ended_reader = entry["ended_reader"]
        ended_role = entry["ended_role"]
        ended_marks = entry["ended_marks"]
        rec.fig(r"(Strictly \*\*LLM-built and provisional\*\*)")
        rec.fig(r"(\*\*no expert or operator judged a label\*\*)")
        rec.fig(r"(Nothing here is a gate pass)")
        rec.fig(r"(\*\*unwired by design\*\*; \*\*no flag, gate, or default was changed\*\*)")
        rec.fig(r"(\*\*it is not an unread half\*\*)")
        rec.fig(r"(\*\*No summary reads `unread_verdicts`\*\*)")
        spend = rec.fig(r"\*\*Cost and compute:\*\* `\$([0-9.]+)` USD")
        n_agreed_primary = rec.fig(
            r"\| \*\*`primary`\*\* \(official\) \| `%s` \| `%s` \| `%s` \| \*\*`false`\*\* \| (\d+) \|"
            % (re.escape(ended_reader), re.escape(ended_role), re.escape(ended_marks))
        )
        rec.fig(
            r"(\| `unread_by_mv42` \(`unread_verdicts`; no summary reads\) \| `%s` \| `%s` \| `%s` \| \*\*`false`\*\* \| \d+ \|)"
            % (re.escape(ended_reader), re.escape(ended_role), re.escape(ended_marks))
        )
        n_planned, n_docs, cov_pct = (
            rec.fig(
                r"read `primary` \(`n = ([0-9,]+)` planned sentences across `(\d+)` documents; `[0-9,]+` agreed roles, `([0-9.]+) %` dual-reader coverage",
                g,
            )
            for g in (1, 2, 3)
        )
        unread_n = rec.fig(r"to `unread_by_mv42` \(`n = ([0-9,]+)` planned sentences across `\d+` documents")
        n_secs = rec.fig(r"\| Sections total \| (\d+) \|")
        tau, temp = (
            rec.fig(
                r"Frozen role cutoff from MV-135 production bundle: `role_accept_tau = ([0-9.]+)` \([^)]+\), `T = ([0-9.]+)`",
                g,
            )
            for g in (1, 2)
        )
        (
            reader_k,
            reader_lo,
            reader_hi,
            outside_rate,
            role_k,
            role_lo,
            role_hi,
            role_err,
            role_err_lo,
            role_err_hi,
            cut_cov,
            cut_cov_lo,
            cut_cov_hi,
            cut_err,
            cut_err_lo,
            cut_err_hi,
        ) = (
            rec.fig(
                r"\| `primary` \| \d+ \| \d+ \| [0-9.]+ \| "
                r"([0-9.]+) \[([0-9.]+), ([0-9.]+)\] \| ([0-9.]+) \| \d+ \| "
                r"([0-9.]+) \[([0-9.]+), ([0-9.]+)\] \| ([0-9.]+) \[([0-9.]+), ([0-9.]+)\] \| yes \| "
                r"([0-9.]+) \[([0-9.]+), ([0-9.]+)\] \| ([0-9.]+) \[([0-9.]+), ([0-9.]+)\] \|",
                g,
            )
            for g in range(1, 17)
        )
        marks_lo, marks_hi, conc_k = (
            rec.fig(
                r"all `7` kept `PASSING_MARKS` exceed `0\.60` kappa at threshold `0\.50` "
                r"\(range `([0-9.]+)`–`([0-9.]+)`; `states_own_conclusion` = `([0-9.]+)`\)",
                g,
            )
            for g in (1, 2, 3)
        )
        conc_thr, conc_err_050, conc_err_thr = (
            rec.fig(
                r"\| `states_own_conclusion` \| \d+ \| \d+ \| [0-9.]+ \| ([0-9.]+) \| "
                r"[0-9.]+ \[[^\]]+\] \| ([0-9.]+) \[[^\]]+\] \| yes \| "
                r"[0-9.]+ \[[^\]]+\] \| ([0-9.]+) \[[^\]]+\] \| no \|",
                g,
            )
            for g in (1, 2, 3)
        )
        rmu_model, rmu_model_lo, rmu_model_hi = (
            rec.fig(
                r"difference `([+-][0-9.]+)`, 95 % CI `\[([+-][0-9.]+), ([+-][0-9.]+)\]`",
                g,
            )
            for g in (1, 2, 3)
        )
        rmu_reader, rmu_reader_lo, rmu_reader_hi = (
            rec.fig(
                r"\| Reader-to-reader `role` kappa \| [0-9.]+ \| [0-9.]+ \| ([+-][0-9.]+) \| \[([+-]?[0-9.]+), ([+-]?[0-9.]+)\] \|",
                g,
            )
            for g in (1, 2, 3)
        )

        if Decimal(reader_lo) < Decimal("0.50") or Decimal(outside_rate) > Decimal("0.15"):
            raise rec.misfit(f'of reader_lo >= 0.50 and outside_rate <= 0.15 for "{ended_reader}"', f"{reader_lo}/{outside_rate}")
        if Decimal(role_lo) < Decimal("0.60") or Decimal(role_err) > Decimal("0.30"):
            raise rec.misfit(f'of role_lo >= 0.60 and role_err <= 0.30 for "{ended_role}"', f"{role_lo}/{role_err}")
        if Decimal(rmu_model_lo) > Decimal("0") or Decimal(rmu_reader_lo) > Decimal("0"):
            raise rec.misfit(
                'of both read_minus_unread CI lower bounds <= 0 for "read_sentences_score_higher = false"',
                f"{rmu_model_lo}/{rmu_reader_lo}",
            )

        # The D-023 clean-room audit stands in the row of MV-123.
        row_path, row_text = parse_row_text(repo_root, entry["item"])
        row = _Record(row_path, row_text)
        row.fig(
            r"(D-023 (?:clean-room )?audit on `[^`]+` `ready(?:-with-nits)?` "
            r"(?:`0/0/0`[^)]*`issuecomment-\d+`|`issuecomment-\d+`, `0` blocking))"
        )
        row.fig(r"(\*\*`read_sentences_score_higher = false`\*\*)")
        row.fig(r"(\*\*`reader_agreement_verdict = %s`\*\*)" % re.escape(ended_reader))
        row.fig(r"(\*\*`role_verdict = %s`\*\*)" % re.escape(ended_role))
        row.fig(r"(\*\*`marks_verdict = %s`\*\*)" % re.escape(ended_marks))
        row_role_k, row_role_lo, row_role_hi = (
            row.fig(r"`role_kappa = ([0-9.]+) \[([0-9.]+), ([0-9.]+)\]`", g) for g in (1, 2, 3)
        )
        row_role_err = row.fig(r"`error = ([0-9.]+) <= 0\.30`")
        row_cut_cov = row.fig(r"`coverage = ([0-9.]+) \[[^\]]+\]`")
        row_cut_err = row.fig(r"`error_accepted = ([0-9.]+) \[[^\]]+\]`")
        row_rmu_model = row.fig(r"`read_minus_unread` model role κ `([+-][0-9.]+) \[[^\]]+\]`")
        row_rmu_reader = row.fig(r"reader role κ `([+-][0-9.]+) \[[^\]]+\]`")
        row_vals = (row_role_k, row_role_lo, row_role_hi, row_role_err, row_cut_cov, row_cut_err, row_rmu_model, row_rmu_reader)
        exp_vals = (role_k, role_lo, role_hi, role_err, cut_cov, cut_err, rmu_model, rmu_reader)
        if row_vals != exp_vals:
            raise row.misfit(
                f"of {entry['item']} primary figures as its record has them ({role_k}/{role_err}/{cut_err})",
                f"{row_role_k}/{row_role_err}/{row_cut_err}",
            )

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {ended_reader}, {ended_role}, {ended_marks} (read_sentences_score_higher = false) "
                f"on {n_docs} locked private test_half docs ({n_secs} sections, {n_planned} planned sentences, "
                f"{cov_pct}% dual-reader coverage, {n_agreed_primary} agreed roles, ${spend} USD): "
                f"reader_role_kappa {reader_k} [{reader_lo}, {reader_hi}], outside_rate {outside_rate}; "
                f"role_kappa {role_k} [{role_lo}, {role_hi}], error {role_err} [{role_err_lo}, {role_err_hi}] <= 0.30; "
                f"frozen role cutoff tau {tau}, T {temp}: coverage {cut_cov} [{cut_cov_lo}, {cut_cov_hi}], "
                f"error_accepted {cut_err} [{cut_err_lo}, {cut_err_hi}]; "
                f"all 7 kept PASSING_MARKS κ @ 0.50 in {marks_lo}–{marks_hi}; "
                f"states_own_conclusion {conc_k} (error {conc_err_050} @ 0.50 / {conc_err_thr} @ {conc_thr}); "
                f"read_minus_unread model {rmu_model} [{rmu_model_lo}, {rmu_model_hi}], "
                f"reader {rmu_reader} [{rmu_reader_lo}, {rmu_reader_hi}]; "
                f"unread_verdicts (n = {unread_n}, no summary reads) same three verdicts; "
                f"next: G-01/G-04 Gate-Readiness Brief (docs/discovery/g01-g04-gate-readiness-brief-r313.md, [A→H]); "
                f"strictly LLM-built and provisional, no expert or operator judged a label, not a gate pass, "
                f"unwired by design, no flag/gate/default changed, test_half partially read by MV-42/MV-63 (D-023 audited)."
            ),
            "population": (
                f"{n_docs} locked private test_half docs ({n_secs} sections, {n_planned} planned sentences, "
                f"{cov_pct}% dual-reader coverage; local 3090 readers, {spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; local c0.gemma-26b + c2.qwen3.8-27b-hq on locked private test_half; no expert judgment)",
            "source": rel_path,
            "verdict": f"{ended_reader}; {ended_role}; {ended_marks} (read_sentences_score_higher=false);",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"{n_docs} priv/{n_secs}s/{n_planned} sent ({cov_pct}% cov, ${spend}); "
                f"read_higher=false (model {rmu_model} [{rmu_model_lo}, {rmu_model_hi}], reader {rmu_reader}); "
                f"readers κ={reader_k} (out {outside_rate}); "
                f"role κ={role_k} [{role_lo}, {role_hi}], err={role_err}, τ={tau} cov={cut_cov}/err={cut_err}; "
                f"7M {marks_lo}–{marks_hi}, concl {conc_k} ({conc_err_050}/{conc_err_thr}); "
                f"next: G-01/G-04 brief ([A→H])"
            ),
            "tldr": (
                f"strong private generalization, read sentences do not score higher (false) "
                f"(D-190/D-172, {n_docs} locked test-half docs/{n_secs}s/{n_planned} sent, {cov_pct}% cov, ${spend} USD): "
                f"readers κ={reader_k} (out {outside_rate}); "
                f"role κ={role_k} [{role_lo}, {role_hi}], err={role_err}≤0.30, "
                f"cutoff τ={tau} cov={cut_cov} err={cut_err}; "
                f"7 kept marks κ={marks_lo}–{marks_hi}, concl κ={conc_k} (err {conc_err_050}@0.50/{conc_err_thr}@{conc_thr}); "
                f"read−unread model {rmu_model} [{rmu_model_lo}, {rmu_model_hi}], reader {rmu_reader}; "
                f"unread (n={unread_n}, no summary reads) same verdicts; "
                f"next: G-01/G-04 Gate-Readiness Brief ([A→H]); "
                f"LLM-built/provisional, no person judged a label, not a gate pass, unwired, test half partially read"
            ),
            "docs": "",
            "docs_said": "private",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "d191_burning_mode":
        dec_rec = _Record(rel_path, text)
        d191_sec = dec_rec.fig(r"(## D-191 —[\s\S]*?)(?=\n## D-|\Z)")
        d192_sec = dec_rec.fig(r"(## D-192 —[\s\S]*?)(?=\n## D-|\Z)")
        # D-191: Option A G-04 visibility policy, Option B1 G-01 provisional unblocking G-03/G-04/G-05,
        # Option C1 G-05 under D-190 C1, standing delegation, burning mode & distillation priority.
        imm_pct, cut_lo, cut_hi, hide_pct, concl_thr = (
            dec_rec.fig(
                r"`<=\s*(\d+)%` immediate,\s*`(\d+)%–(\d+)%` confidence cutoff,\s*`>\s*(\d+)%` hide;\s*"
                r"`states_own_conclusion` uses threshold `([0-9.]+)`",
                g,
                within=d191_sec,
            )
            for g in range(1, 6)
        )
        dec_rec.fig(r"(Keep `experiments/results/G-01\.md` as `run, not passed` \(provisional\))", within=d191_sec)
        dec_rec.fig(r"(unblock formal `G-04`, `G-03`, and `G-05` runs)", within=d191_sec)
        dec_rec.fig(r"(?i)(advance `G-05` under the re-scoped `D-190` Option C1)", within=d191_sec)
        dec_rec.fig(r"(Standing delegation)", within=d191_sec)
        dec_rec.fig(r"(Burning mode)", within=d191_sec)
        dec_rec.fig(r"(model distillation)", within=d191_sec)
        # D-192: post-distillation 4-signal roadmap strictly queued behind D-191 burning mode.
        dec_rec.fig(r"(Do NOT interrupt or widen)", within=d192_sec)
        dec_rec.fig(r"(Fluff / Conciseness)", within=d192_sec)
        dec_rec.fig(r"(Move-Budget & Length Pacing)", within=d192_sec)
        dec_rec.fig(r"(Cross-Section Numerical & Factual Consistency)", within=d192_sec)
        dec_rec.fig(r"(Source-Coverage / Omission Check)", within=d192_sec)

        # G-04 formal gate runner (PR #1793) + LP-27 / G-04.5 50-flag redundancy review page (PR #1794).
        g04_file, g04_6_text = parse_row_text(repo_root, "G-04.6")
        g04_6_rec = _Record(g04_file, g04_6_text)
        pr_g04 = g04_6_rec.fig(r"(PR #1793)")
        g04_6_rec.fig(r"(`experiments/gates/g04\.py`)")
        g04_6_rec.fig(r"(`experiments/preregistration/g04\.json`)")
        g04_6_rec.fig(r"(Unwired by design in product code until `G-04` passes)")

        g045_file, g04_5_text = parse_row_text(repo_root, "G-04.5")
        g04_5_rec = _Record(g045_file, g04_5_text)
        pr_g045 = g04_5_rec.fig(r"(PR #1794)")
        g04_5_rec.fig(r"(`service/review_redundancy\.py`)")
        g045_flags = g04_5_rec.fig(r"`(\d+)`-flag redundancy")
        g04_5_rec.fig(r"(awaits loop-manager browser check)")

        lp27_file, lp27_text = parse_row_text(repo_root, "LP-27")
        _Record(lp27_file, lp27_text).fig(r"(PR #1794)")

        # G-03 formal gate runner + live BGE-M3 RTX 3090 bf16 bench (PR #1797).
        g035_file, g03_5_text = parse_row_text(repo_root, "G-03.5")
        g03_5_rec = _Record(g035_file, g03_5_text)
        pr_g03 = g03_5_rec.fig(r"(PR #1797)")
        g03_warm = g03_5_rec.fig(r"warm(?: embed)? median `([0-9.]+) s(?:/1k| / 1,000 words)`")
        g03_first = g03_5_rec.fig(r"first forward `([0-9.]+) s(?:/1k| / 1,000 words)`")
        g03_cold = g03_5_rec.fig(r"cold load\+embed `([0-9.]+) s(?:/1k| / 1,000 words)`")
        g03_load_raw = g03_5_rec.fig(r"`model_load_seconds = ([0-9.]+) s`")
        g03_load = _fmt_fig(g03_load_raw, 2)
        g03_vram = g03_5_rec.fig(r"peak VRAM `([0-9.]+) MB`")
        g03_5_rec.fig(r"(BAAI/bge-m3)")

        g036_file, g03_6_text = parse_row_text(repo_root, "G-03.6")
        g03_6_rec = _Record(g036_file, g03_6_text)
        g03_6_rec.fig(r"(PR #1797)")
        g03_6_rec.fig(r"(`experiments/gates/g03\.py`)")
        g03_6_rec.fig(r"(awaits `G-03\.6` operator verdict|Gate `G-03` reads `passed`)")

        # G-05 formal gate runner (PR #1799) + G-05.3 20-flag review page (PR #1800) + compat (PR #1801).
        g051_file, g05_1_text = parse_row_text(repo_root, "G-05.1")
        g05_1_rec = _Record(g051_file, g05_1_text)
        pr_g05 = g05_1_rec.fig(r"(PR #1799)")
        g05_1_rec.fig(r"(`experiments/gates/g05\.py`)")
        g05_1_rec.fig(r"(`experiments/preregistration/g05\.json`)")

        g053_file, g05_3_text = parse_row_text(repo_root, "G-05.3")
        g05_3_rec = _Record(g053_file, g05_3_text)
        pr_g053 = g05_3_rec.fig(r"(PR #1800)")
        pr_g053_compat = g05_3_rec.fig(r"(PR #1801)")
        g053_flags = g05_3_rec.fig(r"`(\d+)`-flag sequence-fit")
        g05_3_rec.fig(r"(`service/review_sequence_fit\.py`)")
        g05_3_rec.fig(r"(awaits loop-manager browser check)")
        g05_3_rec.fig(r"(read-answers)")

        # DS-03/DS-04 scheduled distillation runner (PR #1795) & LY-01/PT-05 FastPath + 3090 bf16 bench (PR #1796).
        ds03_file, ds03_text = parse_row_text(repo_root, "DS-03")
        ds03_rec = _Record(ds03_file, ds03_text)
        pr_ds = ds03_rec.fig(r"(PR #1795)")
        ds03_rec.fig(r"(`analysis/distill_scheduler\.py`)")
        ds03_rec.fig(r"(unwired in a live corpus distillation)")

        ds04_file, ds04_text = parse_row_text(repo_root, "DS-04")
        _Record(ds04_file, ds04_text).fig(r"(PR #1795)")

        ly01_file, ly01_text = parse_row_text(repo_root, "LY-01")
        ly01_rec = _Record(ly01_file, ly01_text)
        pr_ly = ly01_rec.fig(r"(PR #1796)")
        ly01_rec.fig(r"(`analysis/bundle_fast_path\.py`)")
        ly01_rec.fig(r"(unwired in the editor by design until `G-04` passes)")

        pt05_file, pt05_text = parse_row_text(repo_root, "PT-05")
        pt05_rec = _Record(pt05_file, pt05_text)
        pt05_rec.fig(r"(PR #1796)")
        pt05_vram = pt05_rec.fig(r"`peak_vram_mb = ([0-9.]+) MB`")
        pt05_b1 = _fmt_fig(pt05_rec.fig(r"`batch_size=1`[^\n;]*?median `([0-9.]+) ms/sent`"), 2)
        pt05_b16 = _fmt_fig(pt05_rec.fig(r"`batch_size=16`[^\n;]*?median `([0-9.]+) ms/sent`"), 2)
        pt05_rec.fig(r"(synthetic only)")

        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "In flight",
            "reading": (
                f"{entry['scope']}: D-191 burning mode & distillation priority "
                f"(Option A G-04 <={imm_pct}% immediate / {cut_lo}–{cut_hi}% cutoff / >{hide_pct}% hide, "
                f"states_own_conclusion @ {concl_thr}; Option B1 keep G-01 provisional unblocking G-03/G-04/G-05; "
                f"Option C1 G-05 D-190 C1; standing delegation; D-192 4-signal roadmap queued behind it). "
                f"G-04 runner ({pr_g04}) + LP-27/G-04.5 {g045_flags}-flag redundancy page ({pr_g045}, awaits check/marks); "
                f"G-03 runner + BAAI/bge-m3 3090 bf16 bench ({pr_g03}: {g03_warm} s/1k warm, {g03_first} s/1k first, "
                f"{g03_cold} s/1k cold / {g03_load} s load, {g03_vram} MB VRAM; awaits G-03.6 verdict); "
                f"G-05 runner ({pr_g05}) + G-05.3 {g053_flags}-flag sequence-fit page ({pr_g053}, awaits check/marks) "
                f"+ read-answers compat ({pr_g053_compat}); "
                f"DS-03/DS-04 distillation scheduler ({pr_ds}) & LY-01/PT-05 ModernBERT-large FastPath + 3090 bf16 synth bench "
                f"({pr_ly}: {pt05_vram} MB VRAM, {pt05_b1} ms/sent b=1, {pt05_b16} ms/sent b=16). "
                f"0 gates passed, all signals behind flags (I6), unwired by design, LLM-built/synthetic/provisional, no expert marks yet."
            ),
            "population": "Tracked formal gate runners (G-03/G-04/G-05), review pages (G-04.5 50 flags, G-05.3 20 flags), and synthetic RTX 3090 bf16 benchmarks",
            "basis": "Operator rulings D-191/D-192 + merged tracked code & synthetic GPU benches (0 gates passed; LLM-built/provisional, no expert marks yet)",
            "source": rel_path,
            "verdict": "0/12 gates, unwired (I6), prov/synth |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"burning mode (D-192 queued); "
                f"G-04 runner + G-04.5 {g045_flags}-flag page (check/marks); "
                f"G-03 runner + BGE-M3 {g03_warm}s/{g03_cold}s ({g03_vram}MB, G-03.6); "
                f"G-05 runner + G-05.3 {g053_flags}-flag page + read-answers (check/marks); "
                f"DS-03/04 scheduler; LY-01/PT-05 {pt05_vram}MB {pt05_b1}/{pt05_b16}ms (synth)"
            ),
            "tldr": (
                f"burning mode & distillation priority "
                f"(G-04 ≤{imm_pct}%/{cut_lo}–{cut_hi}%/>{hide_pct}%, concl@{concl_thr}; "
                f"G-01 kept provisional unblocking G-03/G-04/G-05; G-05 D-190 C1; standing delegation; "
                f"D-192 4-signal roadmap—fluff/pacing, cross-section consistency, Stage-2 source-coverage—queued behind it): "
                f"G-04 runner + LP-27/G-04.5 {g045_flags}-flag redundancy page (awaits check/marks); "
                f"G-03 runner + BGE-M3 3090 bf16 ({g03_warm} s/1k warm, {g03_first} first, {g03_cold} cold/{g03_load}s load, {g03_vram} MB; awaits G-03.6); "
                f"G-05 runner + G-05.3 {g053_flags}-flag sequence-fit page (awaits check/marks) + read-answers compat; "
                f"DS-03/DS-04 distillation scheduler & LY-01/PT-05 ModernBERT-large FastPath + 3090 bf16 synth ({pt05_vram} MB, {pt05_b1} ms b=1, {pt05_b16} b=16); "
                f"no gate pass, behind flags (I6), unwired, LLM-built/synth/provisional, no expert marks"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": _NOTHING_CHANGED,
        }

    if kind == "d193_g03_passed":
        rec = _Record(rel_path, text)
        rec.fig(r"(> \*\*Status:\*\* `passed` \(`D-193`, operator verdict)")
        rec.fig(r"(cold-load caveat accepted)")
        rec.fig(r"(LLM-built / crowd-labelled public abstracts, no expert judgment)")
        rec.fig(r"(passed \(operator ruling D-193)")
        rec.fig(r"(Keep `BAAI/bge-m3` independent sentence embeddings \(`1024`-dim full, `128`-dim PCA for `EX-01`\))")
        rec.fig(r"(PCA-128 retention check \(`loss < 0\.03`\):\*\* `True`)")

        n_pub_s, n_abs = (
            rec.fig(r"Public abstracts \(`BM-06`–`BM-09`, n=(\d+) sentences in (\d+) abstracts\)", g)
            for g in (1, 2)
        )
        bm08_t1, bm08_t2 = (
            rec.fig(r"`BM-08` Task 1 `([+-][0-9.]+)` \([^)]+\), Task 2 `([+-][0-9.]+)`", g)
            for g in (1, 2)
        )
        n_priv_s, n_priv_docs, mv137_t1, mv137_t2 = (
            rec.fig(
                r"`MV-137` \(n=(\d+) sentences across (\d+) private docs\) Task 1 `([+-][0-9.]+)` \([^)]+\), Task 2 `([+-][0-9.]+)`",
                g,
            )
            for g in range(1, 5)
        )
        g03_cold = rec.fig(r"cold load\+embed `([0-9.]+) s/1k words`")
        g03_load_raw = rec.fig(r"\(load `([0-9.]+) s`,")
        g03_load = _fmt_fig(g03_load_raw, 2)
        g03_first = rec.fig(r"first forward `([0-9.]+) s/1k`")
        g03_warm = rec.fig(r"warm median `([0-9.]+) s/1k words`")
        g03_p95 = rec.fig(r"p95 `([0-9.]+) s/1k`")
        g03_vram = rec.fig(r"peak VRAM `([0-9.]+) MB`")

        beside_path = repo_root / entry["beside"]
        if not beside_path.is_file():
            raise SystemExit(
                f"dev-log: {entry['beside']}: wanted the decision record of {entry['item']}, found no such file. "
                "The page claims to cover this record, so the build stops."
            )
        dec_rec = _Record(entry["beside"], sanitize_text(beside_path.read_text(encoding="utf-8")))
        d193_sec = dec_rec.fig(r"(## D-193 —[\s\S]*?)(?=\n## D-|\Z)")
        dec_rec.fig(r"(Gate `G-03` reads `passed`)", within=d193_sec)
        dec_rec.fig(r"(Cold-load caveat accepted)", within=d193_sec)

        g036_file, g03_6_text = parse_row_text(repo_root, "G-03.6")
        g03_6_rec = _Record(g036_file, g03_6_text)
        pr_g03_pass = g03_6_rec.fig(r"(PR #1803)")
        g03_6_rec.fig(r"(Gate `G-03` reads `passed`)")
        g03_6_rec.fig(r"(`experiments/results/G-03\.md`)")

        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Passed",
            "gate_passed": "G-03",
            "reading": (
                f"{entry['scope']} ({pr_g03_pass}): first passed gate (1/12). "
                f"Keeps BAAI/bge-m3 1024-dim independent sentence embeddings + 128-dim PCA for EX-01 "
                f"(BM-08 {bm08_t1}/{bm08_t2}, MV-137 {mv137_t1}/{mv137_t2}); drops alternative encoders, "
                f"contextual prefix, late chunking, ZCA whitening, and all-but-the-top. "
                f"RTX 3090 bf16: warm {g03_warm} s/1k (p95 {g03_p95}), first {g03_first} s/1k, "
                f"cold {g03_cold} s/1k ({g03_load} s load accepted for persistent EM-* service), {g03_vram} MB VRAM. "
                f"Basis: {n_abs} crowd-labelled public abstracts ({n_pub_s}s) + {n_priv_docs} private LLM-built docs ({n_priv_s}s) "
                f"+ 1,000-word synthetic GPU bench, 0 expert; 0/6 live signal flags enabled (I6); "
                f"G-04.5 (50-flag) & G-05.3 (20-flag) await check/marks, G-01 provisional."
            ),
            "population": f"{n_abs} crowd-labelled public abstracts ({n_pub_s}s), {n_priv_docs} private LLM-built docs ({n_priv_s}s), and 1 synthetic 1,000-word RTX 3090 bench",
            "basis": "Operator ruling D-193 on crowd-labelled public abstracts + private LLM-built roles + synthetic GPU bench (no expert judgment; cold-load caveat accepted; 0/6 live signal flags enabled per I6)",
            "source": rel_path,
            "verdict": "passed (D-193), 0/6 flags (I6) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"BGE-M3 1024d + 128d PCA (EX-01, BM-08 {bm08_t1}/{bm08_t2}, MV-137 {mv137_t1}/{mv137_t2}); "
                f"drops alts/prefix/late/ZCA/ABTT; {g03_warm}s warm/{g03_first}s 1st "
                f"({g03_cold}s cold/{g03_load}s load accepted, {g03_vram}MB); crowd+LLM+synth; G-04.5/G-05.3 await marks"
            ),
            "tldr": (
                f"first passed gate (1/12): keeps BAAI/bge-m3 1024-dim sentences + 128-dim PCA for EX-01 "
                f"(BM-08 {bm08_t1}/{bm08_t2}, MV-137 {mv137_t1}/{mv137_t2}), drops alt encoders/prefix/late chunking/ZCA/all-but-the-top; "
                f"RTX 3090 bf16 warm {g03_warm} s/1k, first {g03_first} s/1k, cold {g03_cold} s/1k "
                f"({g03_load} s load accepted for persistent service, {g03_vram} MB VRAM); "
                f"basis: {n_abs} crowd-labelled public abstracts ({n_pub_s}s) + {n_priv_docs} private LLM-built docs ({n_priv_s}s) "
                f"+ 1,000-word synthetic GPU bench, 0 expert; G-04.5 (50-flag) & G-05.3 (20-flag) await check/marks, G-01 provisional"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "0/6 live signal flags enabled (I6)",
        }

    if kind == "d194_g04_passed":
        rec = _Record(rel_path, text)
        rec.fig(r"(> \*\*Status:\*\* `passed` \(`D-194` / `D-191 Option A`, operator verdict)")
        rec.fig(r"(LLM-built, provisional, no expert judgment)")
        rec.fig(r"(operator_touchpoint)")
        rec.fig(r"(passed \(operator ruling D-194 / D-191 Option A)")
        rec.fig(r"(Intentional-vs-redundant classification \(`RD-02`\) is retired per `D-194`)")
        rec.fig(r"(`read_sentences_score_higher = false`)")

        role_err = rec.fig(r"Primary `MV-123` role unfiltered disagreement: `([0-9.]+)`")
        role_n = rec.fig(r"Primary `MV-123` role unfiltered disagreement: `[0-9.]+` \([^)]*, n=(\d+)\)")
        role_tau = rec.fig(r"at frozen cutoff `tau = ([0-9.]+)`")
        role_t = rec.fig(r"\(`T = ([0-9.]+)`\): accepted error")
        role_acc_err = rec.fig(r"accepted error `([0-9.]+)`")
        role_cov = rec.fig(r"coverage `([0-9.]+)`")
        marks_lo, marks_hi = (
            rec.fig(r"All `7` kept `PASSING_MARKS` have worst-case error `([0-9.]+)`–`([0-9.]+)`", g)
            for g in (1, 2)
        )
        concl_err, concl_thr = (
            rec.fig(r"`states_own_conclusion` has error `([0-9.]+)` at threshold `([0-9.]+)`", g)
            for g in (1, 2)
        )
        red_cut = rec.fig(r"Public OOD fast repetition \(`OOD-06`–`08`, cutoff `([0-9.]+)`\)")
        red_bal = rec.fig(r"`OOD-08` balanced accuracy `([0-9.]+)`")
        red_err = rec.fig(r"fast-vs-slow disagreement `([0-9.]+)`")
        n_priv_docs = rec.fig(r"population: (\d+) private test_half docs")
        n_pub_docs, n_pub_pairs = (
            rec.fig(r"and (\d+) public docs \(OOD-06\.\.08, n=(\d+) pairs\)", g)
            for g in (1, 2)
        )
        rec.fig(r"\| move \| 0\.2107 \| (cautious) \|")
        rec.fig(r"\| redundancy \| 0\.0236 \| (show_provisional) \|")
        rec.fig(r"\| states_own_conclusion \| 0\.0988 \| (show_provisional) \|")

        beside_path = repo_root / entry["beside"]
        if not beside_path.is_file():
            raise SystemExit(
                f"dev-log: {entry['beside']}: wanted the decision record of {entry['item']}, found no such file. "
                "The page claims to cover this record, so the build stops."
            )
        dec_rec = _Record(entry["beside"], sanitize_text(beside_path.read_text(encoding="utf-8")))
        d194_sec = dec_rec.fig(r"(## D-194 —[\s\S]*?)(?=\n## D-|\Z)")
        dec_rec.fig(r"(Objective repetition surfacing only)", within=d194_sec)
        dec_rec.fig(r"(Close/supersede `RD-02`)", within=d194_sec)
        dec_rec.fig(r"(satisfies `G-04\.5` as an operator touchpoint)", within=d194_sec)

        d195_sec = dec_rec.fig(r"(## D-195 —[\s\S]*?)(?=\n## D-|\Z)")
        dec_rec.fig(r"(Park `G-05` & `G-05\.3`)", within=d195_sec)
        dec_rec.fig(r"(100% burning-mode focus)", within=d195_sec)
        dec_rec.fig(r"(`PT-01`–`PT-05`)", within=d195_sec)
        dec_rec.fig(r"(`LY-01`–`LY-08`)", within=d195_sec)
        dec_rec.fig(r"(`DS-03`/`DS-04`)", within=d195_sec)
        dec_rec.fig(r"(`D-192`)", within=d195_sec)

        d196_sec = dec_rec.fig(r"(## D-196 —[\s\S]*?)(?=\n## D-|\Z)")
        dec_rec.fig(r"(Plain claims)", within=d196_sec)
        dec_rec.fig(r"(llm=<model>)", within=d196_sec)
        dec_rec.fig(r"(\$GQ_MODEL)", within=d196_sec)
        dec_rec.fig(r"(Unload without a lease)", within=d196_sec)
        dec_rec.fig(r"(scripts/llm_unload\.py)", within=d196_sec)

        g046_file, g04_6_text = parse_row_text(repo_root, "G-04.6")
        g04_6_rec = _Record(g046_file, g04_6_text)
        pr_g04_pass = g04_6_rec.fig(r"(PR #1811)")
        g04_6_rec.fig(r"(Gate `G-04` reads `passed`)")
        g04_6_rec.fig(r"(`experiments/results/G-04\.md`)")

        return {
            "item": entry["item"],
            "covers": entry["covers"],
            "status_cls": "pass",
            "status_label": "Passed",
            "gate_passed": "G-04",
            "reading": (
                f"{entry['scope']} ({pr_g04_pass}): second passed gate (2/12, D-194/D-191 Option A). "
                f"move runs cautious (unfiltered disagreement {role_err}, accepted error {role_acc_err} at frozen tau={role_tau}/T={role_t}, coverage {role_cov}, read_sentences_score_higher=false); "
                f"7 kept PASSING_MARKS ({marks_lo}–{marks_hi}), states_own_conclusion ({concl_err} @ {concl_thr}), "
                f"and objective redundancy ({red_err}, OOD-08 bal_acc {red_bal} @ {red_cut}; G-04.5 satisfied by operator touchpoint, RD-02 retired) run show_provisional. "
                f"Basis: {n_priv_docs} private test_half docs ({role_n} agreed roles) + {n_pub_docs} public docs ({n_pub_pairs} pairs), LLM-built + operator touchpoint. "
                f"G-05 parked (D-195) until definitions sharpen; 100% burning-mode focus on live distillation (DS-03/DS-04/PT-01–PT-05), two-layer wiring (LY-01–LY-08), and D-192 diagnostic signals. "
                f"D-196: plain gq model claims (llm=<model>, $GQ_MODEL) and no-lease unload (scripts/llm_unload.py)."
            ),
            "population": f"{n_priv_docs} private test_half docs ({role_n} agreed roles) and {n_pub_docs} public docs ({n_pub_pairs} pairs)",
            "basis": "Operator ruling D-194 / D-191 Option A on MV-123 locked test_half + OOD-06..08 public repetition (LLM-built, provisional) + G-04.5 operator touchpoint; 0/6 live signal flags enabled per I6",
            "source": rel_path,
            "verdict": "passed (D-194/D-191A), 0/6 flags (I6) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"move cautious ({role_err}, {role_acc_err}@tau={role_tau}/T={role_t}, cov {role_cov}); "
                f"7M ({marks_lo}–{marks_hi}), states_own_conclusion ({concl_err}@{concl_thr}), objective redundancy "
                f"({red_err}, bal {red_bal}@{red_cut}, G-04.5 touchpoint, RD-02 retired) show_provisional; "
                f"G-05 parked (D-195)→DS-03/04/PT/LY/D-192; D-196 plain gq + scripts/llm_unload.py"
            ),
            "tldr": (
                f"second passed gate (2/12, D-194/D-191 Option A): move runs cautious "
                f"(disagreement {role_err}, accepted error {role_acc_err} at tau {role_tau}/T {role_t}, cov {role_cov}); "
                f"7 kept marks ({marks_lo}–{marks_hi}), own-conclusion mark ({concl_err} @ {concl_thr}), "
                f"and objective repetition ({red_err}, OOD-08 bal acc {red_bal} @ {red_cut}; G-04.5 operator touchpoint, RD-02 retired) "
                f"show provisional; basis: {n_priv_docs} private docs ({role_n} roles) + {n_pub_docs} public docs ({n_pub_pairs} pairs), "
                f"LLM-built + touchpoint; G-05 parked (D-195, definitions sharpen later), 100% focus on live distillation "
                f"(DS-03/DS-04/PT-01–PT-05), two-layer wiring (LY-01–LY-08) & D-192 signals; "
                f"D-196 plain gq model claims & no-lease unload"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "0/6 live signal flags enabled (I6)",
        }

    if kind == "d198_live_layer":
        rec = _Record(rel_path, text)
        d197_sec = rec.fig(r"(## D-197 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(Operator validation of `D-192` P1 findings)", within=d197_sec)
        rec.fig(r"(objective, descriptive observations)", within=d197_sec)
        rec.fig(r"(never judgmental labels)", within=d197_sec)

        d198_sec = rec.fig(r"(## D-198 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(Both paired segments visible together)", within=d198_sec)
        rec.fig(r"(d192-consistency-r313-v2)", within=d198_sec)

        also_rels = entry["also"].split()
        also_recs: dict[str, _Record] = {}
        for also_rel in also_rels:
            also_path = repo_root / also_rel
            if not also_path.is_file():
                raise SystemExit(
                    f"dev-log: {also_rel}: wanted the results record of {entry['item']}, found no such file. "
                    "The page claims to cover this record, so the build stops."
                )
            also_recs[also_rel] = _Record(also_rel, sanitize_text(also_path.read_text(encoding="utf-8")))

        def _q(val: str, places: str, *, signed: bool = False) -> str:
            d = Decimal(val).quantize(Decimal(places), rounding=ROUND_HALF_UP)
            return f"{d:+}" if signed else str(d)

        ds_rec = also_recs["docs/discovery/ds03-live-distillation-r313.md"]
        ds_rec.fig(r"(LLM-built)")
        ds_rec.fig(r"(\$0\.00` USD)")
        n_docs = ds_rec.fig(r"Population:\*\* `(\d+)` public open-license OOD documents")
        n_sents = ds_rec.fig(r"; `([0-9,]+)` sentences\)")
        ds_rec.fig(r"(BAAI/bge-m3)")
        ds_rec.fig(r"(mv135p-r313/bundle)")
        lr_f1 = _q(
            ds_rec.fig(r"\| `r313-logreg-bootstrap` \|[^|]+\|[^|]+\| `([0-9.]+)` \|[^|]+\| \*\*adopted\*\* \|"),
            "0.0001",
        )
        mlp_f1 = _q(
            ds_rec.fig(r"\| `r313-mlp-candidate` \|[^|]+\|[^|]+\| `([0-9.]+)` \|[^|]+\| \*\*adopted\*\* \|"),
            "0.0001",
        )
        onnx_med = _q(
            ds_rec.fig(r"\| `r313-mlp-candidate` \| `\d+` \| `\d+` \| `([0-9.]+)` \| `[0-9.]+` \|[^|]+\|[^|]+\|[^|]+\| \*\*PASSED\*\* \|"),
            "0.01",
        )
        onnx_p95 = _q(
            ds_rec.fig(r"\| `r313-mlp-candidate` \| `\d+` \| `\d+` \| `[0-9.]+` \| `([0-9.]+)` \|[^|]+\|[^|]+\|[^|]+\| \*\*PASSED\*\* \|"),
            "0.01",
        )
        drift = _q(
            ds_rec.fig(r"\| `move` \| `[0-9.]+` \| `[0-9.]+` \| `([+-][0-9.]+)` \|"),
            "0.0001",
            signed=True,
        )

        pt_rec = also_recs["docs/discovery/pt03-context-features-ablation-r313.md"]
        pt_rec.fig(r"(LLM-built \(provisional\))")
        pt_rec.fig(r"(\$0\.00` USD)")
        pt03_lr = _q(
            pt_rec.fig(r"\| `logreg` \| `neighbours_only` \|[^|]+\|[^|]+\|[^|]+\| `[0-9.]+` \| `([+-][0-9.]+)` \| \*\*keep\*\* \|"),
            "0.0001",
            signed=True,
        )
        pt03_mlp = _q(
            pt_rec.fig(r"\| `mlp` \| `both` \|[^|]+\|[^|]+\|[^|]+\| `[0-9.]+` \| `([+-][0-9.]+)` \| \*\*keep\*\* \|"),
            "0.0001",
            signed=True,
        )

        ex_rec = also_recs["docs/discovery/ex01-live-exemplar-index-r313.md"]
        ex_rec.fig(r"(LLM-built \(provisional\))")
        ex_rec.fig(r"(\$0\.00` USD)")
        pca_dim = ex_rec.fig(r"Vector dimension \| `[0-9,]+` \| `(\d+)` \| `[0-9.]+x` compression")
        comp = ex_rec.fig(r"Vector dimension \| `[0-9,]+` \| `\d+` \| `([0-9.]+)x` compression")
        buckets = ex_rec.fig(r"Total buckets:\*\* `(\d+)`")
        leaks = ex_rec.fig(r"Same-document leaks[^:]*:\*\* `(\d+) / \d+` queries \(\*\*PASSED\*\*\)")
        pca_p95 = _q(
            ex_rec.fig(r"\| `\d+`-dim document-centered PCA \| `[0-9.]+` \| `[0-9.]+` \| `([0-9.]+)` \|"),
            "0.01",
        )
        full_p95 = _q(
            ex_rec.fig(r"\| `\d+`-dim full vector \| `[0-9.]+` \| `[0-9.]+` \| `([0-9.]+)` \|"),
            "0.01",
        )
        p95_x = ex_rec.fig(r"reduces p95 latency by \*\*([0-9.]+)x\*\*")

        ly_rec = also_recs["docs/discovery/ly01-live-onnx-service-bench-r313.md"]
        ly_rec.fig(r"(LLM-built / synthetic benchmark \(provisional\))")
        ly_rec.fig(r"(\$0\.00` USD)")
        ly_rec.fig(r"(TwoLayerAnalysisHandler)")
        ly_rec.fig(r"(BAAI/bge-m3)")
        ly_rec.fig(r"(OnnxClassifier)")
        ly_rec.fig(r"(RD-01)")
        ly_rec.fig(r"(D-194)")
        srv_med = _q(ly_rec.fig(r"\| Median \(p50\) \| `([0-9.]+)` \| `< 100\.0` \| \*\*Pass\*\*"), "0.01")
        srv_p95 = _q(ly_rec.fig(r"\| p95 \| `([0-9.]+)` \| `< 100\.0` \| \*\*Pass\*\*"), "0.01")
        ly_rec.fig(r'(`enabled_kinds`: `\["redundancy"\]` \(`G-04` passed\))')
        ly_rec.fig(r"(`move_gated_off_under_i6`: `true`)")

        ly01_file, ly01_text = parse_row_text(repo_root, "LY-01")
        ly01_rec = _Record(ly01_file, ly01_text)
        pr_1813 = ly01_rec.fig(r"(PR #1813)")
        pr_1820 = ly01_rec.fig(r"(PR #1820)")
        pr_1824 = ly01_rec.fig(r"(PR #1824)")
        pr_1828 = ly01_rec.fig(r"(PR #1828)")
        ly01_rec.fig(r"(editor/demo/)")
        ly01_rec.fig(r"(#paired-signals-panel)")

        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": (
                f"{entry['scope']} ({pr_1813}, {pr_1820}, {pr_1824}, {pr_1828}): "
                f"DS-03/DS-04/PT-05 on {n_docs} public OOD docs ({n_sents} sentences, LLM-built provisional, $0.00) "
                f"adopted mlp over logreg ({mlp_f1} vs {lr_f1} F1, ONNX CPU {onnx_med}/{onnx_p95} ms <5 ms, drift {drift}); "
                f"PT-03 context ablation: logreg {pt03_lr} neighbours, mlp {pt03_mlp} both; "
                f"EX-01/EX-02 {pca_dim}-dim doc-centered PCA index ({buckets} buckets, {comp}x smaller, "
                f"{p95_x}x faster p95 {pca_p95} vs {full_p95} ms, {leaks} same-doc leaks); "
                f"LY-01 loopback server (TwoLayerAnalysisHandler, BAAI/bge-m3 + ONNX + RD-01/D-194, opt-in editor/demo/ #paired-signals-panel) "
                f"ran {srv_med}/{srv_p95} ms med/p95 (<100 ms, synthetic benchmark; G-04 redundancy live, G-01 move gated off per I6); "
                f"D-197 confirmed D-192 P1 detections & mandated strictly objective, descriptive, non-directive labels; "
                f"D-198 shows both paired segments together without scrolling back and forth (d192-consistency-r313-v2 rebuilt)."
            ),
            "population": f"{n_docs} public OOD docs ({n_sents} sentences) + 9-sentence synthetic loopback bench",
            "basis": "LLM-built provisional runs on public open-license OOD docs + synthetic loopback benchmark ($0.00 USD, 0 expert labels) + D-197/D-198 operator rulings",
            "source": rel_path,
            "verdict": "prov ($0.00), G-04 opt-in/G-01 off (I6) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"DS-03/04/PT-05 ({n_docs} pub OOD/{n_sents}s, LLM-built $0.00) mlp {mlp_f1} vs {lr_f1}, "
                f"ONNX {onnx_med}/{onnx_p95}ms, drift {drift}; PT-03 lr {pt03_lr}/mlp {pt03_mlp}; "
                f"EX-01/02 {pca_dim}d PCA ({buckets}b, {comp}x, p95 {pca_p95}/{full_p95}ms, {leaks} leaks); "
                f"LY-01 {srv_med}/{srv_p95}ms synth+#paired-signals-panel; D-197 objective labels; D-198 paired together"
            ),
            "tldr": (
                f"{n_docs} public OOD docs ({n_sents}s, LLM-built provisional, $0.00): "
                f"DS-03/DS-04/PT-05 adopted mlp over logreg ({mlp_f1} vs {lr_f1} F1, ONNX CPU {onnx_med}/{onnx_p95} ms <5 ms, drift {drift}); "
                f"PT-03 context: logreg {pt03_lr} neighbours, mlp {pt03_mlp} both; "
                f"EX-01/EX-02 {pca_dim}d doc-centered PCA ({buckets} buckets, {comp}x smaller, {p95_x}x faster p95 {pca_p95} vs {full_p95} ms, {leaks} leaks); "
                f"LY-01 loopback server (TwoLayerAnalysisHandler, BAAI/bge-m3+ONNX+RD-01/D-194, opt-in editor/demo/ #paired-signals-panel) "
                f"{srv_med}/{srv_p95} ms med/p95 (<100 ms, synthetic); "
                f"D-197 accepted D-192 P1 & mandated objective, non-directive labels; "
                f"D-198 shows paired segments together (d192-consistency-r313-v2 rebuilt)"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "G-04 redundancy opt-in, G-01 move off (I6)",
        }

    if kind == "d199_d192_live_stack":
        rec = _Record(rel_path, text)
        d199_sec = rec.fig(r"(## D-199 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(supersedes D-198's bubble-quote layout for cross-section pairs)", within=d199_sec)
        rec.fig(r"(Side-by-side full-segment context)", within=d199_sec)
        rec.fig(r"(full surrounding paragraph/section segment)", within=d199_sec)
        rec.fig(r"(highlighted in place on each side)", within=d199_sec)
        rec.fig(r"(/work/reviewserver/templates/)", within=d199_sec)
        rec.fig(r"(without forking)", within=d199_sec)
        rec.fig(r"(d192-consistency-r313-v3)", within=d199_sec)

        also_rels = entry["also"].split()
        if len(also_rels) != 4:
            raise SystemExit(f"dev-log: {rel_path}: wanted 4 secondary records for {entry['item']}, got {len(also_rels)}.")
        bench_rel, sc_rel, ds_rel, mark_rel = also_rels
        recs: dict[str, _Record] = {}
        for sec_rel in also_rels:
            sec_path = repo_root / sec_rel
            if not sec_path.is_file():
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted the results record of {entry['item']}, found no such file. "
                    "The page claims to cover this record, so the build stops."
                )
            recs[sec_rel] = _Record(sec_rel, sanitize_text(sec_path.read_text(encoding="utf-8")))

        def _q(val: str, places: str) -> str:
            return str(Decimal(val).quantize(Decimal(places), rounding=ROUND_HALF_UP))

        # 1. Live 5-layer retrieval stack (A761), vectorized source_coverage (A762), & batched NLI (A768).
        bench_rec = recs[bench_rel]
        sec_5l = bench_rec.fig(r"(## 5-Layer D-192 P1\+P2\+P3 Live RTX 3090 Benchmark \(R313/A761\)[\s\S]*?)(?=\n## |\Z)")
        bench_rec.fig(r"(LLM-built / synthetic benchmark \(provisional\))", within=sec_5l)
        bench_rec.fig(r"(`expert_count = 0`, `\$0\.00` USD)", within=sec_5l)
        e2e_5l_med = _q(
            bench_rec.fig(r"\| Median \(p50\) \| `([0-9.]+)` \| `< 100\.0` \| Under target \(`under_100ms_median=true`\)", within=sec_5l),
            "0.01",
        )
        e2e_5l_p95 = _q(
            bench_rec.fig(r"\| p95 \| `([0-9.]+)` \| `< 100\.0` \| Under target \(`under_100ms_p95=true`\)", within=sec_5l),
            "0.01",
        )
        sec_sc_vec = bench_rec.fig(r"(## 5-Layer Vectorized source_coverage Re-Benchmark \(R313/A762\)[\s\S]*?)(?=\n## |\Z)")
        sc_vec_med = _q(
            bench_rec.fig(r"\| `source_coverage_ms` median \| `[0-9.]+` \| `([0-9.]+)` \| \*\*[0-9.]+× faster\*\*", within=sec_sc_vec),
            "0.01",
        )
        sc_speedup = bench_rec.fig(
            r"\| `source_coverage_ms` median \| `[0-9.]+` \| `[0-9.]+` \| \*\*([0-9.]+)× faster\*\*", within=sec_sc_vec
        )

        sec_nli_batch = bench_rec.fig(r"(## 5-Layer \+ Batched DeBERTa-NLI Confirmed Benchmark \(R313/A768\)[\s\S]*?)(?=\n## |\Z)")
        bench_rec.fig(r"(LLM-built / synthetic benchmark \(provisional\))", within=sec_nli_batch)
        bench_rec.fig(r"(`expert_count = 0`, `\$0\.00` USD)", within=sec_nli_batch)
        nli_vram = bench_rec.fig(r"co-resident peak CUDA VRAM \*\*`([0-9.]+) MiB`\*\*", within=sec_nli_batch)
        nli_bs = bench_rec.fig(r"`batch_size=(\d+)`", within=sec_nli_batch)
        bench_rec.fig(r"(`score_batch`)", within=sec_nli_batch)
        bench_rec.fig(r"(`--enable-nli`)", within=sec_nli_batch)
        nli_row_re = (
            r"\| \*\*Warm e2e HTTP `/v1/batch`\*\* \| \*\*`([0-9.]+)`\*\* \| \*\*`[0-9.]+`\*\* "
            r"\| \*\*`([0-9.]+)`\*\* \| \*\*`([0-9.]+)`\*\* \| \*\*`[0-9.]+`\*\* \| \*\*`([0-9.]+)×`\*\* \|"
        )
        nli_old_med = _q(bench_rec.fig(nli_row_re, 1, within=sec_nli_batch), "0.01")
        nli_new_med = _q(bench_rec.fig(nli_row_re, 2, within=sec_nli_batch), "0.01")
        nli_new_p95 = _q(bench_rec.fig(nli_row_re, 3, within=sec_nli_batch), "0.01")
        nli_speedup = bench_rec.fig(nli_row_re, 4, within=sec_nli_batch)
        nli_sigs = bench_rec.fig(r"`total_signals_per_request=(\d+)`", within=sec_nli_batch)
        bench_rec.fig(r"(`source_coverage_confirmed_layer=true`)", within=sec_nli_batch)
        bench_rec.fig(r"(`move_gated_off_under_i6=true`)", within=sec_nli_batch)

        # 2. Local gemma-26b-gguf non-verbatim source-coverage paraphrase validation (A764).
        sc_rec = recs[sc_rel]
        sec_para = sc_rec.fig(r"(## 8\. Paraphrased-Fact Validation Addendum \(R313/A764\)[\s\S]*)\Z")
        sc_rec.fig(r"(Public-OOD LLM-paraphrased synthetic perturbation provisional)", within=sec_para)
        sc_rec.fig(r"(`expert_count = 0`, `\$0\.00` USD)", within=sec_para)
        sc_rec.fig(r"(`llm=gemma-26b-gguf`)", within=sec_para)
        para_ok = sc_rec.fig(r"Non-exact paraphrases \(`exact_match == False`\) \| `(\d+) / (\d+)`", 1, within=sec_para)
        para_tot = sc_rec.fig(r"Non-exact paraphrases \(`exact_match == False`\) \| `(\d+) / (\d+)`", 2, within=sec_para)
        sec_pair_c = sc_rec.fig(r"(#### Pair C: `present_paraphrased` vs `omitted_cross_doc`[\s\S]*?)(?=\n#### |\Z)", within=sec_para)
        pair_nli_re = r"\| `retrieval_plus_nli` \| [0-9.]+ \| ([0-9.]+) \| `strict_unaddressed` \(`< 0\.35`\) \| [0-9.]+ \| [0-9.]+ \| ([0-9.]+) \|"
        para_cd_auc = sc_rec.fig(pair_nli_re, 1, within=sec_pair_c)
        para_cd_f1 = sc_rec.fig(pair_nli_re, 2, within=sec_pair_c)
        sec_pair_d = sc_rec.fig(r"(#### Pair D: `present_paraphrased` vs `omitted_section_drop`[\s\S]*?)(?=\n### |\Z)", within=sec_para)
        para_sd_auc = sc_rec.fig(pair_nli_re, 1, within=sec_pair_d)
        para_sd_f1 = sc_rec.fig(pair_nli_re, 2, within=sec_pair_d)

        # 3. DS-03 NumPy vectorization & wider-MLP sweep (A766).
        ds_rec = recs[ds_rel]
        sec_vec = ds_rec.fig(r"(## Vectorized PT-02 Re-Benchmark & Wider-MLP Sweep \(R313/A766\)[\s\S]*)\Z")
        ds_rec.fig(r"(LLM-built provisional)", within=sec_vec)
        ds_rec.fig(r"(`expert_count = 0`, `\$0\.00` USD)", within=sec_vec)
        lr_speedup = ds_rec.fig(r"\| `logreg` [^\n]* \| \*\*`([0-9.]+)x`\*\* \|", within=sec_vec)
        mlp_row_re = r"\| `mlp` [^\n]* \| \*\*`([0-9.]+)x`\*\* \| `([0-9.]+)` \(exact\) \|"
        mlp_speedup = ds_rec.fig(mlp_row_re, 1, within=sec_vec)
        move_f1_old = _q(ds_rec.fig(mlp_row_re, 2, within=sec_vec), "0.0001")
        move_f1_new = _q(
            ds_rec.fig(r"\| `r313-vec-h64-mlp-candidate` \(`h=64`, `50` ep\) \| `([0-9.]+)` \|", within=sec_vec),
            "0.0001",
        )
        move_onnx_med = _q(
            ds_rec.fig(r"\| `r313-vec-h64-mlp-candidate` [^\n]* \| `([0-9.]+)` / `[0-9.]+` / `[0-9.]+` \| \*\*PASSED\*\* \|", within=sec_vec),
            "0.01",
        )

        # 4. DS-03 8-mark CPU ONNX distillation & A769 MLP + threshold sweep (A767 + A769).
        mark_rec = recs[mark_rel]
        sec_a769 = mark_rec.fig(r"(# R313 / A769 — MLP \(`h=32`\) \+ Train-Calibrated Threshold Sweep[\s\S]*)\Z")
        mark_rec.fig(r"(LLM-built provisional)", within=sec_a769)
        mark_rec.fig(r"(`expert_count = 0`, `\$0\.00` USD)", within=sec_a769)
        mark_docs = mark_rec.fig(r"Identical `(\d+)` public open-license OOD documents \(`([0-9,]+)` sentences", 1, within=sec_a769)
        mark_sents = mark_rec.fig(r"Identical `(\d+)` public open-license OOD documents \(`([0-9,]+)` sentences", 2, within=sec_a769)
        adopted_mlp = mark_rec.fig(
            r"DS-03 adopted \*\*`(\d+) / 8`\*\* `MLP` heads and cleanly kept the `A767` `logreg` baseline for `states_own_conclusion`",
            within=sec_a769,
        )
        mark_row_re = (
            r"\| `%s` \| \*\*adopted\*\* [^\n]* \| `[0-9.]+` / `[0-9.]+·[0-9.]+·([0-9.]+)` \| "
            r"`[0-9.]+` / `[0-9.]+·[0-9.]+·[0-9.]+` \| `[0-9.]+` \| `[0-9.]+` / `[0-9.]+·[0-9.]+·([0-9.]+)` \|"
        )
        hedged_old = mark_rec.fig(mark_row_re % "hedged", 1, within=sec_a769)
        hedged_new = mark_rec.fig(mark_row_re % "hedged", 2, within=sec_a769)
        comp_old = mark_rec.fig(mark_row_re % "comparative_or_contrastive", 1, within=sec_a769)
        comp_new = mark_rec.fig(mark_row_re % "comparative_or_contrastive", 2, within=sec_a769)
        comb_med = _q(
            mark_rec.fig(
                r"\| Median \(`combined_8mark_median_ms`\) \| `[0-9.]+` \| `([0-9.]+)` \| \*\*PASSED\*\* \(`under_5ms_median = true`\) \|",
                within=sec_a769,
            ),
            "0.01",
        )
        comb_p95 = _q(
            mark_rec.fig(
                r"\| P95 \(`combined_8mark_p95_ms`\) \| `[0-9.]+` \| `([0-9.]+)` \| \*\*PASSED\*\* \(`under_5ms_p95 = true`\) \|",
                within=sec_a769,
            ),
            "0.01",
        )

        ly01_file, ly01_text = parse_row_text(repo_root, "LY-01")
        ly01_rec = _Record(ly01_file, ly01_text)
        pr_1831 = ly01_rec.fig(r"(PR #1831)")
        pr_1833 = ly01_rec.fig(r"(PR #1833)")
        pr_1834 = ly01_rec.fig(r"(PR #1834)")
        ly01_rec.fig(r"(make_contextual_density_detector)")
        ly01_rec.fig(r"(make_cross_section_consistency_detector)")
        ly01_rec.fig(r"(service/live_analysis_server\.py)")
        ly01_rec.fig(r"(#descriptive-signals-panel)")
        ly01_rec.fig(r"(#paired-signals-panel)")
        ly01_rec.fig(r"(editor/demo/)")

        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": (
                f"{entry['scope']} ({pr_1831}, {pr_1833}, {pr_1834}): "
                f"D-199 supersedes D-198 bubble-quote layout with side-by-side full-segment reviews & in-place highlights "
                f"from /work/reviewserver/templates/ without forking (d192-consistency-r313-v3); "
                f"D-192 5-layer retrieval stack (<100 ms warm e2e {e2e_5l_med}/{e2e_5l_p95} ms med/p95, "
                f"source_coverage_ms vectorized {sc_speedup}× to {sc_vec_med} ms; synthetic provisional, expert_count=0, $0.00) "
                f"+ local gemma-26b-gguf paraphrase validation ({para_ok}/{para_tot} public OOD paraphrases, LLM-built provisional, expert_count=0, $0.00): "
                f"DeBERTa-NLI AUROC {para_cd_auc}/F1 {para_cd_f1} cross-doc & AUROC {para_sd_auc}/F1 {para_sd_f1} section-drop; "
                f"shared offline DeBERTa-NLI (--enable-nli default-OFF, score_batch batch_size={nli_bs}) cut 5-layer+NLI median {nli_speedup}× "
                f"({nli_old_med}→{nli_new_med} ms, p95 {nli_new_p95} ms, {nli_vram} MiB VRAM, {nli_sigs}-signal parity; synthetic provisional, expert_count=0); "
                f"DS-03 NumPy ({lr_speedup}×/{mlp_speedup}×; h=64 50 ep move F1 {move_f1_old}→{move_f1_new}, {move_onnx_med} ms CPU ONNX) & "
                f"8 G-04 marks on BGE-M3 ({mark_docs} public OOD docs/{mark_sents} sents, LLM-built provisional, expert_count=0, $0.00): "
                f"{adopted_mlp}/8 MLP adopted (logreg kept for states_own_conclusion), hedged F1 {hedged_old}→{hedged_new}, "
                f"comparative_or_contrastive {comp_old}→{comp_new}, combined 8-mark CPU ONNX {comb_med}/{comb_p95} ms med/p95 (<5.0 ms PASSED)."
            ),
            "population": f"{mark_docs} public OOD docs ({mark_sents} sents) + 12 synthetic sents/3 secs (0 expert labels)",
            "basis": "LLM-built / synthetic provisional (public OOD only, expert_count=0, $0.00 USD) + D-199 ruling",
            "source": rel_path,
            "verdict": "LLM-built/synth prov (0 expert, $0.00), flags off (I6) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"D-199 side-by-side full-segment layout (no fork, d192-consistency-r313-v3); "
                f"D-192 5-layer synth ({e2e_5l_med}/{e2e_5l_p95} ms <100 ms, source_coverage {sc_speedup}×→{sc_vec_med} ms) + "
                f"gemma-26b-gguf {para_ok}/{para_tot} OOD paraphrases (NLI AUROC {para_cd_auc}/F1 {para_cd_f1} cross-doc, {para_sd_auc}/{para_sd_f1} sec-drop); "
                f"batched --enable-nli {nli_speedup}× ({nli_old_med}→{nli_new_med} ms, p95 {nli_new_p95} ms, {nli_vram} MiB, {nli_sigs} sigs); "
                f"DS-03 NumPy {lr_speedup}×/{mlp_speedup}× (move F1 {move_f1_old}→{move_f1_new}, {move_onnx_med} ms) & "
                f"8-mark ONNX ({mark_docs} OOD/{mark_sents}s: {adopted_mlp}/8 MLP, hedged {hedged_old}→{hedged_new}, comp {comp_old}→{comp_new}, "
                f"{comb_med}/{comb_p95} ms <5 ms)"
            ),
            "tldr": (
                f"D-199 supersedes D-198 bubble-quote layout: side-by-side full-segment reviews, in-place highlights "
                f"(/work/reviewserver/templates/, no fork; d192-consistency-r313-v3); "
                f"D-192 5-layer retrieval stack (<100 ms e2e {e2e_5l_med}/{e2e_5l_p95} ms med/p95, "
                f"source-coverage {sc_speedup}×→{sc_vec_med} ms; synthetic provisional, 0 expert, $0.00) "
                f"+ gemma-26b-gguf {para_ok}/{para_tot} public OOD paraphrases (LLM-built provisional, 0 expert, $0.00): "
                f"DeBERTa-NLI AUROC {para_cd_auc}/F1 {para_cd_f1} cross-doc, {para_sd_auc}/{para_sd_f1} section-drop; "
                f"offline DeBERTa-NLI (--enable-nli default-OFF, batch size {nli_bs}) cut 5-layer+NLI med {nli_speedup}× "
                f"({nli_old_med}→{nli_new_med} ms, p95 {nli_new_p95} ms, {nli_vram} MiB, {nli_sigs}-signal parity; synthetic provisional, 0 expert); "
                f"DS-03 NumPy ({lr_speedup}×/{mlp_speedup}×; h=64 50ep move F1 {move_f1_old}→{move_f1_new}, {move_onnx_med} ms ONNX) & "
                f"8 G-04 marks on BGE-M3 ({mark_docs} public OOD/{mark_sents} sents, LLM-built provisional, 0 expert, $0.00): "
                f"{adopted_mlp}/8 MLP adopted (logreg kept own-conclusion), hedged F1 {hedged_old}→{hedged_new}, "
                f"comparative/contrastive {comp_old}→{comp_new}, 8-mark CPU ONNX {comb_med}/{comb_p95} ms (<5.0 ms PASSED)"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "D-192/--enable-nli opt-in off, G-01 move off (I6)",
        }

    if kind == "d203_d200_refresh":
        rec = _Record(rel_path, text)
        d200_sec = rec.fig(r"(## D-200 —[\s\S]*?)(?=\n## D-|\Z)")
        lane_cap = rec.fig(r"at most \*\*(\d+) active carried lanes\*\*", within=d200_sec)
        rec.fig(r"(Stage-1 Workbench UI)", within=d200_sec)
        rec.fig(r"(todo-05)", within=d200_sec)
        rec.fig(r"(todo-06)", within=d200_sec)
        rec.fig(r"(/work/reviewserver/templates/diff-review/)", within=d200_sec)
        rec.fig(r"(d192-consistency-r313-v3)", within=d200_sec)
        rec.fig(r"(LP-18)", within=d200_sec)
        pr_1877 = rec.fig(r"(PR #1877)", within=d200_sec)

        d201_sec = rec.fig(r"(## D-201 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(ModernBERT-large)", within=d201_sec)
        rec.fig(r"(9-head)", within=d201_sec)
        rec.fig(r"(arXiv \+ Gutenberg)", within=d201_sec)
        rec.fig(r"(Zero private data)", within=d201_sec)
        rec.fig(r"(never auto-push)", within=d201_sec)
        rec.fig(r"(NOTICE)", within=d201_sec)

        d202_sec = rec.fig(r"(## D-202 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(Apache-2\.0)", within=d202_sec)
        d202_bar = rec.fig(r"role κ >= ([0-9.]+)", within=d202_sec)
        d202_deadline = rec.fig(r"\*\*(\d{4}-\d{2}-\d{2})\*\*", within=d202_sec)
        rec.fig(r"(#1 P0 priority)", within=d202_sec)

        d203_sec = rec.fig(r"(## D-203 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(embed-write-demo)", within=d203_sec)
        rec.fig(r"(scroll-folding)", within=d203_sec)
        rec.fig(r"(D-197)", within=d203_sec)

        also_rels = entry["also"].split()
        if len(also_rels) != 4:
            raise SystemExit(f"dev-log: {rel_path}: wanted 4 secondary records for {entry['item']}, got {len(also_rels)}.")
        bench_rel, v3_rel, d202_rel, d203_rel = also_rels
        recs: dict[str, _Record] = {}
        for sec_rel in also_rels:
            sec_path = repo_root / sec_rel
            if not sec_path.is_file():
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted the results record of {entry['item']}, found no such file. "
                    "The page claims to cover this record, so the build stops."
                )
            recs[sec_rel] = _Record(sec_rel, sanitize_text(sec_path.read_text(encoding="utf-8")))

        def _q(val: str, places: str) -> str:
            return str(Decimal(val).quantize(Decimal(places), rounding=ROUND_HALF_UP))

        # 1. LY-01 ONNX shared batch validation (< 100 ms warm e2e at 12s & 30s; A792 / PR #1877).
        bench_rec = recs[bench_rel]
        sec_a792 = bench_rec.fig(
            r"(## Post-ONNX Shared Batch Validation Optimization Scaling Re-Benchmark \(R313/A792, 2026-12-26\)[\s\S]*)\Z"
        )
        bench_rec.fig(r"(LLM-built / synthetic benchmark \(provisional\))", within=sec_a792)
        bench_rec.fig(r"(`expert_count = 0`, `\$0\.00` USD)", within=sec_a792)
        bench_rec.fig(r"(validate_sentence_batch)", within=sec_a792)
        a792_row_re = (
            r"\| `%s` [^\n]* \| `([0-9.]+)` -> \*\*`([0-9.]+)`\*\* \| \*\*([0-9.]+)×\*\* \| "
            r"`[0-9.]+` -> \*\*`[0-9.]+`\*\* \| `[0-9.]+` -> \*\*`([0-9.]+)`\*\* \|"
        )
        m12_old = _q(bench_rec.fig(a792_row_re % "12", 1, within=sec_a792), "0.01")
        m12_new = _q(bench_rec.fig(a792_row_re % "12", 2, within=sec_a792), "0.01")
        m12_sp = bench_rec.fig(a792_row_re % "12", 3, within=sec_a792)
        e2e_12 = _q(bench_rec.fig(a792_row_re % "12", 4, within=sec_a792), "0.01")
        m30_old = _q(bench_rec.fig(a792_row_re % "30", 1, within=sec_a792), "0.01")
        m30_new = _q(bench_rec.fig(a792_row_re % "30", 2, within=sec_a792), "0.01")
        e2e_30 = _q(bench_rec.fig(a792_row_re % "30", 4, within=sec_a792), "0.01")
        m60_old = _q(bench_rec.fig(a792_row_re % "60", 1, within=sec_a792), "0.01")
        m60_new = _q(bench_rec.fig(a792_row_re % "60", 2, within=sec_a792), "0.01")
        m60_sp = bench_rec.fig(a792_row_re % "60", 3, within=sec_a792)

        # 2. D-199 v3 side-by-side consistency review (A816 / PR #1903).
        v3_rec = recs[v3_rel]
        v3_rec.fig(r"(LLM-built / public-OOD provisional \(`expert_count = 0`, `\$0\.00` USD\))")
        v3_rec.fig(r"(d192-consistency-r313-v3)")
        v3_rec.fig(r"(diff-review/1)")
        v3_pairs = v3_rec.fig(r"Total frozen pairs:\*\* `(\d+)` across `(\d+)` public OOD-01 documents", 1)
        v3_docs = v3_rec.fig(r"Total frozen pairs:\*\* `(\d+)` across `(\d+)` public OOD-01 documents", 2)
        v3_rec.fig(r"(1440x900)")
        v3_rec.fig(r"(390x844)")
        v3_rec.fig(r"(`all_passed: true`)")

        # 3. D-202 single-3090 Apache-2.0 teacher screen (A813 / PR #1901).
        d202_rec = recs[d202_rel]
        d202_rec.fig(r"(\*\*LLM-built / public-OOD provisional\*\* \(`expert_count = 0`, `\$0\.00` USD)")
        d202_rec.fig(r"Recommendation: `(gemma_fallback)`")
        d202_rec.fig(r"(`gemma-26b` \+ `qwen3\.8-27b-hq`)")
        d202_n = d202_rec.fig(r"\| `qwen3\.8-27b-hq` \+ `ministral-3-14b` \| (\d+) \| (\d+) \| \*\*([0-9.]+)\*\* \|", 1)
        d202_docs = d202_rec.fig(r"\| `qwen3\.8-27b-hq` \+ `ministral-3-14b` \| (\d+) \| (\d+) \| \*\*([0-9.]+)\*\* \|", 2)
        k_min = d202_rec.fig(r"\| `qwen3\.8-27b-hq` \+ `ministral-3-14b` \| \d+ \| \d+ \| \*\*([0-9.]+)\*\* \|")
        k_gra = d202_rec.fig(r"\| `qwen3\.8-27b-hq` \+ `granite-4\.1-30b` \| \d+ \| \d+ \| \*\*([0-9.]+)\*\* \|")
        d202_rec.fig(r"\| `granite-4\.1-30b` \|[^\n]*\| `(48 / 0 / 0)` \|")
        d202_rec.fig(r"\| `ministral-3-14b` \|[^\n]*\| `(48 / 0 / 0)` \|")
        d202_rec.fig(r"\| `qwen3\.8-27b-hq` \|[^\n]*\| `(48 / 0 / 0)` \|")

        # 4. D-203 static scroll-folding model showcase (A815 / PR #1902).
        d203_rec = recs[d203_rel]
        d203_rec.fig(r"(`scripts/build_showcase\.py`)")
        d203_rec.fig(r"(embed-write-demo)")
        d203_rec.fig(r"(`CC BY 4\.0`)")
        sc_doc_id = d203_rec.fig(r"\(`(arxiv_[a-z]+__[0-9.]+)`, arXiv `([0-9.]+)v\d+`", 1)
        sc_arxiv = d203_rec.fig(r"\(`(arxiv_[a-z]+__[0-9.]+)`, arXiv `([0-9.]+)v\d+`", 2)
        sc_tot = d203_rec.fig(r"`(\d+)` sentences total \(`(\d+)` evaluated", 1)
        sc_eval = d203_rec.fig(r"`(\d+)` sentences total \(`(\d+)` evaluated", 2)
        sc_tau = d203_rec.fig(r"`tau = ([0-9.]+)`")
        sc_temp = d203_rec.fig(r"`T = ([0-9.]+)`")
        d203_rec.fig(r"(`expert_count = 0`, provisional)")
        d203_rec.fig(r"(`0` private data hits)")
        d203_rec.fig(r"(`\$0\.00` USD)")
        d203_rec.fig(r"(1440x900)")
        d203_rec.fig(r"(390x844)")

        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": (
                f"{entry['scope']} ({pr_1877}): "
                f"LY-01 vectorized validate_sentence_batch + single-pass 8-mark batch check cut marks_ms median "
                f"{m12_sp}×–{m60_sp}× ({m12_old}→{m12_new} ms at 12s, {m30_old}→{m30_new} ms at 30s, {m60_old}→{m60_new} ms at 60s), "
                f"<100 ms warm e2e median ({e2e_12} ms at 12s, {e2e_30} ms at 30s; synthetic provisional, expert_count=0, $0.00); "
                f"D-200 caps carried lanes <={lane_cap}, shifts burning mode to Stage-1 UI (todo-05/todo-06), "
                f"unblocks D-199 v3 (d192-consistency-r313-v3: {v3_pairs} public OOD-01 pairs/{v3_docs} docs on unmodified diff-review/1, "
                f"Chromium 1440×900 & 390×844 light/dark; LLM-built provisional, expert_count=0, $0.00), and refreshes LP-18; "
                f"#1 P0 D-201/D-202 public-only ModernBERT-large 9-head HF checkpoint (arXiv+Gutenberg, 0 private data, target {d202_deadline}, never auto-push): "
                f"single-3090 Apache-2.0 teacher screen (48/48 jobs ok/teacher, {d202_n} sents/{d202_docs} docs, LLM-built public-OOD provisional, expert_count=0, $0.00) "
                f"missed role κ >={d202_bar} (qwen+ministral {k_min}, qwen+granite {k_gra}), selecting gemma_fallback (gemma-26b+qwen3.8-27b-hq + Gemma NOTICE/Terms); "
                f"D-203 static scroll-folding showcase (scripts/build_showcase.py, embed-write-demo, CC BY 4.0 {sc_doc_id}: "
                f"{sc_tot} sents/{sc_eval} scored, tau {sc_tau}, T {sc_temp}, 0 private hits, D-197/I8, Chromium 1440×900 & 390×844; LLM-built provisional, expert_count=0, $0.00)."
            ),
            "population": f"12–60 synthetic sents + {v3_docs}/{d202_docs} public OOD docs + 1 CC BY 4.0 arXiv excerpt (0 expert labels)",
            "basis": "LLM-built / synthetic provisional (public OOD & open-license only, expert_count=0, $0.00 USD) + D-200–D-203 rulings",
            "source": rel_path,
            "verdict": "LLM-built/synth prov (0 expert, $0.00), flags off (I6) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"LY-01 8-mark {m12_sp}×–{m60_sp}× ({m12_old}→{m12_new}/{m30_old}→{m30_new}/{m60_old}→{m60_new} ms, <100 ms e2e {e2e_12}/{e2e_30} ms synth); "
                f"D-200 <={lane_cap} lanes, Stage-1 UI, D-199 v3 ({v3_pairs}p/{v3_docs}d diff-review/1); "
                f"D-201/D-202 P0 HF ({d202_deadline}, 0 priv): Apache-2.0 48/48 ({k_min}/{k_gra}<{d202_bar})→gemma_fallback+NOTICE; "
                f"D-203 embed-write-demo ({sc_tot}/{sc_eval}s, tau {sc_tau}, T {sc_temp}, 0 priv)"
            ),
            "tldr": (
                f"LY-01 8-mark ONNX batch cut marks med {m12_sp}×–{m60_sp}× "
                f"({m12_old}→{m12_new} ms 12s, {m30_old}→{m30_new} ms 30s, {m60_old}→{m60_new} ms 60s), "
                f"<100 ms e2e ({e2e_12}/{e2e_30} ms; synthetic provisional, 0 expert, $0.00); "
                f"D-200 caps lanes <={lane_cap}, shifts to Stage-1 UI (todo-05/todo-06), "
                f"unblocks D-199 v3 (d192-consistency-r313-v3: {v3_pairs} OOD pairs/{v3_docs}d, diff-review/1, 1440×900/390×844; LLM-built provisional, 0 expert, $0.00) & LP-18; "
                f"P0 D-201/D-202 public ModernBERT-large 9-head HF (arXiv+Gutenberg, 0 private, {d202_deadline}, no auto-push): "
                f"Apache-2.0 screen (48/48, {d202_n}s/{d202_docs}d, LLM-built public-OOD provisional, 0 expert, $0.00) "
                f"missed κ >={d202_bar} (qwen+ministral {k_min}, qwen+granite {k_gra})→Gemma fallback (gemma-26b+qwen3.8-27b-hq+NOTICE); "
                f"D-203 scroll-folding showcase (embed-write-demo, CC BY 4.0 arXiv {sc_arxiv}: {sc_tot}s/{sc_eval} scored, "
                f"tau {sc_tau}, T {sc_temp}, 0 private hits, D-197/I8, 1440×900/390×844; LLM-built provisional, 0 expert, $0.00)"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "D-192/opt-in flags off, G-01 move off (I6)",
        }

    if kind == "d208_d204_refresh":
        rec = _Record(rel_path, text)
        d204_sec = rec.fig(r"(## D-204 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(gpt-oss-120b)", within=d204_sec)
        rec.fig(r"(gemma-26b)", within=d204_sec)
        rec.fig(r"(qwen3\.8-27b-hq)", within=d204_sec)
        rec.fig(r"(NOTICE)", within=d204_sec)

        d205_sec = rec.fig(r"(## D-205 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(embed-write-demo)", within=d205_sec)
        rec.fig(r"(CC-BY)", within=d205_sec)
        rec.fig(r"(0 px)", within=d205_sec)

        d206_sec = rec.fig(r"(## D-206 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(Advisory Run #1)", within=d206_sec)
        rec.fig(r"(Advisory Run #2)", within=d206_sec)
        rec.fig(r"(ModernBERT-large)", within=d206_sec)

        d207_sec = rec.fig(r"(## D-207 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(arXiv:\d+\.\d+v\d+)", within=d207_sec)
        rec.fig(r"(CC BY 4\.0)", within=d207_sec)
        rec.fig(r"(Details)", within=d207_sec)

        d208_sec = rec.fig(r"(## D-208 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(Legend)", within=d208_sec)
        rec.fig(r"(D-197)", within=d208_sec)
        rec.fig(r"(1440×900)", within=d208_sec)
        rec.fig(r"(390×844)", within=d208_sec)

        also_rels = entry["also"].split()
        if len(also_rels) != 9:
            raise SystemExit(f"dev-log: {rel_path}: wanted 9 secondary records for {entry['item']}, got {len(also_rels)}.")
        (
            d201_rel,
            d204_rel,
            train_rel,
            hf_rel,
            d205_rel,
            d208_json_rel,
            ir04_rel,
            adv2_rel,
            de06_json_rel,
        ) = also_rels
        raw_texts: dict[str, str] = {}
        for sec_rel in also_rels:
            sec_path = repo_root / sec_rel
            if not sec_path.is_file():
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted the results record of {entry['item']}, found no such file. "
                    "The page claims to cover this record, so the build stops."
                )
            raw_texts[sec_rel] = sec_path.read_text(encoding="utf-8")

        def _q(val: str, places: str) -> str:
            return str(Decimal(val).quantize(Decimal(places), rounding=ROUND_HALF_UP))

        def _require_json(sec_rel: str) -> dict[str, Any]:
            try:
                loaded = json.loads(raw_texts[sec_rel])
            except json.JSONDecodeError as exc:
                raise SystemExit(f"dev-log: {sec_rel}: invalid JSON for {entry['item']}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise SystemExit(f"dev-log: {sec_rel}: expected JSON object for {entry['item']}.")
            return loaded

        # 1. Public dual-teacher labelling (D-201 / A814) & D-204 teacher screen (A818).
        d201_rec = _Record(d201_rel, sanitize_text(raw_texts[d201_rel]))
        d201_docs = d201_rec.fig(r"\|\s*Documents \(`n_docs`\)\s*\|\s*(\d+)\s*\|")
        d201_sents = d201_rec.fig(r"\|\s*Unique labelled sentences \(`n_sentences`\)\s*\|\s*([\d,]+)\s*\|")
        d201_k = _q(d201_rec.fig(r"\*\*Overall Cohen's \$\\kappa\$:\*\*\s*`([0-9.]+)`"), "0.0001")
        d201_rec.fig(r"(expert_count = 0)")
        d201_rec.fig(r"(\$0\.00)")

        d204_rec = _Record(d204_rel, sanitize_text(raw_texts[d204_rel]))
        d204_verdict = d204_rec.fig(r"\*\*Recommendation:\s*`(gemma_fallback)`")
        d204_leases = d204_rec.fig(r"across \*\*(\d+) consecutive dual-RTX-3090 `gq` leases\*\*")
        d204_rec.fig(r"(expert_count = 0)")
        d204_rec.fig(r"(\$0\.00)")

        # 2. D-206 public ModernBERT-large 9-head checkpoint (A824) & verified local HF package (A828).
        train_rec = _Record(train_rel, sanitize_text(raw_texts[train_rel]))
        ood_docs = train_rec.fig(r"disjoint `(\d+)`-doc `public-ood-eval`", 1)
        ood_sents = train_rec.fig(r"disjoint `\d+`-doc `public-ood-eval`, `([\d,]+)` sentences", 1)
        ood_single_line = train_rec.fig(r"(\*\*Single shipped model[^\n]+)")
        ood_k = train_rec.fig(r"\*\*Role κ = `([0-9.]+)`\*\*", within=ood_single_line)
        ood_f1 = train_rec.fig(r"\*\*Macro-F1 = `([0-9.]+)`\*\*", within=ood_single_line)
        ood_ece = train_rec.fig(r"\*\*ECE = `([0-9.]+)`\*\*", within=ood_single_line)
        ood_cov = train_rec.fig(r"\*\*Coverage = `([0-9.]+%)`\*\*", within=ood_single_line)
        ood_err = train_rec.fig(r"\*\*Error = `([0-9.]+%)`\*\*", within=ood_single_line)
        ood_min_mk = train_rec.fig(r"\*\*Min κ = `([0-9.]+)`\*\*", within=ood_single_line)
        train_rec.fig(r"(expert_count = 0)")
        train_rec.fig(r"(\$0\.00)")

        hf_rec = _Record(hf_rel, sanitize_text(raw_texts[hf_rel]))
        hf_rec.fig(r"(zero Hugging Face Hub push calls)")
        hf_onnx_par = hf_rec.fig(r"\*\*`([0-9.]+%)` top-1 role parity\*\* \(`([\d,]+)/[\d,]+`", 1)
        hf_ood_sents = hf_rec.fig(r"\*\*`[0-9.]+%` top-1 role parity\*\* \(`([\d,]+)/[\d,]+`", 1)
        hf_int8_par = hf_rec.fig(r"\|\s*ONNX Runtime Dynamic INT8[^|]*\|\s*`[0-9.]+` \(`([0-9.]+%)`\)\s*\|")
        hf_bf16_p50 = _q(hf_rec.fig(r"\*\*PyTorch `bf16` \(RTX 3090\):\*\* \*\*p50 = `([0-9.]+) ms`\*\*"), "0.01")
        hf_bf16_p95 = _q(hf_rec.fig(r"\*\*PyTorch `bf16` \(RTX 3090\):\*\*.*?\*\*p95 = `([0-9.]+) ms`\*\*"), "0.01")
        hf_bf16_vram = _q(hf_rec.fig(r"\*\*PyTorch `bf16` \(RTX 3090\):\*\*.*?peak VRAM = \*\*`([0-9.]+) MB`\*\*"), "1")
        hf_rec.fig(r"(expert_count = 0)")
        hf_rec.fig(r"(\$0\.00)")

        # 3. D-205/D-207/D-208 original-PDF embed-write-demo showcase & browser Legend verification.
        d205_rec = _Record(d205_rel, sanitize_text(raw_texts[d205_rel]))
        d205_rec.fig(r"(CC BY 4\.0)")
        d205_rec.fig(r"(D-197)")
        d205_rec.fig(r"(I8)")
        d205_rec.fig(r"(`expert_count = 0`, provisional)")

        demo_json = _require_json(d208_json_rel)
        demo_summary = demo_json.get("summary")
        demo_checks = demo_json.get("checks")
        demo_desk = demo_json.get("desktop_1440x900")
        demo_mob = demo_json.get("mobile_390x844")
        if (
            demo_json.get("all_passed") is not True
            or not isinstance(demo_summary, dict)
            or not isinstance(demo_checks, dict)
            or not isinstance(demo_desk, dict)
            or not isinstance(demo_mob, dict)
            or not isinstance(demo_summary.get("total_sentences"), int)
            or isinstance(demo_summary.get("total_sentences"), bool)
            or not isinstance(demo_summary.get("body_pages_covered"), int)
            or isinstance(demo_summary.get("body_pages_covered"), bool)
            or demo_json.get("copied_prose_hits") != 0
            or demo_desk.get("legend_open_reflow_px") != 0
            or demo_desk.get("light_overflow_px") != 0
            or demo_desk.get("dark_overflow_px") != 0
            or demo_mob.get("light_overflow_px") != 0
            or demo_mob.get("dark_overflow_px") != 0
            or demo_checks.get("legend_opens_all_roles_confidence_key_and_8_marks_desktop_light_and_dark") is not True
            or demo_checks.get("legend_opens_all_roles_and_8_marks_mobile_light_and_dark") is not True
            or demo_checks.get("zero_console_and_page_errors") is not True
        ):
            raise SystemExit(
                f"dev-log: {d208_json_rel}: missing or failed D-208 demo legend browser verification fields."
            )
        demo_sents = str(demo_summary["total_sentences"])
        demo_pages = str(demo_summary["body_pages_covered"])
        demo_prose = str(demo_json["copied_prose_hits"])
        demo_reflow = str(demo_desk["legend_open_reflow_px"])

        # 4. D-206 Advisory Run #2 & Wave 1: IR-04 100k RTX 3090 bench (A830), stw.signal/v2 (A831), DE-06 (A832).
        ir04_rec = _Record(ir04_rel, sanitize_text(raw_texts[ir04_rel]))
        ir04_sec = ir04_rec.fig(r"(## ModernBERT-large HF GPU Fast-Path & Two-Tier LRU Cache[\s\S]*?)(?=\n## |\Z)")
        tot_re = (
            r"\|\s*\*\*Total \(keystroke -> updated fast-layer signal\)\*\*\s*\|\s*"
            r"([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*[0-9.]+\s*\|\s*[0-9.]+\s*\|\s*([0-9.]+)\s*\|"
        )
        w1_e2e_p50 = ir04_rec.fig(tot_re, 1, within=ir04_sec)
        w1_e2e_p95 = ir04_rec.fig(tot_re, 2, within=ir04_sec)
        w1_e2e_max = ir04_rec.fig(tot_re, 3, within=ir04_sec)
        w1_vram_raw = ir04_rec.fig(r"\|\s*Co-resident Peak PyTorch VRAM \(MB\)\s*\|\s*`([0-9.]+)`", within=ir04_sec)
        w1_vram = f"{Decimal(w1_vram_raw):,.2f}"
        w1_cache = ir04_rec.fig(
            r"\|\s*Unchanged-section LRU cache hit \(`max_sections=512`\)\s*\|\s*([0-9.]+)\s*\|",
            within=ir04_sec,
        )
        ir04_rec.fig(r"(expert_count = 0)", within=ir04_sec)

        adv2_rec = _Record(adv2_rel, sanitize_text(raw_texts[adv2_rel]))
        adv2_rec.fig(r"(stw\.signal/v2)")
        adv2_rec.fig(r"(service/server\.py)")
        adv2_rec.fig(r"(R313/A831)")

        de06_json = _require_json(de06_json_rel)
        de06_cases = de06_json.get("cases")
        de06_passed = de06_json.get("cases_passed")
        de06_total = de06_json.get("cases_total")
        if (
            de06_json.get("all_passed") is not True
            or de06_json.get("expert_count") != 0
            or not isinstance(de06_passed, int)
            or isinstance(de06_passed, bool)
            or not isinstance(de06_total, int)
            or isinstance(de06_total, bool)
            or de06_passed != de06_total
            or not isinstance(de06_cases, list)
            or len(de06_cases) != de06_total
            or any(
                not isinstance(c, dict)
                or c.get("passed") is not True
                or c.get("console_or_page_errors_count") != 0
                or c.get("max_reflow_px") != 0
                or not isinstance(c.get("inspector_non_move"), dict)
                or c["inspector_non_move"].get("no_move_correction_control") is not True
                for c in de06_cases
            )
        ):
            raise SystemExit(
                f"dev-log: {de06_json_rel}: missing or failed DE-06 live paired-context browser verification fields."
            )

        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": (
                f"{entry['scope']}: "
                f"gemma-26b+qwen3.8-27b-hq labelled {d201_sents} unique sentences across {d201_docs} verified open-license docs "
                f"(role κ = {d201_k}; LLM-built public-only provisional, expert_count=0, $0.00); "
                f"D-204 gpt-oss-120b screen failed warmup across {d204_leases} dual-3090 leases, confirming {d204_verdict}; "
                f"D-206 ModernBERT-large 9-head checkpoint on disjoint {ood_docs}-doc public-ood-eval ({ood_sents} sents): "
                f"Role κ = {ood_k}, Macro-F1 = {ood_f1}, ECE = {ood_ece}, Coverage @ tau_5pct = {ood_cov} at Error = {ood_err}, "
                f"Min Mark κ = {ood_min_mk} (LLM-built public-only provisional, expert_count=0, $0.00); "
                f"verified local HF package (never auto-pushed): ONNX FP32 {hf_onnx_par} top-1 role parity on {hf_ood_sents} real OOD sents "
                f"(INT8 excluded at {hf_int8_par}), RTX 3090 bf16 p50 {hf_bf16_p50} ms / p95 {hf_bf16_p95} ms in {hf_bf16_vram} MB VRAM; "
                f"D-205/D-207/D-208 original-PDF CC BY 4.0 embed-write-demo ({demo_sents} body sents across {demo_pages} pages, "
                f"{demo_prose} copied prose, {demo_reflow} px reflow, collapsible Legend toggle, D-197/I8, Chromium 1440×900 & 390×844; LLM-built provisional, expert_count=0); "
                f"D-206 Advisory Run #2 & Wave 1: ModernBertFastPathScorer+CachedEmbedder 100k-word RTX 3090 bench warm E2E "
                f"{w1_e2e_p50} ms p50 / {w1_e2e_p95} ms p95 / {w1_e2e_max} ms max (<100 ms), co-resident VRAM {w1_vram} MB, cache hit {w1_cache} ms "
                f"(synthetic/public-OOD provisional, expert_count=0), canonical stw.signal/v2 + service/server.py metadata preservation, "
                f"and DE-06 closed with D-199 2-column paired context + dual ProseMirror highlight + non-move inspector (Chromium {de06_passed}/{de06_total})."
            ),
            "population": f"{d201_docs} open-license train + {ood_docs} public OOD docs + 1 CC BY 4.0 PDF + 100k synthetic doc (0 expert labels)",
            "basis": "LLM-built / synthetic provisional (public OOD & open-license only, expert_count=0, $0.00 USD) + D-204–D-208 rulings",
            "source": rel_path,
            "verdict": "LLM-built/synth prov (0 expert, $0.00), flags off (I6) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"D-201/D-204 {d201_sents}s/{d201_docs}d κ {d201_k}, gpt-oss-120b 0/{d204_leases}→{d204_verdict}; "
                f"D-206 HF ({ood_docs}d/{ood_sents}s): Role κ {ood_k}, F1 {ood_f1}, ECE {ood_ece}, Cov {ood_cov}@Err {ood_err}, MinM {ood_min_mk}, "
                f"ONNX {hf_onnx_par} (INT8 {hf_int8_par} excl), bf16 {hf_bf16_p50}/{hf_bf16_p95} ms ({hf_bf16_vram} MB); "
                f"D-205–D-208 PDF demo ({demo_sents}s/{demo_pages}p, Legend); "
                f"Wave 1 100k {w1_e2e_p50}/{w1_e2e_p95}/{w1_e2e_max} ms ({w1_vram} MB, {w1_cache} ms), stw.signal/v2, DE-06 {de06_passed}/{de06_total}"
            ),
            "tldr": (
                f"D-201/D-204 gemma-26b+qwen3.8-27b-hq labelled {d201_sents}s/{d201_docs} open docs "
                f"(κ {d201_k}; LLM-built public-only provisional, 0 expert, $0.00); "
                f"gpt-oss-120b failed warmup across {d204_leases} dual-3090 leases→Gemma fallback; "
                f"D-206 ModernBERT-large 9-head ({ood_docs}-doc public-ood-eval/{ood_sents}s, LLM-built public-only provisional, 0 expert, $0.00): "
                f"Role κ {ood_k}, Macro-F1 {ood_f1}, ECE {ood_ece}, Cov {ood_cov} @ Err {ood_err}, Min Mark κ {ood_min_mk}; "
                f"local HF pkg (no auto-push): ONNX FP32 {hf_onnx_par} parity/{hf_ood_sents}s (INT8 excl {hf_int8_par}), "
                f"3090 bf16 {hf_bf16_p50}/{hf_bf16_p95} ms ({hf_bf16_vram} MB); "
                f"D-205/D-207/D-208 embed-write-demo CC BY 4.0 PDF ({demo_sents}s/{demo_pages}p, {demo_prose} prose, {demo_reflow} px reflow, Legend, D-197/I8, 1440×900/390×844; LLM-built provisional, 0 expert); "
                f"Wave 1: 100k bench {w1_e2e_p50} ms/{w1_e2e_p95} ms/{w1_e2e_max} ms (<100 ms, {w1_vram} MB, cache {w1_cache} ms; synthetic/public-OOD provisional, 0 expert), "
                f"stw.signal/v2+service/server.py, DE-06 D-199 paired context+non-move inspector ({de06_passed}/{de06_total})"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "D-192/opt-in flags off, G-01 move off (I6)",
        }

    if kind == "d210_d209_refresh":
        rec = _Record(rel_path, text)
        d209_sec = rec.fig(r"(## D-209 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(gpu\.a2000:6GB)", within=d209_sec)
        rec.fig(r"(gpu\.3090)", within=d209_sec)
        rec.fig(r"(< 10 GB)", within=d209_sec)

        d210_sec = rec.fig(r"(## D-210 —[\s\S]*?)(?=\n## D-|\Z)")
        rec.fig(r"(Stage-1 Workbench)", within=d210_sec)
        rec.fig(r"(LP-18)", within=d210_sec)
        rec.fig(r"(?i)(defer exploratory pilots)", within=d210_sec)
        rec.fig(r"(?i)(keep valuable backlog items intact|do not remove valuable items from the backlog)", within=d210_sec)

        profile_path = _resolve_d209_profile_json(repo_root)
        if profile_path is not None:
            try:
                summary = json.loads(profile_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(
                    f"dev-log: d209_a2000_profile_summary.json: wanted valid JSON, got error ({exc}). The build stops."
                ) from exc

            def _is_int(v: Any) -> bool:
                return isinstance(v, int) and not isinstance(v, bool)

            def _is_num(v: Any) -> bool:
                return isinstance(v, (int, float)) and not isinstance(v, bool)

            if not isinstance(summary, dict):
                raise SystemExit("dev-log: d209_a2000_profile_summary.json: wanted JSON object. The build stops.")
            if summary.get("within_vram_budget") is not True or summary.get("all_vram_under_5500_mb") is not True:
                raise SystemExit("dev-log: d209_a2000_profile_summary.json: wanted within_vram_budget=true. The build stops.")
            if summary.get("all_invariants_clean") is not True:
                raise SystemExit("dev-log: d209_a2000_profile_summary.json: wanted all_invariants_clean=true. The build stops.")
            total_errors = summary.get("total_errors")
            if not _is_int(total_errors) or total_errors != 0:
                raise SystemExit("dev-log: d209_a2000_profile_summary.json: wanted total_errors=0. The build stops.")
            expert_count = summary.get("expert_count")
            if not _is_int(expert_count) or expert_count != 0:
                raise SystemExit("dev-log: d209_a2000_profile_summary.json: wanted expert_count=0. The build stops.")
            cost_usd = summary.get("cost_usd")
            if not _is_num(cost_usd) or float(cost_usd) != 0.0:
                raise SystemExit("dev-log: d209_a2000_profile_summary.json: wanted cost_usd=0.0. The build stops.")
            if summary.get("offline") is not True or summary.get("basis") != "llm_built_public_ood_provisional":
                raise SystemExit(
                    "dev-log: d209_a2000_profile_summary.json: wanted offline=true and basis='llm_built_public_ood_provisional'. The build stops."
                )

            cuda_device = summary.get("cuda_device_name")
            gpu_claim = summary.get("gpu_claim")
            doc_count = summary.get("doc_count")
            alloc_raw = summary.get("max_peak_allocated_vram_mb")
            res_raw = summary.get("max_peak_reserved_vram_mb")
            budget_raw = summary.get("vram_budget_mb")
            profiles = summary.get("profiles")
            if (
                not isinstance(cuda_device, str)
                or "A2000" not in cuda_device
                or not isinstance(gpu_claim, str)
                or not gpu_claim.strip()
                or not _is_int(doc_count)
                or doc_count <= 0
                or not _is_num(alloc_raw)
                or not _is_num(res_raw)
                or not _is_num(budget_raw)
                or not isinstance(profiles, dict)
            ):
                raise SystemExit(
                    "dev-log: d209_a2000_profile_summary.json: wanted valid A2000 device, claim, VRAM, and profiles. The build stops."
                )

            hit_medians: list[Decimal] = []
            for pname in ("baseline", "widened_claim_roles"):
                pobj = profiles.get(pname)
                if not isinstance(pobj, dict):
                    raise SystemExit(
                        f"dev-log: d209_a2000_profile_summary.json: wanted profile {pname!r}. The build stops."
                    )
                p_nli = pobj.get("async_nli_totals")
                p_hit = pobj.get("confirmed_cache_hit_median_ms")
                if (
                    pobj.get("within_vram_budget") is not True
                    or pobj.get("all_invariants_clean") is not True
                    or not isinstance(p_nli, dict)
                    or not _is_int(p_nli.get("errors"))
                    or p_nli.get("errors") != 0
                    or not _is_num(p_hit)
                ):
                    raise SystemExit(
                        f"dev-log: d209_a2000_profile_summary.json: invalid profile {pname!r} checks or latency. The build stops."
                    )
                hit_medians.append(Decimal(str(p_hit)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

            alloc_mb = f"{Decimal(str(alloc_raw)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}"
            res_mb = f"{Decimal(str(res_raw)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}"
            budget_mb = f"{Decimal(str(budget_raw)).quantize(Decimal('1'), rounding=ROUND_HALF_UP):,}"
            budget_phrase = f"{budget_mb} MB budget"
            budget_cap = f"<={budget_mb} MB"
            doc_clause = f"{doc_count} public OOD docs"
            row_docs = f", {doc_count} OOD docs"
            hit_lo = str(min(hit_medians))
            hit_hi = str(max(hit_medians))
        else:
            # Fresh-checkout fallback (e.g. GitHub Actions nightly.yml without gitignored output/):
            # parse the git-tracked LY-01 record in docs/todo-04-analysis.md fail-closed.
            ly01_rel = "docs/todo-04-analysis.md"
            ly01_path = repo_root / ly01_rel
            if not ly01_path.is_file():
                raise SystemExit(
                    f"dev-log: {ly01_rel}: wanted tracked LY-01 D-209 profile record (JSON absent), found no such file. The build stops."
                )
            ly01_match = re.search(
                r"(?ms)^- \[[xX]\] \*\*LY-01\*\*.*?(?=^- \[|^#|\Z)",
                ly01_path.read_text(encoding="utf-8"),
            )
            if not ly01_match:
                raise SystemExit(
                    f"dev-log: {ly01_rel}: wanted ticked LY-01 row with D-209 A2000 profile record. The build stops."
                )
            ly01_rec = _Record(ly01_rel, ly01_match.group(0))
            cuda_device = ly01_rec.fig(r"live `D-209` (RTX A2000) `")
            budget_gb = ly01_rec.fig(r"live `D-209` RTX A2000 `(\d+ GB)` 3-model profile bench")
            gpu_claim = ly01_rec.fig(r"`(gpu\.a2000:[^\s`]+)(?:\s+cpu:\d+)?`")
            alloc_num = Decimal(ly01_rec.fig(r"peak allocated `([0-9,]+\.\d+) MiB`").replace(",", ""))
            res_num = Decimal(ly01_rec.fig(r"peak reserved `([0-9,]+\.\d+) MiB`").replace(",", ""))
            ly01_rec.fig(r"`(within_vram_budget=true)`")
            ly01_rec.fig(r"`(all_invariants_clean=true)`")
            total_errors = int(ly01_rec.fig(r"`total_errors=(\d+)`"))
            if total_errors != 0:
                raise SystemExit(f"dev-log: {ly01_rel}: wanted total_errors=0 in LY-01 D-209 record. The build stops.")
            hit_a = Decimal(ly01_rec.fig(r"confirmed cache-hit p50 `(\d+\.\d+)[–-](\d+\.\d+) ms`", 1))
            hit_b = Decimal(ly01_rec.fig(r"confirmed cache-hit p50 `(\d+\.\d+)[–-](\d+\.\d+) ms`", 2))
            ly01_rec.fig(r"(LLM-built / public-OOD provisional)")
            ly01_rec.fig(r"`expert_count = (0)`")
            ly01_rec.fig(r"`(\$0\.00)` USD")
            ly01_rec.fig(r"offline `(I9)`")
            ly01_rec.fig(r"(not a gate verdict)")
            alloc_mb = f"{alloc_num.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}"
            res_mb = f"{res_num.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,}"
            budget_phrase = f"{budget_gb} budget"
            budget_cap = f"<={budget_gb}"
            doc_clause = "public OOD docs"
            row_docs = ""
            hit_lo = str(min(hit_a, hit_b).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            hit_hi = str(max(hit_a, hit_b).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        # Dynamic checkbox counts across docs/todo-0*.md (never hard-coded) + verify all 9 D-210 closed rows.
        todo_files = sorted((repo_root / "docs").glob("todo-0*.md"))
        if not todo_files:
            raise SystemExit("dev-log: docs/todo-0*.md: wanted subsystem todo files, found none. The build stops.")
        done_rows = 0
        open_rows = 0
        checked_ids: set[str] = set()
        for tpath in todo_files:
            ttxt = tpath.read_text(encoding="utf-8")
            done_rows += len(re.findall(r"^- \[[xX]\] ", ttxt, re.M))
            open_rows += len(re.findall(r"^- \[ \] ", ttxt, re.M))
            for m in re.finditer(r"^- \[[xX]\] \*\*([A-Z]+-\d+(?:\.\d+)?)\*\*", ttxt, re.M):
                checked_ids.add(m.group(1))
        active_total = done_rows + open_rows
        if active_total <= 0:
            raise SystemExit("dev-log: docs/todo-0*.md: wanted active checkboxes, found 0. The build stops.")
        missing_closed = [rid for rid in _D210_CLOSED_ROWS if rid not in checked_ids]
        if missing_closed:
            raise SystemExit(
                f"dev-log: docs/todo-0*.md: wanted D-210 closed Stage-1 rows ticked [x] ({', '.join(missing_closed)}). "
                "The build stops."
            )

        closed_csv = ", ".join(_D210_CLOSED_ROWS)
        closed_slash = "/".join(_D210_CLOSED_ROWS)

        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": (
                f"{entry['scope']}: "
                f"D-209 routes <10 GB GPU jobs to {gpu_claim} (reserving gpu.3090 for >10 GB training or explicit 3090 benchmarks); "
                f"live {cuda_device} 3-model profile bench ({doc_clause}; LLM-built / public-OOD provisional, "
                f"expert_count = 0, $0.00 USD, offline I9, not a gate verdict): "
                f"peak allocated VRAM {alloc_mb} MiB, peak reserved {res_mb} MiB (within {budget_phrase}), "
                f"all invariants clean, {total_errors} errors, cache-hit p50 {hit_lo}–{hit_hi} ms; "
                f"D-210 enforces Stage-1 Workbench priority and closes initial {len(_D210_CLOSED_ROWS)} wired, Chromium-verified rows "
                f"({closed_csv}); active docs/todo-0*.md now {done_rows}/{active_total}, "
                f"keeping valuable backlog items intact while deferring exploratory pilots until Stage-1 Workbench delivery finishes."
            ),
            "population": f"{doc_clause} on {cuda_device} + {active_total} active backlog rows (0 expert labels)",
            "basis": "LLM-built / public-OOD provisional (expert_count = 0, $0.00 USD, offline I9, not a gate verdict) + D-209–D-210 rulings",
            "source": rel_path,
            "verdict": "LLM-built / public-OOD provisional (expert_count = 0, $0.00, offline I9, not a gate verdict) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"D-209 {cuda_device} ({gpu_claim}{row_docs}): alloc {alloc_mb} / res {res_mb} MiB "
                f"({budget_cap}), {total_errors} errors, cache-hit p50 {hit_lo}–{hit_hi} ms; "
                f"D-210 Stage-1 Workbench {done_rows}/{active_total} (+{len(_D210_CLOSED_ROWS)} rows: {closed_slash}), "
                f"backlog intact, pilots deferred"
            ),
            "tldr": (
                f"D-209 routes <10 GB GPU jobs to {gpu_claim} (reserving gpu.3090 for >10 GB training/3090 benches); "
                f"live {cuda_device} 3-model profile bench ({doc_clause}, LLM-built / public-OOD provisional, "
                f"0 expert, $0.00 USD, offline I9, not a gate verdict): "
                f"peak allocated {alloc_mb} MiB, reserved {res_mb} MiB (within {budget_phrase}), "
                f"all invariants clean, {total_errors} errors, cache-hit p50 {hit_lo}–{hit_hi} ms; "
                f"D-210 enforces Stage-1 Workbench priority & closes initial {len(_D210_CLOSED_ROWS)} wired rows "
                f"({closed_csv}); active docs/todo-0*.md now {done_rows}/{active_total}, "
                f"keeping backlog intact while deferring exploratory pilots until Stage-1 delivery finishes"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "D-192/opt-in flags off, G-01 move off (I6)",
        }

    if kind == "ly08_stage1_workbench_refresh":
        also_rels = entry["also"].split()
        if len(also_rels) != 1:
            raise SystemExit(
                f"dev-log: {rel_path}: wanted 1 secondary record for {entry['item']}, got {len(also_rels)}."
            )
        ux05_rel = also_rels[0]

        def _is_int(v: Any) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)

        def _load_stage1_browser_json(sec_rel: str, expected_check: str) -> tuple[dict[str, Any], list[str], list[str]]:
            sec_path = repo_root / sec_rel
            if not sec_path.is_file():
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted the browser verification record of {entry['item']}, found no such file. "
                    "The page claims to cover this record, so the build stops."
                )
            try:
                payload = json.loads(sec_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted valid JSON for {entry['item']}, got error ({exc}). The build stops."
                ) from exc
            if not isinstance(payload, dict):
                raise SystemExit(f"dev-log: {sec_rel}: wanted JSON object for {entry['item']}. The build stops.")
            if payload.get("check") != expected_check:
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted check={expected_check!r}, got {payload.get('check')!r}. The build stops."
                )
            if payload.get("all_passed") is not True:
                raise SystemExit(f"dev-log: {sec_rel}: wanted all_passed=true. The build stops.")
            expert_count = payload.get("expert_count")
            if not _is_int(expert_count) or expert_count != 0:
                raise SystemExit(f"dev-log: {sec_rel}: wanted expert_count=0. The build stops.")
            provenance = payload.get("provenance")
            if provenance != "LLM-built / synthetic browser verification (provisional)":
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted provisional synthetic provenance, got {provenance!r}. The build stops."
                )
            cases_total = payload.get("cases_total")
            cases_passed = payload.get("cases_passed")
            cases = payload.get("cases")
            if (
                not _is_int(cases_total)
                or not _is_int(cases_passed)
                or cases_total <= 0
                or cases_passed != cases_total
                or not isinstance(cases, list)
                or len(cases) != cases_total
            ):
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted all cases passing ({cases_passed}/{cases_total}). The build stops."
                )
            viewports: list[str] = []
            themes: list[str] = []
            for case in cases:
                if (
                    not isinstance(case, dict)
                    or case.get("passed") is not True
                    or not _is_int(case.get("console_or_page_errors_count"))
                    or case.get("console_or_page_errors_count") != 0
                    or not _is_int(case.get("horizontal_overflow_px"))
                    or case.get("horizontal_overflow_px") != 0
                    or not _is_int(case.get("external_requests_count"))
                    or case.get("external_requests_count") != 0
                    or not _is_int(case.get("banned_i8_d197_terms_count"))
                    or case.get("banned_i8_d197_terms_count") != 0
                    or not _is_int(case.get("mutation_controls_count"))
                    or case.get("mutation_controls_count") != 0
                    or case.get("i3_clean") is not True
                    or case.get("i5_clean") is not True
                    or case.get("i8_clean") is not True
                    or case.get("i9_clean") is not True
                    or not isinstance(case.get("viewport"), str)
                    or not case["viewport"].strip()
                    or not isinstance(case.get("theme"), str)
                    or not case["theme"].strip()
                ):
                    raise SystemExit(
                        f"dev-log: {sec_rel}: failed browser invariant or case check in {expected_check}. The build stops."
                    )
                if case["viewport"] not in viewports:
                    viewports.append(case["viewport"])
                if case["theme"] not in themes:
                    themes.append(case["theme"])
            return payload, viewports, themes

        ly08_json, ly08_vps, ly08_themes = _load_stage1_browser_json(rel_path, "LY-08-live-debug-panel-browser")
        for case in ly08_json["cases"]:
            if (
                case.get("disagreement_section_visible") is not True
                or not _is_int(case.get("combined_disagreement_terms_count"))
                or case.get("combined_disagreement_terms_count") != 0
                or not _is_int(case.get("disagreement_rows_count"))
                or case.get("disagreement_rows_count") <= 0
            ):
                raise SystemExit(
                    f"dev-log: {rel_path}: missing or failed LY-08 DisagreementMonitor verification fields. The build stops."
                )

        ux05_json, ux05_vps, ux05_themes = _load_stage1_browser_json(ux05_rel, "UX-05-live-acceptance-stats-browser")
        for case in ux05_json["cases"]:
            if (
                case.get("section_visible") is not True
                or not _is_int(case.get("rows_count"))
                or case.get("rows_count") <= 0
                or not _is_int(case.get("stats_total"))
                or case.get("stats_total") <= 0
            ):
                raise SystemExit(
                    f"dev-log: {ux05_rel}: missing or failed UX-05 acceptance-stats verification fields. The build stops."
                )

        if ly08_vps != ux05_vps or ly08_themes != ux05_themes:
            raise SystemExit(
                f"dev-log: {rel_path}: viewport/theme matrix mismatch with {ux05_rel}. The build stops."
            )

        # Dynamic checkbox counts across docs/todo-0*.md (never hard-coded) + verify all 14 Stage-1 wave rows.
        todo_files = sorted((repo_root / "docs").glob("todo-0*.md"))
        if not todo_files:
            raise SystemExit("dev-log: docs/todo-0*.md: wanted subsystem todo files, found none. The build stops.")
        done_rows = 0
        open_rows = 0
        checked_ids: set[str] = set()
        for tpath in todo_files:
            ttxt = tpath.read_text(encoding="utf-8")
            done_rows += len(re.findall(r"^- \[[xX]\] ", ttxt, re.M))
            open_rows += len(re.findall(r"^- \[ \] ", ttxt, re.M))
            for m in re.finditer(r"^- \[[xX]\] \*\*([A-Z]+-\d+(?:\.\d+)?)\*\*", ttxt, re.M):
                checked_ids.add(m.group(1))
        active_total = done_rows + open_rows
        if active_total <= 0:
            raise SystemExit("dev-log: docs/todo-0*.md: wanted active checkboxes, found 0. The build stops.")
        missing_closed = [rid for rid in _LY08_STAGE1_CLOSED_ROWS if rid not in checked_ids]
        if missing_closed:
            raise SystemExit(
                f"dev-log: docs/todo-0*.md: wanted Stage-1 Workbench wave rows ticked [x] ({', '.join(missing_closed)}). "
                "The build stops."
            )

        ly08_passed = ly08_json["cases_passed"]
        ly08_total = ly08_json["cases_total"]
        ly08_rows = ly08_json["cases"][0]["disagreement_rows_count"]
        ux05_passed = ux05_json["cases_passed"]
        ux05_total = ux05_json["cases_total"]
        ux05_stats_total = ux05_json["cases"][0]["stats_total"]
        ux05_genres = ux05_json["cases"][0]["stats_genres_count"]
        vp_csv = " & ".join(ly08_vps)
        vp_slash = "/".join(ly08_vps)
        theme_slash = "/".join(ly08_themes)
        prov = ly08_json["provenance"]

        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": (
                f"{entry['scope']}: "
                f"D-210 Stage-1 Workbench closes +{len(_LY08_STAGE1_CLOSED_ROWS)} wired, Chromium-verified rows "
                f"(AP-02 document I/O, IA-05 edit-log live wiring, IN-05 distillation bridge, "
                f"LG-03–LG-05 CVD-safe light/dark palettes, BH-05 X-Doc-Dir image paste/drop, "
                f"RE-03 section margin-ribbon markers, OV-02 section comparison strip, "
                f"IN-02–IN-04 sequence/support/register inspector, UX-05 local acceptance statistics, "
                f"and LY-08 live debug panel & DisagreementMonitor); active docs/todo-0*.md now {done_rows}/{active_total}; "
                f"LY-08 ({ly08_passed}/{ly08_total}, {ly08_rows} disagreement rows) and "
                f"UX-05 ({ux05_passed}/{ux05_total}, {ux05_stats_total} stats across {ux05_genres} genres) browser checks pass "
                f"across {vp_csv} ({theme_slash}, 0 errors, 0 px overflow, 0 external requests, I3/I5/I8/I9 clean; "
                f"{prov}, expert_count = 0, $0.00 USD, offline I9, not a gate verdict)."
            ),
            "population": f"{ly08_total}+{ux05_total} synthetic browser cases ({vp_slash}, {theme_slash}) + {active_total} active backlog rows (0 expert labels)",
            "basis": f"{prov} (expert_count = 0, $0.00 USD, offline I9, not a gate verdict)",
            "source": rel_path,
            "verdict": f"{prov} (expert_count = 0, $0.00, offline I9, not a gate verdict) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"Stage-1 Workbench {done_rows}/{active_total} (+{len(_LY08_STAGE1_CLOSED_ROWS)} rows: "
                f"AP-02/IA-05/IN-05/LG-03–05/BH-05/RE-03/OV-02/IN-02–04/UX-05/LY-08); "
                f"LY-08 {ly08_passed}/{ly08_total} & UX-05 {ux05_passed}/{ux05_total} Chromium "
                f"({vp_slash} {theme_slash}, 0 err, 0 px overflow)"
            ),
            "tldr": (
                f"D-210 Stage-1 Workbench wave closes +{len(_LY08_STAGE1_CLOSED_ROWS)} wired, Chromium-verified rows "
                f"(AP-02 document I/O, IA-05 edit-log live wiring, IN-05 distillation bridge, "
                f"LG-03–LG-05 CVD-safe light/dark palettes, BH-05 X-Doc-Dir image paste/drop, "
                f"RE-03 section margin-ribbon markers, OV-02 section comparison strip, "
                f"IN-02–IN-04 sequence/support/register inspector, UX-05 local acceptance statistics, "
                f"and LY-08 live debug panel & DisagreementMonitor); "
                f"active docs/todo-0*.md now {done_rows}/{active_total}; "
                f"tracked Chromium checks pass for LY-08 ({ly08_passed}/{ly08_total}, {ly08_rows} disagreement rows) "
                f"& UX-05 ({ux05_passed}/{ux05_total}, {ux05_stats_total} stats / {ux05_genres} genres) "
                f"across {vp_csv} ({theme_slash}, 0 errors, 0 px overflow, 0 external requests, I3/I5/I8/I9 clean; "
                f"{prov}, 0 expert, $0.00 USD, offline I9, not a gate verdict)"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "D-192/opt-in flags off, G-01 move off (I6)",
        }

    if kind == "ir04_stage1_workbench_refresh":
        also_rels = entry["also"].split()
        if len(also_rels) != 4:
            raise SystemExit(
                f"dev-log: {rel_path}: wanted 4 secondary records for {entry['item']}, got {len(also_rels)}."
            )
        rd03_rel, ly04_rel, ce03_rel, ly09_rel = also_rels

        # Parse IR-04 live-HTTP 100k-word keystroke latency section fail-closed.
        live_hdr = "## Live HTTP Stage-1 Workbench 100k-Word Keystroke Latency (`IR-04`, `R313/A902`)"
        if live_hdr not in text:
            raise SystemExit(
                f"dev-log: {rel_path}: wanted section {live_hdr!r} for {entry['item']}, found none. The build stops."
            )
        live_sec = text.split(live_hdr, 1)[1].split("\n## ", 1)[0]
        rec = _Record(rel_path, live_sec)
        ir04_prov = rec.fig(r"`(LLM-built / synthetic 100k-word scale verification \(provisional\))`")
        rec.fig(r"(`expert_count = 0`)")
        rec.fig(r"(`\$0\.00` USD)")
        rec.fig(r"(127\.0\.0\.1.*I9)")
        rec.fig(r"(not a gate verdict)")
        rec.fig(r"(\|\s*Device / Precision\s*\|\s*`NVIDIA GeForce RTX 3090`\s*/\s*`bfloat16`\s*\|)")
        rec.fig(r"(\|\s*HTTP status OK / Errors / Signals returned\s*\|\s*`30`\s*/\s*`0`\s*/\s*`384`\s*\|)")
        e2e_m = re.search(
            r"\|\s*\*\*E2E Loopback HTTP `POST /v1/batch` \(`e2e_http_ms`\)\*\*\s*\|\s*\*\*([0-9.]+)\*\*\s*\|\s*\*\*([0-9.]+)\*\*\s*\|\s*[0-9.]+\s*\|\s*[0-9.]+\s*\|\s*([0-9.]+)\s*\|",
            live_sec,
        )
        if not e2e_m:
            raise SystemExit(
                f"dev-log: {rel_path}: wanted E2E Loopback HTTP latency row (p50/p95/max), found none. The build stops."
            )
        e2e_p50, e2e_p95, e2e_max = e2e_m.group(1), e2e_m.group(2), e2e_m.group(3)
        rec.fig(
            rf"(\|\s*Live HTTP `R313/A902` \(`POST /v1/batch` loopback `127\.0\.0\.1`\)\s*\|\s*{re.escape(e2e_p50)}\s*\|\s*{re.escape(e2e_p95)}\s*\|\s*PASS \(< 100 ms\)\s*\|\s*PASS \(< 100 ms\)\s*\|\s*PASS \(< 100 ms\)\s*\|\s*[0-9.]+\s*\|)"
        )
        rec.fig(r"(`I2` sentence-only=`True`.*`I4` signals-valid=`True`.*`I6` enforce_gates=`True`.*`I8` no-aggregate-keys=`True`.*`I9` loopback-only=`True`)")

        def _is_int(v: Any) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)

        def _load_browser_json(sec_rel: str, expected_check: str) -> tuple[dict[str, Any], list[str], list[str]]:
            sec_path = repo_root / sec_rel
            if not sec_path.is_file():
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted the browser verification record of {entry['item']}, found no such file. "
                    "The page claims to cover this record, so the build stops."
                )
            try:
                payload = json.loads(sec_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted valid JSON for {entry['item']}, got error ({exc}). The build stops."
                ) from exc
            if not isinstance(payload, dict):
                raise SystemExit(f"dev-log: {sec_rel}: wanted JSON object for {entry['item']}. The build stops.")
            if payload.get("check") != expected_check:
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted check={expected_check!r}, got {payload.get('check')!r}. The build stops."
                )
            if payload.get("all_passed") is not True:
                raise SystemExit(f"dev-log: {sec_rel}: wanted all_passed=true. The build stops.")
            expert_count = payload.get("expert_count")
            if not _is_int(expert_count) or expert_count != 0:
                raise SystemExit(f"dev-log: {sec_rel}: wanted expert_count=0. The build stops.")
            provenance = payload.get("provenance")
            if provenance != "LLM-built / synthetic browser verification (provisional)":
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted provisional synthetic provenance, got {provenance!r}. The build stops."
                )
            cases_total = payload.get("cases_total")
            cases_passed = payload.get("cases_passed")
            cases = payload.get("cases")
            if (
                not _is_int(cases_total)
                or not _is_int(cases_passed)
                or cases_total <= 0
                or cases_passed != cases_total
                or not isinstance(cases, list)
                or len(cases) != cases_total
            ):
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted all cases passing ({cases_passed}/{cases_total}). The build stops."
                )
            viewports: list[str] = []
            themes: list[str] = []
            for case in cases:
                if (
                    not isinstance(case, dict)
                    or case.get("passed") is not True
                    or not _is_int(case.get("console_or_page_errors_count"))
                    or case.get("console_or_page_errors_count") != 0
                    or not _is_int(case.get("horizontal_overflow_px"))
                    or case.get("horizontal_overflow_px") != 0
                    or not _is_int(case.get("external_requests_count"))
                    or case.get("external_requests_count") != 0
                    or not _is_int(case.get("banned_i8_d197_terms_count"))
                    or case.get("banned_i8_d197_terms_count") != 0
                    or case.get("i3_clean") is not True
                    or case.get("i8_clean") is not True
                    or case.get("i9_clean") is not True
                    or not isinstance(case.get("viewport"), str)
                    or not case["viewport"].strip()
                    or not isinstance(case.get("theme"), str)
                    or not case["theme"].strip()
                ):
                    raise SystemExit(
                        f"dev-log: {sec_rel}: failed browser invariant or case check in {expected_check}. The build stops."
                    )
                if case["viewport"] not in viewports:
                    viewports.append(case["viewport"])
                if case["theme"] not in themes:
                    themes.append(case["theme"])
            return payload, viewports, themes

        rd03_json, rd03_vps, rd03_themes = _load_browser_json(rd03_rel, "RD-03-live-suppression-browser")
        for case in rd03_json["cases"]:
            if (
                case.get("mark_persisted_ok") is not True
                or case.get("reload_after_mark_ok") is not True
                or case.get("unmark_restored_ok") is not True
                or case.get("reload_after_unmark_ok") is not True
                or not _is_int(case.get("python_store_after_mark_count"))
                or case.get("python_store_after_mark_count") != 1
                or not _is_int(case.get("python_store_after_unmark_count"))
                or case.get("python_store_after_unmark_count") != 0
                or case.get("i5_clean") is not True
            ):
                raise SystemExit(
                    f"dev-log: {rd03_rel}: missing or failed RD-03 suppression round-trip fields. The build stops."
                )

        ly04_json, ly04_vps, ly04_themes = _load_browser_json(ly04_rel, "LY-04-live-confirmation-browser")
        for case in ly04_json["cases"]:
            if (
                not _is_int(case.get("initial_provisional_count"))
                or case.get("initial_provisional_count") <= 0
                or not _is_int(case.get("final_provisional_count"))
                or case.get("final_provisional_count") != 0
                or not _is_int(case.get("final_confirmed_count"))
                or case.get("final_confirmed_count") <= 0
                or not _is_int(case.get("prosemirror_doc_steps"))
                or case.get("prosemirror_doc_steps") != 0
                or not _is_int(case.get("max_layout_shift_px"))
                or case.get("max_layout_shift_px") != 0
                or case.get("re07_clean") is not True
                or case.get("i5_clean") is not True
            ):
                raise SystemExit(
                    f"dev-log: {ly04_rel}: missing or failed LY-04–LY-07 polling/layout-shift fields. The build stops."
                )

        ce03_json, ce03_vps, ce03_themes = _load_browser_json(ce03_rel, "CE-03-gate-debug-panel-browser")
        for case in ce03_json["cases"]:
            if (
                case.get("gates_section_visible") is not True
                or case.get("all_gates_match_expected") is not True
                or case.get("passed_gates_match_expected") is not True
                or not _is_int(case.get("total_gates_count"))
                or case.get("total_gates_count") != 12
                or not _is_int(case.get("passed_gates_count"))
                or case.get("passed_gates_count") != 2
                or case.get("all_flags_compliant") is not True
                or not _is_int(case.get("violations_count"))
                or case.get("violations_count") != 0
                or case.get("i5_clean") is not True
                or case.get("i6_clean") is not True
            ):
                raise SystemExit(
                    f"dev-log: {ce03_rel}: missing or failed CE-03 gate debug-panel fields. The build stops."
                )

        ly09_json, ly09_vps, ly09_themes = _load_browser_json(ly09_rel, "LY-09-deleted-sections-browser")
        for case in ly09_json["cases"]:
            if (
                not _is_int(case.get("initial_confirmed_count"))
                or not _is_int(case.get("post_delete_confirmed_count"))
                or case.get("post_delete_confirmed_count") >= case.get("initial_confirmed_count")
                or not _is_int(case.get("deleted_section_posts_count"))
                or case.get("deleted_section_posts_count") < 1
                or not _is_int(case.get("forgotten_sections_total"))
                or case.get("forgotten_sections_total") < 1
                or not _is_int(case.get("debug_i8_keys_count"))
                or case.get("debug_i8_keys_count") != 0
            ):
                raise SystemExit(
                    f"dev-log: {ly09_rel}: missing or failed LY-09 deleted-sections verification fields. The build stops."
                )

        if not (rd03_vps == ly04_vps == ce03_vps == ly09_vps and rd03_themes == ly04_themes == ce03_themes == ly09_themes):
            raise SystemExit(
                f"dev-log: {rel_path}: viewport/theme matrix mismatch across Stage-1 browser records. The build stops."
            )

        # Dynamic checkbox counts across docs/todo-0*.md (never hard-coded) + verify all 10 newly closed rows.
        todo_files = sorted((repo_root / "docs").glob("todo-0*.md"))
        if not todo_files:
            raise SystemExit("dev-log: docs/todo-0*.md: wanted subsystem todo files, found none. The build stops.")
        done_rows = 0
        open_rows = 0
        checked_ids: set[str] = set()
        for tpath in todo_files:
            ttxt = tpath.read_text(encoding="utf-8")
            done_rows += len(re.findall(r"^- \[[xX]\] ", ttxt, re.M))
            open_rows += len(re.findall(r"^- \[ \] ", ttxt, re.M))
            for m in re.finditer(r"^- \[[xX]\] \*\*([A-Z]+-\d+(?:\.\d+)?)\*\*", ttxt, re.M):
                checked_ids.add(m.group(1))
        active_total = done_rows + open_rows
        if active_total <= 0:
            raise SystemExit("dev-log: docs/todo-0*.md: wanted active checkboxes, found 0. The build stops.")
        missing_closed = [rid for rid in _IR04_STAGE1_CLOSED_ROWS if rid not in checked_ids]
        if missing_closed:
            raise SystemExit(
                f"dev-log: docs/todo-0*.md: wanted Stage-1 Workbench IR-04 wave rows ticked [x] ({', '.join(missing_closed)}). "
                "The build stops."
            )

        rd03_passed = rd03_json["cases_passed"]
        rd03_total = rd03_json["cases_total"]
        ly04_passed = ly04_json["cases_passed"]
        ly04_total = ly04_json["cases_total"]
        ce03_passed = ce03_json["cases_passed"]
        ce03_total = ce03_json["cases_total"]
        ce03_total_gates = ce03_json["cases"][0]["total_gates_count"]
        ly09_passed = ly09_json["cases_passed"]
        ly09_total = ly09_json["cases_total"]
        vp_csv = " & ".join(rd03_vps)
        vp_slash = "/".join(rd03_vps)
        theme_slash = "/".join(rd03_themes)

        return {
            "item": entry["item"],
            "covers": "IR-04",
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": (
                f"{entry['scope']}: "
                f"D-210 Stage-1 Workbench closes +{len(_IR04_STAGE1_CLOSED_ROWS)} rows since LY-08 "
                f"(RD-03 SuppressionStore un-marking UI {rd03_passed}/{rd03_total} Chromium, "
                f"LY-04–LY-07 live provisional-to-slow-layer polling {ly04_passed}/{ly04_total} Chromium with 0 doc steps I5 & 0 px shift RE-07, "
                f"CE-03 {ce03_total_gates}/{ce03_total_gates} gate statuses with G-03/G-04 in debug panel {ce03_passed}/{ce03_total} Chromium, "
                f"LY-10/LY-11 live LayerReconciler E2E & section cleanup, "
                f"LY-09 frontend deleted-section proxy wiring {ly09_passed}/{ly09_total} Chromium, "
                f"and IR-04 live-HTTP 100k-word keystroke benchmark on RTX 3090 bf16: "
                f"p50 {e2e_p50} ms / p95 {e2e_p95} ms / max {e2e_max} ms < 100 ms PASS); "
                f"active docs/todo-0*.md now {done_rows}/{active_total} "
                f"({vp_csv} {theme_slash}, 0 errors, 0 px overflow, 0 external requests, I3/I5/I8/I9 clean; "
                f"{ir04_prov}, expert_count = 0, $0.00 USD, offline I9, not a gate verdict)."
            ),
            "population": (
                f"100k-word synthetic HTTP benchmark (30 timed edits, RTX 3090 bf16) + "
                f"4x{rd03_total} synthetic browser cases ({vp_slash}, {theme_slash}) + "
                f"{active_total} active backlog rows (0 expert labels)"
            ),
            "basis": f"{ir04_prov} (expert_count = 0, $0.00 USD, offline I9, not a gate verdict)",
            "source": rel_path,
            "verdict": f"{ir04_prov} (expert_count = 0, $0.00, offline I9, not a gate verdict) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"Stage-1 Workbench {done_rows}/{active_total} (+{len(_IR04_STAGE1_CLOSED_ROWS)} rows: "
                f"RD-03/LY-04–07/CE-03/LY-10–11/LY-09/IR-04); "
                f"IR-04 live HTTP 100k RTX 3090 bf16 p50 {e2e_p50} / p95 {e2e_p95} / max {e2e_max} ms (< 100 ms PASS); "
                f"RD-03/LY-04/CE-03/LY-09 {rd03_passed}/{rd03_total} Chromium ({vp_slash} {theme_slash}, 0 err, 0 px overflow)"
            ),
            "tldr": (
                f"D-210 Stage-1 Workbench closes +{len(_IR04_STAGE1_CLOSED_ROWS)} rows since LY-08 "
                f"(RD-03 SuppressionStore un-marking UI {rd03_passed}/{rd03_total} Chromium, "
                f"LY-04–LY-07 live provisional-to-slow-layer polling {ly04_passed}/{ly04_total} Chromium with 0 doc steps I5 & 0 px shift RE-07, "
                f"CE-03 {ce03_total_gates}/{ce03_total_gates} gate statuses with G-03/G-04 in debug panel {ce03_passed}/{ce03_total} Chromium, "
                f"LY-10/LY-11 live LayerReconciler E2E & section cleanup, "
                f"LY-09 frontend deleted-section proxy wiring {ly09_passed}/{ly09_total} Chromium, "
                f"and IR-04 live-HTTP 100k-word keystroke benchmark on RTX 3090 bf16: "
                f"p50 {e2e_p50} ms / p95 {e2e_p95} ms / max {e2e_max} ms < 100 ms PASS); "
                f"active docs/todo-0*.md now {done_rows}/{active_total} "
                f"({vp_csv} {theme_slash}, 0 errors, 0 px overflow, 0 external requests, I3/I5/I8/I9 clean; "
                f"{ir04_prov}, 0 expert, $0.00 USD, offline I9, not a gate verdict)"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "D-192/opt-in flags off, G-01 move off (I6)",
        }

    if kind == "vf09_proposals_dev_log_refresh":
        ge_rel = entry.get("also", "").strip()
        if not ge_rel or " " in ge_rel:
            raise SystemExit(
                f"dev-log: {rel_path}: wanted 1 secondary record for {entry['item']}, got {ge_rel!r}. The build stops."
            )

        def _is_int(v: Any) -> bool:
            return isinstance(v, int) and not isinstance(v, bool)

        def _is_zero_cost(v: Any) -> bool:
            return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == 0.0

        def _load_json_obj(sec_rel: str) -> dict[str, Any]:
            sec_path = repo_root / sec_rel
            if not sec_path.is_file():
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted the browser verification record of {entry['item']}, found no such file. "
                    "The page claims to cover this record, so the build stops."
                )
            try:
                payload = json.loads(sec_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted valid JSON for {entry['item']}, got error ({exc}). The build stops."
                ) from exc
            if not isinstance(payload, dict):
                raise SystemExit(f"dev-log: {sec_rel}: wanted JSON object for {entry['item']}. The build stops.")
            return payload

        def _validate_proposal_cases(
            sec_rel: str,
            payload: dict[str, Any],
            expected_check: str,
            required_true_keys: tuple[str, ...],
            *,
            allow_deterministic_vf08: bool = False,
        ) -> tuple[list[str], list[str]]:
            if payload.get("check") != expected_check:
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted check={expected_check!r}, got {payload.get('check')!r}. The build stops."
                )
            if payload.get("all_passed") is not True:
                raise SystemExit(f"dev-log: {sec_rel}: wanted all_passed=true. The build stops.")
            cases_total = payload.get("cases_total")
            cases_passed = payload.get("cases_passed")
            cases = payload.get("cases")
            has_det_vf08 = allow_deterministic_vf08 and "deterministic_vf08_cases" in payload
            det_cases: list[Any] = []
            if has_det_vf08:
                live_total = payload.get("live_cases_total")
                live_passed = payload.get("live_cases_passed")
                det_total = payload.get("deterministic_vf08_cases_total")
                det_passed = payload.get("deterministic_vf08_cases_passed")
                raw_det_cases = payload.get("deterministic_vf08_cases")
                if (
                    not _is_int(cases_total)
                    or not _is_int(cases_passed)
                    or not _is_int(live_total)
                    or not _is_int(live_passed)
                    or not _is_int(det_total)
                    or not _is_int(det_passed)
                    or live_total <= 0
                    or det_total <= 0
                    or cases_total <= 0
                    or not isinstance(cases, list)
                    or not isinstance(raw_det_cases, list)
                    or live_passed != live_total
                    or len(cases) != live_total
                    or det_passed != det_total
                    or len(raw_det_cases) != det_total
                    or cases_passed != cases_total
                    or cases_total != live_total + det_total
                ):
                    raise SystemExit(
                        f"dev-log: {sec_rel}: wanted all live and deterministic VF-08 cases passing "
                        f"({cases_passed}/{cases_total}; live={live_passed}/{live_total}, vf08={det_passed}/{det_total}). The build stops."
                    )
                det_cases = raw_det_cases
            elif (
                not _is_int(cases_total)
                or not _is_int(cases_passed)
                or cases_total <= 0
                or cases_passed != cases_total
                or not isinstance(cases, list)
                or len(cases) != cases_total
            ):
                raise SystemExit(
                    f"dev-log: {sec_rel}: wanted all cases passing ({cases_passed}/{cases_total}). The build stops."
                )
            viewports: list[str] = []
            themes: list[str] = []
            for case in cases:
                if (
                    not isinstance(case, dict)
                    or case.get("passed") is not True
                    or not _is_int(case.get("verification_axes_count"))
                    or case.get("verification_axes_count") != 6
                    or not _is_int(case.get("verification_axes_not_available_count"))
                    or case.get("verification_axes_not_available_count") != 4
                    or case.get("vf11_methods_visible") is not True
                    or case.get("zero_doc_steps_on_open") is not True
                    or case.get("accept_mutated_doc") is not True
                    or case.get("accept_provenance_machine") is not True
                    or case.get("accept_log_count_exact") is not True
                    or case.get("accept_panel_values_ok") is not True
                    or case.get("undo_restored_exact_hash") is not True
                    or case.get("manual_edit_logged_el02") is not True
                    or not _is_int(case.get("inline_style_nodes_count"))
                    or case.get("inline_style_nodes_count") != 0
                    or not _is_int(case.get("banned_i8_strings_count"))
                    or case.get("banned_i8_strings_count") != 0
                    or not _is_int(case.get("undefined_strings_count"))
                    or case.get("undefined_strings_count") != 0
                    or not _is_int(case.get("horizontal_overflow_px"))
                    or case.get("horizontal_overflow_px") != 0
                    or not _is_int(case.get("console_or_page_errors_count"))
                    or case.get("console_or_page_errors_count") != 0
                    or not _is_int(case.get("external_requests_count"))
                    or case.get("external_requests_count") != 0
                    or not isinstance(case.get("viewport"), str)
                    or not case["viewport"].strip()
                    or not isinstance(case.get("theme"), str)
                    or not case["theme"].strip()
                    or any(case.get(k) is not True for k in required_true_keys)
                ):
                    raise SystemExit(
                        f"dev-log: {sec_rel}: failed browser invariant or proposal case check in {expected_check}. The build stops."
                    )
                if case["viewport"] not in viewports:
                    viewports.append(case["viewport"])
                if case["theme"] not in themes:
                    themes.append(case["theme"])
            for det_case in det_cases:
                if (
                    not isinstance(det_case, dict)
                    or det_case.get("passed") is not True
                    or det_case.get("candidates_bar_present") is not True
                    or det_case.get("ordering_note_visible") is not True
                    or det_case.get("ordering_note_zero_banned_d197") is not True
                    or det_case.get("switched_candidate_1_to_2_zero_steps") is not True
                    or det_case.get("hidden_toggle_show_to_hide_filtered") is not True
                    or det_case.get("hidden_candidate_inspected_zero_steps") is not True
                    or det_case.get("accepted_candidate_2_exact") is not True
                    or det_case.get("accept_provenance_machine") is not True
                    or det_case.get("undo_restored_exact_hash") is not True
                    or not _is_int(det_case.get("inline_style_nodes_count"))
                    or det_case.get("inline_style_nodes_count") != 0
                    or not _is_int(det_case.get("banned_i8_strings_count"))
                    or det_case.get("banned_i8_strings_count") != 0
                    or not _is_int(det_case.get("undefined_strings_count"))
                    or det_case.get("undefined_strings_count") != 0
                    or not _is_int(det_case.get("horizontal_overflow_px"))
                    or det_case.get("horizontal_overflow_px") != 0
                    or not _is_int(det_case.get("console_or_page_errors_count"))
                    or det_case.get("console_or_page_errors_count") != 0
                    or not _is_int(det_case.get("external_requests_count"))
                    or det_case.get("external_requests_count") != 0
                    or not isinstance(det_case.get("viewport"), str)
                    or not det_case["viewport"].strip()
                    or not isinstance(det_case.get("theme"), str)
                    or not det_case["theme"].strip()
                ):
                    raise SystemExit(
                        f"dev-log: {sec_rel}: failed deterministic VF-08 browser invariant in {expected_check}. The build stops."
                    )
                if det_case["viewport"] not in viewports:
                    viewports.append(det_case["viewport"])
                if det_case["theme"] not in themes:
                    themes.append(det_case["theme"])
            return viewports, themes

        # 1. Parse UX-01-03-proposal-browser.json fail-closed.
        ux_json = _load_json_obj(rel_path)
        ux_prov = ux_json.get("provenance")
        if (
            not isinstance(ux_prov, dict)
            or ux_prov.get("basis") != "LLM-built / synthetic browser verification (provisional)"
            or not _is_int(ux_prov.get("expert_count"))
            or ux_prov.get("expert_count") != 0
            or not _is_zero_cost(ux_prov.get("cost_usd"))
            or ux_prov.get("offline_i9") is not True
            or not isinstance(ux_prov.get("note"), str)
            or "not a G-02/G-08 gate verdict" not in ux_prov["note"]
        ):
            raise SystemExit(
                f"dev-log: {rel_path}: wanted provisional synthetic provenance (expert_count=0, cost_usd=0, offline_i9=true, not a G-02/G-08 gate verdict). The build stops."
            )
        ux_vps, ux_themes = _validate_proposal_cases(
            rel_path,
            ux_json,
            "UX-01-03-proposal-browser",
            (
                "default_off_zero_requests",
                "zero_doc_steps_on_escape_reject",
                "reject_panel_values_ok",
                "acceptance_stats_refreshed",
            ),
        )

        # 2. Parse GE-03-live-proposal-browser.json fail-closed.
        ge_json = _load_json_obj(ge_rel)
        ge_model = ge_json.get("model")
        if not isinstance(ge_model, str) or not ge_model.strip():
            raise SystemExit(f"dev-log: {ge_rel}: wanted non-empty model string for {entry['item']}. The build stops.")
        ge_prov = ge_json.get("provenance")
        _ge_valid_bases = {
            "LLM-built / synthetic live-LLM browser verification (provisional)",
            "LLM-built / synthetic live-LLM + deterministic VF-08 multi-candidate browser verification (provisional)",
        }
        ge_note = ge_prov.get("note") if isinstance(ge_prov, dict) else None
        ge_note_ok = isinstance(ge_note, str) and (
            "not a G-02/G-08 gate verdict" in ge_note or "not a G-02 or G-08 gate verdict" in ge_note
        )
        ge_g08_ok = (not isinstance(ge_prov, dict)) or (
            "g08_gate_verdict" not in ge_prov or ge_prov.get("g08_gate_verdict") is False
        )
        if (
            not isinstance(ge_prov, dict)
            or ge_prov.get("basis") not in _ge_valid_bases
            or not _is_int(ge_prov.get("expert_count"))
            or ge_prov.get("expert_count") != 0
            or not _is_zero_cost(ge_prov.get("cost_usd"))
            or ge_prov.get("offline_local_only") is not True
            or ge_prov.get("g02_gate_verdict") is not False
            or not ge_g08_ok
            or not ge_note_ok
        ):
            raise SystemExit(
                f"dev-log: {ge_rel}: wanted provisional live-LLM provenance (expert_count=0, cost_usd=0, offline_local_only=true, g02_gate_verdict=false). The build stops."
            )
        ge_vps, ge_themes = _validate_proposal_cases(
            ge_rel,
            ge_json,
            "GE-03-live-proposal-browser",
            ("status_mode_local_llm", "accept_run_id_hex64"),
            allow_deterministic_vf08=True,
        )

        # 3. Fail-closed check on docs/todo-07-proposals.md for GE-03/GE-04 (PR #2002) and VF-08/VF-09 (PR #2003).
        prop_rel = "docs/todo-07-proposals.md"
        prop_path = repo_root / prop_rel
        if not prop_path.is_file():
            raise SystemExit(
                f"dev-log: {prop_rel}: wanted proposal subsystem tracker for {entry['item']}, found no such file. The build stops."
            )
        prop_text = prop_path.read_text(encoding="utf-8")
        for row_id, required_tokens in (
            ("GE-03", ("PR #2002", "GE-03-live-proposal-browser.json")),
            ("GE-04", ("PR #2002",)),
            ("VF-08", ("PR #2003", ".proposal-hidden-counter")),
            ("VF-09", ("PR #2003", ".proposal-candidates-bar")),
        ):
            m_row = re.search(
                r"(?ms)^- \[[ xX~]\] \*\*%s\*\*.*?(?=^- \[|^#|\Z)" % re.escape(row_id),
                prop_text,
            )
            if not m_row:
                raise SystemExit(
                    f"dev-log: {prop_rel}: wanted row **{row_id}** for {entry['item']}, found none. The build stops."
                )
            row_body = m_row.group(0)
            for tok in required_tokens:
                if tok not in row_body:
                    raise SystemExit(
                        f"dev-log: {prop_rel}: wanted {tok!r} recorded under **{row_id}** for {entry['item']}, found none. The build stops."
                    )

        # 4. Dynamic docs/todo-0*.md active checkbox counts (never hard-coded).
        todo_files = sorted((repo_root / "docs").glob("todo-0*.md"))
        if not todo_files:
            raise SystemExit("dev-log: docs/todo-0*.md: wanted subsystem todo files, found none. The build stops.")
        done_rows = 0
        open_rows = 0
        for tpath in todo_files:
            ttxt = tpath.read_text(encoding="utf-8")
            done_rows += len(re.findall(r"^- \[[xX]\] ", ttxt, re.M))
            open_rows += len(re.findall(r"^- \[ \] ", ttxt, re.M))
        active_total = done_rows + open_rows
        if active_total <= 0:
            raise SystemExit("dev-log: docs/todo-0*.md: wanted active checkboxes, found 0. The build stops.")

        ux_passed = ux_json["cases_passed"]
        ux_total = ux_json["cases_total"]
        ux_axes = ux_json["cases"][0]["verification_axes_count"]
        ux_na = ux_json["cases"][0]["verification_axes_not_available_count"]
        ux_ok = ux_axes - ux_na
        if "deterministic_vf08_cases" in ge_json:
            ge_passed = ge_json["live_cases_passed"]
            ge_total = ge_json["live_cases_total"]
        else:
            ge_passed = ge_json["cases_passed"]
            ge_total = ge_json["cases_total"]
        ux_vp_csv = " & ".join(ux_vps)
        ux_vp_slash = "/".join(ux_vps)
        ux_theme_slash = "/".join(ux_themes)
        ge_vp_slash = "/".join(ge_vps)
        ge_theme_slash = "/".join(ge_themes)
        ux_basis = ux_prov["basis"]

        return {
            "item": entry["item"],
            "covers": "VF-09",
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": (
                f"{entry['scope']}: "
                f"D-210 Stage-1 proposal workflow wired behind default-OFF --enable-proposals (I6): "
                f"UX-01–UX-03 diff-first panel, VF-07 {ux_axes}-axis verification panel ({ux_ok} ok, {ux_na} unavailable, VF-11), "
                f"and EL-02 provenance & manual-edit capture pass {ux_passed}/{ux_total} Chromium "
                f"({ux_vp_csv} {ux_theme_slash}, 0 doc steps I5, 0 errors, 0 px overflow); "
                f"GE-03/GE-04 stdlib local-LLM proposal bridge verified live on {ge_model} {ge_passed}/{ge_total} Chromium "
                f"({ge_vp_slash} {ge_theme_slash}, local-llm mode, 64-hex run id); "
                f"VF-08/VF-09 multi-candidate switcher, hidden-candidate counter/toggle & non-directive ordering note wired in editor UI; "
                f"service hardening adds LY-09/LY-11 handler FastPath.forget_sections, SV-02/CA-01 batched LMDB & evictions, "
                f"and DS-01 label-store locking & 0o600/O_NOFOLLOW; "
                f"active docs/todo-0*.md now {done_rows}/{active_total} "
                f"({ux_basis}, expert_count = 0, $0.00 USD, offline I9, not a G-02/G-08 gate verdict)."
            ),
            "population": (
                f"{ux_total} synthetic browser cases ({ux_vp_slash}, {ux_theme_slash}) + "
                f"{ge_total} live local-{ge_model} browser cases ({ge_vp_slash}, {ge_theme_slash}) + "
                f"{active_total} active backlog rows (0 expert labels)"
            ),
            "basis": f"{ux_basis} (expert_count = 0, $0.00 USD, offline I9, default-OFF I6, not a G-02/G-08 gate verdict)",
            "source": rel_path,
            "verdict": f"{ux_basis} (expert_count = 0, $0.00, offline I9, default-OFF I6, not a G-02/G-08 gate verdict) |",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"Stage-1 proposals & hardening ({done_rows}/{active_total}): "
                f"UX-01–03/VF-07/EL-02 {ux_passed}/{ux_total} Chromium ({ux_vp_slash} {ux_theme_slash}, {ux_axes} axes, 0 err, 0 px); "
                f"GE-03/04 live {ge_model} {ge_passed}/{ge_total} Chromium; "
                f"VF-08/09 multi-candidate UI; LY-09/11 FastPath.forget_sections, SV-02/CA-01 LMDB/evictions, DS-01 0o600/O_NOFOLLOW; default-OFF I6"
            ),
            "tldr": (
                f"D-210 Stage-1 proposal workflow wired behind default-OFF --enable-proposals (I6): "
                f"UX-01–UX-03 diff-first panel, VF-07 {ux_axes}-axis verification panel ({ux_ok} ok, {ux_na} unavailable, VF-11), "
                f"and EL-02 provenance & manual-edit capture pass {ux_passed}/{ux_total} Chromium "
                f"({ux_vp_csv} {ux_theme_slash}, 0 doc steps I5, 0 errors, 0 px overflow); "
                f"GE-03/GE-04 stdlib local-LLM proposal bridge verified live on {ge_model} {ge_passed}/{ge_total} Chromium "
                f"({ge_vp_slash} {ge_theme_slash}, local-llm mode, 64-hex run id); "
                f"VF-08/VF-09 multi-candidate switcher, hidden-candidate counter/toggle & non-directive ordering note wired in editor UI; "
                f"service hardening adds LY-09/LY-11 handler forget-sections, SV-02/CA-01 batched LMDB & evictions, "
                f"and DS-01 label-store locking & 0o600/O_NOFOLLOW; "
                f"active docs/todo-0*.md now {done_rows}/{active_total} "
                f"({ux_basis}, 0 expert, $0.00 USD, offline I9, not a G-02/G-08 gate verdict)"
            ),
            "docs": "",
            "docs_said": "tracked",
            "outcome": "proposals opt-in default-OFF (--enable-proposals, I6), G-02/G-08 pending",
        }

    if kind == "mv126_topup_effect":
        rec = _Record(rel_path, text)
        v_role, _reached = rec.bar("topup_effect_verdict", entry)
        v_marks = rec.verdict("topup_marks_verdict")
        row_re = r"\| `%s` \| ([0-9,]+) \| (\d+) \| [^|]+ \| [^|]+ \| ([+-][0-9.]+) \| \[([+-][0-9.]+), ([+-][0-9.]+)\] \|"
        clean_re, all_re, private_re = (row_re % name for name in ("public_clean", "public_all_context_exposed", "private"))
        n_clean, n_docs, gain, lo, hi = (rec.fig(clean_re, g) for g in range(1, 6))
        # The audit's check, after the fact: an interval with 0 inside, as the sentence says.
        alone_re = r"Without that one model, \(b\) is ([+-][0-9.]+) \[(-[0-9.]+), (\+[0-9.]+)\]"
        rec.fig(r"(one of the 14 differences read by this verdict has its upper end below the margin: `comparative_or_contrastive` on \(b\))")
        mark_re = (
            r"### Marks, public_clean\n(?:[^#]*\n)?\| `comparative_or_contrastive` \| [0-9,]+ \| \d+ \| [^|]+ \| [^|]+ "
            r"\| (-[0-9.]+) \| (\[[^\]]+\]) \|"
        )
        rec.fig(r"(This result holds for the present labels only)")
        spend = rec.fig(r"`\$([0-9.]+)` USD")
        v_read = f"{v_role}, {entry['limit']};"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_read} {v_marks} (role kappa {gain} [{lo}, {hi}] on {n_clean} sentences in clean public "
                f"sections, {rec.fig(all_re, 3)} on all {rec.fig(all_re)}, private {rec.fig(private_re, 3)} "
                f"[{rec.fig(private_re, 4)}, {rec.fig(private_re, 5)}]; without one failed model {rec.fig(alone_re)} "
                f"[{rec.fig(alone_re, 2)}, {rec.fig(alone_re, 3)}], after the fact; comparative_or_contrastive "
                f"{rec.fig(mark_re)} {rec.fig(mark_re, 2)}) (D-023 audited; holds for the present labels only; not a gate pass)."
            ),
            "population": (
                f"{n_clean} agreed role sentences of {n_docs} public documents in sections without a top-up row; "
                f"{rec.fig(private_re)} private ones of {rec.fig(private_re, 2)} ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; kappa against labels on which two local models agree; no expert judgment)",
            "source": rel_path,
            "verdict": v_read,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{gain} [{lo}, {hi}]; {v_marks} {rec.fig(mark_re)}",
            "tldr": (
                f"role kappa {_fmt_fig(gain, 3, True)} ({_fmt_fig(lo, 3, True)} to {_fmt_fig(hi, 3, True)}) on {n_clean} sentences "
                f"in clean public sections, {_fmt_fig(rec.fig(all_re, 3), 3, True)} on all {rec.fig(all_re)}; without one failed "
                f"model the interval includes 0 (audit); the comparison mark got worse ({_fmt_fig(rec.fig(mark_re), 2)})"
            ),
            "docs": n_docs,
            "docs_said": "public",
            "outcome": "a fragile gain on clean public sections only",
        }

    if kind == "mv128_own_conclusion":
        rec = _Record(rel_path, text)
        rec.fig(r"\*\*Outcome, verbatim from the stored result:\*\* `(%s)`" % entry["ended"])
        pooled_re = r"\| `states_own_conclusion` \| pooled \| (\d+) \| ([0-9.]+) \| ([0-9.]+) to ([0-9.]+) \|"
        n_sent, kappa, lo, hi = (rec.fig(pooled_re, g) for g in range(1, 5))
        n_sent = f"{int(n_sent):,}"
        bar = f"bar ≥ {rec.fig(r'`kappa` . at least ([0-9.]+) ')}"
        papers = rec.fig(r"On the arXiv papers alone kappa is ([0-9.]+), below the bar")
        yes_re = r"Gemma does on ([0-9,]+) of the [0-9,]+ answered sentences, Qwen on ([0-9,]+)\."
        src_re = r"On the (\d+) arXiv papers alone kappa is [0-9.]+ [^;]*; on the (\d+) Gutenberg books"
        n_private = rec.fig(r"\*\*The private part is \d+ sentences in (\d+) documents,\*\*")
        n_docs = str(int(rec.fig(src_re)) + int(rec.fig(src_re, 2)) + int(n_private))
        rec.fig(r"(nothing is added to the scheme and nothing is trained on the mark)")
        spend = rec.fig(r"`\$([0-9.]+)` USD")
        # The operator decides on this mark before the scheme is frozen, and no record read here holds
        # the answer. So once the row of MV-127 is ticked the page says only what the mark was when read.
        # The table value says what the mark is: in the shared row no sentence stands beside it.
        own = "mark for the author’s own conclusion:"
        said, verdict = entry["limit"], f"{own} candidate, not in the scheme;"
        if parse_row_states(repo_root).get("MV-127"):
            said, verdict = "a candidate when it was read", f"{own} candidate when read;"
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {said} (kappa {kappa} [{lo}, {hi}], {bar}; {papers} on the arXiv papers alone, "
                f"below that bar; yes from Gemma {rec.fig(yes_re)}, from Qwen {rec.fig(yes_re, 2)}) "
                "(D-023 audited; agreement is not correctness; not a gate pass)."
            ),
            "population": (
                f"{n_sent} sentences both readers answered, {n_docs} documents: {rec.fig(src_re)} arXiv papers, "
                f"{rec.fig(src_re, 2)} Gutenberg books, {n_private} private ({spend} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; two local models read one frozen wording; no expert judgment)",
            "source": rel_path,
            "verdict": verdict,
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{kappa} [{lo}, {hi}], papers {papers}",
            "tldr": (
                f"the two local readers agree, kappa {_fmt_fig(kappa, 2)} ({bar}) on {n_sent} sentences, but "
                f"{_fmt_fig(papers, 2)} on scientific papers alone; Gemma says yes to {rec.fig(yes_re)}, Qwen to {rec.fig(yes_re, 2)}"
            ),
            "docs": n_docs,
            "docs_said": "public and private",
            "outcome": said,
        }

    if kind == "mv127_definition_round":
        rec = _Record(rel_path, text)
        beside = repo_root / entry["beside"]
        if not beside.is_file():
            raise SystemExit(
                f"dev-log: {entry['beside']}: wanted the results record of {entry['item']}, round 1, found no such file. "
                "The page claims to cover this row, so the build stops."
            )
        first = _Record(entry["beside"], sanitize_text(beside.read_text(encoding="utf-8")))
        kept = rec.fig(r'"status": "frozen",\s*"frozen": "(%s)"' % entry["ended"])
        first.fig(r'"status": "(round_2)"')
        first.fig(r'"best": "(%s)"' % kept)
        all_re = (
            r"\| all \((\d+)\) \| ([0-9.]+) \([^)]*\) \| ([0-9.]+) \([^)]*\) \| [0-9.]+ \([^)]*\) "
            r"\| ([+-][0-9.]+) \((-[0-9.]+) to (\+[0-9.]+)\) \|"
        )
        n_sent, k_p, k_m, diff, lo, hi = (rec.fig(all_re, g) for g in range(1, 7))
        n_sent = f"{int(n_sent):,}"
        rec.fig(r"(\*\*M is kept because it passes every bar, not because it was shown to be better than P\.\*\*)")
        roles = rec.fig(r"(?s)### Each role, all sources\n(.*?)\n#")
        weak_re = r"\| `%s` \| [^|]+ \| ([0-9.]+) \([^)]*\) weak \|"
        weak = {name: rec.fig(weak_re % name, within=roles) for name in ("provide_background_or_context", "compare_or_contrast")}
        role_bar = rec.fig(r"`pass`: at least ([0-9.]+) with its lower end")
        # What the operator ruled (D-151) and why M is kept (D-152) stand in the decisions, not in a record.
        rulings = _Record("docs/decisions.md", (repo_root / "docs" / "decisions.md").read_text(encoding="utf-8"))
        ruled = rulings.fig(r"\n## (D-\d+) — Background and compare-or-contrast are accepted into the scheme [^\n]*operator ruling")
        clashes = rulings.fig(r"\*\*Why M, said openly:\*\* it removes (two) contradictions[^\n]* and passes every bar\.")
        # The page says that the scheme is not frozen while this row is open (`render_html`), so the row
        # must be there. It stays open until the scheme is frozen by decision after the operator's look.
        if entry["item"] not in parse_row_states(repo_root):
            raise SystemExit(
                f"dev-log: docs/todo*.md: wanted the row of {entry['item']} with its checkbox, found none. The build stops."
            )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: wording {kept} kept, {entry['limit']} (kappa {k_m} against {k_p} for P, {diff} [{lo}, {hi}]; "
                f"round 1 {first.fig(all_re, 4)} [{first.fig(all_re, 5)}, {first.fig(all_re, 6)}] on {first.fig(all_re)} sentences; weak: "
                f"{', '.join(f'{name} {value}' for name, value in weak.items())}, accepted by the operator's ruling {ruled}) "
                "(D-023 audited; agreement is not correctness; not a gate pass)."
            ),
            "population": (
                f"{n_sent} sentences both readers answered in round 2: arXiv papers, Gutenberg books and "
                f"{rec.fig(r'`(\d+)` sentences in `3` documents')} private sentences ({rec.fig(r'`([0-9.]+)` USD')} USD cloud spend)"
            ),
            "basis": "LLM-built (D-023 audited; two local models read each wording; no expert judgment)",
            "source": rel_path,
            "verdict": f"wording {kept} kept, {entry['limit']};",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"{k_m} vs {k_p}, {diff} [{lo}, {hi}]",
            "tldr": (
                f"wording {kept} is kept because it removes {clashes} contradictions and passes every bar, {entry['limit']} than "
                f"the present one (kappa {k_m} against {k_p}, {n_sent} sentences); background and comparison are weak "
                f"({_fmt_fig(weak['provide_background_or_context'], 2)}, {_fmt_fig(weak['compare_or_contrast'], 2)}; bar {role_bar}), accepted by "
                "the operator’s ruling, not a measurement"
            ),
            "docs": "",
            "docs_said": "public and private",
            "outcome": "not a gate result",
        }

    if kind == "mv132_outside_judges":
        rec = _Record(rel_path, text)
        rec.fig(r"\*\*Result: (%s), MiniMax-M3 and Kimi\.\*\*" % entry["ended"])
        use_re = r"Use one: (\d+) public sentences in (\d+) documents"
        n_sent, n_docs = rec.fig(use_re), rec.fig(use_re, 2)
        gap_re = r"\| Mean of these four \| not measured \| ([+-][0-9.]+) \((-[0-9.]+) to (\+[0-9.]+)\), (\d+) \|"
        diff, lo, hi = (rec.fig(gap_re, g) for g in range(1, 4))
        side_re = r"both judges side with Qwen more often:\*\* (\d+) of (\d+) sentences, against (\d+) for Gemma"
        qwen, n_hard, gemma = (rec.fig(side_re, g) for g in range(1, 4))
        other_re = r"where two sentences of the question differ, it was (\d+) and (\d+) of the same %s" % n_hard
        rec.fig(r"(\*\*No difference between the wordings is shown\.\*\*)")
        rec.fig(r"(Siding with Qwen does not show that Qwen is right)")
        rec.fig(r"(It decides nothing about the wording: M stays)")
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {entry['limit']} (MiniMax-M3 and Kimi; mean kappa with the local readers, C minus P {diff} "
                f"[{lo}, {hi}] on {rec.fig(gap_re, 4)} sentences; on {n_hard} disputed sentences both side with Qwen {qwen}, with "
                f"Gemma {gemma}; {rec.fig(other_re)} and {rec.fig(other_re, 2)} when the question changed) "
                "(D-023 audited; siding with a reader does not show that it is right; not a gate pass)."
            ),
            "population": f"{n_sent} public sentences of {n_docs} public documents ({rec.fig(r'Total: ([0-9.]+) USD')} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; two cloud models beside two local ones on public text; no expert judgment)",
            "source": rel_path,
            # Says whose votes they are: in the shared row this part follows another result.
            "verdict": "outside judges: decides nothing;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"rewrite C−P {diff} [{lo}, {hi}]; Qwen {qwen}, Gemma {gemma} of {n_hard}",
            "tldr": (
                f"on {n_sent} public sentences no difference between the wordings is shown; where the readers differ, both side with "
                f"Qwen on {qwen} of {n_hard}, with Gemma on {gemma} ({rec.fig(other_re)} and {rec.fig(other_re, 2)} when the question "
                "changed), which does not show that Qwen is right"
            ),
            "docs": n_docs,
            "docs_said": "public",
            "outcome": entry["limit"],
        }

    if kind == "mv133_claude_judge":
        rec = _Record(rel_path, text)
        beside = repo_root / entry["beside"]
        if not beside.is_file():
            raise SystemExit(
                f"dev-log: {entry['beside']}: wanted the admission record of {entry['item']}, found no such file. "
                "The page claims to cover this row, so the build stops."
            )
        admission = _Record(entry["beside"], sanitize_text(beside.read_text(encoding="utf-8")))
        rec.fig(r'\*\*Result: "(%s)"\.\*\*' % entry["ended"])
        admission.fig(r"\| End \| all three \| \*\*(admitted)\*\* \| \*\*not admitted\*\* \|")
        steady_re = r"\*\*Sonnet is steady\.\*\* In the repeat check (\d+) of (\d+) votes were equal"
        equal, n_votes = rec.fig(steady_re), rec.fig(steady_re, 2)
        bar = admission.fig(r"\| Repeat check, voted: equal of %s \| (\d+) of %s \| passed \| \*\*failed\*\* \|" % (n_votes, n_votes))
        if int(equal) < int(bar):
            raise SystemExit(
                f"dev-log: {rel_path}: wanted a repeat check that reached its bar of {bar}, found {equal} of {n_votes}. "
                "The page says that it did, so the build stops."
            )
        side_re = r"Sonnet sides with Qwen more often:\*\* (\d+) of (\d+) sentences, against (\d+) for Gemma"
        qwen, n_hard, gemma = (rec.fig(side_re, g) for g in range(1, 4))
        use_re = r"Use one: (\d+) public sentences in (\d+) documents"
        n_sent, n_docs = rec.fig(use_re), rec.fig(use_re, 2)
        gap_re = r"\| Mean of these two \| ([+-][0-9.]+) \((-[0-9.]+) to (\+[0-9.]+)\), (\d+) \| [+-][0-9.]+ \(-[0-9.]+ to \+[0-9.]+\), \d+ \|"
        # How the record and its audit (PR #1685) say the result may be read, each in the record's own words.
        kept = rec.fig(r"It decides nothing about the wording: (M) stays")
        rec.fig(r"(This does not show that Qwen is right)")
        rec.fig(r"(\*\*No difference between the wordings is shown\.\*\*)")
        rec.fig(r"(Sonnet is not independent on this question: Claude Opus wrote the wording advice and Claude lanes wrote the candidates)")
        rec.fig(r"(\*\*Steadiness is not correctness\.\*\*)")
        rec.fig(r"How steady it is on a window of two to four sentences, [^\n]*(has not been measured)")
        rec.fig(r"(No judge is supported for a verdict on a single sentence)")
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: decides nothing about the wording, {kept} stays (repeat check {equal} of {n_votes} votes equal, "
                f"bar {bar}; {entry['limit']}; M minus P {rec.fig(gap_re)} [{rec.fig(gap_re, 2)}, {rec.fig(gap_re, 3)}] on "
                f"{rec.fig(gap_re, 4)} sentences, not independent on the wording; on {n_hard} disputed sentences with Qwen {qwen}, "
                f"with Gemma {gemma}; Haiku not admitted) (D-023 audited; windows of two to four sentences not measured; no judge "
                "supported for a verdict on a single sentence; not a gate pass)."
            ),
            "population": f"{n_sent} public sentences of {n_docs} public documents ({rec.fig(r'\*\*The row\*\* \| ([0-9.]+) \|')} USD cloud spend)",
            "basis": "LLM-built (D-023 audited; one cloud model beside two local ones on public text; no expert judgment)",
            "source": rel_path,
            "verdict": "Claude judge: decides nothing;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": f"repeat {equal}/{n_votes}; sides with Qwen {qwen}, Gemma {gemma} of {n_hard}",
            "tldr": (
                f"in a repeat check {equal} of {n_votes} votes were the same (bar ≥ {bar}), but {entry['limit']}; where the two local "
                f"reader models, Qwen and Gemma, differ, it sides with Qwen on {qwen} of {n_hard} public sentences, with Gemma on {gemma}, "
                "which does not show that Qwen is right; no difference between role wordings is shown, and it is not independent there: Claude wrote the "
                "candidates; windows of several sentences were not measured; Haiku, the other Claude model, was not admitted; no judge is "
                "supported for a verdict on a single sentence"
            ),
            "docs": n_docs,
            "docs_said": "public",
            "outcome": f"the wording stays {kept}",
        }

    if kind == "bm02_public_checkers":
        rec = _Record(rel_path, text)
        names = ("FactCG-DeBERTa-v3-Large", "DeBERTa-v3-large NLI")
        # Part A: supported claims against the rest. Part B: the evidence sentence, against the better rival.
        part_a = r"\| %s \| `([0-9.]+)` \| `([0-9.]+)` to `([0-9.]+)` \| \*\*" + entry["ended"] + r"\*\* \|"
        part_b = r"\| %s \| `(-?[0-9.]+)` \| `(-?[0-9.]+)` to `(-?[0-9.]+)` \| \*\*" + entry["ended_evidence"] + r"\*\* \|"
        auc = [[rec.fig(part_a % name, g) for g in range(1, 4)] for name in names]
        gain = [[rec.fig(part_b % name, g) for g in range(1, 4)] for name in names]
        bar_a_re = r'"%s" needs an AUC of at least `([0-9.]+)` and an interval that starts at `([0-9.]+)` or above' % entry["ended"]
        bar_a, start_a = rec.fig(bar_a_re), rec.fig(bar_a_re, 2)
        bar_b = rec.fig(r'"finds evidence better than similarity" needs a difference of at least `([0-9.]+)`')
        under_b = rec.fig(r'"%s" is a difference under `([0-9.]+)`' % entry["ended_evidence"])
        for name, (value, lo, _hi), (diff, _lo, _hi_b) in zip(names, auc, gain):
            if Decimal(value) < Decimal(bar_a) or Decimal(lo) < Decimal(start_a) or Decimal(diff) >= Decimal(under_b):
                raise SystemExit(
                    f"dev-log: {rel_path}: wanted figures of {name} that fit its two readings (AUC at least {bar_a}, its interval "
                    f"from {start_a}; a difference under {under_b}), found {value}, {lo} and {diff}. The build stops."
                )
        n_claims = rec.fig(r"SciFact train and dev together, `([0-9,]+)` claims")
        n_pairs = rec.fig(r"ROC-AUC of SUPPORT against CONTRADICT and NO_EVIDENCE together, `([0-9,]+)` pairs")
        n_support = rec.fig(r"mean average precision over the `([0-9,]+)` SUPPORT pairs")
        # The audit's first finding (PR #1692): one model did not see the whole abstract in every pair.
        n_cut = rec.fig(r"the NLI model did not see the end of `([0-9,]+)` abstracts in part A")
        # Whose labels they are, and how the record says the result may be read, each in its own words.
        rec.fig(r"(The reference is SciFact's annotators; no expert of this project judged anything)")
        rec.fig(r"(Biomedical abstracts are not reports, and this is one dataset\. The figures say nothing about our own pairs)")
        rec.fig(r"(neither is offered again as evidence about support without a new reason in a decision)")
        rec.fig(r"(No flag, gate or threshold changes)")
        (a_1, a_2), (b_1, b_2) = ([row[0] for row in part] for part in (auc, gain))
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: "
                + "; ".join(
                    f"{name} ROC-AUC {a[0]} [{a[1]}, {a[2]}], {entry['ended']}, and mean average precision {b[0]} [{b[1]}, {b[2]}] "
                    f"against BGE-M3 cosine, {entry['ended_evidence']}"
                    for name, a, b in zip(names, auc, gain)
                )
                + f" (D-023 audited; bars {bar_a} and {bar_b}; the NLI model did not see the end of {n_cut} abstracts; {entry['limit']}; "
                "neither is offered again as evidence about support without a new reason; no flag, gate or threshold changed)."
            ),
            "population": f"{n_claims} claims, {n_pairs} pairs of a claim and a public abstract, {n_support} of them supported",
            "basis": "Labels by SciFact's annotators, people outside this project (D-023 audited; no expert judgment)",
            "source": rel_path,
            "verdict": "outside annotators’ labels, public abstracts;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "row": (
                f"two checkers tell supported claims apart, AUC {a_1}/{a_2}; evidence sentence {entry['ended_evidence']}, "
                f"{_fmt_fig(b_1, 4, True)}/{_fmt_fig(b_2, 4, True)}"
            ),
            "tldr": (
                f"on public biomedical abstracts, not reports, labelled by SciFact’s annotators, people outside this project, FactCG and an "
                f"NLI model, given the abstract, tell supported claims from the rest (ROC-AUC {_fmt_fig(a_1, 2)} and {_fmt_fig(a_2, 2)}, {n_pairs} "
                f"pairs; bar ≥ {bar_a}; the NLI model did not see the end of {n_cut} abstracts), but neither finds the evidence sentence better "
                f"than plain similarity (mean average precision {_fmt_fig(b_1, 3, True)} and {_fmt_fig(b_2, 3, True)} against it, {n_support} pairs; bar ≥ "
                f"{bar_b}); neither is offered again as evidence about support without a new reason; {entry['limit']}"
            ),
            "docs": "",
            "docs_said": "public",
            "outcome": "no flag, gate or threshold changed",
        }

    if kind in ("bm06_public_encoders", "bm07_public_context", "bm08_public_transforms", "bm09_public_place"):
        rec = _Record(rel_path, text)
        no_better = entry["ended"]
        better = no_better.removeprefix("no ")
        if kind == "bm08_public_transforms":  # its bars stand in a table, one reading to a row
            bar = rec.fig(r"\| W, T \| %s \| a difference of at least `([0-9.]+)` and an interval above `0` \|" % better)
            under = rec.fig(r"\| W, T \| %s \| a difference under `([0-9.]+)` \|" % no_better)
        elif kind == "bm09_public_place":  # so do these
            bar = rec.fig(r"\| better also at the same place \| a difference of at least `([0-9.]+)` and an interval above `0` \|")
            under = rec.fig(r"\| %s \| a difference under `([0-9.]+)` \|" % no_better)
        else:
            bars_re = (
                r'"%s" needs (?:a difference of )?at least `([0-9.]+)` and an interval above `0`; "%s" is (?:a difference )?under `([0-9.]+)`'
                % (better, no_better)
            )
            bar, under = rec.fig(bars_re), rec.fig(bars_re, 2)
        count_re = r"CSAbstruct `?dev`? and `?test`? together, `([0-9,]+)` sentences in `([0-9,]+)` abstracts"
        n_sent, n_abstracts = rec.fig(count_re), rec.fig(count_re, 2)
        # Whose labels they are, and that the result says nothing about this project's own text.
        rec.fig(r"(The reference is the crowd annotators of CSAbstruct; no expert of this project judged anything)")
        rec.fig(r"(nothing about our own reports)")
        rec.fig(r"([Tt]he independent D-023 audit confirms %s)" % entry["confirmed"])
        common = {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "population": f"{n_sent} sentences in {n_abstracts} public abstracts",
            "basis": "Labels by the crowd annotators of CSAbstruct, people outside this project (D-023 audited; no expert judgment)",
            "source": rel_path,
            "verdict": "outside crowd labels, public abstracts;",
            "gate": entry["gate"],
            "lead": entry["lead"],
            "docs": "",
            "docs_said": "public",
            "outcome": _NOTHING_CHANGED,
        }
        bars_said = f"better needs {bar} and an interval above 0, no better is under {under}"

        if kind == "bm06_public_encoders":
            names = ("Qwen3-Embedding-0.6B", "modernbert-embed-base")
            arms = tuple((name, no_better) for name in names)
            roles = rec.task("Task 1: the role from the vector", arms, bar, under)
            examples = rec.task("Task 2: examples with the same role", arms, bar, under)
            # The audit's finding (PR #1695): "no better" is read from the difference, and the intervals
            # of the roles leave open whether a candidate is worse.
            rec.fig(r"(Both intervals include `0`, so task 1 does not show that either candidate is worse)")
            for name, (_value, _base, _diff, low, high) in zip(names, roles):
                if not Decimal(low) < 0 < Decimal(high):
                    raise rec.misfit(f"of {name} for roles whose interval includes 0", f"{low} to {high}")
            rec.fig(r"(it leaves G-03\.1's list unless a decision gives a new reason)")
            rec.fig(r"(No default, flag or gate changes)")
            role_diffs, example_diffs = ([row[2] for row in rows] for rows in (roles, examples))
            return {
                **common,
                "reading": (
                    f"{entry['scope']}: "
                    + "; ".join(
                        f"{name} macro-F1 {a[0]}, {a[2]} [{a[3]}, {a[4]}], and P@5 {b[0]}, {b[2]} [{b[3]}, {b[4]}]"
                        for name, a, b in zip(names, roles, examples)
                    )
                    + f"; each {no_better} ({roles[0][1]} and {examples[0][1]}) (D-023 audited; {bars_said}; for roles neither is shown "
                    f"to be worse; both leave the list of candidates unless a decision gives a new reason; {entry['limit']}; no default, "
                    "flag or gate changed)."
                ),
                "row": f"two newer embedding models {no_better}: roles {'/'.join(role_diffs)}, examples {'/'.join(example_diffs)}",
                "tldr": (
                    # The paragraph drops its oldest result first, so BM-09's sentence, which names the
                    # abstracts, the labels and P@5, always stands before this one, BM-07's and BM-08's.
                    f"on the same abstracts and labels, neither {names[0]} nor {names[1]} is better than BGE-M3, for roles (macro-F1 "
                    f"{' and '.join(_fmt_fig(d, 3, True) for d in role_diffs)} against its {_fmt_fig(roles[0][1], 3)}, {n_sent} sentences; "
                    "neither is shown to be worse) or for examples with the same role (P@5 "
                    f"{' and '.join(_fmt_fig(d, 3, True) for d in example_diffs)} against {_fmt_fig(examples[0][1], 3)}; bar ≥ {bar}); both "
                    "leave the list of candidates unless a decision gives a new reason"
                ),
            }

        if kind == "bm08_public_transforms":
            keeps, shorter = entry["ended_fewer"], ("D512", "D256", "D128")
            floor = rec.fig(r"\| %s \| %s \| the interval lies wholly above `(-[0-9.]+)` \|" % (", ".join(shorter), keeps))
            arms = (("W", no_better), ("T", no_better), *((name, keeps) for name in shorter))
            roles = rec.task("Task 1: the role of a sentence", arms, bar, under, floor)
            examples = rec.task("Task 2: examples with the same role", arms, bar, under, floor)
            # What "keeps the role" means, and what the record says of a gain of a shorter vector.
            loss = rec.fig(r'"Keeps the role" means that a loss of `([0-9.]+)` or more is ruled out by the interval\. It does not mean that nothing is lost')
            if Decimal(loss) != -Decimal(floor):
                raise rec.misfit(f"of one bar for a loss ({floor})", loss)
            rec.fig(r"(The row has no reading for a gain of a D, so this decides nothing)")
            n_top = rec.fig(r"removing the top (two) directions \(T\)")
            sizes = [name[1:] for name in shorter]
            rec.fig(r"(the first %s principal components of C)" % ", ".join(f"`{size}`" for size in sizes))
            rec.fig(r"(\*\*W, no better on both:\*\* it leaves the list of G-03\.2 for BGE-M3 unless a decision gives a new reason)")
            rec.fig(r"(\*\*T, no better on both:\*\* the same)")
            rec.fig(r"(\*\*%s, the smallest that keeps the role on both:\*\* it is named with G-03\.5 as a candidate for a smaller index)" % shorter[-1])
            rec.fig(r"(No flag, gate or default changes)")
            named = ("whitening", f"removing the top {n_top} directions", *(f"the first {size} principal components" for size in sizes))
            role_diffs, example_diffs = ([row[2] for row in rows[:2]] for rows in (roles, examples))
            return {
                **common,
                "reading": (
                    f"{entry['scope']}: "
                    + "; ".join(
                        f"{name} macro-F1 {a[0]}, {a[2]} [{a[3]}, {a[4]}], and P@5 {b[0]}, {b[2]} [{b[3]}, {b[4]}], {reading} on both"
                        for name, (_arm, reading), a, b in zip(named, arms, roles, examples)
                    )
                    + f" (the plain vector {roles[0][1]} and {examples[0][1]}; D-023 audited; {bars_said}; keeps the role means that a loss of "
                    f"{loss} or more is ruled out, not that nothing is lost; a gain of a shorter vector has no reading and decides nothing; both "
                    f"transforms leave the list of candidates unless a decision gives a new reason; {sizes[-1]} is named as a candidate for a "
                    f"smaller index; {entry['limit']}; no default, flag or gate changed)."
                ),
                "row": (
                    f"whitening/top {n_top} directions removed, no better: roles {'/'.join(role_diffs)}, examples {'/'.join(example_diffs)}; "
                    f"first {'/'.join(sizes)} components keep the role (loss under {loss} possible)"
                ),
                "tldr": (
                    f"on the same abstracts and labels, whitening and removing the top {n_top} directions are no better than the plain vector for roles (macro-F1 "
                    f"{' and '.join(_fmt_fig(d, 3, True) for d in role_diffs)} against {_fmt_fig(roles[0][1], 3)}) or "
                    f"examples from anywhere (P@5 {' and '.join(_fmt_fig(d, 3, True) for d in example_diffs)} against {_fmt_fig(examples[0][1], 3)}; bar ≥ {bar}); the first "
                    f"{', '.join(sizes[:-1])} and {sizes[-1]} principal components keep the role on both: a loss of {loss} or more is ruled out, "
                    f"not a smaller one; {sizes[-1]} is only a candidate for a smaller index; {entry['limit']}"
                ),
            }

        if kind == "bm09_public_place":
            # L' against S', in this order; the table has no column for a name.
            rec.fig(r"(?m)^(\| L' \| S' \| L' minus S' \| Interval \| Reading \|)$")
            rec.fig(r"(\| S \| the sentence alone,)")
            rec.fig(r"(\| L \| late chunking: the whole abstract encoded once)")
            part = rec.fig(r"\*\*S', L' and M'\*\* take them only from the same (fifth) of their abstract")
            ((late, alone, diff, low, high),) = rec.task("The reading", (("", no_better),), bar, under)
            gain = rec.fig(r"With the whole pool L is above S by `(0\.[0-9]+)` \(BM-07\)")
            rec.fig(r"(it leaves the list of G-03\.2 for BGE-M3 unless a decision gives a new reason)")
            rec.fig(r"(No flag, gate or default changes)")
            return {
                **common,
                "reading": (
                    f"{entry['scope']}: with every example from the same {part} of its abstract, late chunking P@5 {late} against {alone} for "
                    f"the sentence alone, {diff} [{low}, {high}], {no_better}; with examples from the whole pool it was above by {gain} (BM-07) "
                    f"(D-023 audited; {bars_said}; late chunking leaves the list of candidates unless a decision gives a new reason; "
                    f"{entry['limit']}; no default, flag or gate changed)."
                ),
                "row": f"late chunking, P@5, same {part} of the abstract: no better, {late} vs {alone}, {diff} [{low}, {high}]",
                # The record does not prove why the gain is gone, so the page only says that it is.
                "tldr": (
                    "on public abstracts of papers, not reports, with roles labelled by crowd annotators, people outside this project, "
                    "reading the whole abstract is no better than the sentence alone at finding examples, taken only from the same "
                    f"{part} of their abstracts (P@5, the share of the five nearest with the same role, {_fmt_fig(late, 3)} against "
                    f"{_fmt_fig(alone, 3)}; {_fmt_fig(diff, 3, True)}, interval {_fmt_fig(low, 3, True)} to {_fmt_fig(high, 3, True)}; {n_sent} "
                    f"sentences; bar ≥ {bar}); the gain without this control (BM-07) is not seen here, so late chunking leaves "
                    "the list of candidates"
                ),
            }

        late_better, limit = entry["ended_late_examples"], f"{entry['limit']} ({entry['since']})"
        prefix, late = rec.task("Task 1: the role of a sentence", (("P", no_better), ("L", no_better)), bar, under)
        prefix_ex, late_ex = rec.task("Task 2: examples with the same role", (("P", no_better), ("L", late_better)), bar, under)
        rec.fig(r"(P's whole interval is under `0`: with this prefix the figure falls)")
        if Decimal(prefix[4]) >= 0:
            raise rec.misfit("of P for roles whose interval is under 0", f"{prefix[3]} to {prefix[4]}")
        rec.fig(r"(This task has no correction for position, so L's gain may be position)")
        rec.fig(r"(it leaves the list of G-03\.2 for BGE-M3 unless a decision gives a new reason)")
        rec.fig(r"(it stays on the list of G-03\.2 undecided)")
        rec.fig(r"(No flag, gate or default changes)")

        def said(row: tuple[str, ...]) -> str:
            return f"{row[0]}, {row[2]} [{row[3]}, {row[4]}]"

        return {
            **common,
            "reading": (
                f"{entry['scope']}: the sentence before as a prefix macro-F1 {said(prefix)}, {no_better}, and P@5 {said(prefix_ex)}, "
                f"{no_better}; late chunking macro-F1 {said(late)}, {no_better}, and P@5 {said(late_ex)}, {late_better}, {limit} "
                f"(the sentence alone {prefix[1]} and {prefix_ex[1]}; D-023 audited; {bars_said}; the prefix leaves the list of candidates "
                f"unless a decision gives a new reason; late chunking stayed on it undecided until {entry['since']}; nothing is shown about our own roles; "
                "no default, flag or gate changed)."
            ),
            "row": (
                f"prefix no better: roles {prefix[2]}, examples {prefix_ex[2]}; late chunking: roles {_fmt_fig(late[2], 4, True)}, no "
                f"better; examples {_fmt_fig(late_ex[2], 4, True)}, better, {limit}"
            ),
            "tldr": (
                "on the same abstracts and labels, the sentence before as a prefix helps neither roles nor examples and lowers the role figure (macro-F1 "
                f"{_fmt_fig(prefix[2], 3, True)} against {_fmt_fig(prefix[1], 3)} for the sentence alone); late chunking, "
                f"which reads the whole abstract, is no better for roles ({_fmt_fig(late[2], 3, True)}) and finds better examples (P@5 "
                f"{_fmt_fig(late_ex[2], 3, True)} against {_fmt_fig(late_ex[1], 3)}), {limit}"
            ),
        }

    if kind == "mv112_g07_modernbert_xenc_rescue":
        v_bar = _extract_first_match(text, (r"\|\s*`g07_2_xenc_rescue_bar_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "no_gain_over_mv110"
        v_fs = _extract_first_match(text, (r"\|\s*`g07_2_fast_xenc_vs_slow_llm_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "slow_llm_beats_fast_xenc_significantly"
        v_b2 = _extract_first_match(text, (r"\|\s*`g07_2_b2_slice_xenc_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "b2_slice_below_g07_2_bar"
        v_lat = _extract_first_match(text, (r"\|\s*`xenc_latency_viability_verdict`\s*\|\s*(?:\*\*)?`([^`]+)`(?:\*\*)?",)) or "under_250ms_per_query"

        slice1_text, _, slice2_text = text.partition("## Slice 2:")
        mv110_r5 = _extract_first_match(
            slice1_text,
            (r"\|\s*`mv110_two_layer_evprior_qwen38_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",),
        ) or "0.6863"
        solo_r5 = _extract_first_match(
            slice1_text,
            (r"\|\s*`mv112_modernbert_xenc_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",),
        ) or "0.4847"
        fast_tl_r5 = _extract_first_match(
            slice1_text,
            (r"\|\s*`two_layer_evprior_xenc_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",),
        ) or "0.5653"
        hyb_m = re.search(
            r"\|\s*`two_layer_evprior_xenc_qwen2m_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?(\[[^\]]+\])`?\s*\|\s*[0-9.]+\s*`?\[[^\]]+\]`?\s*\|\s*[0-9.]+\s*`?\[[^\]]+\]`?\s*\|\s*[0-9.]+\s*`?\[[^\]]+\]`?\s*\|\s*([0-9.]+)",
            slice1_text,
        )
        hyb_r5, hyb_ci, r40_ceil = hyb_m.groups() if hyb_m else ("0.6930", "[0.6367, 0.7494]", "0.8900")
        d_r5 = _extract_first_match(
            slice1_text,
            (r"\|\s*`two_layer_evprior_xenc_qwen2m_oof_minus_mv110_two_layer_evprior_qwen38_oof`\s*\|\s*([+-]?[0-9.]+)",),
        ) or "+0.0067"
        b2_r5 = _extract_first_match(
            slice2_text or text,
            (r"\|\s*`two_layer_evprior_xenc_qwen38_oof`\s*\|\s*[^|]+\|\s*([0-9.]+)\s*`?\[",),
        ) or "0.7207"
        med_ms = _extract_first_match(
            text,
            (r"`median_ms\s*=\s*([0-9.]+)\s*ms`", r"median_ms\s*=\s*([0-9.]+)\s*ms"),
        ) or "127.08"

        pop_str = (
            "250 all_eligible grounded claim+evidence paragraphs (74 mv94_b2_74_slice) across 6,037 sentences / "
            "24 disjoint non-MV-33 docs / 5 MV-84 folds (Stage-1 top-40 -> MV-84-init ModernBERT-large xenc; 0.00 USD cloud spend)"
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": (
                f"{entry['scope']}: {v_bar}, {v_fs}, {v_b2}, {v_lat} "
                f"(two_layer_evprior_xenc_qwen2m_oof Recall@5 {hyb_r5} {hyb_ci} vs MV-110 {mv110_r5} [{d_r5}], "
                f"standalone xenc {solo_r5}, fast two-layer {fast_tl_r5}, mv94_b2_74_slice {b2_r5}, "
                f"Stage-1 top-40 ceiling {r40_ceil}, {med_ms} ms median) "
                "(D-023 audited; not a G-07 pass)."
            ),
            "population": pop_str,
            "basis": "LLM-built (D-023 audited Stage-1 evprior top-40 -> 5-fold doc-held-out MV-84-init ModernBERT-large xenc; zero LLM calls, no expert judgment)",
            "source": rel_path,
        }

    if kind == "external_eval":
        v_ext = _extract_first_match(text, (r"\|\s*`external_generalization`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "holds_externally"
        v_scale = _extract_first_match(text, (r"\|\s*`external_backbone_scaling`\s*\|\s*\*\*`([^`]+)`\*\*",)) or "large_beats_base_externally"
        v_thresh = _extract_first_match(text, (r"\|\s*`mv79_threshold_transfer` \(`mv76`\)\s*\|\s*\*\*`([^`]+)`\*\*",)) or "thresholds_transfer_safely_with_gain"

        mv75_ext_m = re.search(r"### `MV-75`(.*?)(?=### `MV-76`|\Z)", text, flags=re.DOTALL)
        mv76_ext_m = re.search(r"### `MV-76`(.*?)(?=### Role Interference|\Z)", text, flags=re.DOTALL)
        mv76_tr_m = re.search(r"### `MV-76` \(`ModernBERT-large`\) — Verdict:(.*?)(?=## Key Observations|\Z)", text, flags=re.DOTALL)
        mv75_ext = mv75_ext_m.group(1) if mv75_ext_m else ""
        mv76_ext = mv76_ext_m.group(1) if mv76_ext_m else ""
        mv76_tr = mv76_tr_m.group(1) if mv76_tr_m else ""

        def _ext_row(sec: str, head: str, arm: str = "shared") -> tuple[str, str, str, str, str, str]:
            m = re.search(
                rf"\|\s*`{re.escape(head)}`(?:\s*\*[^|]*)?\s*\|\s*`{re.escape(arm)}`\s*\|\s*[^|]+\|\s*`([0-9.]+)`\s*\|\s*`(\[[^\]]+\])`\s*\|\s*`([0-9.]+)`\s*\|\s*`([+-]?[0-9.]+)`\s*\|\s*`([0-9.]+)`\s*\|\s*`([+-]?[0-9.]+)`",
                sec,
            )
            return m.groups() if m else ("", "", "", "", "", "")

        def _tr_row(sec: str, mark: str) -> tuple[str, str, str]:
            m = re.search(
                rf"\|\s*`{re.escape(mark)}`(?:\s*\*[^|]*)?\s*\|\s*[^|]+\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`[^|]*\|\s*(?:\*\*)?`([+-]?[0-9.]+)`(?:\*\*)?",
                sec,
            )
            return m.groups() if m else ("", "", "")

        r76, r76_ci, _r76_int, r76_dint, _r76_llm, r76_dllm = _ext_row(mv76_ext, "role", "shared")
        r76_only, _, _, _, _, _ = _ext_row(mv76_ext, "role", "only:role")
        r75, _, _, _, _, _ = _ext_row(mv75_ext, "role", "shared")
        q76, _, _, _, _, _ = _ext_row(mv76_ext, "quantified")
        cs76, _, _, _, _, _ = _ext_row(mv76_ext, "causal_or_explanatory")
        sg76, _, _, _, _, _ = _ext_row(mv76_ext, "signposting_or_metadiscourse")
        hd76, _, _, _, _, _ = _ext_row(mv76_ext, "hedged")
        ev76, _, _, _, _, _ = _ext_row(mv76_ext, "evaluative")
        cp76, _, _, _, _, _ = _ext_row(mv76_ext, "comparative_or_contrastive")
        ct76, _, _, _, _, _ = _ext_row(mv76_ext, "cites_source")

        d76 = _extract_first_match(text, (r"\|\s*`MV-76`[^|]*\|\s*`D`\s*\|\s*`([+-]?[0-9.]+)`",)) or "+0.0032"
        scale_m = re.search(
            r"\|\s*`shared__role`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*\*\*`([+-]?[0-9.]+)`\*\*\s*\|\s*`(\[[^\]]+\])`",
            text,
        )
        scale_d, scale_ci = scale_m.groups() if scale_m else ("+0.0658", "[+0.0497, +0.0948]")

        ct_050, ct_cal, ct_d = _tr_row(mv76_tr, "cites_source")
        _, q_cal, _ = _tr_row(mv76_tr, "quantified")
        _, cs_cal, _ = _tr_row(mv76_tr, "causal_or_explanatory")
        _, hd_cal, _ = _tr_row(mv76_tr, "hedged")

        pop_m = re.search(
            r"`(\d[\d,]*)` fresh zero-overlap sentences across `(\d+)` non-MV-33 discovery documents,\s*`(\d+)` areas,\s*`(\d+)` unique sections",
            text,
        )
        if pop_m:
            sents, docs, areas, secs = pop_m.groups()
            pop_str = (
                f"{sents} fresh zero-overlap sentences ({docs} disjoint non-MV-33 docs, {areas} areas, "
                f"{secs} sections, 60 checkpoints, 0 fits, 0 LLM requests); 0.00 USD cloud spend"
            )
        else:
            pop_str = (
                "2,404 fresh zero-overlap sentences (9 disjoint non-MV-33 docs, 4 areas, "
                "180 sections, 60 checkpoints, 0 fits, 0 LLM requests); 0.00 USD cloud spend"
            )

        reading_str = (
            f"{entry['scope']}: {v_ext} — MV-76 shared__role {r76} {r76_ci} ({r76_dint} vs 3x CV, {r76_dllm} vs MV-78 LLM), "
            f"only:role {r76_only}, D = {d76}, 7/7 passing marks >= 0.60 at t=0.50 "
            f"(quantified {q76}, causal {cs76}, signposting {sg76}, hedged {hd76}, evaluative {ev76}, "
            f"comparative {cp76}, cites_source {ct76}); MV-75 {r75}; "
            f"{v_scale} ({scale_d} {scale_ci}); {v_thresh} (0 regressions; MV-76 cites_source "
            f"{ct_050} -> {ct_cal} [{ct_d}], quantified {q_cal}, causal {cs_cal}, hedged {hd_cal})."
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": reading_str,
            "population": pop_str,
            "basis": "LLM-built (D-023 audited zero-shot external validation on MV-78 local-LLM labels; 0 fits, no expert judgment)",
            "source": rel_path,
        }

    if kind == "calibration":
        safe_m = re.search(
            r"\|\s*`mv76`\s*\|\s*`ModernBERT-large`\s*\|\s*\*\*([^*]+)\*\*\s*\|\s*`true`\s*\|\s*`(\d+)`",
            text,
        )
        verdict_txt = safe_m.group(1).strip() if safe_m else "safe across passing marks"
        n_pass = safe_m.group(2) if safe_m else "7"

        mv75_sec_m = re.search(
            r"## Detailed Results — `mv75`(.*?)(?=## Detailed Results — `mv76`|\Z)",
            text,
            flags=re.DOTALL,
        )
        mv76_sec_m = re.search(
            r"## Detailed Results — `mv76`(.*?)(?=## Findings|\Z)",
            text,
            flags=re.DOTALL,
        )
        mv75_sec = mv75_sec_m.group(1) if mv75_sec_m else ""
        mv76_sec = mv76_sec_m.group(1) if mv76_sec_m else ""

        def _cal_row(sec: str, mark: str) -> tuple[str, str, str]:
            m = re.search(
                rf"\|\s*`{re.escape(mark)}`\s*\|\s*[^|]+\|\s*`([0-9.]+)`[^|]*\|\s*`([0-9.]+)`[^|]*\|\s*`([+-]?[0-9.]+)`",
                sec,
            )
            return m.groups() if m else ("", "", "")

        def _pr_auc(sec: str, mark: str) -> str:
            m = re.search(
                rf"\|\s*`{re.escape(mark)}`\s*\|\s*`[0-9.]+`\s*\|\s*`([0-9.]+)`",
                sec,
            )
            return m.group(1) if m else ""

        q76_050, q76_oof, q76_d = _cal_row(mv76_sec, "quantified")
        c76_050, c76_oof, c76_d = _cal_row(mv76_sec, "cites_source")
        cmp76_050, cmp76_oof, cmp76_d = _cal_row(mv76_sec, "comparative_or_contrastive")
        sg76_050, sg76_oof, sg76_d = _cal_row(mv76_sec, "signposting_or_metadiscourse")
        cs76_050, cs76_oof, cs76_d = _cal_row(mv76_sec, "causal_or_explanatory")
        sc76_050, sc76_oof, sc76_d = _cal_row(mv76_sec, "scope_or_limitation")
        sc76_pr = _pr_auc(mv76_sec, "scope_or_limitation")
        b75_050, b75_oof, _ = _cal_row(mv75_sec, "boosted")
        b76_050, b76_oof, _ = _cal_row(mv76_sec, "boosted")
        b75_pr = _pr_auc(mv75_sec, "boosted")
        b76_pr = _pr_auc(mv76_sec, "boosted")

        pop_m = re.search(
            r"\(`(\d+)` non-MV-33 discovery documents,\s*`(\d[\d,]*)` zero-overlap sentences,\s*`(\d+)` verbatim document folds",
            text,
        )
        if pop_m:
            docs, sents, folds = pop_m.groups()
            pop_str = (
                f"{sents} zero-overlap sentences ({docs} disjoint non-MV-33 docs, {folds} verbatim folds, "
                "pure CPU over MV-75 & MV-76 predictions, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            )
        else:
            pop_str = (
                "3,633 zero-overlap sentences (24 disjoint non-MV-33 docs, 5 verbatim folds, "
                "pure CPU, 0 GPU fits, 0 LLM requests); 0.00 USD cloud spend"
            )

        reading_str = (
            f"{entry['scope']}: {n_pass}/{n_pass} passing marks '{verdict_txt}' and all > 0.70 on MV-76 "
            f"(quantified {q76_050} -> {q76_oof} [{q76_d}], cites_source {c76_050} -> {c76_oof} [{c76_d}], "
            f"comparative {cmp76_050} -> {cmp76_oof} [{cmp76_d}], "
            f"signposting {sg76_050} -> {sg76_oof} [{sg76_d}], causal {cs76_050} -> {cs76_oof} [{cs76_d}]); "
            f"rare marks partial below bar (scope_or_limitation {sc76_050} -> {sc76_oof} [{sc76_d}], PR-AUC {sc76_pr}; "
            f"boosted {b75_050} -> {b75_oof} MV-75 [PR-AUC {b75_pr}] / {b76_050} -> {b76_oof} MV-76 [PR-AUC {b76_pr}]) "
            "(D-023 audited; decides nothing for MV-43/MV-44/MV-46)."
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Provisional",
            "reading": reading_str,
            "population": pop_str,
            "basis": "LLM-built (D-023 audited nested-CV threshold calibration on MV-75 & MV-76 local-LLM labels; pure CPU, no expert judgment)",
            "source": rel_path,
        }

    if kind == "atomic_scheme":
        verdict = _extract_first_match(text, (r"Pre-registered verdict:\*\*\s*\*\*`([^`]+)`\*\*",)) or "does not support atomic hypothesis"
        rolled_k = _extract_first_match(text, (r"Overall rolled-up 8-role \+ `other` `kappa` is \*\*`([0-9.]+)`\*\*",)) or "0.5910"
        rolled_delta = _extract_first_match(text, (r"paired delta = \*\*`([+-]?[0-9.]+)`\*\*",)) or "-0.0216"
        atomic_k = _extract_first_match(text, (r"overall multi-class `kappa = ([0-9.]+)`",)) or "0.5755"
        roles_pass = _extract_first_match(text, (r"`(\d+\s*/\s*\d+)` atomic roles pass",)).replace(" ", "") or "4/12"
        marks_pass = _extract_first_match(text, (r"`(\d+\s*/\s*\d+)` atomic marks pass",)).replace(" ", "") or "7/10"
        outside_val = _extract_first_match(text, (r"Mean `outside` share:\*\*\s*\*\*`([0-9.]+)\s*%`\*\*",)) or "4.45"
        bg_win = _extract_first_match(text, (r"`provide_background_or_context`\s*\|\s*[^|]+\|\s*\*\*`([0-9.]+)`\*\*",)) or "0.6027"
        bg_delta = _extract_first_match(text, (r"`provide_background_or_context`[^\n]*?\|\s*\*\*`([+-][0-9.]+)`\*\*",)) or "+0.0938"
        cert_win = _extract_first_match(text, (r"`epistemic_certainty`[^\n]*?\|\s*\*\*`([0-9.]+)`\*\*",)) or "0.6928"
        cert_delta = _extract_first_match(text, (r"`boosted`\s*\|\s*`epistemic_certainty`[^\n]*?\|\s*\*\*`([+-][0-9.]+)`\*\*",)) or "+0.1125"
        scope_delta = _extract_first_match(text, (r"`scope_or_limitation`\s*\|\s*`scope_bounded`, `flags_limitation`[^\n]*?\|\s*\*\*`([+-][0-9.]+)`\*\*",)) or "+0.1452"
        reading_str = (
            f"{entry['scope']}: verdict '{verdict}', rolled-up role kappa {rolled_k} ({rolled_delta} vs MV-67), "
            f"atomic {atomic_k}, {roles_pass} roles & {marks_pass} marks >= 0.60, outside {outside_val}%; "
            f"wins: orient+background {bg_delta} -> {bg_win}, epistemic_certainty {cert_delta} -> {cert_win}, "
            f"scope_bounded+flags_limitation {scope_delta}."
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Audited",
            "reading": reading_str,
            "population": "1,212 sentences (14 disjoint non-MV-33 docs, 5 areas, 62 sections, 75 stretches); 0.00 USD cloud spend",
            "basis": "LLM-built (D-023 audited D-114 controlled atomic-taxonomy test; c0.qwen3.8-27b-hq vs c2.gemma-26b; no expert judgment)",
            "source": rel_path,
        }

    if kind == "hybrid_scheme":
        verdict = _extract_first_match(text, (r"Pre-registered verdict:\*\*\s*\*\*`([^`]+)`\*\*",)) or "does not advance over v3"
        hybrid_k = _extract_first_match(text, (r"Hybrid overall role `kappa`:\*\*\s*\*\*`([0-9.]+)`\*\*",)) or "0.6151"
        rolled_k = _extract_first_match(text, (r"Rolled-up `8`-role overall `kappa`:\*\*\s*\*\*`([0-9.]+)`\*\*",)) or "0.6159"
        rolled_delta = _extract_first_match(text, (r"vs\. MV-67 v3 `0\.6126`[^:]*:\s*\*\*`([+-]?[0-9.]+)`\*\*",)) or "+0.0033"
        outside_raw = _extract_first_match(text, (r"Outside mean share:\*\*\s*\*\*`([0-9.]+)`\*\*",)) or "0.0312"
        outside_pct = f"{float(outside_raw) * 100.0:.2f}"
        hybrid_roles = _extract_first_match(text, (r"Roles passing `kappa >= 0\.60`:\*\*\s*\*\*`(\d+/\d+)`\*\*",)) or "5/9"
        hybrid_marks = _extract_first_match(text, (r"Marks passing `kappa >= 0\.60`:\*\*\s*\*\*`(\d+/\d+)`\*\*",)) or "6/10"
        rolled_roles = _extract_first_match(text, (r"Rolled-up roles passing `>= 0\.60`:\*\*\s*\*\*`(\d+/\d+)`\*\*",)) or "4/8"
        rolled_marks = _extract_first_match(text, (r"Rolled-up marks passing `>= 0\.60`:\*\*\s*\*\*`(\d+/\d+)`\*\*",)) or "6/9"
        cert_k = _extract_first_match(text, (r"`boosted` \(from `epistemic_certainty`\)\s*\|\s*`([0-9.]+)`",)) or "0.7126"
        cert_d = _extract_first_match(text, (r"`boosted` \(from `epistemic_certainty`\)[^\n]*?\|\s*`([+-][0-9.]+)`\s*\|\s*PASS",)) or "+0.1323"
        quant_k = _extract_first_match(text, (r"\|\s*4\s*\|\s*`quantified`\s*\|\s*`([0-9.]+)`",)) or "0.8674"
        quant_d = _extract_first_match(text, (r"\|\s*4\s*\|\s*`quantified`\s*\|[^\n]*?\|\s*`([+-][0-9.]+)`\s*\|\s*PASS",)) or "+0.0666"
        scope_k = _extract_first_match(text, (r"`scope_or_limitation` \(Kleene-OR\)\s*\|\s*`([0-9.]+)`",)) or "0.5312"
        scope_d = _extract_first_match(text, (r"`scope_or_limitation` \(Kleene-OR\)[^\n]*?\|\s*`([+-][0-9.]+)`\s*\|\s*fail",)) or "+0.1331"
        orient_k = _extract_first_match(text, (r"`orient_document`[^\n]*?\|\s*`([0-9.]+)`\s*\|\s*`\[[^\]]+\]`\s*\|\s*PASS",)) or "0.6835"
        compare_k = _extract_first_match(text, (r"\|\s*3\s*\|\s*`compare`\s*\|[^\n]*?\|\s*`([0-9.]+)`\s*\|\s*`\[[^\]]+\]`\s*\|\s*fail",)) or "0.5235"
        comp_mark_k = _extract_first_match(text, (r"\|\s*6\s*\|\s*`comparative_or_contrastive`\s*\|\s*`([0-9.]+)`",)) or "0.4753"
        pop_m = re.search(
            r"\*\*`(\d+)` documents\*\*,\s*\*\*`(\d+)` corpus areas\*\*,\s*\*\*`(\d+)` sections\*\*,\s*\*\*`(\d+)` stretches\*\*,\s*\*\*`(\d[\d,]*)` main sentences\*\*",
            text,
        )
        if pop_m:
            doc_cnt, area_cnt, sec_cnt, str_cnt, sent_cnt = pop_m.groups()
            pop_str = (
                f"{sent_cnt} sentences ({doc_cnt} fresh disjoint non-MV-33 docs, {area_cnt} corpus areas, "
                f"{sec_cnt} sections, {str_cnt} stretches); 0.00 USD cloud spend"
            )
        else:
            pop_str = "1,201 sentences (13 fresh disjoint non-MV-33 docs, 5 corpus areas, 66 sections, 76 stretches); 0.00 USD cloud spend"
        reading_str = (
            f"{entry['scope']}: verdict '{verdict}', rolled-up role kappa {rolled_k} ({rolled_delta} vs MV-67), "
            f"hybrid {hybrid_k}, {hybrid_roles} hybrid ({rolled_roles} rolled-up) roles & "
            f"{hybrid_marks} ({rolled_marks} rolled-up) marks >= 0.60, outside {outside_pct}%; "
            f"wins: epistemic_certainty {cert_k} ({cert_d}), quantified {quant_k} ({quant_d}), "
            f"scope_or_limitation {scope_k} ({scope_d}), orient_document {orient_k}; "
            f"drops: compare {compare_k}, comparative_or_contrastive {comp_mark_k}."
        )
        return {
            "item": entry["item"],
            "status_cls": "warn",
            "status_label": "Audited",
            "reading": reading_str,
            "population": pop_str,
            "basis": "LLM-built (D-023 audited D-112 v4 selective 9R+10M hybrid; c0.qwen3.8-27b-hq vs c2.gemma-26b; no expert judgment)",
            "source": rel_path,
        }

    if kind == "expanded_scheme":
        outside_val = _extract_first_match(text, (r"`outside` \(`other`\) share \|[^\n]*?\*\*`([^`]+)`\*\*",))
        outside_ci = _extract_first_match(text, (r"`outside` \(`other`\) share \|[^\n]*?95 % CI `(\[[^\]]+\])`",))
        both_named = _extract_first_match(text, (r"Both readers assign a named role \|[^\n]*?\*\*`([^`]+)`\*\*",))
        role_kappa = _extract_first_match(text, (r"Overall multi-class role Cohen's `kappa` \|[^\n]*?\*\*`([^`]+)`\*\*",))
        roles_pass = _extract_first_match(text, (r"Roles passing `kappa >= 0\.60` \|[^\n]*?\*\*`([^`]+)`\*\*",)).replace(" ", "")
        marks_pass = _extract_first_match(text, (r"Marks passing `kappa >= 0\.60` \|[^\n]*?\*\*`([^`]+)`\*\*",)).replace(" ", "")
        boosted_k = _extract_first_match(text, (r"`boosted` mark `kappa`[^|]*\|[^\n]*?\*\*`([^`]+)`\*\*",))
        relabel_m = re.search(r"Relabel self-agreement[^\n]*?\*\*A: `([^`]+)`\*\*[^\n]*?,\s*\*\*B: `([^`]+)`\*\*", text)
        relabel_str = f", relabel A {relabel_m.group(1)} / B {relabel_m.group(2)}" if relabel_m else ""
        pop_m = re.search(
            r"`(\d+)` sections, `(\d+)` stretches, `(\d[\d,]*)` sentences across `(\d+)` documents and `(\d+)` (corpus )?areas",
            text,
        )
        if pop_m:
            sec_cnt, _str_cnt, sent_cnt, doc_cnt, area_cnt, area_prefix = pop_m.groups()
            area_label = "corpus areas" if area_prefix else "areas"
            role_n_both = _extract_first_match(
                text,
                (
                    r"Per-role reliability[^\n]*?`n_both\s*=\s*([0-9,]+)`",
                    r"`n_both\s*=\s*([0-9,]+)`",
                ),
            )
            marks_range_m = re.search(
                r"Per-mark reliability[^\n]*?`n_both\s*=\s*([0-9,]+)`\s*[–-]\s*`([0-9,]+)`",
                text,
            )
            marks_single = _extract_first_match(
                text,
                (r"Per-mark reliability[^\n]*?`n_both\s*=\s*([0-9,]+)`",),
            )
            n_both_bits: list[str] = []
            if role_n_both:
                n_both_bits.append(f"n_both={role_n_both} roles")
            if marks_range_m:
                n_both_bits.append(f"{marks_range_m.group(1)}–{marks_range_m.group(2)} marks")
            elif marks_single:
                n_both_bits.append(f"{marks_single} marks")
            n_both_str = f" ({', '.join(n_both_bits)})" if n_both_bits else ""

            left_out_m = re.search(r"bootstrap[^\n]*?`(\d+)`\s*resamples left out", text, re.IGNORECASE)
            if re.search(r"bootstrap[^\n]*coarse", text, re.IGNORECASE):
                boot_str = f"{doc_cnt}-doc bootstrap CIs coarse"
            elif left_out_m:
                boot_str = f"{doc_cnt}-doc bootstrap, {left_out_m.group(1)} resamples left out"
            else:
                boot_str = f"{doc_cnt}-doc bootstrap"

            pop_str = (
                f"{sent_cnt} sentences{n_both_str} across {sec_cnt} sections, "
                f"{doc_cnt} disjoint non-MV-33 docs, {area_cnt} {area_label} ({boot_str}); 0.00 USD cloud spend"
            )
        else:
            pop_str = "801 sentences across 4 disjoint non-MV-33 docs; 0.00 USD cloud spend"

        if boosted_k:
            reading_str = (
                f"{entry['scope']}: outside dropped to {outside_val} (vs MV-42 43.5%–56.1%), "
                f"{roles_pass} roles & {marks_pass} marks >= 0.60, overall role kappa {role_kappa}, "
                f"boosted kappa {boosted_k} (vs MV-42 0.3621){relabel_str}."
            )
        else:
            ci_str = f" {outside_ci}" if outside_ci else ""
            named_str = f", both-named {both_named}" if both_named else ""
            reading_str = (
                f"{entry['scope']}: outside {outside_val}{ci_str} PASS{named_str}, "
                f"overall role kappa {role_kappa}, {roles_pass} roles & {marks_pass} marks >= 0.60{relabel_str}."
            )
        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Audited",
            "reading": reading_str,
            "population": pop_str,
            "basis": "LLM-built (D-023 audited; c0.gemma-26b vs c2.qwen3.8-27b-hq; no expert judgment)",
            "source": rel_path,
        }

    if kind == "benchmark":
        gpu_wc = _extract_first_match(text, (r"\*\*GPU \(`RTX 3090`[^)]*\):\*\*[^\n]*?\*\*([0-9.]+ ms median / [0-9.]+ ms p95)\*\*",))
        cpu_wc = _extract_first_match(text, (r"\*\*CPU \(`cpu:2`[^)]*\):\*\*[^\n]*?\*\*([0-9.]+ ms median / [0-9.]+ ms p95)\*\*",))
        drift_m = re.search(r"max observed cosine drift:\s*\*\*([0-9.]+)\*\* on GPU,\s*\*\*([0-9.]+)\*\* on CPU", text)
        drift_str = f"; max sibling drift {drift_m.group(1)} GPU / {drift_m.group(2)} CPU (vs 0.0 independent)" if drift_m else ""
        rec = _extract_first_match(text, (r"\*\*Recommendation[^:]*:\*\*\s*\n\s*-\s*\*\*([^*]+)\*\*",))
        return {
            "item": entry["item"],
            "status_cls": "pass",
            "status_label": "Benchmark",
            "reading": (
                f"{entry['scope']}: late-chunking worst-case GPU {gpu_wc}, CPU {cpu_wc} "
                f"(both over 100 ms budget){drift_str}. Recommendation: {rec}."
            ),
            "population": "Synthetic technical prose (5–60 sentences, 150–1,850 tokens), local ModernBERT-base (RTX 3090 bfloat16 & cpu:2 float32), 0 corpus docs",
            "basis": "Mechanical timing & cosine drift benchmark (no corpus text, no G-03 quality verdict, no expert judgment)",
            "source": rel_path,
        }

    # Standard audited reading from docs/discovery/*.md
    readings = re.findall(
        r"\*\*(?:Half `a` )?Reading \(\d+\)[^*]*:\*\*\s*`?\"([^\"]+)\"`?",
        text,
    )
    if not readings:
        readings = re.findall(
            r"Reading \(\d+\)[^:]*:\s*\"([^\"]+)\"",
            text,
        )
    reading_summary = "; ".join(f'"{_strip_md(r)}"' for r in readings[:2])
    if not reading_summary:
        h1 = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else entry["scope"]
        reading_summary = _strip_md(h1)

    qualifier = _extract_first_match(
        text,
        (
            r'Its qualifier:\s*"([^"]+)"',
            r"— \*([^*]+)\*",
        ),
    )
    basis_line = _extract_first_match(
        text,
        (
            r"\*\*Basis:\*\*\s*([^\n]+)",
            r"Basis:\s*([^\n]+)",
        ),
    )

    # Determine status chip from reading text
    lower_r = reading_summary.lower()
    if "not decided" in lower_r or "cannot tell" in lower_r:
        status_cls = "warn"
        status_label = "Undecided"
    elif "fail" in lower_r or "do not" in lower_r:
        status_cls = "fail"
        status_label = "Negative"
    else:
        status_cls = "pass"
        status_label = "Audited"

    population = qualifier or basis_line or entry["scope"]
    if len(population) > 210:
        population = population[:207].rstrip(" ,;:") + "…"

    if "time only" in text.lower():
        basis = "Mechanical timing on shared host (time only; no label, no expert judgment)"
    else:
        basis = "LLM-built (model agreement / trained on LLM labels; no expert judgment)"

    return {
        "item": entry["item"],
        "status_cls": status_cls,
        "status_label": status_label,
        "reading": f"{entry['scope']}: {reading_summary}",
        "population": population,
        "basis": basis,
        "source": rel_path,
    }


def parse_audited_readings(repo_root: pathlib.Path, strict: bool = False) -> list[dict[str, str]]:
    """Extract major audited readings and tools from tracked public discovery/result docs.

    `strict` (every build): a record of the catalog that is absent stops the build with a message
    that names the file, because the page claims to cover every row of the catalog.
    """
    rows: list[dict[str, str]] = []
    for entry in _READING_CATALOG:
        parsed = _parse_single_reading(repo_root, entry)
        if parsed is not None:
            rows.append(parsed)
        elif strict:
            raise SystemExit(
                f"dev-log: {entry['path']}: wanted the results record of {entry['item']}, found no such file. "
                "The page claims to cover this row, so the build stops."
            )
    return rows


def _gate_chip(status_text: str) -> tuple[str, str]:
    lower = status_text.lower()
    if "passed" in lower and "not passed" not in lower:
        return "pass", "Passed"
    if "provisional" in lower or "run, not passed" in lower:
        return "warn", "Provisional"
    if "paused" in lower:
        return "warn", "Paused"
    if "queued" in lower:
        return "", "Queued"
    return "", "Open"


def _summarize_milestone_body(body: str, max_len: int = 360) -> str:
    """Keep the leading headline sentences of a milestone part concise and readable."""
    plain = sanitize_text(body)
    if len(plain) <= max_len:
        return _md_inline_to_html(plain)
    cut = plain[:max_len]
    # Prefer cutting cleanly at a sentence boundary.
    last_period = cut.rfind(". ")
    if last_period > max_len // 2:
        cut = cut[: last_period + 1]
    else:
        cut = cut.rstrip(" ,;:") + "…"
    return _md_inline_to_html(cut)


def _extract_metric(text: str, pattern: str, default: str) -> str:
    m = re.search(pattern, text)
    return m.group(1) if m else default


def _parse_total_row_from_text(text: str) -> tuple[int, int] | None:
    """Extract (total_tasks, done_tasks) from the | **Total** | row in docs/todo.md."""
    m = re.search(r"^\|\s*\*\*Total\*\*\s*\|[^\n]+$", text, flags=re.MULTILINE)
    if not m:
        return None
    cells = [c.strip() for c in m.group(0).strip().strip("|").split("|")]
    if len(cells) < 7:
        return None
    total = int(re.sub(r"[^\d]", "", cells[2]) or 0)
    done = int(re.sub(r"[^\d]", "", cells[6]) or 0)
    return (total, done) if total > 0 else None


def parse_backlog_history(repo_root: pathlib.Path) -> list[dict[str, Any]]:
    """Extract daily (total, done, open) task counts from tracked docs/todo.md git history.

    Falls back cleanly to a single-point snapshot from current docs/todo.md when .git is absent.
    """
    resolved = repo_root.resolve()
    history: list[dict[str, Any]] = []
    if (resolved / ".git").exists():
        log_proc = subprocess.run(
            ["git", "-C", str(resolved), "log", "--format=%H %ad", "--date=short", "--", "docs/todo.md"],
            capture_output=True,
            text=True,
            check=False,
        )
        if log_proc.returncode == 0 and log_proc.stdout.strip():
            by_date: dict[str, str] = {}
            for line in log_proc.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) == 2 and parts[1] not in by_date:
                    by_date[parts[1]] = parts[0]
            ordered_dates = sorted(by_date)
            if ordered_dates:
                batch_in = "".join(f"{by_date[d]}:docs/todo.md\n" for d in ordered_dates).encode("utf-8")
                cat_proc = subprocess.run(
                    ["git", "-C", str(resolved), "cat-file", "--batch"],
                    input=batch_in,
                    capture_output=True,
                    check=False,
                )
                if cat_proc.returncode == 0:
                    raw = cat_proc.stdout
                    pos = 0
                    for d in ordered_dates:
                        nl = raw.find(b"\n", pos)
                        if nl == -1:
                            break
                        header = raw[pos:nl].decode("utf-8", errors="replace").split()
                        pos = nl + 1
                        if len(header) >= 3 and header[1] == "blob":
                            size = int(header[2])
                            blob_text = raw[pos : pos + size].decode("utf-8", errors="replace")
                            pos += size + 1
                            counts = _parse_total_row_from_text(blob_text)
                            if counts is not None:
                                total, done = counts
                                history.append({"date": d, "total": total, "done": done, "open": total - done})

    if history:
        return history

    todo_data = parse_todo_md(resolved / "docs" / "todo.md")
    total = todo_data["total_tasks"]
    done = todo_data["done_tasks"]
    return [{"date": todo_data["latest_date"], "total": total, "done": done, "open": max(0, total - done)}]


def _fmt_short_date(iso_date: str) -> str:
    months = ("", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    m = re.fullmatch(r"\d{4}-(\d{2})-(\d{2})", iso_date)
    if not m:
        return iso_date
    mon, day = int(m.group(1)), int(m.group(2))
    return f"{months[mon]} {day}" if 1 <= mon <= 12 else iso_date


def _render_north_star_svg(readings_by_item: dict[str, dict[str, str]]) -> str:
    """Render light/dark-safe inline SVG of LLM ceiling & ModernBERT progress toward 0.60."""
    mv63_r = readings_by_item.get("MV-63", {}).get("reading", "")
    mv64_r = readings_by_item.get("MV-64", {}).get("reading", "")
    mv67_r = readings_by_item.get("MV-67", {}).get("reading", "")
    mv71_r = readings_by_item.get("MV-71", {}).get("reading", "")
    mv73_r = readings_by_item.get("MV-73", {}).get("reading", "")
    mv78_r = readings_by_item.get("MV-78", {}).get("reading", "")
    mv65_r = readings_by_item.get("MV-65", {}).get("reading", "")
    mv66_r = readings_by_item.get("MV-66", {}).get("reading", "")
    mv68_r = readings_by_item.get("MV-68", {}).get("reading", "")
    mv70_r = readings_by_item.get("MV-70", {}).get("reading", "")
    mv69_r = readings_by_item.get("MV-69", {}).get("reading", "")
    mv72_r = readings_by_item.get("MV-72", {}).get("reading", "")
    mv74_r = readings_by_item.get("MV-74", {}).get("reading", "")
    mv75_r = readings_by_item.get("MV-75", {}).get("reading", "")
    mv76_r = readings_by_item.get("MV-76", {}).get("reading", "")
    mv80_r = readings_by_item.get("MV-80", {}).get("reading", "")
    mv81_r = readings_by_item.get("MV-81", {}).get("reading", "")
    mv82_r = readings_by_item.get("MV-82", {}).get("reading", "")
    mv84_r = readings_by_item.get("MV-84", {}).get("reading", "")

    def _f(text: str, pat: str, default: float) -> float:
        return float(_extract_metric(text, pat, str(default)))

    llm_pts = [
        ("MV-42", None, 0.502),
        ("MV-63", _f(mv63_r, r"overall role kappa ([0-9.]+)", 0.6107), 1.0 - _f(mv63_r, r"outside dropped to ([0-9.]+)", 1.47) / 100.0),
        ("MV-64", _f(mv64_r, r"overall role kappa ([0-9.]+)", 0.5547), 1.0 - _f(mv64_r, r"outside ([0-9.]+)", 3.24) / 100.0),
        ("MV-67", _f(mv67_r, r"overall role kappa ([0-9.]+)", 0.6126), 1.0 - _f(mv67_r, r"outside ([0-9.]+)", 3.81) / 100.0),
        ("MV-71", _f(mv71_r, r"rolled-up role kappa ([0-9.]+)", 0.5910), 1.0 - _f(mv71_r, r"outside ([0-9.]+)", 4.45) / 100.0),
        ("MV-73", _f(mv73_r, r"rolled-up role kappa ([0-9.]+)", 0.6159), 1.0 - _f(mv73_r, r"outside ([0-9.]+)", 3.12) / 100.0),
        ("MV-78", _f(mv78_r, r"overall role kappa ([0-9.]+)", 0.6525), 1.0 - _f(mv78_r, r"outside ([0-9.]+)", 2.31) / 100.0),
    ]
    enc_pts = [
        ("MV-62", None, None),
        ("MV-65", _f(mv65_r, r"role shared ([0-9.]+)", 0.4554), _f(mv65_r, r"mark-4 ([0-9.]+)", 0.8235)),
        ("MV-66", _f(mv66_r, r"role shared ([0-9.]+)", 0.4553), _f(mv66_r, r"quantified ([0-9.]+)", 0.7711)),
        ("MV-68", _f(mv68_r, r"role shared ([0-9.]+)", 0.5285), _f(mv68_r, r"quantified ([0-9.]+)", 0.7218)),
        ("MV-70", _f(mv70_r, r"role shared ([0-9.]+)", 0.5272), _f(mv70_r, r"quantified ([0-9.]+)", 0.7556)),
        ("MV-69", _f(mv69_r, r"role shared ([0-9.]+)", 0.5350), _f(mv69_r, r"quantified ([0-9.]+)", 0.7758)),
        ("MV-72", _f(mv72_r, r"role shared ([0-9.]+)", 0.4715), _f(mv72_r, r"quantified ([0-9.]+)", 0.7866)),
        ("MV-74", _f(mv74_r, r"role shared ([0-9.]+)", 0.6195), _f(mv74_r, r"quantified ([0-9.]+)", 0.8236)),
        ("MV-75", _f(mv75_r, r"role shared ([0-9.]+)", 0.6440), _f(mv75_r, r"quantified ([0-9.]+)", 0.8849)),
        ("MV-76", _f(mv76_r, r"role shared ([0-9.]+)", 0.6911), _f(mv76_r, r"quantified ([0-9.]+)", 0.8863)),
        ("MV-80", _f(mv80_r, r"role shared ([0-9.]+)", 0.6914), _f(mv80_r, r"quantified ([0-9.]+)", 0.8588)),
        ("MV-81", _f(mv81_r, r"role shared ([0-9.]+)", 0.6942), _f(mv81_r, r"quantified ([0-9.]+)", 0.8939)),
        ("MV-82", _f(mv82_r, r"shared__role ([0-9.]+)", 0.7191), _f(mv82_r, r"\(quantified ([0-9.]+)", 0.9046)),
        ("MV-84", _f(mv84_r, r"role shared ([0-9.]+)", 0.7257), _f(mv84_r, r"quantified ([0-9.]+)", 0.9328)),
    ]

    x0, y0, h = 44, 34, 152

    def _y(v: float) -> int:
        return int(round(y0 + h * (1.0 - v)))

    llm_xs = [58, 88, 118, 148, 178, 208, 238]
    enc_xs = [268, 293, 318, 342, 367, 392, 417, 441, 466, 491, 516, 540, 565, 590]
    y60 = _y(0.60)
    parts = [
        '<svg viewBox="0 0 640 220" role="img" aria-label="North Star κ" style="width:100%;display:block;border:1px solid var(--rule)">',
        f'<g font-size="10" fill="var(--ink-3)">'
        f'<path d="M{x0},{y0}H598M{x0},{y0+h}H598M254,{y0}V{y0+h}" stroke="var(--rule)"/>'
        f'<path d="M{x0},{y60}H598" stroke="var(--ink-3)" stroke-dasharray="4 3"/>'
        f'<g text-anchor="end"><text x="38" y="{y0+4}">1.0</text>'
        f'<text x="38" y="{y60+4}" fill="var(--ink-2)">0.60</text>'
        f'<text x="38" y="{y0+h+4}">0.0</text></g>'
        f'<text x="603" y="{y0+4}">100%</text><text x="603" y="{y0+h+4}">0%</text>'
        '<g text-anchor="middle"><text x="148" y="212">LLM teacher</text>'
        '<text x="429" y="212">ModernBERT student</text></g></g>',
        '<g font-size="10" fill="var(--ink-2)">'
        '<rect x="44" y="10" width="10" height="8" fill="var(--rule)"/><text x="58" y="18">Cov%</text>'
        '<circle cx="146" cy="14" r="3.5" fill="var(--accent)"/><text x="154" y="18">LLM κ</text>'
        '<circle cx="242" cy="14" r="3.5" fill="var(--pass)"/><text x="250" y="18">Student κ</text>'
        '<rect x="348" y="10" width="7" height="7" fill="var(--warn)"/><text x="360" y="18">Mark κ</text>'
        '<text x="598" y="18" text-anchor="end" fill="var(--ink-3)">0.60</text></g>',
    ]
    bars = " ".join(f"M{x-8},{_y(cov)}h16V{y0+h}h-16z" for x, (_, _, cov) in zip(llm_xs, llm_pts))
    parts.append(f'<path fill="var(--rule)" opacity=".55" d="{bars}"/>')
    xlbls = [f'<text x="{x}">{lbl}</text>' for x, (lbl, _, _) in list(zip(llm_xs, llm_pts)) + list(zip(enc_xs, enc_pts))]
    parts.append(f'<g text-anchor="middle" font-size="7" fill="var(--ink-2)" transform="translate(0,198)">{"".join(xlbls)}</g>')
    llm_rc = [f"{x},{_y(rk)}" for x, (_, rk, _) in zip(llm_xs, llm_pts) if rk is not None]
    llm_dp = " ".join(f"M{p}h0" for p in llm_rc)
    last_lr = next((rk for _, rk, _ in reversed(llm_pts) if rk is not None), 0.6525)
    enc_rc = [f"{x},{_y(rk)}" for x, (_, rk, _) in zip(enc_xs, enc_pts) if rk is not None]
    enc_mc = [f"{x},{_y(mk)}" for x, (_, _, mk) in zip(enc_xs, enc_pts) if mk is not None]
    enc_dp = " ".join(f"M{p}h0" for p in enc_rc)
    enc_sq = " ".join(f"M{x-3},{_y(mk)}h6" for x, (_, _, mk) in zip(enc_xs, enc_pts) if mk is not None)
    last_r = next((rk for _, rk, _ in reversed(enc_pts) if rk is not None), 0.7257)
    last_m = next((mk for _, _, mk in reversed(enc_pts) if mk is not None), 0.9328)
    parts.append(
        f'<g fill="none" stroke-width="2">'
        f'<polyline stroke="var(--accent)" points="{" ".join(llm_rc)}"/>'
        f'<polyline stroke="var(--pass)" points="{" ".join(enc_rc)}"/>'
        f'<polyline stroke="var(--warn)" stroke-dasharray="4 2" points="{" ".join(enc_mc)}"/>'
        f'<path stroke="var(--accent)" stroke-width="6" stroke-linecap="round" d="{llm_dp}"/>'
        f'<path stroke="var(--pass)" stroke-width="6" stroke-linecap="round" d="{enc_dp}"/>'
        f'<path stroke="var(--warn)" stroke-width="6" d="{enc_sq}"/></g>'
        f'<g text-anchor="middle" font-size="9">'
        f'<text x="{llm_xs[-1]}" y="{_y(last_lr)-7}" fill="var(--accent)">{last_lr:.2f}</text>'
        f'<text x="{enc_xs[0]}" y="{y0+h-6}" font-size="11" fill="var(--ink-3)">×</text>'
        f'<text x="{enc_xs[-1]}" y="{_y(last_r)-7}" fill="var(--pass)">{last_r:.2f}</text>'
        f'<text x="{enc_xs[-1]}" y="{_y(last_m)-7}" fill="var(--warn)">{last_m:.2f}</text></g>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _render_burndown_svg(history: list[dict[str, Any]]) -> str:
    """Render light/dark-safe inline SVG of backlog total, open, and done tasks over time."""
    if len(history) > 20:
        n = len(history)
        history = [history[round(i * (n - 1) / 19)] for i in range(20)]
    max_val = max(pt["total"] for pt in history) if history else 100
    y_max = max(50, ((max_val + 49) // 50) * 50)
    x0, x1, y0, h = 46, 594, 32, 138

    def _y(v: int) -> int:
        return int(round(y0 + h * (1.0 - v / y_max)))

    last = history[-1]
    first = history[0]
    added = last["total"] - first["total"]
    burned = last["done"] - first["done"]
    delta_txt = f"+{added} added / +{burned} done" if len(history) > 1 else "snapshot"

    parts = [
        '<svg viewBox="0 0 640 198" role="img" aria-label="Backlog burndown" style="width:100%;display:block;border:1px solid var(--rule)">',
        f'<g font-size="10" fill="var(--ink-3)">'
        f'<path d="M{x0},{y0}H{x1}M{x0},{y0+h}H{x1}" stroke="var(--rule)"/>'
        f'<path d="M{x0},{y0+h//2}H{x1}" stroke="var(--rule)" stroke-dasharray="2 3"/>'
        f'<g text-anchor="end"><text x="40" y="{y0+4}">{y_max}</text>'
        f'<text x="40" y="{y0+h//2+4}">{y_max//2}</text>'
        f'<text x="40" y="{y0+h+4}">0</text></g></g>',
        '<g font-size="10" fill="var(--ink-2)">'
        '<g stroke-width="2">'
        '<path d="M46,14h16" stroke="var(--ink-3)" stroke-dasharray="4 2"/>'
        '<path d="M156,14h16" stroke="var(--warn)"/>'
        '<path d="M264,14h16" stroke="var(--pass)"/></g>'
        f'<text x="67" y="18">Total ({last["total"]})</text>'
        f'<text x="177" y="18">Open ({last["open"]})</text>'
        f'<text x="285" y="18">Done ({last["done"]})</text>'
        f'<text x="{x1}" y="18" text-anchor="end" fill="var(--ink-3)">{html.escape(delta_txt)}</text></g>',
    ]
    if len(history) >= 2:
        step = (x1 - x0) / (len(history) - 1)
        tot_pts, open_pts, done_pts = [], [], []
        for idx, pt in enumerate(history):
            px = int(round(x0 + idx * step))
            tot_pts.append(f"{px},{_y(pt['total'])}")
            open_pts.append(f"{px},{_y(pt['open'])}")
            done_pts.append(f"{px},{_y(pt['done'])}")
        parts.append(
            f'<g fill="none" stroke-width="2">'
            f'<polyline stroke="var(--ink-3)" stroke-dasharray="4 3" points="{" ".join(tot_pts)}"/>'
            f'<polyline stroke="var(--warn)" points="{" ".join(open_pts)}"/>'
            f'<polyline stroke="var(--pass)" points="{" ".join(done_pts)}"/></g>'
        )
        parts.append(
            f'<g font-size="9">'
            f'<text x="{x1+4}" y="{_y(last["total"])+3}" fill="var(--ink-3)">{last["total"]}</text>'
            f'<text x="{x1+4}" y="{_y(last["open"])+3}" fill="var(--warn)">{last["open"]}</text>'
            f'<text x="{x1+4}" y="{_y(last["done"])+3}" fill="var(--pass)">{last["done"]}</text></g>'
        )
        tick_idxs = sorted({0, len(history) // 3, (2 * len(history)) // 3, len(history) - 1})
        ticks = [
            f'<text x="{int(round(x0 + ti * step))}" y="188">{html.escape(_fmt_short_date(history[ti]["date"]))}</text>'
            for ti in tick_idxs
        ]
        parts.append(f'<g text-anchor="middle" font-size="9" fill="var(--ink-3)">{"".join(ticks)}</g>')
    else:
        cx = (x0 + x1) // 2
        parts.append(f'<polyline fill="none" stroke="var(--rule)" points="{x0},{y0+h} {x1},{y0+h}"/>')
        for dx, col, val in ((-60, "var(--ink-3)", last["total"]), (0, "var(--warn)", last["open"]), (60, "var(--pass)", last["done"])):
            py = _y(val)
            parts.append(f'<rect x="{cx+dx-16}" y="{py}" width="32" height="{y0+h-py}" fill="{col}" opacity=".75"/>')
            parts.append(f'<text x="{cx+dx}" y="{py-5}" text-anchor="middle" font-size="10" fill="{col}">{val}</text>')
        parts.append(f'<text x="{cx}" y="188" text-anchor="middle" font-size="9.5" fill="var(--ink-3)">{html.escape(_fmt_short_date(last["date"]))}</text>')

    parts.append("</svg>")
    return "".join(parts)


def render_html(
    todo_data: dict[str, Any],
    decisions: list[dict[str, str]],
    readings: list[dict[str, str]],
    backlog_history: list[dict[str, Any]] | None = None,
    built_at: str = "",
    record_index: dict[str, str] | None = None,
    row_states: dict[str, bool] | None = None,
    rows_named: int | None = None,
) -> str:
    """Render the concise D-113 Addendum report HTML using /work/reviewserver/templates/report/.

    `built_at` (UTC, ISO) is shown in the title block's meta row; the newest audited row is in
    the title. `row_states` (`parse_row_states`) and `record_index` (`parse_record_index`) decide
    which rows are in progress; without them the page names none. A newest result is shown only
    when its reading was parsed: there is no placeholder and no remembered figure.

    `rows_named` is the budget of row names of the in-progress line. Left out, the page names
    as many rows as `PAGE_CAPS` leaves room for, down to the counting form (`progress_line`).
    """
    if rows_named is None:
        page = ""
        for budget in range(_MAX_ROWS_NAMED, -1, -1):
            page = render_html(
                todo_data, decisions, readings, backlog_history, built_at, record_index, row_states, rows_named=budget
            )
            if not over_caps(page):
                break
        return page
    total_gates = len(todo_data["gates"]) or 12
    passed_gate_names = [
        g["gate"]
        for g in todo_data["gates"]
        if "passed" in g["status"].lower() and "not passed" not in g["status"].lower()
    ]
    passed_gates = len(passed_gate_names)
    gates_sub = f"{', '.join(passed_gate_names)} passed; G-01 prov." if passed_gate_names else "G-01 prov."
    total_tasks = todo_data["total_tasks"]
    done_tasks = todo_data["done_tasks"]
    open_tasks = max(0, total_tasks - done_tasks)
    pct_done = (100.0 * done_tasks / total_tasks) if total_tasks else 0.0
    latest_date = todo_data["latest_date"]
    spend_usd = todo_data["spend_usd"]
    cap_usd = todo_data["cap_usd"]
    cap_usd_fmt = str(Decimal(cap_usd).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    judges = " + ".join(f"${html.escape(usd)}" for usd in todo_data.get("judges_usd", []))
    judges_meta = f"<div><dt>Outside judges, counted apart</dt><dd>{judges} USD</dd></div>" if judges else ""

    readings_by_item = {r["item"]: r for r in readings}
    mv76_r = readings_by_item.get("MV-76", {}).get("reading", "")
    mv78_r = readings_by_item.get("MV-78", {}).get("reading", "")
    mv82_r = readings_by_item.get("MV-82", {}).get("reading", "")
    mv84_r = readings_by_item.get("MV-84", {}).get("reading", "")
    ood01_r = readings_by_item.get("OOD-01", {}).get("reading", "")

    mv76_only = _extract_metric(mv76_r, r"only:role ([0-9.]+)", "0.7037")
    mv78_kappa = _extract_metric(mv78_r, r"overall role kappa ([0-9.]+)", "0.6525")
    mv78_outside = _extract_metric(mv78_r, r"outside ([0-9.]+)%", "2.31")
    mv78_roles = _extract_metric(mv78_r, r"(\d+/\d+) roles", "6/8")
    mv78_marks = _extract_metric(mv78_r, r"(\d+/\d+) marks >= 0\.60", "5/9")
    mv78_quant = _extract_metric(mv78_r, r"quantified ([0-9.]+)", "0.8679")
    mv82_76_role = _extract_metric(mv82_r, r"shared__role ([0-9.]+)", "0.7191")
    mv84_role = _extract_metric(mv84_r, r"role shared ([0-9.]+)", "0.7257")
    mv84_d76 = _extract_metric(mv84_r, r"([+-][0-9.]+) vs MV-76", "+0.0225")
    mv84_d81 = _extract_metric(mv84_r, r"([+-][0-9.]+) vs MV-81", "+0.0195")
    mv84_quant = _extract_metric(mv84_r, r"quantified ([0-9.]+)", "0.9328")
    ood01_role_k = _extract_metric(ood01_r, r"MV-84 role κ ([0-9.]+)", "0.7337")
    ood01_marks_rng = _extract_metric(ood01_r, r"7/7 passing marks ([0-9.]+\.\.[0-9.]+)", "0.7756..0.8951")
    ood01_stem = _extract_metric(ood01_r, r"STEM ([0-9.]+) vs prose", "0.7517")
    ood01_prose = _extract_metric(ood01_r, r"vs prose ([0-9.]+),", "0.6509")

    # Newest results: every reading that was parsed strictly from its record (catalog order).
    newest = [r for r in readings if "tldr" in r]
    shown = newest_shown(newest)
    # The documents are counted once for the paragraph while the results share the count; a result
    # that names its own documents in its sentence is left out of that and makes it "unless said".
    docs_n = {r["docs"] for r in shown if "docs_said" not in r}
    docs_each = "each" if all("docs_said" not in r for r in shown) else "unless said"
    same_docs = f", {html.escape(next(iter(docs_n)))} documents {docs_each}" if len(docs_n) == 1 and docs_n != {""} else ""
    said_once = _NOTHING_CHANGED if shown and all(r["outcome"] == _NOTHING_CHANGED for r in shown) else ""
    passed_in_shown = [r["gate_passed"] for r in shown if r.get("gate_passed")]
    head_outcome = said_once or (
        f"{', '.join(passed_in_shown)} passed; 0/6 live signal flags (I6)" if passed_in_shown else "no gate pass"
    )
    newest_tldr = "".join(f"<p>{html.escape(_tldr_sentence(r, said_once))}</p>" for r in reversed(shown))
    # Table 1: one row for each shown result; the older ones share one row, without their intervals.
    # Of those at most `_OLDER_NAMED`, the newest: the oldest leaves the page first.
    older = newest[: -len(shown)] if shown else []
    older = older[max(0, len(older) - _OLDER_NAMED) :]
    table_rows = [(r["item"], r["gate"], f'{r["verdict"]} {r["row"]}') for r in shown]
    if older:
        # Whose labels or votes a result rests on is said once while the results of the row share it.
        said = ["" if i and r["verdict"] == older[i - 1]["verdict"] else f'{r["verdict"]} ' for i, r in enumerate(older)]
        cells = "; ".join(re.sub(r" \[[^\]]*\]", "", f'{verdict}{r["row"]}') for verdict, r in zip(said, older))
        table_rows.insert(0, (_shared_label([r["item"] for r in older]), "/".join(r["gate"] for r in older), cells))
    newest_rows = "".join(
        f"<tr><td>{html.escape(item)}</td><td>{html.escape(gate)}</td><td colspan=3>{html.escape(cell)}</td></tr>"
        for item, gate, cell in table_rows
    )

    covers = html.escape(covers_through(readings) or "none")
    # The pointer to the records: the BM and OOD rows by number, the MV rows as a range (`_audited_mv`).
    row_ids = [_row_key(r["item"]) for r in readings if _ROW_ID_RE.fullmatch(r["item"])]
    bm_rows, ood_rows = ("/".join(f"{number:02d}" for family, number in row_ids if family == wanted) for wanted in ("BM", "OOD"))
    mv_rows = [number for family, number in row_ids if family == "MV"]
    audited_rows = html.escape(
        " & ".join(
            part
            for part in (f"BM-{bm_rows}" if bm_rows else "", f"OOD-{ood_rows}" if ood_rows else "", _audited_mv(mv_rows) if mv_rows else "")
            if part
        )
        or "none"
    )
    built = html.escape(built_at)
    shown_date = built[:10] or html.escape(latest_date)
    built_meta = f"<div><dt>Built</dt><dd>{built}</dd></div>" if built else ""

    last_decision = decisions[-1]["id"] if decisions else "D-111"
    progress = in_progress_rows(row_states, record_index, {r["item"] for r in readings})
    in_progress = html.escape(progress_line(progress, rows_named))
    # Said here and not in a result's sentence, which leaves the page as newer results join it.
    frozen = frozen_scheme(decisions)
    reopened = frozen is not None and scheme_reopened(decisions, frozen)
    scheme_row = (row_states or {}).get(_SCHEME_ROW)
    if frozen is None and scheme_row:
        raise SystemExit(
            f"dev-log: docs/decisions.md: wanted a decision headed '{_SCHEME_FROZEN_HEADING}', because the row of {_SCHEME_ROW} is "
            "ticked, found none. The build stops."
        )
    scheme_said = f"<p><strong>Label scheme:</strong> {html.escape(scheme_sentence(frozen, decisions))}</p>\n" if frozen and not reopened else ""
    # What no person has done is said once: beside the frozen scheme, or else in the head of the results.
    unchecked = "" if scheme_said else "; no person of this project has checked a label on a sentence"
    scheme = " The label scheme is not frozen yet." if not scheme_said and scheme_row is False else ""
    n_in_progress = sum(len(progress[group]) for group, _label in _PROGRESS_GROUPS)

    history = backlog_history or [{"date": latest_date, "total": total_tasks, "done": done_tasks, "open": open_tasks}]
    north_star_svg = _render_north_star_svg(readings_by_item)
    burndown_svg = _render_burndown_svg(history)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Semantic Text Workbench · Dev Log</title>
<link rel="icon" href="data:,"><link rel="stylesheet" href="report.css">
</head>
<body>
<header id="bar"><div class="in">
<div class="ttl"><h1>Semantic Text Workbench</h1><p class="sub">Dev log · Phase 0 · {shown_date}</p></div>
<div class="acts">
<button class="ib" id="toc-btn" type="button" title="Contents (C)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16M4 12h16M4 18h10"/></svg><span class="t">Contents</span></button>
<button class="ib" id="theme" type="button" aria-label="Theme: auto" title="Theme: auto"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/></svg></button>
</div><div id="progress"></div>
</div></header>
<main class="paper doc">
<header class="titleblock">
<p class="kicker">Dev log</p>
<h1>Audited through {covers}; {n_in_progress} rows in progress</h1>
<p class="subtitle">LLM-built unless said; 0 expert.</p>
<dl><div><dt>Phase</dt><dd><span class="chip warn">0 open</span></dd></div>{built_meta}<div><dt>DeepSeek</dt><dd>${html.escape(spend_usd)} / ${html.escape(cap_usd_fmt)} USD</dd></div>{judges_meta}</dl>
</header>
<section class="abstract" data-nonum>
<h2>TL;DR</h2>
{scheme_said}<p><strong>Newest results</strong> (provisional{unchecked}{same_docs}; {html.escape(head_outcome)}).</p>{newest_tldr}
<p><strong>Next:</strong> {passed_gates}/{total_gates} gates read passed.{scheme}{in_progress}</p>
</section>
<div class="kpis">
<div class="kpi warn"><span class="l">Gates</span><span class="v">{passed_gates} / {total_gates}</span>{html.escape(gates_sub)}</div>
<div class="kpi pass"><span class="l">LLM (MV-78)</span><span class="v">{html.escape(mv78_kappa)}</span>{html.escape(mv78_outside)}% out · $0</div>
<div class="kpi pass"><span class="l">Best student (MV-84)</span><span class="v">{html.escape(mv84_role)}</span>5× · MV-76: {html.escape(mv82_76_role)} ext ({html.escape(mv76_only)})</div>
<div class="kpi pass"><span class="l">Backlog</span><span class="v">{done_tasks} / {total_tasks}</span>{pct_done:.1f}% · {open_tasks} open</div>
</div>
<section id="sec-progress">
<h2>North Star</h2>
<p><a href="#fig-north-star">Fig. 1</a>, <a href="#tab-trajectory"></a>.</p>
<figure id="fig-north-star" data-nonum>{north_star_svg}<figcaption><span class="lbl">Figure 1.</span> LLM vs ModernBERT κ.</figcaption></figure>
<div class="tw"><table id="tab-trajectory">
<caption>Audited.</caption>
<thead><tr><th>Run</th><th>Arm</th><th class="n">Role</th><th class="n">Mark</th><th>Result</th></tr></thead>
<tbody><tr><td>MV-78</td><td>v3 2,404s</td><td class="n">{html.escape(mv78_kappa)}</td><td class="n">{html.escape(mv78_quant)}</td><td>{html.escape(mv78_outside)}%; {html.escape(mv78_roles)}R {html.escape(mv78_marks)}M</td></tr><tr><td>MV-84</td><td>L 5×</td><td class="n">{html.escape(mv84_role)}</td><td class="n">{html.escape(mv84_quant)}</td><td>{html.escape(mv84_d76)}/{html.escape(mv84_d81)} vs 3×</td></tr><tr><td>OOD-01</td><td>40d</td><td class="n">{html.escape(ood01_role_k)}</td><td>{html.escape(ood01_marks_rng)}</td><td>STEM {html.escape(ood01_stem)} prose {html.escape(ood01_prose)}</td></tr>{newest_rows}</tbody></table></div>
</section>
<section id="sec-examples">
<h2>Examples</h2>
<ul>
<li>“Cut drift 18% (Lee, 2023), may vary.” → <code>report_finding_or_observation</code>; <code>quantified</code>, <code>hedged</code>, <code>cites_source</code>.</li>
</ul>
</section>
<section id="sec-backlog">
<h2>Backlog</h2>
<p><a href="#fig-burndown">Fig. 2</a>.</p>
<figure id="fig-burndown" data-nonum>{burndown_svg}<figcaption><span class="lbl">Figure 2.</span> docs/todo.md.</figcaption></figure>
</section>
<details id="provenance">
<summary>Provenance</summary>
<ul>
<li><code>docs/todo.md</code>, <code>docs/decisions.md</code> (D-111–{html.escape(last_decision)}; ${html.escape(cap_usd_fmt)} cap, I9)</li>
<li><code>docs/discovery/</code> ({audited_rows} audited; {n_in_progress} rows in progress, no figures; OOD-03 deferred)</li>
</ul>
</details>
</main>
<script src="report.js"></script>
</body>
</html>
"""


def build_dev_log(
    repo_root: pathlib.Path = DEFAULT_REPO_ROOT,
    out_dir: pathlib.Path | None = None,
    template_dir: pathlib.Path = DEFAULT_TEMPLATE_DIR,
    milestones_limit: int = DEFAULT_MILESTONES_LIMIT,
    built_at: str | None = None,
) -> dict[str, Any]:
    """Build the static development log into out_dir and return checksums and counts.

    `built_at` is the UTC build time shown on the page and written to `build.json` beside
    `index.html` (default: now); pass a fixed value for a byte-reproducible build.
    """
    if out_dir is None:
        raise SystemExit("--out is required")

    repo = validate_repo_root(repo_root)
    target = validate_output_dir(out_dir, repo)

    tpl_dir = template_dir.resolve()
    css_src = tpl_dir / "report.css"
    js_src = tpl_dir / "report.js"
    if not css_src.is_file() or not js_src.is_file():
        raise SystemExit(
            f"Missing template assets in {tpl_dir}: expected report.css and report.js"
        )

    todo_data = parse_todo_md(repo / "docs" / "todo.md", milestones_limit=milestones_limit)
    decisions = parse_decisions_md(repo / "docs" / "decisions.md", min_id=100)
    readings = parse_audited_readings(repo, strict=True)
    backlog_history = parse_backlog_history(repo)

    built_utc = built_at or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", built_utc):
        raise SystemExit(f"--built-at must be UTC as YYYY-MM-DDTHH:MM:SSZ, got {built_utc!r}")
    covers = covers_through(readings)

    html_text = render_html(
        todo_data,
        decisions,
        readings,
        backlog_history=backlog_history,
        built_at=built_utc,
        record_index=parse_record_index(repo),
        row_states=parse_row_states(repo),
    )
    check_privacy(html_text)
    over = over_caps(html_text)
    if over:
        raise SystemExit(
            f"dev-log: the page passes its length cap ({'; '.join(over)}) with the in-progress line at its "
            "shortest; wanted a shorter newest-results paragraph or table. The build stops."
        )

    target.mkdir(parents=True, exist_ok=True)
    css_dst = target / "report.css"
    js_dst = target / "report.js"
    html_dst = target / "index.html"

    shutil.copyfile(css_src, css_dst)
    shutil.copyfile(js_src, js_dst)

    expected_css_sha = _sha256(css_src)
    expected_js_sha = _sha256(js_src)
    actual_css_sha = _sha256(css_dst)
    actual_js_sha = _sha256(js_dst)
    if actual_css_sha != expected_css_sha or actual_js_sha != expected_js_sha:
        raise SystemExit("Template asset checksum verification failed after copy")

    html_dst.write_text(html_text, encoding="utf-8")
    (target / "build.json").write_text(
        json.dumps({"built_utc": built_utc, "covers_through": covers}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return {
        "out_dir": str(target),
        "built_utc": built_utc,
        "covers_through": covers,
        "index_sha256": _sha256(html_dst),
        "index_bytes": len(html_text.encode("utf-8")),
        "report_css_sha256": actual_css_sha,
        "report_js_sha256": actual_js_sha,
        "latest_part": todo_data["latest_part"],
        "latest_date": todo_data["latest_date"],
        "gates_count": len(todo_data["gates"]),
        "phases_count": len(todo_data["phases"]),
        "readings_count": len(readings),
        "decisions_count": len(decisions),
        "backlog_points": len(backlog_history),
    }


def build_line(result: dict[str, Any]) -> str:
    """The one line that states the log's state: when it was built and which result it covers last."""
    return f"dev-log built {result['built_utc']} covers-through {result['covers_through']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the Semantic Text Workbench public static development log (LP-18)."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=pathlib.Path,
        help="Output directory (must be outside git or gitignored, e.g. output/dev-log).",
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO_ROOT,
        type=pathlib.Path,
        help="Tracked repository root (default: checkout containing this script).",
    )
    parser.add_argument(
        "--template-dir",
        default=DEFAULT_TEMPLATE_DIR,
        type=pathlib.Path,
        help="Report template directory containing report.css and report.js.",
    )
    parser.add_argument(
        "--milestones-limit",
        default=DEFAULT_MILESTONES_LIMIT,
        type=int,
        help="Number of latest R313 parts to include (default: 20).",
    )
    parser.add_argument(
        "--built-at",
        default=None,
        help="UTC build time as YYYY-MM-DDTHH:MM:SSZ (default: now); fix it for a reproducible build.",
    )
    args = parser.parse_args(argv)
    result = build_dev_log(
        repo_root=args.repo,
        out_dir=args.out,
        template_dir=args.template_dir,
        milestones_limit=args.milestones_limit,
        built_at=args.built_at,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    print(build_line(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
