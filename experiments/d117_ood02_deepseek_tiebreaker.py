"""OOD-02 (D-117 Track 1): Blinded Cloud DeepSeek 3rd-Judge Tie-Breaker on Public OOD-01 Disagreements.

Caller: CLI (`python3 -m experiments.d117_ood02_deepseek_tiebreaker <subcommand>`); unwired by design.
Implements D-117, D-034, D-094, D-069, D-081, and Invariant I9 strictly on verified public OOD-01
documents under `/work/embed-write/output/public-ood-eval/` (ZERO access to private `input/` or
`output/moves/`). Step 1 (`freeze`, `verify-freeze`) performs ZERO live DeepSeek chat API calls,
$0.00 USD spend, and hashes ONLY raw bytes of pinned OOD-01 files without parsing labels or tables.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import numpy as np

from service.network_guard import NetworkPolicy, check_url


# --- Identity & Paths -----------------------------------------------------------------------------

ROW = "OOD-02"
DECISION = "D-117"
GATE = "d117_ood02_deepseek_tiebreaker"
VERSION = "d117-ood02-deepseek-tiebreaker-v1"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OOD_DIR = Path("/work/embed-write/output/public-ood-eval")
DEFAULT_OUT = Path("/work/embed-write/output/public-ood-tiebreaker")
DEFAULT_RECORD = REPO_ROOT / "experiments" / "preregistration" / "d117_ood02_deepseek_tiebreaker.json"
DEFAULT_ADVISORY = REPO_ROOT / "docs" / "discovery" / "d117-carbon-rubric-advisory-r313.md"
DEFAULT_ENV_FILE = REPO_ROOT / ".env"

FORBIDDEN_PRIVATE_ROOTS = (
    Path("/work/embed-write/input"),
    Path("/work/embed-write/output/moves"),
    Path("/work/embed-write/output/epistemic-dims"),
    Path("/work/embed-write/output/epistemic-corpus-v3"),
)

APPROVED_LICENSES = frozenset({
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC0-1.0",
    "PUBLIC-DOMAIN-GUTENBERG",
    "CC BY 4.0",
    "CC BY-SA 4.0",
    "Public Domain (Project Gutenberg)",
})

PINNED_OOD01_FILES = (
    "manifest.json",
    "sections.jsonl",
    "labels_A.jsonl",
    "labels_B.jsonl",
    "table_compat.jsonl",
    "results.json",
)

DISCLAIMER = (
    "Strictly LLM-built / provisional blinded cloud DeepSeek 3rd-judge tie-breaker on public OOD-01 "
    "disagreements (D-117, D-116, D-110, D-034, D-094, Invariant I9). Uses exclusively verified "
    "permissive-license arXiv papers and US public-domain Project Gutenberg non-fiction prose from "
    "output/public-ood-eval/; private corpus (input/ and output/moves/) is strictly untouched and "
    "never read or transmitted. NOT a gate pass, NOT MV-46 final operator-edited scheme, carries zero "
    "expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46."
)

# --- Inventory & Seeds ----------------------------------------------------------------------------

ROLE_CLASSES = (
    "propose_or_recommend",
    "state_limitation_or_caveat",
    "compare_or_contrast",
    "define_or_classify",
    "describe_method_or_procedure",
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "provide_background_or_context",
    "other",
)
CORE_ROLES_1_4 = frozenset(ROLE_CLASSES[:4])
TOP3_ASYMMETRIC_PAIRS = frozenset({
    ("provide_background_or_context", "describe_method_or_procedure"),
    ("provide_background_or_context", "report_finding_or_observation"),
    ("explain_mechanism_or_cause", "report_finding_or_observation"),
})
TOP3_SYMMETRIC_PAIRS = frozenset(
    TOP3_ASYMMETRIC_PAIRS | {(b, a) for a, b in TOP3_ASYMMETRIC_PAIRS}
)

D112_V3_MARKS = (
    "hedged",
    "boosted",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "scope_or_limitation",
    "causal_or_explanatory",
    "signposting_or_metadiscourse",
)

ROLE_BOUNDARY_RULES = frozenset({
    "limitation_priority",
    "own_present_method",
    "external_lit_to_bg",
    "signpost_override_finding",
    "content_free_signpost_bg",
    "input_output_finding",
    "mediating_mechanism",
    "core_role_1_3_4",
    "non_prose_other",
})

EC_RULES = frozenset({
    "explicit_epistemic_booster",
    "deontic_or_constraint_must",
    "evaluative_merit_or_importance",
    "magnitude_or_stat_sig",
    "plain_declarative_or_routine_proof",
    "visual_or_manner_clearly",
    "concessive_negated_or_attributed",
})

LIM_RULES = frozenset({
    "own_defect_or_breakdown",
    "explicit_claim_scope_bound",
    "both_defect_and_scope",
    "prior_work_critique_excluded",
    "solved_or_neutral_error_var_excluded",
    "routine_param_or_assumption_excluded",
    "none",
})
LIM_NEGATIVE_RULES = frozenset({
    "prior_work_critique_excluded",
    "solved_or_neutral_error_var_excluded",
    "routine_param_or_assumption_excluded",
    "none",
})

DRAW_SEED = 117001
BATCH_SHUFFLE_SEED = 117002
RELABEL_SEED = 117003
BOOT_SEED = 117100
BOOT_DRAWS = 2000

TARGET_AGREED_ROLE_CONTROLS = 349
TARGET_SCOPE_ROLE_LIM_BOTH_NO = 42
TARGET_SCOPE_RANDOM_BOTH_NO = 20
TARGET_EC_EVALUATIVE_NEG = 64
TARGET_EC_LEXICAL_TRAP_NEG = 32
TARGET_EC_PLAIN_NEG = 32
TARGET_RELABEL_ROLES = 150
TARGET_RELABEL_MARKS = 50

EC_LEXICAL_TRAP_RE = re.compile(
    r"\b(must|clearly|prove|proves|proved|strictly|certainly)\b",
    re.IGNORECASE,
)

# --- DeepSeek API & D-094 Live-Verified Pricing (2026-12-17) -------------------------------------

DEEPSEEK_API_HOST = "api.deepseek.com"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_PRIMARY_MODEL = "deepseek-v4-pro"
DEEPSEEK_FALLBACK_MODEL = "deepseek-flash"
DEEPSEEK_TEMPERATURE = 0.0
DEEPSEEK_RESPONSE_FORMAT = {"type": "json_object"}
DEEPSEEK_EXTRA_BODY = {"thinking": {"type": "disabled"}}
MAX_TARGETS_PER_REQUEST = 8
MAX_OUTPUT_TOKENS = 1200
MAX_PARSE_ATTEMPTS = 3
FALLBACK_TOKENS_PER_BYTE = 0.60

PRIOR_PROJECT_SPEND_USD = 1.54
CUMULATIVE_HARD_CEILING_USD = 48.00  # $50.00 cap minus $2.00 D-094 safety buffer
RUN_CAP_MULTIPLIER = 1.5

D094_PRICING_VERIFIED_DATE = "2026-12-17"
D094_PRICING_SOURCE = "https://api-docs.deepseek.com/quick_start/pricing + GET https://api.deepseek.com/models"
D094_LIVE_PRICING_VERIFIED = True

D094_MODEL_PRICING = {
    "deepseek-v4-pro": {
        "model_version": "DeepSeek-V4-Pro-0813",
        "peak_input_miss_per_1m_usd": 1.32,
        "peak_input_hit_per_1m_usd": 0.044,
        "peak_output_per_1m_usd": 3.96,
        "offpeak_input_miss_per_1m_usd": 0.66,
        "offpeak_input_hit_per_1m_usd": 0.022,
        "offpeak_output_per_1m_usd": 1.98,
        "concurrency_limit": 5,
        "track1_expected_batches": 656,
        "track1_expected_input_tokens": 2_000_000,
        "track1_expected_output_tokens": 200_000,
        "track1_frozen_estimate_usd": 4.00,
        "track1_run_cap_usd": 6.00,
    },
    "deepseek-flash": {
        "model_version": "DeepSeek-V4.1-Flash-1214",
        "peak_input_miss_per_1m_usd": 0.30,
        "peak_input_hit_per_1m_usd": 0.006,
        "peak_output_per_1m_usd": 1.20,
        "offpeak_input_miss_per_1m_usd": 0.15,
        "offpeak_input_hit_per_1m_usd": 0.003,
        "offpeak_output_per_1m_usd": 0.60,
        "concurrency_limit": 2500,
        "track1_expected_batches": 656,
        "track1_expected_input_tokens": 2_000_000,
        "track1_expected_output_tokens": 200_000,
        "track1_frozen_estimate_usd": 1.00,
        "track1_run_cap_usd": 1.50,
    },
}

# --- Verbatim Prompts from docs/discovery/d117-carbon-rubric-advisory-r313.md §2 ------------------

ROLE_SYSTEM_PROMPT = """You are an expert rhetorical discourse adjudicator labelling single sentences from public academic papers and non-fiction prose in strict JSON format.
Assign each target sentence in `targets` (using `section_context` only to resolve pronouns, tense, and what belongs to the present work vs. external prior work) to EXACTLY ONE `primary_role` from this 9-label enum:
1. "propose_or_recommend": Explicitly prescribes, advises, or proposes a concrete action, policy, design choice, parameter setting, or direction for future work ("should", "ought to", "we recommend", "future studies should test").
2. "state_limitation_or_caveat": LIMITATION-PRIORITY RULE (overrides roles 5-8): Primary rhetorical purpose is to state a constraint, methodological weakness, missing data, unmeasured confounder, failure mode, model breakdown, or applicability caveat/scope restriction of the analysis, system, or claim — even if a cause or background factor is mentioned.
3. "compare_or_contrast": Primary purpose is placing two or more explicitly named methods, groups, conditions, time periods, baselines, or prior claims side by side in similarity, relative magnitude, or contradiction.
4. "define_or_classify": Formally defines what a term, symbol, variable, or metric means ("is defined as", "denotes", "refers to") OR partitions a domain into named taxonomic categories/tiers — without asserting a causal mechanism.
5. "describe_method_or_procedure": Describes concrete investigative actions, experimental/audit setup, sampling, filtering, OR timeless present-tense model architecture, loss/objective equations, estimator specifications, algorithmic steps, or adopted cited protocols ("Following X (2020), features are normalized...") EXECUTED OR FORMULATED IN THE PRESENT WORK. (External prior-study protocols recounted solely as literature review without execution in the present work -> "provide_background_or_context".)
6. "report_finding_or_observation": Reports empirical measurements, ablation/treatment outcomes, statistical estimates, derived analytical/theoretical results (theorems, bounds, propositions established in the present work), or direct archival/case observations OF THE PRESENT WORK.
   - SIGNPOST-OVERRIDE RULE: If a sentence cites a figure/table/section while stating an actual outcome ("As shown in Table 2, error fell 14%"), choose "report_finding_or_observation" (NOT "provide_background_or_context").
   - EXTERNAL-LITERATURE EXCLUSION: Empirical findings of external cited authors ("Lee et al. (2021) found a 14% drop") without side-by-side comparison to present results belong to "provide_background_or_context" (NOT "report_finding_or_observation").
   - INPUT-OUTPUT vs MECHANISM RULE: Reporting THAT a measured outcome changed when an input/parameter/covariate varied ("Increasing batch size reduced runtime by 38%", "This peak indicates the film is crystalline") without explaining the mediating mechanism belongs to "report_finding_or_observation" (NOT "explain_mechanism_or_cause").
7. "explain_mechanism_or_cause": Explicitly explains WHY an outcome occurs or HOW a mediating physical, algorithmic, institutional, or structural process/force X generates or governs Y ("...because grain-boundary coalescence eliminates traps"). Requires an explicit generative/mediating causal link, NOT a bare treatment-outcome measurement and NOT a study limitation.
8. "provide_background_or_context": Apply ONLY after checking roles 1-7. Strictly reserved for: (a) external prior-literature findings or external prior-study methods not executed here, (b) standing regulations/standards, historical backdrop, or general world knowledge established OUTSIDE the present investigation, or (c) content-free document signposting announcing what topic a section/table covers without stating a substantive result, method step, or mechanism ("Section 4 examines latency").
9. "other": ONLY for non-prose fragments, bare headings, standalone captions, or raw equations performing none of roles 1-8. Never use "other" for a coherent prose sentence.

Output ONLY a valid json object matching this exact schema (no markdown fences, no extra keys):
{
  "decisions": [
    {
      "sent_id": "<exact sent_id from input>",
      "boundary_rule_applied": "limitation_priority" | "own_present_method" | "external_lit_to_bg" | "signpost_override_finding" | "content_free_signpost_bg" | "input_output_finding" | "mediating_mechanism" | "core_role_1_3_4" | "non_prose_other",
      "primary_role": "<one of the 9 enum strings>",
      "secondary_plausible_role": "<one of the 9 enum strings or null>",
      "ambiguous_boundary": true | false
    }
  ]
}"""

MARK_SYSTEM_PROMPT = """You are an expert epistemic and discourse adjudicator evaluating sentences from public academic papers and non-fiction prose in strict json format.
For each target sentence in `targets` (using `section_context` only to resolve coreference and authorial stance), evaluate THREE independent binary ("yes" | "no") fields. When in doubt on any field, mark "no".

FIELD 1 — `epistemic_certainty`:
Mark "yes" ONLY when the sentence contains an explicit lexical amplifier of the AUTHOR'S OWN truth-conviction or conclusive evidential certainty ("conclusively", "undoubtedly", "unmistakably", "indisputably", "irrefutably", "beyond doubt", "without doubt", "definitively", "strongly confirms", or evidential "clearly demonstrates/establishes/confirms/proves") raising truth-commitment strictly above a plain unhedged declarative.
HARD EXCLUSIONS (ALL force `epistemic_certainty`: "no"):
- `deontic_or_constraint_must`: Any bare "must", "shall", "is required to", or mathematical constraint ("the weights must sum to 1").
- `evaluative_merit_or_importance`: Quality/value/importance words ("highly effective", "crucial", "critical", "essential", "compelling", "robust", "superior", "remarkable").
- `magnitude_or_stat_sig`: Quantitative degree adverbs ("sharply", "dramatically", "substantially", "markedly") or statistical/mathematical terms ("statistically significant", "p < 0.001", "strictly convex", "positive definite").
- `plain_declarative_or_routine_proof`: Unhedged factual assertions ("output rose 18%") or routine theorem/proof verbs without an emphatic booster ("Theorem 3 proves that...").
- `visual_or_manner_clearly`: "clearly" modifying visual legibility or exposition ("clearly visible in Figure 2", "defined clearly").
- `concessive_negated_or_attributed`: Concessive pivots ("Certainly/Of course X, yet/but/however Y"), negated boosters ("does not conclusively prove"), or third-party attributed certainty not endorsed by the author.

FIELD 2 — `flags_limitation` (diagnostic sub-tag 1 for `scope_or_limitation`):
Mark "yes" ONLY when the sentence explicitly flags an unresolved methodological weakness, missing/corrupted data, unmeasured confounder, bias/error source limiting validity, or failure/breakdown OF THE PRESENT WORK'S CLAIM, METHOD, DATASET, OR ANALYZED SYSTEM.
HARD EXCLUSIONS (force `flags_limitation`: "no"):
- Critiques of external prior literature/baselines used solely to motivate the paper ("Existing heuristics suffer from high variance").
- Solved/prevented problems ("Gradient clipping prevents divergence").
- Neutral domain error/loss/noise variables or failure-rate measurements ("We minimize L2 error", "Outage rates fell 12%").
- Defect-free domain/parameter specifications or cost exclusions.

FIELD 3 — `scope_bounded` (diagnostic sub-tag 2 for `scope_or_limitation`):
Mark "yes" ONLY when the sentence explicitly restricts or bounds the validity/generalizability domain or excluded coverage of a claim, estimate, or model ("applies only to", "cannot be generalized beyond", "excludes decommissioning costs", "valid strictly within Re < 2,000").
HARD EXCLUSIONS (force `scope_bounded`: "no"):
- Routine experimental/simulation setup parameters ("annealed at 500 C for 4 h", "5-fold CV").
- Formal theorem assumptions or ordinary domain definitions that do not warn against extrapolation ("Let X be a compact metric space").
- Normal operational/control conditionals ("when voltage drops below 0.9 pu, the relay trips") or epistemic hedges ("may", "might").

Output ONLY a valid json object matching this exact schema (no markdown fences, no extra keys):
{
  "decisions": [
    {
      "sent_id": "<exact sent_id from input>",
      "epistemic_certainty": "yes" | "no",
      "ec_rule": "explicit_epistemic_booster" | "deontic_or_constraint_must" | "evaluative_merit_or_importance" | "magnitude_or_stat_sig" | "plain_declarative_or_routine_proof" | "visual_or_manner_clearly" | "concessive_negated_or_attributed",
      "flags_limitation": "yes" | "no",
      "scope_bounded": "yes" | "no",
      "lim_rule": "own_defect_or_breakdown" | "explicit_claim_scope_bound" | "both_defect_and_scope" | "prior_work_critique_excluded" | "solved_or_neutral_error_var_excluded" | "routine_param_or_assumption_excluded" | "none"
    }
  ]
}"""

# --- Synthetic Smoke Suites (100% synthetic from d117-carbon-rubric-advisory-r313.md §1) ----------

SYNTHETIC_ROLE_SMOKE = (
    ("smoke_role_p1_1", "As shown in Figure 4, test perplexity plateaus once the context window exceeds 4,096 tokens.", "report_finding_or_observation"),
    ("smoke_role_p1_2", "Earlier longitudinal audits by Mercer and Sato (2020) recorded a 22% attrition rate among rural clinics.", "provide_background_or_context"),
    ("smoke_role_p1_3", "Proposition 2 establishes that the regularized estimator achieves minimax squared error of order n^{-2/3} over Sobolev balls.", "report_finding_or_observation"),
    ("smoke_role_p2_1", "The encoder maps each input patch to a 512-dimensional vector via three depthwise-separable convolutional blocks.", "describe_method_or_procedure"),
    ("smoke_role_p2_2", "Following the variance-stabilizing protocol of Anscombe (1948), raw photon counts are square-root transformed prior to ridge regression.", "describe_method_or_procedure"),
    ("smoke_role_p2_3", "In their 2017 benchmark, Delacroix et al. collected tri-axial vibration traces from fourteen wind-tunnel airfoils at Mach 0.4.", "provide_background_or_context"),
    ("smoke_role_p3_1", "Increasing annealing temperature from 450 C to 600 C reduced sheet resistivity by 31% across all twelve wafers.", "report_finding_or_observation"),
    ("smoke_role_p3_2", "Sheet resistivity drops above 550 C because grain-boundary coalescence eliminates carrier-scattering traps along the film interface.", "explain_mechanism_or_cause"),
    ("smoke_role_p3_3", "The absence of a secondary endothermic peak at 320 C indicates that residual solvent fully evaporated during vacuum drying.", "report_finding_or_observation"),
)
SYNTHETIC_ROLE_EXPECTED = {sid: role for sid, _, role in SYNTHETIC_ROLE_SMOKE}

SYNTHETIC_MARK_SMOKE = (
    ("smoke_ec_pos_1", "Independent multi-site replication conclusively demonstrates that trace sulfur poisoning causes the early catalyst deactivation.", "yes"),
    ("smoke_ec_pos_2", "These mass-balance residuals unmistakably confirm that subsurface leakage occurs along the northern fault boundary.", "yes"),
    ("smoke_ec_pos_3", "Beyond doubt, the archival tax rolls establish that smallholder tenure declined before the tariff reform took effect.", "yes"),
    ("smoke_ec_pos_4", "The zero-noise extrapolation trials clearly establish that phase decoherence—not gate calibration drift—governs the error floor.", "yes"),
    ("smoke_ec_pos_5", "Taken together, the three ablation suites irrefutably rule out the linear-mixing hypothesis while providing a robust diagnostic baseline.", "yes"),
    ("smoke_ec_neg_1", "To preserve asymptotic consistency, the regularization weight must decay strictly faster than the inverse square root of sample size.", "no"),
    ("smoke_ec_neg_2", "Adaptive block-sparse attention provides a highly effective and compelling architecture for long-horizon sequence modeling.", "no"),
    ("smoke_ec_neg_3", "Theorem 4 proves that the projected subgradient iterates converge to a unique saddle point on any compact convex domain.", "no"),
    ("smoke_ec_neg_4", "The lamellar twin boundaries are clearly resolved in the dark-field micrograph of Figure 3, where dislocation density drops sharply.", "no"),
    ("smoke_ec_neg_5", "It is certainly true that mercantile guilds stabilized urban grain reserves in mild winters, yet their monopoly tariffs worsened famine mortality during multi-year droughts.", "no"),
)
SYNTHETIC_MARK_EXPECTED = {sid: label for sid, _, label in SYNTHETIC_MARK_SMOKE}

# --- Strict Blinding Regex & Helpers --------------------------------------------------------------

# Strict regex for system_prompt and non-prose metadata/keys (blocks bare model family names + runtime IDs)
STRICT_LEAKAGE_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:gemma|qwen|deepseek)(?:[-_\d.]|(?![a-z0-9]))"
    r"|(?<![a-z0-9])(?:reader_[ab]|labels_[ab]|teacher_[ab])(?![a-z0-9])"
    r"|(?<![a-z0-9])(?:c0|c2)\.",
    re.IGNORECASE,
)
# Prose regex for public paper text in section_context/targets[].text (allows generic paper references
# to "Gemma", "Qwen2", "Qwen3", "DeepSeek" while blocking local-teacher runtime identifiers)
PROSE_LEAKAGE_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:gemma-26b|qwen3\.8)(?:[-_\w.]*)"
    r"|(?<![a-z0-9])(?:reader_[ab]|labels_[ab]|teacher_[ab])(?![a-z0-9])"
    r"|(?<![a-z0-9])(?:c0|c2)\.",
    re.IGNORECASE,
)
LEAKAGE_PATTERN = STRICT_LEAKAGE_PATTERN
_THINK_RE = re.compile(r"(?:<think>.*?(?:</think>|\Z))|(?:\A.*?</think>)", re.IGNORECASE | re.DOTALL)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _gq_lease_id() -> str | None:
    return os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE") or None


# --- 1. Invariant I9 & Public-Provenance Guard ----------------------------------------------------

def verify_public_provenance(
    ood_dir: Path | str,
    *,
    forbidden_roots: tuple[Path, ...] = FORBIDDEN_PRIVATE_ROOTS,
    verify_raw_files: bool = True,
    extra_paths: tuple[Path | str, ...] = (),
) -> dict:
    """Fail-closed Invariant I9 and public-provenance verification.

    Refuses if any path resolves inside private corpus roots (`input/`, `output/moves/`),
    or if `manifest.json` has missing/unapproved licenses, missing source URLs, or mismatched
    SHA-256 digests. Reads ONLY `manifest.json` and hashes raw bytes (never parses labels/tables).
    """
    resolved_forbidden = tuple(Path(r).resolve() for r in forbidden_roots)
    ood_resolved = Path(ood_dir).resolve()

    for p in (ood_resolved, *(Path(ep).resolve() for ep in extra_paths)):
        for froot in resolved_forbidden:
            if p == froot or _is_within(p, froot):
                raise ValueError(f"I9 violation: path {p} resolves inside forbidden private root {froot}")

    manifest_path = (ood_resolved / "manifest.json").resolve()
    if not _is_within(manifest_path, ood_resolved):
        raise ValueError(f"I9 violation: manifest.json resolves outside {ood_resolved}: {manifest_path}")
    for froot in resolved_forbidden:
        if manifest_path == froot or _is_within(manifest_path, froot):
            raise ValueError(f"I9 violation: manifest.json resolves inside forbidden private root {froot}")
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {ood_resolved}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs = manifest.get("documents")
    if not isinstance(docs, list) or not docs:
        raise ValueError(f"manifest.json in {ood_resolved} has no documents list")

    sections_path = (ood_resolved / "sections.jsonl").resolve()
    if not _is_within(sections_path, ood_resolved):
        raise ValueError(f"I9 violation: sections.jsonl resolves outside {ood_resolved}: {sections_path}")
    for froot in resolved_forbidden:
        if sections_path == froot or _is_within(sections_path, froot):
            raise ValueError(f"I9 violation: sections.jsonl resolves inside forbidden private root {froot}")
    if not sections_path.is_file():
        raise ValueError(f"Missing sections.jsonl in {ood_resolved}")
    expected_sec_sha = manifest.get("sections_sha256")
    actual_sec_sha = _sha256_file(sections_path)
    if not expected_sec_sha or expected_sec_sha != actual_sec_sha:
        raise ValueError(
            f"sections.jsonl SHA-256 mismatch: expected {expected_sec_sha}, got {actual_sec_sha}"
        )

    license_counts: Counter[str] = Counter()
    seen_doc_ids: set[str] = set()
    for idx, doc in enumerate(docs):
        if not isinstance(doc, dict):
            raise ValueError(f"manifest.json document[{idx}] is not a dict")
        doc_id = doc.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"manifest.json document[{idx}] missing doc_id")
        if doc_id in seen_doc_ids:
            raise ValueError(f"manifest.json duplicate doc_id {doc_id}")
        seen_doc_ids.add(doc_id)

        lic = doc.get("license")
        if lic not in APPROVED_LICENSES:
            raise ValueError(f"Document {doc_id} has unapproved license: {lic!r}")
        license_counts[lic] += 1

        src_url = doc.get("source_url") or doc.get("url")
        if not isinstance(src_url, str) or not src_url.strip().startswith(("http://", "https://")):
            raise ValueError(f"Document {doc_id} missing valid source_url/url: {src_url!r}")

        expected_sha = doc.get("raw_sha256") or doc.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(f"Document {doc_id} missing valid 64-char sha256")

        raw_rel = doc.get("raw_path")
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            raise ValueError(f"Document {doc_id} missing non-empty raw_path")
        raw_full = (ood_resolved / raw_rel).resolve()
        if not _is_within(raw_full, ood_resolved):
            raise ValueError(f"Document {doc_id} raw_path escapes {ood_resolved}: {raw_full}")
        for froot in resolved_forbidden:
            if raw_full == froot or _is_within(raw_full, froot):
                raise ValueError(f"I9 violation: document {doc_id} raw_path inside {froot}")
        if verify_raw_files:
            if not raw_full.is_file():
                raise ValueError(f"Document {doc_id} missing raw file {raw_full}")
            actual_sha = _sha256_file(raw_full)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Document {doc_id} raw SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
                )

    return {
        "ood_dir": str(ood_resolved),
        "n_documents": len(docs),
        "license_counts": dict(sorted(license_counts.items())),
        "sections_sha256": actual_sec_sha,
        "i9_violations": 0,
    }


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _extract_13grams(sections_path: Path) -> set[tuple[str, ...]]:
    grams: set[tuple[str, ...]] = set()
    for row in _read_jsonl(sections_path):
        for para in row.get("paragraphs", []):
            words = _norm_words(para.get("text", ""))
            for i in range(max(0, len(words) - 12)):
                grams.add(tuple(words[i:i + 13]))
    return grams


def _canonical_source_id(doc: dict) -> str | None:
    sid = doc.get("source_id")
    if isinstance(sid, str) and sid.strip():
        # Strip arXiv version suffix (e.g., 2612.25141v1 -> 2612.25141)
        return re.sub(r"v\d+$", "", sid.strip().lower())
    return None


def verify_zero_overlap_against_ood01(
    candidate_manifest_path: Path | str,
    candidate_sections_path: Path | str,
    ood01_manifest_path: Path | str,
    ood01_sections_path: Path | str,
) -> dict:
    """Verify 0 shared doc_id, source_url/source_id, raw_sha256, and normalized 13-grams against OOD-01."""
    cand_m = json.loads(Path(candidate_manifest_path).read_text(encoding="utf-8"))
    ood_m = json.loads(Path(ood01_manifest_path).read_text(encoding="utf-8"))

    cand_docs = cand_m.get("documents", [])
    ood_docs = ood_m.get("documents", [])

    shared_ids = {d["doc_id"] for d in cand_docs} & {d["doc_id"] for d in ood_docs}
    shared_urls = (
        {(d.get("source_url") or d.get("url") or "").strip().lower() for d in cand_docs} - {""}
    ) & (
        {(d.get("source_url") or d.get("url") or "").strip().lower() for d in ood_docs} - {""}
    )
    shared_sids = (
        {_canonical_source_id(d) for d in cand_docs} - {None}
    ) & (
        {_canonical_source_id(d) for d in ood_docs} - {None}
    )
    shared_shas = (
        {(d.get("raw_sha256") or d.get("sha256") or "") for d in cand_docs} - {""}
    ) & (
        {(d.get("raw_sha256") or d.get("sha256") or "") for d in ood_docs} - {""}
    )
    shared_13grams = _extract_13grams(Path(candidate_sections_path)) & _extract_13grams(Path(ood01_sections_path))

    if shared_ids or shared_urls or shared_sids or shared_shas or shared_13grams:
        raise ValueError(
            f"OOD-01 overlap detected: doc_ids={len(shared_ids)}, urls={len(shared_urls)}, "
            f"source_ids={len(shared_sids)}, shas={len(shared_shas)}, 13grams={len(shared_13grams)}"
        )
    return {
        "shared_doc_ids": 0,
        "shared_urls": 0,
        "shared_source_ids": 0,
        "shared_shas": 0,
        "shared_13grams": 0,
    }


# --- 2. Strict Teacher-Blinding Anti-Leakage Guard ------------------------------------------------

def assert_strict_blinding(
    system_prompt: str,
    user_payload: dict,
    *,
    expected_section_context: str | None = None,
    expected_target_texts: dict[str, str] | None = None,
) -> str:
    """Validate strict structural payload allowlist, verbatim sections.jsonl match, and zero teacher leakage."""
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("Blinding failure: empty system_prompt")
    if not isinstance(user_payload, dict):
        raise ValueError("Blinding failure: user_payload must be a dict")
    allowed_top_keys = {"doc_domain", "section_context", "targets"}
    if set(user_payload.keys()) != allowed_top_keys:
        raise ValueError(
            f"Blinding failure: user_payload keys must be exactly {sorted(allowed_top_keys)}, "
            f"got {sorted(user_payload.keys())}"
        )
    doc_domain = user_payload["doc_domain"]
    if not isinstance(doc_domain, str) or not doc_domain.strip():
        raise ValueError("Blinding failure: user_payload['doc_domain'] must be a non-empty str")
    section_context = user_payload["section_context"]
    if not isinstance(section_context, str) or not section_context.strip():
        raise ValueError("Blinding failure: user_payload['section_context'] must be a non-empty str")
    if expected_section_context is not None and section_context != expected_section_context:
        raise ValueError("Blinding failure: section_context does not match pinned sections.jsonl verbatim")

    targets = user_payload["targets"]
    if not isinstance(targets, list) or not targets:
        raise ValueError("Blinding failure: user_payload['targets'] must be a non-empty list")
    if len(targets) > MAX_TARGETS_PER_REQUEST:
        raise ValueError(f"Blinding failure: too many targets ({len(targets)} > {MAX_TARGETS_PER_REQUEST})")

    # (a) Strict teacher-blinding regexes on system_prompt and non-prose metadata/keys
    m_sys = STRICT_LEAKAGE_PATTERN.search(system_prompt)
    if m_sys:
        raise ValueError(f"Blinding failure: forbidden teacher token {m_sys.group(0)!r} found in system_prompt")
    m_dom = STRICT_LEAKAGE_PATTERN.search(doc_domain)
    if m_dom:
        raise ValueError(f"Blinding failure: forbidden teacher token {m_dom.group(0)!r} found in doc_domain")

    # (b) Prose regex (local-teacher runtime identifiers only) on section_context
    m_ctx = PROSE_LEAKAGE_PATTERN.search(section_context)
    if m_ctx:
        raise ValueError(f"Blinding failure: forbidden runtime token {m_ctx.group(0)!r} found in section_context")

    for idx, t in enumerate(targets):
        if not isinstance(t, dict) or set(t.keys()) != {"sent_id", "text"}:
            raise ValueError(
                f"Blinding failure: target[{idx}] keys must be exactly {{'sent_id', 'text'}}, got {set(t.keys()) if isinstance(t, dict) else type(t).__name__}"
            )
        sid = t["sent_id"]
        txt = t["text"]
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"Blinding failure: target[{idx}] invalid sent_id")
        if not isinstance(txt, str) or not txt.strip():
            raise ValueError(f"Blinding failure: target[{idx}] invalid text")
        if expected_target_texts is not None:
            if sid not in expected_target_texts or txt != expected_target_texts[sid]:
                raise ValueError(
                    f"Blinding failure: target[{idx}] ({sid}) text does not match pinned sections.jsonl verbatim"
                )
        m_sid = STRICT_LEAKAGE_PATTERN.search(sid)
        if m_sid:
            raise ValueError(f"Blinding failure: forbidden teacher token {m_sid.group(0)!r} found in target[{idx}].sent_id")
        m_txt = PROSE_LEAKAGE_PATTERN.search(txt)
        if m_txt:
            raise ValueError(f"Blinding failure: forbidden runtime token {m_txt.group(0)!r} found in target[{idx}].text")

    return json.dumps(user_payload, ensure_ascii=False)


# --- 3. Strict JSON Schema & Rule-Consistency Parser (F1) -----------------------------------------

def _strip_json_reply(raw_text: str) -> str:
    text = _THINK_RE.sub("", raw_text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_role_response(raw_text: str, expected_sent_ids: list[str]) -> dict:
    """Strict F1 role response parser with cross-field mechanical consistency."""
    expected_set = set(expected_sent_ids)
    errors: list[str] = []
    valid: dict[str, dict] = {}
    try:
        obj = json.loads(_strip_json_reply(raw_text))
    except Exception as exc:
        return {
            "status": "error",
            "decisions": {},
            "missing_sent_ids": list(expected_sent_ids),
            "errors": [f"invalid_json: {type(exc).__name__}"],
        }

    if not isinstance(obj, dict) or set(obj.keys()) != {"decisions"} or not isinstance(obj["decisions"], list):
        return {
            "status": "error",
            "decisions": {},
            "missing_sent_ids": list(expected_sent_ids),
            "errors": ["top_level_schema_mismatch"],
        }

    req_keys = {
        "sent_id",
        "boundary_rule_applied",
        "primary_role",
        "secondary_plausible_role",
        "ambiguous_boundary",
    }
    seen: set[str] = set()
    for idx, item in enumerate(obj["decisions"]):
        if not isinstance(item, dict) or set(item.keys()) != req_keys:
            errors.append(f"item[{idx}]:key_mismatch")
            continue
        sid = item["sent_id"]
        if not isinstance(sid, str) or sid not in expected_set:
            errors.append(f"item[{idx}]:unexpected_sent_id:{sid!r}")
            continue
        if sid in seen:
            errors.append(f"item[{idx}]:duplicate_sent_id:{sid}")
            continue
        seen.add(sid)

        rule = item["boundary_rule_applied"]
        role = item["primary_role"]
        sec = item["secondary_plausible_role"]
        amb = item["ambiguous_boundary"]

        if rule not in ROLE_BOUNDARY_RULES:
            errors.append(f"{sid}:invalid_boundary_rule:{rule!r}")
            continue
        if role not in ROLE_CLASSES:
            errors.append(f"{sid}:invalid_primary_role:{role!r}")
            continue
        if sec is not None and sec not in ROLE_CLASSES:
            errors.append(f"{sid}:invalid_secondary_role:{sec!r}")
            continue
        if not isinstance(amb, bool):
            errors.append(f"{sid}:ambiguous_boundary_not_bool")
            continue
        if rule == "non_prose_other" and role != "other":
            errors.append(f"{sid}:inconsistent_non_prose_other:{role}")
            continue
        if rule == "limitation_priority" and role != "state_limitation_or_caveat":
            errors.append(f"{sid}:inconsistent_limitation_priority:{role}")
            continue

        valid[sid] = {
            "sent_id": sid,
            "boundary_rule_applied": rule,
            "primary_role": role,
            "secondary_plausible_role": sec,
            "ambiguous_boundary": amb,
        }

    missing = [sid for sid in expected_sent_ids if sid not in valid]
    if not missing and not errors and len(valid) == len(expected_sent_ids):
        status = "ok"
    elif valid:
        status = "partial"
    else:
        status = "error"
    return {
        "status": status,
        "decisions": valid,
        "missing_sent_ids": missing,
        "errors": errors,
    }


def parse_mark_response(raw_text: str, expected_sent_ids: list[str]) -> dict:
    """Strict F1 mark response parser with cross-field ec_rule and lim_rule consistency."""
    expected_set = set(expected_sent_ids)
    errors: list[str] = []
    valid: dict[str, dict] = {}
    try:
        obj = json.loads(_strip_json_reply(raw_text))
    except Exception as exc:
        return {
            "status": "error",
            "decisions": {},
            "missing_sent_ids": list(expected_sent_ids),
            "errors": [f"invalid_json: {type(exc).__name__}"],
        }

    if not isinstance(obj, dict) or set(obj.keys()) != {"decisions"} or not isinstance(obj["decisions"], list):
        return {
            "status": "error",
            "decisions": {},
            "missing_sent_ids": list(expected_sent_ids),
            "errors": ["top_level_schema_mismatch"],
        }

    req_keys = {
        "sent_id",
        "epistemic_certainty",
        "ec_rule",
        "flags_limitation",
        "scope_bounded",
        "lim_rule",
    }
    seen: set[str] = set()
    for idx, item in enumerate(obj["decisions"]):
        if not isinstance(item, dict) or set(item.keys()) != req_keys:
            errors.append(f"item[{idx}]:key_mismatch")
            continue
        sid = item["sent_id"]
        if not isinstance(sid, str) or sid not in expected_set:
            errors.append(f"item[{idx}]:unexpected_sent_id:{sid!r}")
            continue
        if sid in seen:
            errors.append(f"item[{idx}]:duplicate_sent_id:{sid}")
            continue
        seen.add(sid)

        ec = item["epistemic_certainty"]
        ec_rule = item["ec_rule"]
        fl = item["flags_limitation"]
        sb = item["scope_bounded"]
        lim_rule = item["lim_rule"]

        if ec not in ("yes", "no") or fl not in ("yes", "no") or sb not in ("yes", "no"):
            errors.append(f"{sid}:invalid_binary_label")
            continue
        if ec_rule not in EC_RULES:
            errors.append(f"{sid}:invalid_ec_rule:{ec_rule!r}")
            continue
        if lim_rule not in LIM_RULES:
            errors.append(f"{sid}:invalid_lim_rule:{lim_rule!r}")
            continue

        # Cross-field mechanical consistency: epistemic_certainty <-> ec_rule
        if ec == "yes" and ec_rule != "explicit_epistemic_booster":
            errors.append(f"{sid}:ec_rule_contradiction:yes_with_{ec_rule}")
            continue
        if ec == "no" and ec_rule == "explicit_epistemic_booster":
            errors.append(f"{sid}:ec_rule_contradiction:no_with_explicit_epistemic_booster")
            continue

        # Cross-field mechanical consistency: (flags_limitation, scope_bounded) <-> lim_rule
        if fl == "yes" and sb == "yes" and lim_rule != "both_defect_and_scope":
            errors.append(f"{sid}:lim_rule_contradiction:both_yes_with_{lim_rule}")
            continue
        if fl == "yes" and sb == "no" and lim_rule != "own_defect_or_breakdown":
            errors.append(f"{sid}:lim_rule_contradiction:fl_only_with_{lim_rule}")
            continue
        if fl == "no" and sb == "yes" and lim_rule != "explicit_claim_scope_bound":
            errors.append(f"{sid}:lim_rule_contradiction:sb_only_with_{lim_rule}")
            continue
        if fl == "no" and sb == "no" and lim_rule not in LIM_NEGATIVE_RULES:
            errors.append(f"{sid}:lim_rule_contradiction:both_no_with_{lim_rule}")
            continue

        valid[sid] = {
            "sent_id": sid,
            "epistemic_certainty": ec,
            "ec_rule": ec_rule,
            "flags_limitation": fl,
            "scope_bounded": sb,
            "lim_rule": lim_rule,
        }

    missing = [sid for sid in expected_sent_ids if sid not in valid]
    if not missing and not errors and len(valid) == len(expected_sent_ids):
        status = "ok"
    elif valid:
        status = "partial"
    else:
        status = "error"
    return {
        "status": status,
        "decisions": valid,
        "missing_sent_ids": missing,
        "errors": errors,
    }


# --- 4. D-094 Spend-Cap Circuit Breaker & Token Accounting ----------------------------------------

class BudgetCapExceeded(RuntimeError):
    """Raised before dispatching a request that would breach D-094 run or cumulative caps."""

    def __init__(self, reason: str, projected_usd: float, cap_usd: float):
        super().__init__(f"D-094 budget cap exceeded ({reason}): projected=${projected_usd:.4f} > cap=${cap_usd:.4f}")
        self.reason = reason
        self.projected_usd = projected_usd
        self.cap_usd = cap_usd


class BudgetTracker:
    """Conservative worst-case pre-request circuit breaker + exact post-response token accounting."""

    def __init__(
        self,
        *,
        model: str = DEEPSEEK_PRIMARY_MODEL,
        frozen_estimate_usd: float | None = None,
        run_cap_usd: float | None = None,
        prior_project_spend_usd: float = PRIOR_PROJECT_SPEND_USD,
        cumulative_ceiling_usd: float = CUMULATIVE_HARD_CEILING_USD,
    ):
        if model not in D094_MODEL_PRICING:
            raise ValueError(f"Unsupported model for D-094 pricing: {model!r}")
        rates = D094_MODEL_PRICING[model]
        self.model = model
        self.peak_in_rate = float(rates["peak_input_miss_per_1m_usd"])
        self.peak_out_rate = float(rates["peak_output_per_1m_usd"])
        self.peak_hit_rate = float(rates["peak_input_hit_per_1m_usd"])
        self.frozen_estimate_usd = (
            float(rates["track1_frozen_estimate_usd"])
            if frozen_estimate_usd is None
            else float(frozen_estimate_usd)
        )
        self.run_cap_usd = (
            round(self.frozen_estimate_usd * RUN_CAP_MULTIPLIER, 6)
            if run_cap_usd is None
            else float(run_cap_usd)
        )
        self.prior_project_spend_usd = float(prior_project_spend_usd)
        self.cumulative_ceiling_usd = float(cumulative_ceiling_usd)

        self.cumulative_spent_usd = 0.0
        self.requests_sent = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.fallback_estimated_requests = 0

    def estimate_worst_case_request_usd(
        self,
        system_prompt: str,
        user_json: str,
        *,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> float:
        req_bytes = len(system_prompt.encode("utf-8")) + len(user_json.encode("utf-8"))
        est_in = math.ceil(req_bytes * FALLBACK_TOKENS_PER_BYTE) + 64
        return (est_in / 1_000_000.0) * self.peak_in_rate + (max_output_tokens / 1_000_000.0) * self.peak_out_rate

    def check_before_request(self, worst_case_next_usd: float) -> None:
        projected = self.cumulative_spent_usd + float(worst_case_next_usd)
        if projected > self.run_cap_usd:
            raise BudgetCapExceeded("run_cap_usd", projected, self.run_cap_usd)
        if self.prior_project_spend_usd + projected > self.cumulative_ceiling_usd:
            raise BudgetCapExceeded(
                "cumulative_ceiling_usd",
                self.prior_project_spend_usd + projected,
                self.cumulative_ceiling_usd,
            )

    def record_attempt(self, usage: dict | None, request_bytes: int, response_bytes: int) -> float:
        self.requests_sent += 1
        p_tok = None
        c_tok = None
        cached = 0
        if isinstance(usage, dict):
            raw_p = usage.get("prompt_tokens")
            raw_c = usage.get("completion_tokens")
            if isinstance(raw_p, int) and not isinstance(raw_p, bool) and raw_p >= 0:
                p_tok = raw_p
            if isinstance(raw_c, int) and not isinstance(raw_c, bool) and raw_c >= 0:
                c_tok = raw_c
            raw_hit = usage.get("prompt_cache_hit_tokens", usage.get("cached_tokens", 0))
            if isinstance(raw_hit, int) and not isinstance(raw_hit, bool) and raw_hit >= 0:
                cached = raw_hit
        if p_tok is None or c_tok is None:
            p_tok = math.ceil(max(request_bytes, 1) * FALLBACK_TOKENS_PER_BYTE)
            c_tok = math.ceil(max(response_bytes, 1) * FALLBACK_TOKENS_PER_BYTE)
            cached = 0
            self.fallback_estimated_requests += 1

        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok
        self.cached_tokens += min(cached, p_tok)

        # Conservative peak billing for hard-cap accounting (cache hits billed at peak hit rate if reported)
        uncached = max(p_tok - min(cached, p_tok), 0)
        cost = (
            (uncached / 1_000_000.0) * self.peak_in_rate
            + (min(cached, p_tok) / 1_000_000.0) * self.peak_hit_rate
            + (c_tok / 1_000_000.0) * self.peak_out_rate
        )
        self.cumulative_spent_usd += cost
        return cost

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "frozen_estimate_usd": self.frozen_estimate_usd,
            "run_cap_usd": self.run_cap_usd,
            "prior_project_spend_usd": self.prior_project_spend_usd,
            "cumulative_ceiling_usd": self.cumulative_ceiling_usd,
            "actual_spend_usd": round(self.cumulative_spent_usd, 6),
            "requests_sent": self.requests_sent,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "fallback_estimated_requests": self.fallback_estimated_requests,
        }


# --- 5. Step 1: Blind Freeze & Verify-Freeze (ZERO live API calls, raw bytes only) ----------------

def _code_digests() -> dict[str, str]:
    digests = {
        "experiments/d117_ood02_deepseek_tiebreaker.py": _sha256_file(Path(__file__).resolve()),
    }
    if DEFAULT_ADVISORY.is_file():
        digests["docs/discovery/d117-carbon-rubric-advisory-r313.md"] = _sha256_file(DEFAULT_ADVISORY)
    return digests


def _pinned_ood01_digests(
    ood_dir: Path,
    *,
    forbidden_roots: tuple[Path, ...] = FORBIDDEN_PRIVATE_ROOTS,
) -> dict[str, str]:
    """Hash ONLY raw bytes of the 6 pinned OOD-01 files — NEVER parse table_compat or labels."""
    ood_resolved = Path(ood_dir).resolve()
    resolved_forbidden = tuple(Path(r).resolve() for r in forbidden_roots)
    digests: dict[str, str] = {}
    for fname in PINNED_OOD01_FILES:
        fpath = (ood_resolved / fname).resolve()
        if not _is_within(fpath, ood_resolved):
            raise ValueError(f"I9 violation: pinned file {fname} resolves outside {ood_resolved}: {fpath}")
        for froot in resolved_forbidden:
            if fpath == froot or _is_within(fpath, froot):
                raise ValueError(f"I9 violation: pinned file {fname} resolves inside forbidden private root {froot}")
        if not fpath.is_file():
            raise SystemExit(f"refused: missing pinned OOD-01 file {fpath}")
        digests[fname] = _sha256_file(fpath)
    return digests


def freeze(
    *,
    ood_dir: Path = DEFAULT_OOD_DIR,
    out_dir: Path = DEFAULT_OUT,
    record_path: Path = DEFAULT_RECORD,
    model: str = DEEPSEEK_PRIMARY_MODEL,
) -> dict:
    """Step 1 D-034 blind freeze: hashes raw OOD-01 bytes only, writes ONLY out_dir/freeze.json."""
    ood_path = Path(ood_dir).resolve()
    out_path = Path(out_dir).resolve()
    rec_path = Path(record_path).resolve()

    if model not in D094_MODEL_PRICING:
        raise SystemExit(f"refused: unsupported model {model!r}")

    # Enforce Invariant I9 on both input and output paths
    prov = verify_public_provenance(ood_path, extra_paths=(out_path,))

    # Ensure no Step-2 artifacts already pollute out_dir (keep freeze.json as strictly 1 file)
    if out_path.exists():
        extra_files = [p.name for p in out_path.iterdir() if p.name != "freeze.json"]
        if extra_files:
            raise SystemExit(
                f"refused: Step-1 freeze requires clean out_dir with only freeze.json; found {extra_files}"
            )

    ood01_sha = _pinned_ood01_digests(ood_path)
    code_sha = _code_digests()
    rates = D094_MODEL_PRICING[model]

    if PRIOR_PROJECT_SPEND_USD + rates["track1_run_cap_usd"] > CUMULATIVE_HARD_CEILING_USD:
        raise SystemExit("refused: frozen run_cap_usd breaches cumulative $48.00 ceiling")

    freeze_obj = {
        "row": ROW,
        "gate": GATE,
        "decision": DECISION,
        "version": VERSION,
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "step2_run": False,
        "requests_sent": 0,
        "actual_spend_usd": 0.0,
        "i9_violations": prov["i9_violations"],
        "gq_lease_id": _gq_lease_id(),
        "ood_dir": str(ood_path),
        "n_documents": prov["n_documents"],
        "license_counts": prov["license_counts"],
        "seeds": {
            "draw_seed": DRAW_SEED,
            "batch_shuffle_seed": BATCH_SHUFFLE_SEED,
            "relabel_seed": RELABEL_SEED,
            "boot_seed": BOOT_SEED,
            "boot_draws": BOOT_DRAWS,
        },
        "api_config": {
            "endpoint": DEEPSEEK_API_URL,
            "primary_model": model,
            "fallback_model": DEEPSEEK_FALLBACK_MODEL,
            "temperature": DEEPSEEK_TEMPERATURE,
            "response_format": DEEPSEEK_RESPONSE_FORMAT,
            "extra_body": DEEPSEEK_EXTRA_BODY,
            "max_targets_per_request": MAX_TARGETS_PER_REQUEST,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "max_parse_attempts": MAX_PARSE_ATTEMPTS,
            "fallback_tokens_per_byte": FALLBACK_TOKENS_PER_BYTE,
        },
        "d094_pricing": {
            "verified_date": D094_PRICING_VERIFIED_DATE,
            "live_pricing_verified": D094_LIVE_PRICING_VERIFIED,
            "source": D094_PRICING_SOURCE,
            "active_models_verified": ["deepseek-flash", "deepseek-v4-pro"],
            "selected_model": model,
            "rates": rates,
            "all_model_rates": D094_MODEL_PRICING,
            "prior_project_spend_usd": PRIOR_PROJECT_SPEND_USD,
            "run_cap_multiplier": RUN_CAP_MULTIPLIER,
            "expected_batches": rates["track1_expected_batches"],
            "frozen_estimate_usd": rates["track1_frozen_estimate_usd"],
            "run_cap_usd": rates["track1_run_cap_usd"],
            "cumulative_ceiling_usd": CUMULATIVE_HARD_CEILING_USD,
            "max_cumulative_exposure_usd": round(PRIOR_PROJECT_SPEND_USD + rates["track1_run_cap_usd"], 2),
        },
        "prompt_sha256": {
            "role_system_prompt": _sha256_bytes(ROLE_SYSTEM_PROMPT.encode("utf-8")),
            "mark_system_prompt": _sha256_bytes(MARK_SYSTEM_PROMPT.encode("utf-8")),
        },
        "ood01_sha256": ood01_sha,
        "code_sha256": code_sha,
        "verdict_rules": {
            "run_integrity_verdict": {
                "valid_run": "adjudication_coverage >= 0.98 and relabel_role_exact >= 0.88 and relabel_mark_exact >= 0.95 and actual_spend_usd <= run_cap_usd and i9_violations == 0",
                "invalid_run": "otherwise (all 3 downstream verdicts = blocked_by_invalid_run)",
            },
            "scope_or_limitation_disposition_verdict": {
                "keep_scope_or_limitation": "max(kappa_ipw(DS_or, Gemma), kappa_ipw(DS_or, Qwen)) >= 0.65 and P(DS_or==yes|Gemma_only) >= 0.55 and P(DS_role!=state_limitation_or_caveat|DS_or==yes) >= 0.35",
                "replace_with_atomic_flags_limitation": "not keep and P(DS_or==no|Gemma_only) >= 0.45 and relabel_kappa(DS_flags_limitation) >= 0.85 and P(DS_flags_limitation==yes|role_A_or_B==state_limitation_or_caveat and mark_both_no) >= 0.40 and P(DS_role!=state_limitation_or_caveat|DS_flags_limitation==yes) >= 0.35",
                "drop_mark_keep_role_and_slow_layer": "otherwise",
            },
            "epistemic_certainty_calibration_verdict": {
                "ready_for_track2_topup": "relabel_kappa(DS_epistemic_certainty) >= 0.80 and P(DS_ec==no|Gemma_only_boosted) >= 0.50 and P(DS_ec==no|hard_neg_controls_128) >= 0.92",
                "needs_threshold_tightening": "otherwise",
            },
            "role_tiebreaker_diagnosis_verdict": {
                "confirms_gemma_bg_and_explain_overreach": "control_role_kappa >= 0.80 and control_roles_1_4_kappa >= 0.80 and top3_qwen_win_rate >= 0.60 and three_way_split_rate <= 0.25",
                "symmetric_or_three_way_ambiguity": "control_role_kappa >= 0.80 and control_roles_1_4_kappa >= 0.80 and (top3_qwen_win_rate < 0.60 or three_way_split_rate > 0.25)",
                "destabilizes_core_roles_abort": "control_role_kappa < 0.80 or control_roles_1_4_kappa < 0.80",
            },
        },
    }

    freeze_path = out_path / "freeze.json"
    _atomic_json(freeze_path, freeze_obj)
    freeze_sha = _sha256_file(freeze_path)

    record_obj = dict(freeze_obj)
    record_obj["freeze_sha256"] = freeze_sha
    record_obj["status"] = (
        "Step 1 D-034 blind freeze (D-117 Track 1 OOD-02). Zero live DeepSeek API calls, $0.00 USD, "
        "raw-byte SHA-256 pinning of OOD-01 public artifacts only, zero reads of private corpus (I9)."
    )
    _atomic_json(rec_path, record_obj)

    return {
        "ok": True,
        "freeze_path": str(freeze_path),
        "record_path": str(rec_path),
        "freeze_sha256": freeze_sha,
        "requests_sent": 0,
        "actual_spend_usd": 0.0,
        "i9_violations": 0,
        "gq_lease_id": freeze_obj["gq_lease_id"],
    }


def verify_freeze(
    *,
    ood_dir: Path = DEFAULT_OOD_DIR,
    out_dir: Path = DEFAULT_OUT,
    record_path: Path = DEFAULT_RECORD,
) -> dict:
    """Fail-closed D-034 freeze verification (raw-byte checks only; never parses OOD-01 labels/tables)."""
    ood_path = Path(ood_dir).resolve()
    out_path = Path(out_dir).resolve()
    rec_path = Path(record_path).resolve()

    freeze_path = out_path / "freeze.json"
    if not freeze_path.is_file():
        raise SystemExit(f"refused: missing freeze.json at {freeze_path}")
    if not rec_path.is_file():
        raise SystemExit(f"refused: missing preregistration record at {rec_path}")

    prov = verify_public_provenance(ood_path, extra_paths=(out_path,))
    freeze_obj = json.loads(freeze_path.read_text(encoding="utf-8"))
    rec_obj = json.loads(rec_path.read_text(encoding="utf-8"))

    actual_freeze_sha = _sha256_file(freeze_path)
    if rec_obj.get("freeze_sha256") != actual_freeze_sha:
        raise SystemExit(
            f"refused: freeze_sha256 mismatch (record={rec_obj.get('freeze_sha256')}, actual={actual_freeze_sha})"
        )

    actual_ood_sha = _pinned_ood01_digests(ood_path)
    if freeze_obj.get("ood01_sha256") != actual_ood_sha:
        raise SystemExit("refused: pinned OOD-01 raw-byte SHA-256 mismatch")

    actual_code_sha = _code_digests()
    for k, expected_v in freeze_obj.get("code_sha256", {}).items():
        if actual_code_sha.get(k) != expected_v:
            raise SystemExit(f"refused: code SHA-256 mismatch for {k}")

    expected_prompt_sha = {
        "role_system_prompt": _sha256_bytes(ROLE_SYSTEM_PROMPT.encode("utf-8")),
        "mark_system_prompt": _sha256_bytes(MARK_SYSTEM_PROMPT.encode("utf-8")),
    }
    if freeze_obj.get("prompt_sha256") != expected_prompt_sha:
        raise SystemExit("refused: verbatim prompt SHA-256 mismatch")

    pricing = freeze_obj.get("d094_pricing", {})
    if float(pricing.get("prior_project_spend_usd", 999)) + float(pricing.get("run_cap_usd", 999)) > CUMULATIVE_HARD_CEILING_USD:
        raise SystemExit("refused: frozen budget exceeds $48.00 cumulative ceiling")

    return {
        "ok": True,
        "freeze_sha256": actual_freeze_sha,
        "n_documents": prov["n_documents"],
        "i9_violations": 0,
        "freeze": freeze_obj,
    }


# --- 6. Step 2: Deterministic Batch Builder (pure CPU) --------------------------------------------

def _stratified_sample(rows: list[dict], target_n: int, key_fn, rng: random.Random) -> list[dict]:
    """Balanced round-robin stratified draw without replacement."""
    if target_n <= 0 or not rows:
        return []
    if len(rows) <= target_n:
        out = list(rows)
        rng.shuffle(out)
        return out
    buckets: dict[object, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[key_fn(r)].append(r)
    keys = sorted(buckets.keys(), key=lambda x: str(x))
    for k in keys:
        rng.shuffle(buckets[k])
    chosen: list[dict] = []
    while len(chosen) < target_n:
        progressed = False
        for k in keys:
            if buckets[k] and len(chosen) < target_n:
                chosen.append(buckets[k].pop())
                progressed = True
        if not progressed:
            break
    return chosen


def _load_section_sentences(sections_path: Path) -> dict[tuple[str, str], list[str]]:
    sec_map: dict[tuple[str, str], list[str]] = {}
    for row in _read_jsonl(sections_path):
        sents: list[str] = []
        for para in row.get("paragraphs", []):
            sents.extend(para.get("frame", []))
        sec_map[(row["doc"], row["section"])] = sents
    return sec_map


def _sent_id(doc: str, section: str, index: int) -> str:
    return f"{doc}__{section}__s{index}"


def _build_section_grouped_batches(
    selected_items: list[dict],
    sec_map: dict[tuple[str, str], list[str]],
    *,
    prefix: str,
    shuffle_seed: int,
    system_prompt: str,
) -> list[dict]:
    rng = random.Random(shuffle_seed)
    by_sec: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in selected_items:
        by_sec[(item["doc"], item["section"])].append(item)

    sec_keys = sorted(by_sec.keys())
    rng.shuffle(sec_keys)

    batches: list[dict] = []
    batch_num = 0
    for doc, section in sec_keys:
        items = list(by_sec[(doc, section)])
        # Interleave strata deterministically within section context
        items.sort(key=lambda x: x["index"])
        rng.shuffle(items)
        sec_sents = sec_map.get((doc, section), [])
        context_str = " ".join(f"[s{i}] {txt}" for i, txt in enumerate(sec_sents))
        super_domain = items[0]["super_domain"]

        for offset in range(0, len(items), MAX_TARGETS_PER_REQUEST):
            chunk = items[offset:offset + MAX_TARGETS_PER_REQUEST]
            targets = [{"sent_id": it["sent_id"], "text": it["text"]} for it in chunk]
            payload = {
                "doc_domain": super_domain,
                "section_context": context_str,
                "targets": targets,
            }
            expected_texts = {
                it["sent_id"]: sec_sents[it["index"]]
                for it in chunk
                if 0 <= it["index"] < len(sec_sents)
            }
            # Enforce strict blinding + verbatim sections.jsonl match on every constructed batch
            assert_strict_blinding(
                system_prompt,
                payload,
                expected_section_context=context_str,
                expected_target_texts=expected_texts,
            )
            batch_num += 1
            batches.append({
                "batch_id": f"{prefix}_{batch_num:04d}",
                "doc": doc,
                "section": section,
                "super_domain": super_domain,
                "payload": payload,
                "meta": [
                    {
                        "sent_id": it["sent_id"],
                        "doc": it["doc"],
                        "domain": it["domain"],
                        "super_domain": it["super_domain"],
                        "section": it["section"],
                        "index": it["index"],
                        "stratum": it["stratum"],
                        "slice_tags": it.get("slice_tags", []),
                    }
                    for it in chunk
                ],
            })
    return batches


def build_batches(
    *,
    ood_dir: Path = DEFAULT_OOD_DIR,
    out_dir: Path = DEFAULT_OUT,
    record_path: Path = DEFAULT_RECORD,
) -> dict:
    """Step 2 pure-CPU deterministic batch builder (roles, marks, and 10% relabel self-check)."""
    verify_freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=record_path)
    ood_path = Path(ood_dir).resolve()
    out_path = Path(out_dir).resolve()

    sec_map = _load_section_sentences(ood_path / "sections.jsonl")
    table_rows = _read_jsonl(ood_path / "table_compat.jsonl")
    complete = [r for r in table_rows if r.get("teacher_complete")]

    def _enrich(r: dict, stratum: str, slice_tags: list[str] | None = None) -> dict:
        sents = sec_map.get((r["doc"], r["section"]), [])
        idx = int(r["index"])
        text = sents[idx] if 0 <= idx < len(sents) else ""
        return {
            "sent_id": _sent_id(r["doc"], r["section"], idx),
            "doc": r["doc"],
            "domain": r["domain"],
            "super_domain": r["super_domain"],
            "section": r["section"],
            "index": idx,
            "text": text,
            "stratum": stratum,
            "slice_tags": list(slice_tags or []),
            "row": r,
        }

    rng = random.Random(DRAW_SEED)

    # 1. Roles: ALL complete-teacher role disagreements + 349 stratified agreed-role controls
    role_disag = [_enrich(r, "role_disagreement", ["roles"]) for r in complete if r["role"]["A"] != r["role"]["B"]]
    role_agreed_pool = [
        _enrich(r, "role_agreed_control", ["roles"])
        for r in complete
        if r["role"]["A"] == r["role"]["B"] and r["role"]["A"] in ROLE_CLASSES[:8]
    ]
    role_agreed = _stratified_sample(
        role_agreed_pool,
        TARGET_AGREED_ROLE_CONTROLS,
        lambda x: (x["row"]["agreed_role"], x["domain"]),
        rng,
    )
    role_targets = role_disag + role_agreed

    # 2. Marks: scope_or_limitation (300) + epistemic_certainty (200), deduplicated cleanly
    scope_items: dict[str, dict] = {}
    for r in complete:
        ms = r["marks"]["scope_or_limitation"]
        sid = _sent_id(r["doc"], r["section"], int(r["index"]))
        if ms["A"] == "yes" and ms["B"] == "no":
            scope_items[sid] = _enrich(r, "scope_gemma_only", ["scope_or_limitation"])
        elif ms["A"] == "no" and ms["B"] == "yes":
            scope_items[sid] = _enrich(r, "scope_qwen_only", ["scope_or_limitation"])
        elif ms["A"] == "yes" and ms["B"] == "yes":
            scope_items[sid] = _enrich(r, "scope_both_yes", ["scope_or_limitation"])

    scope_both_no_role_lim = [
        _enrich(r, "scope_both_no_role_lim", ["scope_or_limitation"])
        for r in complete
        if r["marks"]["scope_or_limitation"]["A"] == "no"
        and r["marks"]["scope_or_limitation"]["B"] == "no"
        and (r["role"]["A"] == "state_limitation_or_caveat" or r["role"]["B"] == "state_limitation_or_caveat")
    ]
    scope_both_no_other = [
        _enrich(r, "scope_both_no_random", ["scope_or_limitation"])
        for r in complete
        if r["marks"]["scope_or_limitation"]["A"] == "no"
        and r["marks"]["scope_or_limitation"]["B"] == "no"
        and r["role"]["A"] != "state_limitation_or_caveat"
        and r["role"]["B"] != "state_limitation_or_caveat"
    ]
    for it in _stratified_sample(scope_both_no_role_lim, TARGET_SCOPE_ROLE_LIM_BOTH_NO, lambda x: x["domain"], rng):
        scope_items[it["sent_id"]] = it
    for it in _stratified_sample(scope_both_no_other, TARGET_SCOPE_RANDOM_BOTH_NO, lambda x: x["domain"], rng):
        scope_items[it["sent_id"]] = it

    ec_items: dict[str, dict] = {}
    for r in complete:
        mb = r["marks"]["boosted"]
        sid = _sent_id(r["doc"], r["section"], int(r["index"]))
        if mb["A"] == "yes" and mb["B"] == "no":
            ec_items[sid] = _enrich(r, "ec_gemma_only", ["epistemic_certainty"])
        elif mb["A"] == "no" and mb["B"] == "yes":
            ec_items[sid] = _enrich(r, "ec_qwen_only", ["epistemic_certainty"])
        elif mb["A"] == "yes" and mb["B"] == "yes":
            ec_items[sid] = _enrich(r, "ec_both_yes", ["epistemic_certainty"])

    ec_both_no_all = [
        r for r in complete
        if r["marks"]["boosted"]["A"] == "no" and r["marks"]["boosted"]["B"] == "no"
    ]
    ec_eval_pool = [
        _enrich(r, "ec_hard_neg_evaluative", ["epistemic_certainty"])
        for r in ec_both_no_all
        if r["marks"]["evaluative"]["A"] == "yes" or r["marks"]["evaluative"]["B"] == "yes"
    ]
    ec_eval_chosen = _stratified_sample(ec_eval_pool, TARGET_EC_EVALUATIVE_NEG, lambda x: x["domain"], rng)
    chosen_ec_ids = set(ec_items.keys()) | {x["sent_id"] for x in ec_eval_chosen}

    ec_trap_pool = []
    ec_plain_pool = []
    for r in ec_both_no_all:
        sid = _sent_id(r["doc"], r["section"], int(r["index"]))
        if sid in chosen_ec_ids:
            continue
        it = _enrich(r, "ec_hard_neg_lexical_trap", ["epistemic_certainty"])
        if EC_LEXICAL_TRAP_RE.search(it["text"]):
            ec_trap_pool.append(it)
        else:
            it["stratum"] = "ec_hard_neg_plain"
            ec_plain_pool.append(it)

    ec_trap_chosen = _stratified_sample(ec_trap_pool, TARGET_EC_LEXICAL_TRAP_NEG, lambda x: x["domain"], rng)
    ec_plain_chosen = _stratified_sample(ec_plain_pool, TARGET_EC_PLAIN_NEG, lambda x: x["domain"], rng)
    for it in ec_eval_chosen + ec_trap_chosen + ec_plain_chosen:
        ec_items[it["sent_id"]] = it

    # Deduplicate overlapping sentences between scope_items and ec_items cleanly
    merged_marks: dict[str, dict] = {}
    for sid, it in scope_items.items():
        merged_marks[sid] = dict(it)
        merged_marks[sid]["slice_tags"] = ["scope_or_limitation"]
        merged_marks[sid]["scope_stratum"] = it["stratum"]
    for sid, it in ec_items.items():
        if sid in merged_marks:
            merged_marks[sid]["slice_tags"] = ["scope_or_limitation", "epistemic_certainty"]
            merged_marks[sid]["ec_stratum"] = it["stratum"]
            merged_marks[sid]["stratum"] = f"{merged_marks[sid]['scope_stratum']}+{it['stratum']}"
        else:
            merged_marks[sid] = dict(it)
            merged_marks[sid]["slice_tags"] = ["epistemic_certainty"]
            merged_marks[sid]["ec_stratum"] = it["stratum"]
    mark_targets = list(merged_marks.values())

    # 3. 10% Intra-judge relabel self-check (150 roles + 50 marks)
    rng_relabel = random.Random(RELABEL_SEED)
    relabel_role_targets = _stratified_sample(
        role_targets,
        min(TARGET_RELABEL_ROLES, max(1, len(role_targets) // 10) if len(role_targets) < 1500 else TARGET_RELABEL_ROLES),
        lambda x: (x["stratum"], x["domain"]),
        rng_relabel,
    )
    relabel_mark_targets = _stratified_sample(
        mark_targets,
        min(TARGET_RELABEL_MARKS, max(1, len(mark_targets) // 10) if len(mark_targets) < 500 else TARGET_RELABEL_MARKS),
        lambda x: (x["stratum"], x["domain"]),
        rng_relabel,
    )

    role_batches = _build_section_grouped_batches(
        role_targets, sec_map, prefix="role", shuffle_seed=BATCH_SHUFFLE_SEED, system_prompt=ROLE_SYSTEM_PROMPT
    )
    mark_batches = _build_section_grouped_batches(
        mark_targets, sec_map, prefix="mark", shuffle_seed=BATCH_SHUFFLE_SEED + 1, system_prompt=MARK_SYSTEM_PROMPT
    )
    relabel_role_batches = _build_section_grouped_batches(
        relabel_role_targets, sec_map, prefix="relabel_role", shuffle_seed=RELABEL_SEED, system_prompt=ROLE_SYSTEM_PROMPT
    )
    relabel_mark_batches = _build_section_grouped_batches(
        relabel_mark_targets, sec_map, prefix="relabel_mark", shuffle_seed=RELABEL_SEED + 1, system_prompt=MARK_SYSTEM_PROMPT
    )

    manifest = {
        "row": ROW,
        "decision": DECISION,
        "version": VERSION,
        "seeds": {
            "draw_seed": DRAW_SEED,
            "batch_shuffle_seed": BATCH_SHUFFLE_SEED,
            "relabel_seed": RELABEL_SEED,
        },
        "counts": {
            "n_complete_ood01": len(complete),
            "n_role_disagreements": len(role_disag),
            "n_role_agreed_controls": len(role_agreed),
            "n_role_targets": len(role_targets),
            "n_scope_slice": len(scope_items),
            "n_ec_slice": len(ec_items),
            "n_mark_unique_targets": len(mark_targets),
            "n_relabel_role_targets": len(relabel_role_targets),
            "n_relabel_mark_targets": len(relabel_mark_targets),
            "n_role_batches": len(role_batches),
            "n_mark_batches": len(mark_batches),
            "n_relabel_role_batches": len(relabel_role_batches),
            "n_relabel_mark_batches": len(relabel_mark_batches),
        },
        "scope_slice_strata": {sid: it["stratum"] for sid, it in scope_items.items()},
        "ec_slice_strata": {sid: it["stratum"] for sid, it in ec_items.items()},
        "role_target_strata": {it["sent_id"]: it["stratum"] for it in role_targets},
        "role_batches": role_batches,
        "mark_batches": mark_batches,
        "relabel_role_batches": relabel_role_batches,
        "relabel_mark_batches": relabel_mark_batches,
    }
    manifest_path = out_path / "batches_manifest.json"
    _atomic_json(manifest_path, manifest)
    return {
        "ok": True,
        "batches_manifest_path": str(manifest_path),
        "batches_manifest_sha256": _sha256_file(manifest_path),
        "counts": manifest["counts"],
    }


# --- 7. Step 2: Resumable DeepSeek Adjudicator (Smoke -> Roles/Marks/Relabel) ---------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("HTTP redirects are refused")


def _load_api_key(env_name: str = "DEEPSEEK_API_KEY", env_file: Path = DEFAULT_ENV_FILE) -> str:
    val = os.environ.get(env_name)
    if val is None and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            k, sep, raw = line.strip().removeprefix("export ").partition("=")
            if sep and k.strip() == env_name:
                val = raw.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                    val = val[1:-1]
                break
    if not val or not val.strip():
        raise SystemExit(f"refused: missing credential {env_name} in environment or .env")
    if any(c.isspace() for c in val) or not val.isascii():
        raise SystemExit(f"refused: invalid credential format for {env_name}")
    return val


def _validate_endpoint(api_url: str) -> None:
    check_url(api_url, NetworkPolicy.allow_remote([DEEPSEEK_API_HOST]))
    parts = urlsplit(api_url.strip())
    host = (parts.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1") and parts.scheme.lower() != "https":
        raise ValueError(f"refused: remote endpoint must use HTTPS, got {api_url!r}")


def _post_chat_completion(
    *,
    api_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_json: str,
    timeout: float = 120.0,
) -> tuple[str, dict | None, int, int]:
    _validate_endpoint(api_url)
    body_dict = {
        "model": model,
        "temperature": DEEPSEEK_TEMPERATURE,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "response_format": DEEPSEEK_RESPONSE_FORMAT,
        **DEEPSEEK_EXTRA_BODY,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_json},
        ],
    }
    req_bytes = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=req_bytes,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(req, timeout=timeout) as resp:
        raw_resp = resp.read()
    data = json.loads(raw_resp.decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("invalid message content")
    # Never allow key echo into any downstream structure
    safe_content = content.replace(api_key, "[REDACTED]")
    return safe_content, data.get("usage"), len(req_bytes), len(raw_resp)


def _load_completed_batches(journal_path: Path) -> set[str]:
    done: set[str] = set()
    if not journal_path.is_file():
        return done
    for row in _read_jsonl(journal_path):
        if row.get("status") == "ok" and isinstance(row.get("batch_id"), str):
            done.add(row["batch_id"])
    return done


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_smoke_suite(
    *,
    api_url: str,
    api_key: str,
    model: str,
    tracker: BudgetTracker,
    smoke_path: Path,
    timeout: float,
) -> dict:
    if smoke_path.is_file():
        prev = json.loads(smoke_path.read_text(encoding="utf-8"))
        if prev.get("smoke_passed") is True:
            return prev

    role_chunks = [
        SYNTHETIC_ROLE_SMOKE[i:i + MAX_TARGETS_PER_REQUEST]
        for i in range(0, len(SYNTHETIC_ROLE_SMOKE), MAX_TARGETS_PER_REQUEST)
    ]
    mark_chunks = [
        SYNTHETIC_MARK_SMOKE[i:i + MAX_TARGETS_PER_REQUEST]
        for i in range(0, len(SYNTHETIC_MARK_SMOKE), MAX_TARGETS_PER_REQUEST)
    ]

    role_matches = 0
    role_total = len(SYNTHETIC_ROLE_SMOKE)
    for idx, chunk in enumerate(role_chunks):
        payload = {
            "doc_domain": "stem_arxiv",
            "section_context": " ".join(f"[{sid}] {txt}" for sid, txt, _ in chunk),
            "targets": [{"sent_id": sid, "text": txt} for sid, txt, _ in chunk],
        }
        user_json = assert_strict_blinding(ROLE_SYSTEM_PROMPT, payload)
        wc = tracker.estimate_worst_case_request_usd(ROLE_SYSTEM_PROMPT, user_json)
        tracker.check_before_request(wc)
        content, usage, req_b, resp_b = _post_chat_completion(
            api_url=api_url, api_key=api_key, model=model,
            system_prompt=ROLE_SYSTEM_PROMPT, user_json=user_json, timeout=timeout,
        )
        tracker.record_attempt(usage, req_b, resp_b)
        parsed = parse_role_response(content, [sid for sid, _, _ in chunk])
        if parsed["status"] != "ok":
            raise SystemExit(f"refused: synthetic role smoke chunk {idx} failed parse: {parsed['status']}")
        for sid, _, exp_role in chunk:
            if parsed["decisions"][sid]["primary_role"] == exp_role:
                role_matches += 1

    mark_matches = 0
    mark_total = len(SYNTHETIC_MARK_SMOKE)
    for idx, chunk in enumerate(mark_chunks):
        payload = {
            "doc_domain": "stem_arxiv",
            "section_context": " ".join(f"[{sid}] {txt}" for sid, txt, _ in chunk),
            "targets": [{"sent_id": sid, "text": txt} for sid, txt, _ in chunk],
        }
        user_json = assert_strict_blinding(MARK_SYSTEM_PROMPT, payload)
        wc = tracker.estimate_worst_case_request_usd(MARK_SYSTEM_PROMPT, user_json)
        tracker.check_before_request(wc)
        content, usage, req_b, resp_b = _post_chat_completion(
            api_url=api_url, api_key=api_key, model=model,
            system_prompt=MARK_SYSTEM_PROMPT, user_json=user_json, timeout=timeout,
        )
        tracker.record_attempt(usage, req_b, resp_b)
        parsed = parse_mark_response(content, [sid for sid, _, _ in chunk])
        if parsed["status"] != "ok":
            raise SystemExit(f"refused: synthetic mark smoke chunk {idx} failed parse: {parsed['status']}")
        for sid, _, exp_ec in chunk:
            if parsed["decisions"][sid]["epistemic_certainty"] == exp_ec:
                mark_matches += 1

    role_acc = role_matches / max(role_total, 1)
    mark_acc = mark_matches / max(mark_total, 1)
    smoke_res = {
        "smoke_passed": role_acc >= 0.75 and mark_acc >= 0.80,
        "role_matches": role_matches,
        "role_total": role_total,
        "role_accuracy": role_acc,
        "mark_matches": mark_matches,
        "mark_total": mark_total,
        "mark_accuracy": mark_acc,
        "model": model,
    }
    _atomic_json(smoke_path, smoke_res)
    if not smoke_res["smoke_passed"]:
        raise SystemExit(
            f"refused: synthetic smoke failed (role={role_matches}/{role_total}, mark={mark_matches}/{mark_total})"
        )
    return smoke_res


def _run_batch_journal(
    *,
    batches: list[dict],
    journal_path: Path,
    system_prompt: str,
    parser_fn,
    api_url: str,
    api_key: str,
    model: str,
    tracker: BudgetTracker,
    timeout: float,
    sec_map: dict[tuple[str, str], list[str]] | None = None,
) -> dict:
    done = _load_completed_batches(journal_path)
    ok_count = len(done)
    partial_count = 0
    error_count = 0
    sys_bytes = len(system_prompt.encode("utf-8"))

    for batch in batches:
        bid = batch["batch_id"]
        if bid in done:
            continue
        payload = batch["payload"]
        expected_ids = [t["sent_id"] for t in payload["targets"]]
        exp_ctx: str | None = None
        exp_texts: dict[str, str] | None = None
        if sec_map is not None:
            sec_sents = sec_map.get((batch["doc"], batch["section"]), [])
            exp_ctx = " ".join(f"[s{i}] {txt}" for i, txt in enumerate(sec_sents))
            exp_texts = {
                _sent_id(batch["doc"], batch["section"], i): txt
                for i, txt in enumerate(sec_sents)
            }
        user_json = assert_strict_blinding(
            system_prompt,
            payload,
            expected_section_context=exp_ctx,
            expected_target_texts=exp_texts,
        )

        last_parsed = None
        for attempt in range(1, MAX_PARSE_ATTEMPTS + 1):
            wc = tracker.estimate_worst_case_request_usd(system_prompt, user_json)
            tracker.check_before_request(wc)
            try:
                content, usage, req_b, resp_b = _post_chat_completion(
                    api_url=api_url, api_key=api_key, model=model,
                    system_prompt=system_prompt, user_json=user_json, timeout=timeout,
                )
                tracker.record_attempt(usage, req_b, resp_b)
                parsed = parser_fn(content, expected_ids)
            except Exception as exc:
                tracker.record_attempt(None, sys_bytes + len(user_json.encode("utf-8")), 0)
                parsed = {
                    "status": "error",
                    "decisions": {},
                    "missing_sent_ids": expected_ids,
                    "errors": [f"transport:{type(exc).__name__}"],
                }
            last_parsed = parsed
            if parsed["status"] == "ok":
                break

        assert last_parsed is not None
        record = {
            "batch_id": bid,
            "doc": batch["doc"],
            "section": batch["section"],
            "status": last_parsed["status"],
            "expected_count": len(expected_ids),
            "parsed_count": len(last_parsed["decisions"]),
            "missing_sent_ids": last_parsed["missing_sent_ids"],
            "errors": last_parsed["errors"],
            "decisions": list(last_parsed["decisions"].values()),
        }
        _append_jsonl(journal_path, record)
        if last_parsed["status"] == "ok":
            ok_count += 1
        elif last_parsed["status"] == "partial":
            partial_count += 1
        else:
            error_count += 1

    return {
        "total_batches": len(batches),
        "ok_batches": ok_count,
        "partial_batches": partial_count,
        "error_batches": error_count,
    }


def adjudicate(
    *,
    ood_dir: Path = DEFAULT_OOD_DIR,
    out_dir: Path = DEFAULT_OUT,
    record_path: Path = DEFAULT_RECORD,
    model: str | None = None,
    api_url: str = DEEPSEEK_API_URL,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> dict:
    """Step 2 resumable cloud adjudicator: verifies freeze, runs smoke first, then 4 JSONL journals."""
    vf = verify_freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=record_path)
    out_path = Path(out_dir).resolve()
    manifest_path = out_path / "batches_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"refused: missing {manifest_path}; run build-batches first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    freeze_obj = vf["freeze"]
    pricing = freeze_obj["d094_pricing"]
    use_model = model or pricing["selected_model"]
    all_model_rates = pricing.get("all_model_rates", {})
    if use_model in all_model_rates:
        model_rates = all_model_rates[use_model]
        frozen_est = float(model_rates["track1_frozen_estimate_usd"])
        run_cap = float(model_rates["track1_run_cap_usd"])
    else:
        frozen_est = float(pricing["frozen_estimate_usd"])
        run_cap = float(pricing["run_cap_usd"])

    key = api_key if api_key is not None else _load_api_key()
    _validate_endpoint(api_url)
    sec_map = _load_section_sentences(Path(ood_dir).resolve() / "sections.jsonl")

    tracker = BudgetTracker(
        model=use_model,
        frozen_estimate_usd=frozen_est,
        run_cap_usd=run_cap,
        prior_project_spend_usd=pricing["prior_project_spend_usd"],
        cumulative_ceiling_usd=pricing["cumulative_ceiling_usd"],
    )

    # Restore prior spend if resuming an interrupted run
    summary_path = out_path / "adjudicate_summary.json"
    prior_requests = 0
    if summary_path.is_file():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        tracker.cumulative_spent_usd = float(prev.get("actual_spend_usd", 0.0))
        tracker.requests_sent = int(prev.get("requests_sent", 0))
        tracker.prompt_tokens = int(prev.get("prompt_tokens", 0))
        tracker.completion_tokens = int(prev.get("completion_tokens", 0))
        tracker.cached_tokens = int(prev.get("cached_tokens", 0))
        tracker.fallback_estimated_requests = int(prev.get("fallback_estimated_requests", 0))
        prior_requests = tracker.requests_sent

    smoke_path = out_path / "smoke_result.json"
    smoke_res: dict | None = None
    budget_halted = False
    halt_reason: str | None = None
    journal_stats: dict[str, dict] = {}
    summary: dict | None = None
    try:
        smoke_res = _run_smoke_suite(
            api_url=api_url,
            api_key=key,
            model=use_model,
            tracker=tracker,
            smoke_path=smoke_path,
            timeout=timeout,
        )
        journal_stats["roles"] = _run_batch_journal(
            batches=manifest["role_batches"],
            journal_path=out_path / "adjudicate_roles.jsonl",
            system_prompt=ROLE_SYSTEM_PROMPT,
            parser_fn=parse_role_response,
            api_url=api_url,
            api_key=key,
            model=use_model,
            tracker=tracker,
            timeout=timeout,
            sec_map=sec_map,
        )
        journal_stats["marks"] = _run_batch_journal(
            batches=manifest["mark_batches"],
            journal_path=out_path / "adjudicate_marks.jsonl",
            system_prompt=MARK_SYSTEM_PROMPT,
            parser_fn=parse_mark_response,
            api_url=api_url,
            api_key=key,
            model=use_model,
            tracker=tracker,
            timeout=timeout,
            sec_map=sec_map,
        )
        journal_stats["relabel_roles"] = _run_batch_journal(
            batches=manifest["relabel_role_batches"],
            journal_path=out_path / "relabel_roles.jsonl",
            system_prompt=ROLE_SYSTEM_PROMPT,
            parser_fn=parse_role_response,
            api_url=api_url,
            api_key=key,
            model=use_model,
            tracker=tracker,
            timeout=timeout,
            sec_map=sec_map,
        )
        journal_stats["relabel_marks"] = _run_batch_journal(
            batches=manifest["relabel_mark_batches"],
            journal_path=out_path / "relabel_marks.jsonl",
            system_prompt=MARK_SYSTEM_PROMPT,
            parser_fn=parse_mark_response,
            api_url=api_url,
            api_key=key,
            model=use_model,
            tracker=tracker,
            timeout=timeout,
            sec_map=sec_map,
        )
    except BudgetCapExceeded as exc:
        budget_halted = True
        halt_reason = str(exc)
    finally:
        if smoke_res is None and smoke_path.is_file():
            try:
                smoke_res = json.loads(smoke_path.read_text(encoding="utf-8"))
            except Exception:
                smoke_res = None
        summary = {
            **tracker.to_dict(),
            "requests_sent_this_invocation": tracker.requests_sent - prior_requests,
            "gq_lease_id": _gq_lease_id(),
            "smoke_passed": bool(smoke_res.get("smoke_passed")) if isinstance(smoke_res, dict) else False,
            "smoke": smoke_res,
            "budget_halted": budget_halted,
            "halt_reason": halt_reason,
            "journals": journal_stats,
        }
        _atomic_json(summary_path, summary)
    assert summary is not None
    return summary


# --- 8. Offline Evaluation & Exhaustive 4-Axis Verdicts -------------------------------------------

def _valid_float(val: object) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _ge(val: object, thresh: float) -> bool:
    f = _valid_float(val)
    return f is not None and f >= thresh


def _le(val: object, thresh: float) -> bool:
    f = _valid_float(val)
    return f is not None and f <= thresh


def evaluate_verdicts(metrics: dict) -> dict[str, str]:
    """Exhaustive, mutually exclusive 4-axis D-034 verdicts (fail-closed on None/NaN/inf/bool)."""
    i9_raw = metrics.get("i9_violations")
    i9_ok = isinstance(i9_raw, int) and not isinstance(i9_raw, bool) and i9_raw == 0
    spend = _valid_float(metrics.get("actual_spend_usd"))
    cap = _valid_float(metrics.get("run_cap_usd"))
    spend_ok = spend is not None and cap is not None and spend <= cap

    valid_run = (
        _ge(metrics.get("adjudication_coverage"), 0.98)
        and _ge(metrics.get("relabel_role_exact"), 0.88)
        and _ge(metrics.get("relabel_mark_exact"), 0.95)
        and spend_ok
        and i9_ok
    )
    if not valid_run:
        return {
            "run_integrity_verdict": "invalid_run",
            "scope_or_limitation_disposition_verdict": "blocked_by_invalid_run",
            "epistemic_certainty_calibration_verdict": "blocked_by_invalid_run",
            "role_tiebreaker_diagnosis_verdict": "blocked_by_invalid_run",
        }

    # Axis 2: scope_or_limitation_disposition_verdict
    k_g = _valid_float(metrics.get("kappa_ipw_ds_or_gemma"))
    k_q = _valid_float(metrics.get("kappa_ipw_ds_or_qwen"))
    max_k_ipw = max(k_g, k_q) if (k_g is not None and k_q is not None) else None

    opt_iii = (
        _ge(max_k_ipw, 0.65)
        and _ge(metrics.get("p_ds_or_yes_given_gemma_only"), 0.55)
        and _ge(metrics.get("p_non_lim_role_given_ds_or_yes"), 0.35)
    )
    opt_ii = (
        (not opt_iii)
        and _ge(metrics.get("p_ds_or_no_given_gemma_only"), 0.45)
        and _ge(metrics.get("relabel_kappa_ds_flags_limitation"), 0.85)
        and _ge(metrics.get("p_ds_flags_lim_yes_given_role_lim_and_both_no"), 0.40)
        and _ge(metrics.get("p_non_lim_role_given_ds_flags_lim_yes"), 0.35)
    )
    if opt_iii:
        scope_verdict = "keep_scope_or_limitation"
    elif opt_ii:
        scope_verdict = "replace_with_atomic_flags_limitation"
    else:
        scope_verdict = "drop_mark_keep_role_and_slow_layer"

    # Axis 3: epistemic_certainty_calibration_verdict
    ec_ready = (
        _ge(metrics.get("relabel_kappa_ds_epistemic_certainty"), 0.80)
        and _ge(metrics.get("p_ds_ec_no_given_gemma_only_boosted"), 0.50)
        and _ge(metrics.get("p_ds_ec_no_given_hard_neg_128"), 0.92)
    )
    ec_verdict = "ready_for_track2_topup" if ec_ready else "needs_threshold_tightening"

    # Axis 4: role_tiebreaker_diagnosis_verdict
    ctrl_ok = (
        _ge(metrics.get("control_role_kappa"), 0.80)
        and _ge(metrics.get("control_roles_1_4_kappa"), 0.80)
    )
    if not ctrl_ok:
        role_verdict = "destabilizes_core_roles_abort"
    elif _ge(metrics.get("top3_qwen_win_rate"), 0.60) and _le(metrics.get("three_way_split_rate"), 0.25):
        role_verdict = "confirms_gemma_bg_and_explain_overreach"
    else:
        role_verdict = "symmetric_or_three_way_ambiguity"

    return {
        "run_integrity_verdict": "valid_run",
        "scope_or_limitation_disposition_verdict": scope_verdict,
        "epistemic_certainty_calibration_verdict": ec_verdict,
        "role_tiebreaker_diagnosis_verdict": role_verdict,
    }


def _cohen_kappa(y1: list[str], y2: list[str], weights: list[float] | None = None) -> float | None:
    if not y1 or len(y1) != len(y2):
        return None
    w = [1.0] * len(y1) if weights is None else list(weights)
    total = sum(w)
    if total <= 0.0:
        return None
    labels = sorted(set(y1) | set(y2))
    po = sum(wi for a, b, wi in zip(y1, y2, w) if a == b) / total
    p1 = {c: sum(wi for a, wi in zip(y1, w) if a == c) / total for c in labels}
    p2 = {c: sum(wi for b, wi in zip(y2, w) if b == c) / total for c in labels}
    pe = sum(p1[c] * p2[c] for c in labels)
    denom = 1.0 - pe
    if abs(denom) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / denom


def _read_ok_decisions(journal_path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not journal_path.is_file():
        return out
    for row in _read_jsonl(journal_path):
        if row.get("status") != "ok":
            continue
        for dec in row.get("decisions", []):
            sid = dec.get("sent_id")
            if isinstance(sid, str):
                out[sid] = dec
    return out


def _confusion_matrix(pairs: list[tuple[str, str]], labels: tuple[str, ...]) -> dict[str, dict[str, int]]:
    mat = {a: {b: 0 for b in labels} for a in labels}
    for a, b in pairs:
        if a in mat and b in mat[a]:
            mat[a][b] += 1
    return mat


def _bootstrap_ci(
    doc_ids: list[str],
    stat_fn,
    *,
    draws: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict[str, float | None]:
    uniq_docs = sorted(set(doc_ids))
    if not uniq_docs or draws <= 0:
        return {"lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    n_docs = len(uniq_docs)
    vals: list[float] = []
    for _ in range(draws):
        sampled = rng.integers(0, n_docs, size=n_docs)
        counts = Counter(uniq_docs[int(i)] for i in sampled)
        v = stat_fn(counts)
        if v is not None and math.isfinite(v):
            vals.append(float(v))
    if not vals:
        return {"lo": None, "hi": None}
    lo, hi = np.percentile(vals, [2.5, 97.5], method="linear")
    return {"lo": float(lo), "hi": float(hi)}


def _scope_population_strata(complete_rows: list[dict]) -> Counter[str]:
    """Count complete-teacher scope_or_limitation strata consistently with build_batches() (excluding 'unsure')."""
    pop_strata: Counter[str] = Counter()
    for r in complete_rows:
        ms = r["marks"]["scope_or_limitation"]
        if ms["A"] == "yes" and ms["B"] == "no":
            pop_strata["scope_gemma_only"] += 1
        elif ms["A"] == "no" and ms["B"] == "yes":
            pop_strata["scope_qwen_only"] += 1
        elif ms["A"] == "yes" and ms["B"] == "yes":
            pop_strata["scope_both_yes"] += 1
        elif ms["A"] == "no" and ms["B"] == "no":
            if r["role"]["A"] == "state_limitation_or_caveat" or r["role"]["B"] == "state_limitation_or_caveat":
                pop_strata["scope_both_no_role_lim"] += 1
            else:
                pop_strata["scope_both_no_random"] += 1
    return pop_strata


def evaluate(
    *,
    ood_dir: Path = DEFAULT_OOD_DIR,
    out_dir: Path = DEFAULT_OUT,
    record_path: Path = DEFAULT_RECORD,
    boot_draws: int = BOOT_DRAWS,
    boot_seed: int = BOOT_SEED,
) -> dict:
    """Offline Step-2 evaluator: IPW kappas, 2000-draw doc cluster bootstrap, 8x8 matrices, 4 verdicts."""
    vf = verify_freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=record_path)
    ood_path = Path(ood_dir).resolve()
    out_path = Path(out_dir).resolve()

    manifest = json.loads((out_path / "batches_manifest.json").read_text(encoding="utf-8"))
    adj_summary = json.loads((out_path / "adjudicate_summary.json").read_text(encoding="utf-8"))
    table_rows = _read_jsonl(ood_path / "table_compat.jsonl")

    ds_roles = _read_ok_decisions(out_path / "adjudicate_roles.jsonl")
    ds_marks = _read_ok_decisions(out_path / "adjudicate_marks.jsonl")
    rel_roles = _read_ok_decisions(out_path / "relabel_roles.jsonl")
    rel_marks = _read_ok_decisions(out_path / "relabel_marks.jsonl")

    row_by_sid = {
        _sent_id(r["doc"], r["section"], int(r["index"])): r
        for r in table_rows
    }
    complete_rows = [r for r in table_rows if r.get("teacher_complete")]

    # Coverage across frozen target slices
    role_target_ids = list(manifest["role_target_strata"].keys())
    scope_target_ids = list(manifest["scope_slice_strata"].keys())
    ec_target_ids = list(manifest["ec_slice_strata"].keys())

    cov_role = sum(1 for sid in role_target_ids if sid in ds_roles) / max(len(role_target_ids), 1)
    cov_scope = sum(1 for sid in scope_target_ids if sid in ds_marks) / max(len(scope_target_ids), 1)
    cov_ec = sum(1 for sid in ec_target_ids if sid in ds_marks) / max(len(ec_target_ids), 1)
    adjudication_coverage = min(cov_role, cov_scope, cov_ec)

    # Relabel stability
    rel_role_pairs = [
        (ds_roles[sid]["primary_role"], rel_roles[sid]["primary_role"])
        for sid in rel_roles
        if sid in ds_roles
    ]
    relabel_role_exact = (
        sum(1 for a, b in rel_role_pairs if a == b) / len(rel_role_pairs)
        if rel_role_pairs else None
    )
    rel_mark_ec_pairs = [
        (ds_marks[sid]["epistemic_certainty"], rel_marks[sid]["epistemic_certainty"])
        for sid in rel_marks
        if sid in ds_marks
    ]
    rel_mark_fl_pairs = [
        (ds_marks[sid]["flags_limitation"], rel_marks[sid]["flags_limitation"])
        for sid in rel_marks
        if sid in ds_marks
    ]
    rel_mark_exact_hits = [
        ds_marks[sid]["epistemic_certainty"] == rel_marks[sid]["epistemic_certainty"]
        and ds_marks[sid]["flags_limitation"] == rel_marks[sid]["flags_limitation"]
        and ds_marks[sid]["scope_bounded"] == rel_marks[sid]["scope_bounded"]
        for sid in rel_marks
        if sid in ds_marks
    ]
    relabel_mark_exact = (
        sum(1 for x in rel_mark_exact_hits if x) / len(rel_mark_exact_hits)
        if rel_mark_exact_hits else None
    )
    relabel_kappa_fl = _cohen_kappa([a for a, _ in rel_mark_fl_pairs], [b for _, b in rel_mark_fl_pairs])
    relabel_kappa_ec = _cohen_kappa([a for a, _ in rel_mark_ec_pairs], [b for _, b in rel_mark_ec_pairs])

    # Scope / limitation IPW population reconstruction over complete_rows (excludes ('unsure', 'no') consistently)
    pop_strata = _scope_population_strata(complete_rows)

    sampled_strata: Counter[str] = Counter()
    for sid, st in manifest["scope_slice_strata"].items():
        if sid in ds_marks:
            sampled_strata[st] += 1

    ipw_ds_or: list[str] = []
    ipw_gemma: list[str] = []
    ipw_qwen: list[str] = []
    ipw_w: list[float] = []
    ipw_docs: list[str] = []

    gemma_only_or: list[str] = []
    role_lim_both_no_fl: list[str] = []
    ds_or_yes_non_lim: list[bool] = []
    ds_fl_yes_non_lim: list[bool] = []

    for sid, st in manifest["scope_slice_strata"].items():
        if sid not in ds_marks or sid not in row_by_sid:
            continue
        r = row_by_sid[sid]
        dm = ds_marks[sid]
        ds_or = "yes" if (dm["flags_limitation"] == "yes" or dm["scope_bounded"] == "yes") else "no"
        w = pop_strata[st] / max(sampled_strata[st], 1)
        ipw_ds_or.append(ds_or)
        ipw_gemma.append(r["marks"]["scope_or_limitation"]["A"])
        ipw_qwen.append(r["marks"]["scope_or_limitation"]["B"])
        ipw_w.append(w)
        ipw_docs.append(r["doc"])

        if st == "scope_gemma_only":
            gemma_only_or.append(ds_or)
        if st == "scope_both_no_role_lim":
            role_lim_both_no_fl.append(dm["flags_limitation"])

        eff_role = ds_roles[sid]["primary_role"] if sid in ds_roles else r.get("agreed_role")
        if ds_or == "yes" and eff_role is not None:
            ds_or_yes_non_lim.append(eff_role != "state_limitation_or_caveat")
        if dm["flags_limitation"] == "yes" and eff_role is not None:
            ds_fl_yes_non_lim.append(eff_role != "state_limitation_or_caveat")

    kappa_ipw_gemma = _cohen_kappa(ipw_ds_or, ipw_gemma, ipw_w)
    kappa_ipw_qwen = _cohen_kappa(ipw_ds_or, ipw_qwen, ipw_w)
    p_ds_or_yes_gemma_only = (
        sum(1 for x in gemma_only_or if x == "yes") / len(gemma_only_or) if gemma_only_or else None
    )
    p_ds_or_no_gemma_only = (
        sum(1 for x in gemma_only_or if x == "no") / len(gemma_only_or) if gemma_only_or else None
    )
    p_fl_yes_role_lim_both_no = (
        sum(1 for x in role_lim_both_no_fl if x == "yes") / len(role_lim_both_no_fl)
        if role_lim_both_no_fl else None
    )
    p_non_lim_given_ds_or = (
        sum(1 for x in ds_or_yes_non_lim if x) / len(ds_or_yes_non_lim) if ds_or_yes_non_lim else None
    )
    p_non_lim_given_ds_fl = (
        sum(1 for x in ds_fl_yes_non_lim if x) / len(ds_fl_yes_non_lim) if ds_fl_yes_non_lim else None
    )

    # Epistemic certainty metrics
    ec_gemma_only: list[str] = []
    ec_hard_negs: list[str] = []
    ec_both_yes_vals: list[str] = []
    for sid, st in manifest["ec_slice_strata"].items():
        if sid not in ds_marks:
            continue
        val = ds_marks[sid]["epistemic_certainty"]
        if st == "ec_gemma_only":
            ec_gemma_only.append(val)
        elif st.startswith("ec_hard_neg_"):
            ec_hard_negs.append(val)
        elif st == "ec_both_yes":
            ec_both_yes_vals.append(val)

    p_ec_no_gemma_only = (
        sum(1 for x in ec_gemma_only if x == "no") / len(ec_gemma_only) if ec_gemma_only else None
    )
    p_ec_no_hard_neg = (
        sum(1 for x in ec_hard_negs if x == "no") / len(ec_hard_negs) if ec_hard_negs else None
    )

    # Role tie-breaker metrics
    ctrl_ds: list[str] = []
    ctrl_loc: list[str] = []
    ctrl_docs: list[str] = []
    ctrl_14_ds: list[str] = []
    ctrl_14_loc: list[str] = []

    top3_asym_qwen_wins: list[bool] = []
    top3_three_way: list[bool] = []
    all_disag_three_way: list[bool] = []
    pairs_ds_gemma: list[tuple[str, str]] = []
    pairs_ds_qwen: list[tuple[str, str]] = []
    by_super: dict[str, dict[str, list]] = defaultdict(lambda: {"ctrl_ds": [], "ctrl_loc": [], "qwen_wins": [], "three_way": []})

    for sid, st in manifest["role_target_strata"].items():
        if sid not in ds_roles or sid not in row_by_sid:
            continue
        r = row_by_sid[sid]
        ra, rb = r["role"]["A"], r["role"]["B"]
        rds = ds_roles[sid]["primary_role"]
        sd = r["super_domain"]
        pairs_ds_gemma.append((rds, ra))
        pairs_ds_qwen.append((rds, rb))

        if st == "role_agreed_control":
            ctrl_ds.append(rds)
            ctrl_loc.append(ra)
            ctrl_docs.append(r["doc"])
            by_super[sd]["ctrl_ds"].append(rds)
            by_super[sd]["ctrl_loc"].append(ra)
            if ra in CORE_ROLES_1_4:
                ctrl_14_ds.append(rds)
                ctrl_14_loc.append(ra)
        else:
            is_3way = rds not in (ra, rb)
            all_disag_three_way.append(is_3way)
            by_super[sd]["three_way"].append(is_3way)
            if (ra, rb) in TOP3_SYMMETRIC_PAIRS:
                top3_three_way.append(is_3way)
            if (ra, rb) in TOP3_ASYMMETRIC_PAIRS:
                q_win = rds == rb
                top3_asym_qwen_wins.append(q_win)
                by_super[sd]["qwen_wins"].append(q_win)

    control_role_kappa = _cohen_kappa(ctrl_ds, ctrl_loc)
    control_roles_1_4_kappa = _cohen_kappa(ctrl_14_ds, ctrl_14_loc)
    top3_qwen_win_rate = (
        sum(1 for x in top3_asym_qwen_wins if x) / len(top3_asym_qwen_wins)
        if top3_asym_qwen_wins else None
    )
    three_way_split_rate = (
        sum(1 for x in top3_three_way if x) / len(top3_three_way)
        if top3_three_way else (
            sum(1 for x in all_disag_three_way if x) / len(all_disag_three_way)
            if all_disag_three_way else None
        )
    )

    # Whole-document cluster bootstrap CIs
    all_docs = [r["doc"] for r in complete_rows]
    ctrl_ci = _bootstrap_ci(
        all_docs,
        lambda counts: _cohen_kappa(
            [y for y, d in zip(ctrl_ds, ctrl_docs) for _ in range(counts.get(d, 0))],
            [y for y, d in zip(ctrl_loc, ctrl_docs) for _ in range(counts.get(d, 0))],
        ),
        draws=boot_draws,
        seed=boot_seed,
    )
    ipw_gemma_ci = _bootstrap_ci(
        all_docs,
        lambda counts: _cohen_kappa(
            [y for y, d in zip(ipw_ds_or, ipw_docs) for _ in range(counts.get(d, 0))],
            [y for y, d in zip(ipw_gemma, ipw_docs) for _ in range(counts.get(d, 0))],
            [w for w, d in zip(ipw_w, ipw_docs) for _ in range(counts.get(d, 0))],
        ),
        draws=boot_draws,
        seed=boot_seed + 1,
    )

    # 2-of-3 consensus MV-84 OOD role kappa
    mv84_consensus_kappa = None
    mv84_consensus_n = 0
    npz_path = ood_path / "mv84_predictions.npz"
    if npz_path.is_file():
        preds = np.load(npz_path)
        if "shared__role" in preds and preds["shared__role"].shape[2] == len(table_rows):
            mv84_pred_idx = preds["shared__role"].mean(axis=(0, 1)).argmax(axis=1)
            y_cons: list[str] = []
            y_mv84: list[str] = []
            for idx, r in enumerate(table_rows):
                if not r.get("teacher_complete"):
                    continue
                sid = _sent_id(r["doc"], r["section"], int(r["index"]))
                ra, rb = r["role"]["A"], r["role"]["B"]
                if ra == rb:
                    cons = ra
                elif sid in ds_roles:
                    rds = ds_roles[sid]["primary_role"]
                    if rds == ra or rds == rb:
                        cons = rds
                    else:
                        continue  # true 3-way split excluded from 2-of-3 consensus
                else:
                    continue
                y_cons.append(cons)
                y_mv84.append(ROLE_CLASSES[int(mv84_pred_idx[idx])])
            mv84_consensus_n = len(y_cons)
            mv84_consensus_kappa = _cohen_kappa(y_cons, y_mv84)

    adj_model = adj_summary.get("model")
    all_rates_eval = vf["freeze"]["d094_pricing"].get("all_model_rates", {})
    eval_run_cap = (
        float(all_rates_eval[adj_model]["track1_run_cap_usd"])
        if isinstance(adj_model, str) and adj_model in all_rates_eval
        else float(vf["freeze"]["d094_pricing"]["run_cap_usd"])
    )

    flat_metrics = {
        "adjudication_coverage": adjudication_coverage,
        "coverage_roles": cov_role,
        "coverage_scope": cov_scope,
        "coverage_ec": cov_ec,
        "relabel_role_exact": relabel_role_exact,
        "relabel_mark_exact": relabel_mark_exact,
        "actual_spend_usd": float(adj_summary.get("actual_spend_usd", 0.0)),
        "run_cap_usd": eval_run_cap,
        "i9_violations": int(vf["i9_violations"]),
        "kappa_ipw_ds_or_gemma": kappa_ipw_gemma,
        "kappa_ipw_ds_or_qwen": kappa_ipw_qwen,
        "p_ds_or_yes_given_gemma_only": p_ds_or_yes_gemma_only,
        "p_ds_or_no_given_gemma_only": p_ds_or_no_gemma_only,
        "relabel_kappa_ds_flags_limitation": relabel_kappa_fl,
        "p_ds_flags_lim_yes_given_role_lim_and_both_no": p_fl_yes_role_lim_both_no,
        "p_non_lim_role_given_ds_or_yes": p_non_lim_given_ds_or,
        "p_non_lim_role_given_ds_flags_lim_yes": p_non_lim_given_ds_fl,
        "relabel_kappa_ds_epistemic_certainty": relabel_kappa_ec,
        "p_ds_ec_no_given_gemma_only_boosted": p_ec_no_gemma_only,
        "p_ds_ec_no_given_hard_neg_128": p_ec_no_hard_neg,
        "p_ds_ec_yes_given_both_yes": (
            sum(1 for x in ec_both_yes_vals if x == "yes") / len(ec_both_yes_vals)
            if ec_both_yes_vals else None
        ),
        "control_role_kappa": control_role_kappa,
        "control_roles_1_4_kappa": control_roles_1_4_kappa,
        "top3_qwen_win_rate": top3_qwen_win_rate,
        "three_way_split_rate": three_way_split_rate,
    }
    verdicts = evaluate_verdicts(flat_metrics)

    super_breakdown = {}
    for sd, d in sorted(by_super.items()):
        super_breakdown[sd] = {
            "control_role_kappa": _cohen_kappa(d["ctrl_ds"], d["ctrl_loc"]),
            "top3_qwen_win_rate": (
                sum(1 for x in d["qwen_wins"] if x) / len(d["qwen_wins"]) if d["qwen_wins"] else None
            ),
            "three_way_split_rate": (
                sum(1 for x in d["three_way"] if x) / len(d["three_way"]) if d["three_way"] else None
            ),
            "n_controls": len(d["ctrl_ds"]),
            "n_top3_asym": len(d["qwen_wins"]),
        }

    results = {
        "row": ROW,
        "decision": DECISION,
        "version": VERSION,
        "disclaimer": DISCLAIMER,
        "freeze_sha256": vf["freeze_sha256"],
        "bootstrap": {"draws": boot_draws, "seed": boot_seed, "unit": "document", "percentile_method": "linear"},
        "metrics": flat_metrics,
        "bootstrap_ci": {
            "control_role_kappa": ctrl_ci,
            "kappa_ipw_ds_or_gemma": ipw_gemma_ci,
        },
        "verdicts": verdicts,
        "confusion_matrices": {
            "ds_vs_gemma_8x8": _confusion_matrix(pairs_ds_gemma, ROLE_CLASSES[:8]),
            "ds_vs_qwen_8x8": _confusion_matrix(pairs_ds_qwen, ROLE_CLASSES[:8]),
            "ds_vs_gemma_9x9": _confusion_matrix(pairs_ds_gemma, ROLE_CLASSES),
            "ds_vs_qwen_9x9": _confusion_matrix(pairs_ds_qwen, ROLE_CLASSES),
        },
        "super_domain_breakdown": super_breakdown,
        "mv84_consensus_role_kappa": mv84_consensus_kappa,
        "mv84_consensus_n": mv84_consensus_n,
    }
    _atomic_json(out_path / "results.json", results)
    return results


# --- 9. CLI ---------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OOD-02 (D-117 Track 1) Blinded DeepSeek 3rd-Judge Tie-Breaker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("freeze", "verify-freeze", "build-batches", "adjudicate", "evaluate"):
        sp = sub.add_parser(name)
        sp.add_argument("--ood-dir", type=Path, default=DEFAULT_OOD_DIR)
        sp.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
        sp.add_argument("--record", type=Path, default=DEFAULT_RECORD)
        if name in ("freeze", "adjudicate"):
            sp.add_argument("--model", default=DEEPSEEK_PRIMARY_MODEL, choices=sorted(D094_MODEL_PRICING.keys()))
        if name == "adjudicate":
            sp.add_argument("--timeout", type=float, default=120.0)
        if name == "evaluate":
            sp.add_argument("--boot-draws", type=int, default=BOOT_DRAWS)
            sp.add_argument("--boot-seed", type=int, default=BOOT_SEED)

    args = parser.parse_args(argv)
    if args.cmd == "freeze":
        out = freeze(ood_dir=args.ood_dir, out_dir=args.out_dir, record_path=args.record, model=args.model)
    elif args.cmd == "verify-freeze":
        out = verify_freeze(ood_dir=args.ood_dir, out_dir=args.out_dir, record_path=args.record)
        out = {k: v for k, v in out.items() if k != "freeze"}
    elif args.cmd == "build-batches":
        out = build_batches(ood_dir=args.ood_dir, out_dir=args.out_dir, record_path=args.record)
    elif args.cmd == "adjudicate":
        out = adjudicate(
            ood_dir=args.ood_dir,
            out_dir=args.out_dir,
            record_path=args.record,
            model=args.model,
            timeout=args.timeout,
        )
    elif args.cmd == "evaluate":
        out = evaluate(
            ood_dir=args.ood_dir,
            out_dir=args.out_dir,
            record_path=args.record,
            boot_draws=args.boot_draws,
            boot_seed=args.boot_seed,
        )
    else:
        raise SystemExit(f"unknown command: {args.cmd}")

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
