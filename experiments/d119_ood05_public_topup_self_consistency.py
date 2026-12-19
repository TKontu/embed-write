"""OOD-05 (D-117 Track (b) / D-119): self-consistency-filtered public training top-up set.

Caller: CLI (`python -m experiments.d119_ood05_public_topup_self_consistency <subcommand>`);
unwired by design. MV-122's `load_topup` reads `topup_dataset.jsonl` (one row per section) only when
`results.json` says `topup_gate_verdict == "topup_gate_passed"` and the dataset hash matches.
`topup_sentences.jsonl` is the per-sentence audit trail.

Public open-license text only (invariant I9): every path must be the OOD-01 public pool or this
row's own output directory. Sentences OOD-01 evaluates on are never candidates, and no local-teacher
label is read. Each candidate gets two blinded DeepSeek reads with the same definitions but another
framing and order; a label is kept only when both reads agree.

Step 1 (`freeze`, `verify-freeze`) hashes raw bytes only: no upstream file is parsed, no request is
sent, nothing is spent. Step 2 is `build-batches` -> `adjudicate --allow-cloud` -> `evaluate`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.error
from urllib.parse import urlsplit

from experiments import d117_ood02_deepseek_tiebreaker as tb

ROW = "OOD-05"
DECISION = "D-119"
VERSION = "d119-ood05-public-topup-self-consistency-v2"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OOD_DIR = Path("/work/embed-write/output/public-ood-eval")
DEFAULT_OUT = Path("/work/embed-write/output/public-ood-topup")
DEFAULT_RECORD = REPO_ROOT / "experiments/preregistration/d119_ood05_public_topup_self_consistency.json"
DEFAULT_ENV_FILE = Path("/work/embed-write/.env")
ALLOWED_POOL_ROOT = DEFAULT_OOD_DIR
ALLOWED_OUT_ROOT = DEFAULT_OUT

DISCLAIMER = (
    "LLM-built / provisional (D-110, D-115, D-117, D-119). Labels come from one cloud judge agreeing "
    "with itself, which measures stability, not correctness. Public arXiv CC BY and Project Gutenberg "
    "text only; no private corpus text and no locked test_half document is read or sent (I9). Carries "
    "no expert or operator judgment, is NOT a gate pass, and decides nothing for MV-33, MV-43, MV-44 "
    "or MV-46."
)

# --- Pinned inputs (digests published in d116-public-ood-eval-results-r313.md) -----------------------

EXPECTED_POOL_SHA256 = {
    "manifest.json": "8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61",
    "sections.jsonl": "9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc",
    "eval_plan.json": "b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d",
}
CODE_FILES = (
    "experiments/d119_ood05_public_topup_self_consistency.py",
    "experiments/d117_ood02_deepseek_tiebreaker.py",
    "service/network_guard.py",
)
# Narrower than OOD-01's own allowlist: D-119 says CC BY, so share-alike documents are left out.
TOPUP_LICENSES = ("CC BY 4.0", "CC-BY-4.0", "Public Domain (Project Gutenberg)", "PUBLIC-DOMAIN-GUTENBERG")
SOURCE_HOSTS = ("arxiv.org", "export.arxiv.org", "gutenberg.org", "www.gutenberg.org")
# MV-122's source names: a document has one only when its licence and its host belong together.
TOPUP_SOURCES = {"arxiv_cc_by": (TOPUP_LICENSES[:2], SOURCE_HOSTS[:2]),
                 "project_gutenberg": (TOPUP_LICENSES[2:], SOURCE_HOSTS[2:])}

STEP2_FILES = ("adjudicate.lock", "adjudicate_summary.json", "batches_manifest.json", "journal.jsonl",
               "results.json", "smoke_result.json", "spend_ledger.jsonl", "topup_dataset.jsonl",
               "topup_sentences.jsonl")

# --- Heads, candidate strata and seeds ---------------------------------------------------------------

ROLE_HEADS = tb.ROLE_CLASSES[:8]  # "other" is a valid answer but never a training label
MARK_HEADS = ("epistemic_certainty", "boosted")  # scope_or_limitation is excluded (D-117 Option (i))
DATASET_MARKS = ("epistemic_certainty",)  # `boosted` is no head of MV-122's schema; audit trail only

DRAW_SEED = 119001
MIN_WORDS, MAX_WORDS = 6, 80
MAX_PER_DOC_PER_STRATUM = 15

_CUES = {
    "compare": r"\b(compared (?:to|with)|whereas|in contrast|by contrast|unlike|outperform\w*|similar to|than)\b",
    "define": r"\b(defined as|denotes?|refers? to|we define|is called|are called|termed|classified|"
              r"categori[sz]ed|divided into|consists? of)\b",
    "propose": r"\b(should|ought to|recommend\w*|future (?:work|research|studies)|we propose)\b",
    "limitation": r"\b(limitations?|limited|caveats?|cannot|unable|fails? to|failed|does not (?:account|capture|"
                  r"consider|include)|beyond the scope|restricted to)\b",
    "method": r"\b(we (?:use|used|apply|applied|train|trained|measure|measured|compute|computed|collect|"
              r"collected|estimate|estimated)|procedure|algorithm|protocol|(?:was|were|is|are) (?:computed|"
              r"calculated|trained|sampled|estimated|measured|collected))\b",
    "finding": r"\b(we (?:find|found|observe|observed|show)|results?|increased?|decreased?|reduced|shown? in|"
               r"theorem|proposition)\b",
    "background": r"(\bet al\b|\bprevious(?:ly)?\b|\bprior\b|\bstudies\b|\bliterature\b|\bhistorically\b|"
                  r"\bsection \d|\(\d{4}\)|\[\d+)",
    "explain": r"\b(because|due to|caused by|therefore|thus|leads? to|owing to|as a result|arises? from)\b",
    "certainty": r"\b(conclusively|undoubtedly|unmistakabl[ye]|indisputabl[ye]|irrefutabl[ye]|unequivocal(?:ly)?|"
                 r"beyond (?:any )?doubt|without (?:a )?doubt|no doubt|definitively|definitely|strongly confirms?|"
                 r"clearly (?:demonstrat|establish|confirm|prov|show|indicat)\w*)\b",
    "booster": r"\b(clearly|certainly|surely|obviously|evidently|indeed|undeniabl[ye]|must|prov(?:e|es|ed|en)|"
               r"demonstrates?)\b",
    "hard_negative": r"\b(crucial|critical|essential|compelling|robust|superior|remarkabl[ye]|highly|sharply|"
                     r"dramatically|substantially|markedly|significant(?:ly)?|strictly)\b",
}
CUES = {name: re.compile(rx, re.IGNORECASE) for name, rx in _CUES.items()}

# (stratum, cues that must all match, quota). Drawn in this order; a sentence is drawn once per kind.
ROLE_STRATA = (
    ("rare_compare", ("compare",), 250),
    ("rare_define", ("define",), 250),
    ("rare_propose", ("propose",), 120),
    ("rare_limitation", ("limitation",), 150),
    ("pair_background_method", ("background", "method"), 150),
    ("pair_background_finding", ("background", "finding"), 150),
    ("pair_explain_finding", ("explain", "finding"), 150),
    ("unfiltered", (), 130),
)
MARK_STRATA = (
    ("certainty_cue", ("certainty",), 200),
    ("booster_cue", ("booster",), 150),
    ("hard_negative_cue", ("hard_negative",), 150),
)
STRATA = {"role": ROLE_STRATA, "mark": MARK_STRATA}
QUOTA_SCALES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
PLANNED_ROLE_CANDIDATES = sum(quota for _, _, quota in ROLE_STRATA)  # 1350

# --- Judge, pricing and budget (D-094 / D-117) -------------------------------------------------------

MODEL = "deepseek-v4-pro"
PRICING_VERIFIED_DATE = "2026-12-18"
PRIOR_PROJECT_SPEND_USD = 3.41
CUMULATIVE_CEILING_USD = 48.0
RUN_CAP_USD = 10.0
PREFLIGHT_TARGET_USD = 8.0  # build-batches shrinks quotas to this; leaves room for retries
EST_TOKENS_PER_BYTE = 0.30
EST_OUTPUT_TOKENS_PER_TARGET = 110  # OOD-02 measured about 87
MAX_ATTEMPTS = tb.MAX_PARSE_ATTEMPTS
MAX_CONSECUTIVE_TRANSPORT_ERRORS = 5
RETRY_SLEEP_S = 2.0

# --- Pre-registered gate -----------------------------------------------------------------------------

MIN_READ_COVERAGE = 0.95
MIN_ROLE_ACCEPTANCE = 0.60
MIN_ROLE_ACCEPTED, MIN_ROLE_ACCEPTED_LOWER = 500, 250  # planned value, lower bound of the effective one
ROLE_HEAD_FLOOR, ROLE_HEAD_FLOOR_LOWER = 40, 20
MIN_ROLE_HEADS_AT_FLOOR = 6
MIN_MARK_AGREEMENT = 0.95
MARK_POSITIVE_FLOOR = 30
MARK_POSITIVE_DOC_FLOOR = 10
SMOKE_MIN_ROLE, SMOKE_MIN_MARK = 0.75, 0.80

AMENDMENT_1 = {
    "title": "Planner Amendment 1 (pre-run)",
    "authority": "planner, supervised round 257; delegated (D-031) under D-123 item 5",
    "what_changed": [
        "min_role_accepted and role_head_floor follow the number of role candidates the pool yields",
        "topup_dataset.jsonl holds one row per section in MV-122's row format; the per-sentence rows move "
        "to topup_sentences.jsonl",
        "results.json carries topup_gate_verdict and i9_violations at top level",
    ],
    "why": "The count floors assumed 1350 role candidates and the public pool yields 837, so the gate would "
           "probably fail for a reason that says nothing about label quality; and MV-122's reader refused "
           "the per-sentence output.",
    "known_when_fixed": {
        "basis": "input-side dry run of the D-034 audit of PR #1640, recomputed by the lane without printing "
                 "or storing text",
        "role_candidates": 837, "requests": 1016, "estimate_usd": 5.50,
        "certainty_cue_candidates": 55, "certainty_cue_documents": 11, "judge_replies": 0,
    },
    "unchanged": "min_role_heads_at_floor, acceptance and coverage minima, mark and smoke floors, integrity "
                 "rules, budget, prompts, seeds, quotas, strata and cue patterns",
    "supersedes_version": "d119-ood05-public-topup-self-consistency-v1",
    "supersedes_freeze_sha256": "6a2c374b59344a8e1a548058baa81bcb28802022afe0e8da717e7350dedc1481",
}


# --- Prompts: read 1 is OOD-02's, read 2 keeps every definition and changes framing and order --------

def split_role_prompt(prompt: str) -> tuple[str, list[str], str]:
    """Split a role prompt into (intro, the nine numbered definitions, output contract)."""
    head, contract = prompt.split("\n\nOutput ONLY", 1)
    parts = re.split(r"\n(?=\d\. \")", head)
    return parts[0], parts[1:], "Output ONLY" + contract


def _second_role_prompt() -> str:
    _, definitions, contract = split_role_prompt(tb.ROLE_SYSTEM_PROMPT)
    intro = (
        "You are a careful second annotator of rhetorical function in public academic papers and "
        "non-fiction prose. Work by elimination: for each sentence in `targets`, rule out every label "
        "whose definition it does not meet, then give the one label that remains best supported as "
        "`primary_role`. Use `section_context` only to resolve pronouns, tense, and what belongs to the "
        "present work vs. external prior work. The label numbers are names that the rules refer to; the "
        "order in which the labels are listed carries no preference."
    )
    return "\n".join([intro, *definitions[::-1]]) + "\n\n" + contract


def _field_one() -> str:
    """OOD-02's `epistemic_certainty` definition, verbatim."""
    text = tb.MARK_SYSTEM_PROMPT
    return text[text.index("FIELD 1"):text.index("FIELD 2")].split("\n", 1)[1].strip()


_BOOSTED = (
    'Mark "yes" ONLY when an explicit lexical certainty or emphatic epistemic booster appears ("clearly", '
    '"undoubtedly", "conclusively", "definitely", "must", "strongly confirms", "unmistakably") that '
    'amplifies certainty or evidential force. Mark "no" for plain declarative assertions, ordinary strong '
    'adjectives ("major", "large", "significant"), value judgments ("effective", "critical"), and mere '
    "factual certainty without an explicit epistemic booster."
)
_EC_RULE_ENUM = " | ".join(f'"{r}"' for r in sorted(tb.EC_RULES))


def _mark_prompt(intro: str, order: tuple[str, ...]) -> str:
    text = {"epistemic_certainty": _field_one(), "boosted": _BOOSTED}
    schema = {"epistemic_certainty": ['"epistemic_certainty": "yes" | "no"', f'"ec_rule": {_EC_RULE_ENUM}'],
              "boosted": ['"boosted": "yes" | "no"']}
    fields = "\n\n".join(f"FIELD `{h}`:\n{text[h]}" for h in order)
    keys = ",\n      ".join(['"sent_id": "<exact sent_id from input>"', *(k for h in order for k in schema[h])])
    return (
        f"{intro}\n\n{fields}\n\n"
        '`ec_rule` is "explicit_epistemic_booster" if and only if `epistemic_certainty` is "yes"; otherwise '
        "it names the exclusion that applies.\n\n"
        "Output ONLY a valid json object matching this exact schema (no markdown fences, no extra keys):\n"
        '{\n  "decisions": [\n    {\n      ' + keys + "\n    }\n  ]\n}"
    )


ROLE_PROMPTS = {1: tb.ROLE_SYSTEM_PROMPT, 2: _second_role_prompt()}
MARK_PROMPTS = {
    1: _mark_prompt(
        "You are an expert epistemic and discourse adjudicator evaluating sentences from public academic "
        "papers and non-fiction prose in strict json format. For each target sentence in `targets` (using "
        "`section_context` only to resolve coreference and authorial stance), evaluate TWO independent "
        'binary ("yes" | "no") fields. When in doubt on any field, mark "no".', MARK_HEADS),
    2: _mark_prompt(
        "You are a careful second annotator of certainty language in public academic papers and "
        "non-fiction prose. For each sentence in `targets`, first look for the exact words that could "
        "justify a \"yes\", then try to refute them with the stated exclusions; answer \"yes\" only if they "
        "survive. Judge the two fields separately. Use `section_context` only to resolve references and "
        'whose view is expressed. When in doubt, answer "no".', MARK_HEADS[::-1]),
}
PROMPTS = {"role": ROLE_PROMPTS, "mark": MARK_PROMPTS}


def parse_mark_response(raw_text: str, expected_ids: list[str]) -> dict:
    """Strict parser for the two-field mark schema, with the same result shape as OOD-02's parsers."""
    valid: dict[str, dict] = {}
    errors: list[str] = []
    try:
        obj = json.loads(tb._strip_json_reply(raw_text))
        items = obj["decisions"]
        if set(obj) != {"decisions"} or not isinstance(items, list):
            raise ValueError
    except (ValueError, TypeError, KeyError):
        items = []
        errors.append("schema_mismatch")
    for i, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != {"sent_id", "ec_rule", *MARK_HEADS}:
            errors.append(f"item[{i}]:key_mismatch")
            continue
        sid, rule = item["sent_id"], item["ec_rule"]
        if sid not in expected_ids or sid in valid:
            errors.append(f"item[{i}]:unexpected_or_duplicate_sent_id")
        elif any(item[h] not in ("yes", "no") for h in MARK_HEADS) or rule not in tb.EC_RULES:
            errors.append(f"item[{i}]:invalid_value")
        elif (item["epistemic_certainty"] == "yes") != (rule == "explicit_epistemic_booster"):
            errors.append(f"item[{i}]:ec_rule_contradiction")
        else:
            valid[sid] = item
    missing = [s for s in expected_ids if s not in valid]
    status = "ok" if not missing and not errors else ("partial" if valid else "error")
    return {"status": status, "decisions": valid, "missing_sent_ids": missing, "errors": errors}


PARSERS = {"role": tb.parse_role_response, "mark": parse_mark_response}


# --- Self-consistency filter -------------------------------------------------------------------------

def accept_role(first: dict | None, second: dict | None) -> str | None:
    """The role both reads chose, or None when a read is missing, they differ, or it is `other`."""
    if first is None or second is None or first["primary_role"] != second["primary_role"]:
        return None
    return first["primary_role"] if first["primary_role"] in ROLE_HEADS else None


def accept_marks(first: dict | None, second: dict | None) -> dict[str, str | None]:
    """Per head: the value both reads gave, else None."""
    if first is None or second is None:
        return dict.fromkeys(MARK_HEADS)
    return {h: first[h] if first[h] == second[h] else None for h in MARK_HEADS}


def role_floors(n: object) -> tuple[int, int] | None:
    """Effective (min_role_accepted, role_head_floor) for `n` role candidates; None when `n` is no count.

    Integer arithmetic: ceil(planned * min(1, n / P)) must not depend on float rounding.
    """
    if not _is_int(n) or n <= 0:
        return None
    n, plan = min(n, PLANNED_ROLE_CANDIDATES), PLANNED_ROLE_CANDIDATES
    return (max(MIN_ROLE_ACCEPTED_LOWER, -(-MIN_ROLE_ACCEPTED * n // plan)),
            max(ROLE_HEAD_FLOOR_LOWER, -(-ROLE_HEAD_FLOOR * n // plan)))


# --- I9 path guard and Step 1 freeze -----------------------------------------------------------------

def _assert_public_paths(ood_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Both directories must resolve to exactly the two public roots of this row."""
    ood, out = Path(ood_dir).resolve(), Path(out_dir).resolve()
    if ood != Path(ALLOWED_POOL_ROOT).resolve():
        raise ValueError(f"I9 violation: {ood} is not the verified public pool")
    if out != Path(ALLOWED_OUT_ROOT).resolve():
        raise ValueError(f"I9 violation: {out} is not this row's output directory")
    return ood, out


def _pool_digests(ood: Path) -> dict:
    """Raw-byte digests of the pinned pool files plus one digest over the raw downloads."""
    files = {}
    for name in EXPECTED_POOL_SHA256:
        real = Path(os.path.realpath(ood / name))
        if not tb._is_within(real, ood):
            raise ValueError(f"I9 violation: {name} resolves outside the public pool")
        if not real.is_file():
            raise SystemExit(f"refused: missing pinned pool file {name}")
        files[name] = tb._sha256_file(real)
    if files != EXPECTED_POOL_SHA256:
        raise SystemExit("refused: pool files differ from the published OOD-01 digests")
    tree = hashlib.sha256()
    names = sorted(os.listdir(ood / "raw"))
    for name in names:
        real = Path(os.path.realpath(ood / "raw" / name))
        if not tb._is_within(real, ood):
            raise ValueError("I9 violation: a raw file resolves outside the public pool")
        tree.update(f"{name}\0{tb._sha256_file(real)}\n".encode())
    return {"files": files, "raw_tree_sha256": tree.hexdigest(), "n_raw_files": len(names)}


def _step2_commands() -> list[str]:
    gq = '/work/gpuqueue/bin/gq run -c cpu:2 -e {est} -n "embed-write OOD-05 Step 2 {cmd}" -- '
    env = ("env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
           "PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m "
           "experiments.d119_ood05_public_topup_self_consistency ")
    args = (" --out /work/embed-write/output/public-ood-topup"
            " --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json")
    steps = (("verify-freeze", "5m", ""), ("build-batches", "5m", ""),
             ("adjudicate", "2h", " --allow-cloud"), ("evaluate", "5m", ""))
    return [gq.format(est=est, cmd=cmd) + env + cmd + args + extra for cmd, est, extra in steps]


def _freeze_body(ood: Path, out: Path) -> dict:
    """Everything the freeze pins except its timestamp and lease id; recomputed by verify-freeze."""
    return {
        "row": ROW, "decision": DECISION, "version": VERSION, "disclaimer": DISCLAIMER,
        "step2_run": False, "upstream_json_parsed": False, "np_load_called": False,
        "requests_sent": 0, "gpu_runs": 0, "actual_spend_usd": 0.0,
        "ood_dir": str(ood), "out_dir": str(out),
        "pool_sha256": _pool_digests(ood),
        "code_sha256": {f: tb._sha256_file(REPO_ROOT / f) for f in CODE_FILES},
        "prompt_sha256": {f"{kind}_read_{n}": tb._sha256_bytes(text.encode())
                          for kind, reads in PROMPTS.items() for n, text in reads.items()},
        "candidates": {
            "licenses": list(TOPUP_LICENSES), "source_hosts": list(SOURCE_HOSTS),
            "excluded": "every OOD-01 eval sentence (by position and by normalized text)",
            "role_heads": list(ROLE_HEADS), "mark_heads": list(MARK_HEADS),
            "excluded_heads": ["scope_or_limitation"],
            "strata": {k: [{"stratum": s, "cues": list(c), "quota": q} for s, c, q in v]
                       for k, v in STRATA.items()},
            "cue_patterns": dict(_CUES), "words": [MIN_WORDS, MAX_WORDS],
            "max_per_doc_per_stratum": MAX_PER_DOC_PER_STRATUM,
            "draw_seed": DRAW_SEED, "quota_scales": list(QUOTA_SCALES),
        },
        "self_consistency_filter": {
            "reads": 2,
            "read_1": "OOD-02 role prompt verbatim; marks in order epistemic_certainty, boosted",
            "read_2": "same definitions, elimination framing, reversed label/field order and target order",
            "role": "kept only when both reads give the same primary_role and it is not 'other'",
            "marks": "each head kept only when both reads give the same value",
            "unread": "a sentence missing either read is never kept",
        },
        "api": {"endpoint": tb.DEEPSEEK_API_URL, "model": MODEL, "temperature": tb.DEEPSEEK_TEMPERATURE,
                "extra_body": tb.DEEPSEEK_EXTRA_BODY, "max_targets_per_request": tb.MAX_TARGETS_PER_REQUEST,
                "max_output_tokens": tb.MAX_OUTPUT_TOKENS, "max_attempts": MAX_ATTEMPTS},
        "budget": {
            "run_cap_usd": RUN_CAP_USD, "preflight_target_usd": PREFLIGHT_TARGET_USD,
            "prior_project_spend_usd": PRIOR_PROJECT_SPEND_USD,
            "cumulative_ceiling_usd": CUMULATIVE_CEILING_USD,
            "pricing": tb.D094_MODEL_PRICING[MODEL], "pricing_source": tb.D094_PRICING_SOURCE,
            "pricing_verified_date": PRICING_VERIFIED_DATE,
            "est_tokens_per_byte": EST_TOKENS_PER_BYTE,
            "est_output_tokens_per_target": EST_OUTPUT_TOKENS_PER_TARGET,
        },
        "planner_amendment_1": AMENDMENT_1,
        "dataset": {
            "file": "topup_dataset.jsonl", "sources": list(TOPUP_SOURCES), "marks": list(DATASET_MARKS),
            "rows": "one per (doc, section) with at least one accepted label; `sentence` is the 0-based index "
                    "over the section's frames in paragraph order; `area` is the pool's domain",
            "row_format": {
                "doc": "str", "section": "str", "area": "str", "source": "one of sources", "heading": "str|null",
                "paragraphs": [{"text": "str", "frame": ["sentence"]}],
                "labels": [{"sentence": "int", "role": "role class|null", "marks": {"mark": "yes|no"}}]},
            "audit_file": "topup_sentences.jsonl",
        },
        "thresholds": {
            "min_read_coverage": MIN_READ_COVERAGE, "min_role_acceptance": MIN_ROLE_ACCEPTANCE,
            "planned_role_candidates": PLANNED_ROLE_CANDIDATES,
            "min_role_accepted": MIN_ROLE_ACCEPTED, "min_role_accepted_lower_bound": MIN_ROLE_ACCEPTED_LOWER,
            "role_head_floor": ROLE_HEAD_FLOOR, "role_head_floor_lower_bound": ROLE_HEAD_FLOOR_LOWER,
            "min_role_heads_at_floor": MIN_ROLE_HEADS_AT_FLOOR, "min_mark_agreement": MIN_MARK_AGREEMENT,
            "mark_positive_floor": MARK_POSITIVE_FLOOR, "mark_positive_doc_floor": MARK_POSITIVE_DOC_FLOOR,
            "smoke_min_role": SMOKE_MIN_ROLE, "smoke_min_mark": SMOKE_MIN_MARK,
        },
        "verdict_rules": {
            "run_integrity_verdict": "valid_run iff role and mark read coverage >= min_read_coverage, "
                                     "i9_violations == 0, eval_sentence_overlap == 0, spend <= run cap <= 10.00, "
                                     "smoke passed and the run was not halted by the budget; else invalid_run",
            "role_floors": "n = counts.candidates.role of batches_manifest.json, P = planned_role_candidates, "
                           "ratio = min(1, n / P); min_role_accepted_effective = max(250, ceil(500 * ratio)); "
                           "role_head_floor_effective = max(20, ceil(40 * ratio)); a missing, zero, "
                           "non-integer or bool n fails closed",
            "role_topup_verdict": "role_topup_sufficient iff acceptance >= min_role_acceptance, accepted >= "
                                  "min_role_accepted_effective and heads with >= role_head_floor_effective "
                                  "accepted labels >= min_role_heads_at_floor; else role_topup_insufficient",
            "mark_topup_verdict": "a head is ready iff agreement >= min_mark_agreement, positives >= "
                                  "mark_positive_floor and documents with a positive >= mark_positive_doc_floor; "
                                  "epistemic_certainty_ready | boosted_only_ready | rare_marks_masked. A head "
                                  "that is not ready is left out of every dataset row and null in the audit file",
            "topup_gate_verdict": "topup_gate_passed iff valid_run and role_topup_sufficient; "
                                  "else topup_gate_failed",
            "fail_closed": "None, NaN, infinity, wrong types and bool-for-number never pass; invalid_run "
                           "sets the role and mark verdicts to blocked_by_invalid_run",
        },
        "step2_commands": _step2_commands(),
    }


def _canonical(obj: object) -> str:
    """JSON text, which keeps `false`, `0` and `0.0` apart where Python equality does not."""
    return json.dumps(obj, sort_keys=True)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def freeze(*, ood_dir: Path = DEFAULT_OOD_DIR, out_dir: Path = DEFAULT_OUT,
           record_path: Path = DEFAULT_RECORD) -> dict:
    """Step 1: pin inputs, code, prompts and rules; writes only freeze.json and the tracked record."""
    ood, out = _assert_public_paths(ood_dir, out_dir)
    if out.exists() and [p.name for p in out.iterdir() if p.name != "freeze.json"]:
        raise SystemExit("refused: the output directory already holds files other than freeze.json")
    body = {**_freeze_body(ood, out),
            "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "gq_lease_id": tb._gq_lease_id()}
    tb._atomic_json(out / "freeze.json", body)
    sha = tb._sha256_file(out / "freeze.json")
    tb._atomic_json(Path(record_path), {**body, "freeze_sha256": sha})
    return {"ok": True, "freeze_sha256": sha, "record_sha256": tb._sha256_file(Path(record_path)),
            "gq_lease_id": body["gq_lease_id"]}


def verify_freeze(*, ood_dir: Path = DEFAULT_OOD_DIR, out_dir: Path = DEFAULT_OUT,
                  record_path: Path = DEFAULT_RECORD, step1_only: bool = True) -> dict:
    """Recompute the freeze from raw bytes and refuse on any difference.

    With `step1_only` the output directory must hold freeze.json alone; Step 2 stages also accept
    this module's own outputs.
    """
    ood, out = _assert_public_paths(ood_dir, out_dir)
    freeze_path, record = out / "freeze.json", Path(record_path)
    if not freeze_path.is_file() or not record.is_file():
        raise SystemExit("refused: freeze.json or the preregistration record is missing")
    files = sorted(p.name for p in out.iterdir())
    allowed = {"freeze.json"} if step1_only else {"freeze.json", *STEP2_FILES}
    if set(files) - allowed:
        raise SystemExit(f"refused: unexpected files in the output directory: {sorted(set(files) - allowed)}")

    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    sha = tb._sha256_file(freeze_path)
    for key in ("requests_sent", "gpu_runs"):
        if not _is_int(frozen.get(key)) or frozen[key] != 0:
            raise SystemExit(f"refused: {key} must be the integer 0")
    spend = frozen.get("actual_spend_usd")
    if not isinstance(spend, float) or not math.isfinite(spend) or spend != 0.0:
        raise SystemExit("refused: actual_spend_usd must be the number 0.0")
    if _canonical(json.loads(record.read_text(encoding="utf-8"))) != _canonical({**frozen, "freeze_sha256": sha}):
        raise SystemExit("refused: the preregistration record does not match freeze.json")
    expected = _freeze_body(ood, out)
    if set(frozen) != {*expected, "frozen_utc", "gq_lease_id"}:
        raise SystemExit("refused: freeze.json has unexpected or missing keys")
    changed = [k for k in expected if _canonical(frozen[k]) != _canonical(expected[k])]
    if changed:
        raise SystemExit(f"refused: frozen values changed: {changed}")
    return {"ok": True, "files": files, "freeze_sha256": sha, "record_sha256": tb._sha256_file(record)}


# --- Step 2: candidates and batches (CPU, no network) ------------------------------------------------

def _load_pool(ood: Path) -> tuple[dict[str, dict], dict[tuple[str, str], dict]]:
    """Documents and sections after full license, URL, path and SHA-256 verification."""
    tb.verify_public_provenance(ood)
    docs = {d["doc_id"]: d for d in json.loads((ood / "manifest.json").read_text(encoding="utf-8"))["documents"]}
    for doc_id, doc in docs.items():
        if (urlsplit(doc.get("source_url") or doc["url"]).hostname or "") not in SOURCE_HOSTS:
            raise ValueError(f"I9 violation: {doc_id} does not come from arXiv or Project Gutenberg")
    sections = {}
    for row in tb._read_jsonl(ood / "sections.jsonl"):
        if row["doc"] not in docs:
            raise ValueError("I9 violation: a section belongs to no document in the manifest")
        sections[(row["doc"], row["section"])] = {
            "domain": row["domain"], "super_domain": row["super_domain"],
            "heading": row.get("heading") or None,
            "paragraphs": [{"text": p["text"], "frame": p["frame"]} for p in row["paragraphs"]],
            "sents": [s for p in row["paragraphs"] for s in p["frame"]]}
    return docs, sections


def topup_source(doc: dict) -> str | None:
    """MV-122's source name, or None when licence and host do not name the same public source."""
    host = urlsplit(doc.get("source_url") or doc["url"]).hostname or ""
    return next((name for name, (licenses, hosts) in TOPUP_SOURCES.items()
                 if doc["license"] in licenses and host in hosts), None)


def _eval_positions(ood: Path) -> set[tuple[str, str, int]]:
    """Positions OOD-01 evaluates on. Only stretch bounds are read; the plan holds no labels."""
    plan = json.loads((ood / "eval_plan.json").read_text(encoding="utf-8"))
    pos = {(s["doc"], s["section"], i) for s in plan["stretches"] for i in range(s["start"], s["end"])}
    if len(pos) != plan["n_eval_sentences"]:
        raise SystemExit("refused: eval_plan.json stretches do not add up to n_eval_sentences")
    return pos


def _norm(text: str) -> str:
    return " ".join(tb._norm_words(text))


def _payload(section: dict, doc: str, sec: str, indices: list[int]) -> dict:
    sents = section["sents"]
    return {"doc_domain": section["super_domain"],
            "section_context": " ".join(f"[s{i}] {t}" for i, t in enumerate(sents)),
            "targets": [{"sent_id": tb._sent_id(doc, sec, i), "text": sents[i]} for i in indices]}


def _rank(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, (DRAW_SEED, *parts))).encode()).hexdigest()


def _eligible(docs: dict, sections: dict, eval_pos: set) -> tuple[list[dict], Counter]:
    """Sentences that may become candidates, and why the others may not."""
    eval_text = {_norm(sections[(d, s)]["sents"][i]) for d, s, i in eval_pos}
    skipped: Counter = Counter()
    pool, seen = [], set()
    for (doc, sec), section in sorted(sections.items()):
        if docs[doc]["license"] not in TOPUP_LICENSES:
            skipped["license"] += len(section["sents"])
            continue
        try:  # a section whose prose trips the blinding guard could never be sent
            if section["sents"]:
                tb.assert_strict_blinding(ROLE_PROMPTS[1], _payload(section, doc, sec, [0]))
        except ValueError:
            skipped["blinding_guard"] += len(section["sents"])
            continue
        for i, text in enumerate(section["sents"]):
            norm = _norm(text)
            if (doc, sec, i) in eval_pos or norm in eval_text:
                skipped["ood01_eval"] += 1
            elif not MIN_WORDS <= len(norm.split()) <= MAX_WORDS:
                skipped["length"] += 1
            elif norm in seen:
                skipped["duplicate"] += 1
            else:
                seen.add(norm)
                pool.append({"sent_id": tb._sent_id(doc, sec, i), "doc": doc, "section": sec, "index": i,
                             "domain": section["domain"], "cues": {c for c, rx in CUES.items() if rx.search(text)}})
    return pool, skipped


def _draw(pool: list[dict], kind: str, scale: float) -> dict[str, dict]:
    """Seeded draw per stratum, round-robin over domains, with a per-document cap."""
    chosen: dict[str, dict] = {}
    for stratum, cues, quota in STRATA[kind]:
        by_domain: dict[str, list[dict]] = defaultdict(list)
        for c in pool:
            if c["sent_id"] not in chosen and set(cues) <= c["cues"]:
                by_domain[c["domain"]].append(c)
        queues = [sorted(v, key=lambda c: _rank(kind, stratum, c["sent_id"])) for _, v in sorted(by_domain.items())]
        want, taken, per_doc = int(quota * scale), 0, Counter()
        while taken < want and any(queues):
            for q in queues:
                while q and per_doc[q[0]["doc"]] >= MAX_PER_DOC_PER_STRATUM:
                    q.pop(0)
                if q and taken < want:
                    c = q.pop(0)
                    chosen[c["sent_id"]] = {**c, "stratum": stratum}
                    per_doc[c["doc"]] += 1
                    taken += 1
    return chosen


def _make_batches(chosen: dict[str, dict], sections: dict, kind: str) -> list[dict]:
    """Two reads over the same targets; read 2 reverses the order of targets within each section."""
    by_section: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in chosen.values():
        by_section[(c["doc"], c["section"])].append(c)
    batches = []
    for read in (1, 2):
        for doc, sec in sorted(by_section, key=lambda k: _rank(kind, read, *k)):
            items = sorted(by_section[(doc, sec)], key=lambda c: _rank(kind, c["sent_id"]))
            if read == 2:
                items.reverse()
            for at in range(0, len(items), tb.MAX_TARGETS_PER_REQUEST):
                chunk = items[at:at + tb.MAX_TARGETS_PER_REQUEST]
                indices = [c["index"] for c in chunk]
                payload = tb.assert_strict_blinding(PROMPTS[kind][read], _payload(sections[(doc, sec)], doc, sec, indices))
                batches.append({"batch_id": f"{kind}_{read}_{len(batches):04d}", "kind": kind, "read": read,
                                "doc": doc, "section": sec, "indices": indices,
                                "sent_ids": [c["sent_id"] for c in chunk],
                                "payload_bytes": len(payload.encode()),
                                "payload_sha256": tb._sha256_bytes(payload.encode())})
    return batches


def estimate_run_usd(batches: list[dict]) -> float:
    """Expected cost at peak rates with no cache credit."""
    rates = tb.D094_MODEL_PRICING[MODEL]
    tokens_in = sum(len(PROMPTS[b["kind"]][b["read"]].encode()) + b["payload_bytes"] for b in batches) * EST_TOKENS_PER_BYTE
    tokens_out = sum(len(b["sent_ids"]) for b in batches) * EST_OUTPUT_TOKENS_PER_TARGET
    return (tokens_in * rates["peak_input_miss_per_1m_usd"] + tokens_out * rates["peak_output_per_1m_usd"]) / 1e6


def build_batches(*, ood_dir: Path = DEFAULT_OOD_DIR, out_dir: Path = DEFAULT_OUT,
                  record_path: Path = DEFAULT_RECORD) -> dict:
    """Draw candidates and write the batch manifest (positions and hashes, no text)."""
    verify_freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=record_path, step1_only=False)
    ood, out = _assert_public_paths(ood_dir, out_dir)
    docs, sections = _load_pool(ood)
    pool, skipped = _eligible(docs, sections, _eval_positions(ood))
    for scale in QUOTA_SCALES:
        chosen = {kind: _draw(pool, kind, scale) for kind in STRATA}
        batches = [b for kind in STRATA for b in _make_batches(chosen[kind], sections, kind)]
        estimate = estimate_run_usd(batches)
        if estimate <= PREFLIGHT_TARGET_USD:
            break
    else:
        raise SystemExit(f"refused: preflight estimate ${estimate:.2f} is above the target at the smallest quota")
    if not all(chosen.values()):
        raise SystemExit("refused: no candidates for one of the label kinds")

    candidates: dict[str, dict] = {}
    for kind in STRATA:
        for sid, c in chosen[kind].items():
            entry = candidates.setdefault(sid, {k: c[k] for k in ("doc", "section", "index", "domain")})
            entry[f"{kind}_stratum"] = c["stratum"]
    manifest = {
        "row": ROW, "version": VERSION, "quota_scale": scale, "estimate_usd": round(estimate, 6),
        "counts": {
            "eligible_sentences": len(pool), "skipped_sentences": dict(sorted(skipped.items())),
            "documents_excluded_by_license": sum(d["license"] not in TOPUP_LICENSES for d in docs.values()),
            "candidates": {k: len(v) for k, v in chosen.items()},
            "strata": {k: dict(Counter(c["stratum"] for c in v.values())) for k, v in chosen.items()},
            "batches": len(batches),
        },
        "candidates": candidates, "batches": batches,
    }
    path = out / "batches_manifest.json"
    if path.exists() and _canonical(json.loads(path.read_text(encoding="utf-8"))) != _canonical(manifest):
        raise SystemExit("refused: an existing batches_manifest.json differs from the rebuilt one")
    tb._atomic_json(path, manifest)
    return {"ok": True, "batches_manifest_sha256": tb._sha256_file(path), "quota_scale": scale,
            "estimate_usd": manifest["estimate_usd"], "counts": manifest["counts"]}


# --- Step 2: budgeted adjudication -------------------------------------------------------------------

class SpendLedger:
    """Write-ahead spend journal: a request is reserved at its worst case before it is sent.

    A reservation that was never settled (crash, kill, lost reply) keeps counting in full, so a
    resumed run can never forget money that may have been spent.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.amounts: dict[int, float] = {}
        self.requests = 0
        for row in tb._read_jsonl(self.path) if self.path.is_file() else []:
            usd = tb._valid_float(row.get("usd"))
            if usd is None or usd < 0 or not _is_int(row.get("id")) or row.get("event") not in ("reserve", "settle"):
                raise SystemExit("refused: corrupt spend ledger")
            self.amounts[row["id"]] = usd
            self.requests += row["event"] == "reserve"

    @property
    def spent(self) -> float:
        return sum(self.amounts.values())

    def _write(self, event: str, rid: int, usd: float) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": event, "id": rid, "usd": usd}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.amounts[rid] = usd

    def reserve(self, usd: float) -> int:
        projected = self.spent + usd
        if projected > RUN_CAP_USD:
            raise tb.BudgetCapExceeded("run_cap_usd", projected, RUN_CAP_USD)
        if PRIOR_PROJECT_SPEND_USD + projected > CUMULATIVE_CEILING_USD:
            raise tb.BudgetCapExceeded("cumulative_ceiling_usd", PRIOR_PROJECT_SPEND_USD + projected,
                                       CUMULATIVE_CEILING_USD)
        rid = max(self.amounts, default=0) + 1
        self._write("reserve", rid, usd)
        self.requests += 1
        return rid

    def settle(self, rid: int, usd: float) -> None:
        reserved = self.amounts[rid]
        self._write("settle", rid, usd)
        if usd > reserved:
            raise tb.BudgetCapExceeded("billed_above_reservation", usd, reserved)


class _Judge:
    """Sends one blinded request at a time through the ledger."""

    def __init__(self, ledger: SpendLedger, api_url: str, api_key: str, timeout: float):
        self.ledger, self.api_url, self.api_key, self.timeout = ledger, api_url, api_key, timeout
        self.tracker = tb.BudgetTracker(model=MODEL, frozen_estimate_usd=PREFLIGHT_TARGET_USD, run_cap_usd=RUN_CAP_USD,
                                        prior_project_spend_usd=PRIOR_PROJECT_SPEND_USD,
                                        cumulative_ceiling_usd=CUMULATIVE_CEILING_USD)
        self.transport_errors = 0

    def ask(self, kind: str, read: int, user_json: str, ids: list[str]) -> dict:
        """Up to MAX_ATTEMPTS requests until a reply parses completely; returns the last parse."""
        prompt = PROMPTS[kind][read]
        parsed: dict = {}
        for attempt in range(1, MAX_ATTEMPTS + 1):
            rid = self.ledger.reserve(self.tracker.estimate_worst_case_request_usd(prompt, user_json))
            try:
                content, usage, sent, received = tb._post_chat_completion(
                    api_url=self.api_url, api_key=self.api_key, model=MODEL, system_prompt=prompt,
                    user_json=user_json, timeout=self.timeout)
            except Exception as exc:  # the reservation stays in full: the request may have been billed
                code = getattr(exc, "code", None) if isinstance(exc, urllib.error.HTTPError) else None
                self.transport_errors += 1
                if code is not None and 400 <= code < 500 and code != 429:
                    raise SystemExit(f"refused: the API rejected the request (HTTP {code})") from None
                if self.transport_errors >= MAX_CONSECUTIVE_TRANSPORT_ERRORS:
                    raise SystemExit(f"refused: {self.transport_errors} transport errors in a row "
                                     f"({type(exc).__name__}); rerun to resume") from None
                parsed = {"status": "error", "decisions": {}, "errors": [f"transport:{type(exc).__name__}"]}
                time.sleep(RETRY_SLEEP_S * attempt)
                continue
            self.transport_errors = 0
            self.ledger.settle(rid, self.tracker.record_attempt(usage, sent, received))
            parsed = PARSERS[kind](content, ids)
            if parsed["status"] == "ok":
                break
        return parsed


def _run_smoke(judge: _Judge, path: Path) -> dict:
    """Synthetic sentences with known answers through all four prompts, before any corpus text."""
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("smoke_passed") is True:
            return previous
    accuracy = {}
    suites = {"role": (tb.SYNTHETIC_ROLE_SMOKE, "primary_role"), "mark": (tb.SYNTHETIC_MARK_SMOKE, "epistemic_certainty")}
    for kind, (suite, field) in suites.items():
        for read in (1, 2):
            hits = 0
            for at in range(0, len(suite), tb.MAX_TARGETS_PER_REQUEST):
                chunk = suite[at:at + tb.MAX_TARGETS_PER_REQUEST]
                payload = {"doc_domain": "stem_arxiv",
                           "section_context": " ".join(f"[{sid}] {text}" for sid, text, _ in chunk),
                           "targets": [{"sent_id": sid, "text": text} for sid, text, _ in chunk]}
                parsed = judge.ask(kind, read, tb.assert_strict_blinding(PROMPTS[kind][read], payload),
                                   [sid for sid, _, _ in chunk])
                hits += sum(parsed["decisions"].get(sid, {}).get(field) == want for sid, _, want in chunk)
            accuracy[f"{kind}_read_{read}"] = hits / len(suite)
    floors = {"role": SMOKE_MIN_ROLE, "mark": SMOKE_MIN_MARK}
    result = {"smoke_passed": all(v >= floors[k.split("_")[0]] for k, v in accuracy.items()), "accuracy": accuracy}
    tb._atomic_json(path, result)
    return result


def adjudicate(*, ood_dir: Path = DEFAULT_OOD_DIR, out_dir: Path = DEFAULT_OUT, record_path: Path = DEFAULT_RECORD,
               api_url: str = tb.DEEPSEEK_API_URL, api_key: str | None = None, env_file: Path = DEFAULT_ENV_FILE,
               timeout: float = 120.0, allow_cloud: bool = False) -> dict:
    """Resumable dual-read run: preflight, smoke, then every batch that has no complete reply yet."""
    ood, out = _assert_public_paths(ood_dir, out_dir)
    if allow_cloud is not True:
        raise SystemExit("refused: adjudicate sends public text to a cloud API; pass --allow-cloud")
    verify_freeze(ood_dir=ood, out_dir=out, record_path=record_path, step1_only=False)
    manifest_path = out / "batches_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("refused: batches_manifest.json is missing; run build-batches first")
    # Rebuilding proves that the manifest still follows from the pinned pool and the frozen rules.
    build_batches(ood_dir=ood, out_dir=out, record_path=record_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _, sections = _load_pool(ood)

    with (out / "adjudicate.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("refused: another adjudicate run holds the lock") from None
        journal = out / "journal.jsonl"
        done = tb._load_completed_batches(journal)
        todo = [b for b in manifest["batches"] if b["batch_id"] not in done]
        ledger = SpendLedger(out / "spend_ledger.jsonl")
        estimate = estimate_run_usd(todo)
        if todo and ledger.spent + estimate > RUN_CAP_USD:
            raise SystemExit(f"refused: preflight ${ledger.spent:.4f} spent + ${estimate:.4f} estimated "
                             f"is above the ${RUN_CAP_USD:.2f} run cap")
        judge = _Judge(ledger, api_url, api_key or tb._load_api_key(env_file=Path(env_file)), timeout)
        smoke: dict = {}
        halt_reason = None
        try:
            smoke = _run_smoke(judge, out / "smoke_result.json")
            if not smoke["smoke_passed"]:
                raise SystemExit(f"refused: synthetic smoke failed: {smoke['accuracy']}")
            for b in todo:
                payload = _payload(sections[(b["doc"], b["section"])], b["doc"], b["section"], b["indices"])
                user_json = tb.assert_strict_blinding(PROMPTS[b["kind"]][b["read"]], payload)
                if tb._sha256_bytes(user_json.encode()) != b["payload_sha256"]:
                    raise SystemExit("refused: a payload differs from the batch manifest")
                parsed = judge.ask(b["kind"], b["read"], user_json, b["sent_ids"])
                tb._append_jsonl(journal, {"batch_id": b["batch_id"], "payload_sha256": b["payload_sha256"],
                                           "status": parsed["status"], "errors": parsed["errors"],
                                           "decisions": list(parsed["decisions"].values())})
        except tb.BudgetCapExceeded as exc:
            halt_reason = str(exc)
        finally:
            ok = len(tb._load_completed_batches(journal))
            summary = {
                "model": MODEL, "run_cap_usd": RUN_CAP_USD, "actual_spend_usd": round(ledger.spent, 6),
                "requests_sent": ledger.requests, "smoke_passed": smoke.get("smoke_passed") is True,
                "smoke_accuracy": smoke.get("accuracy"), "budget_halted": halt_reason is not None,
                "halt_reason": halt_reason, "batches_total": len(manifest["batches"]), "batches_ok": ok,
                "batches_manifest_sha256": tb._sha256_file(manifest_path), "gq_lease_id": tb._gq_lease_id(),
            }
            tb._atomic_json(out / "adjudicate_summary.json", summary)
    return summary


# --- Step 2: evaluation ------------------------------------------------------------------------------

def _mark_ready(heads: object, head: str) -> bool:
    m = heads.get(head) if isinstance(heads, dict) else None
    return (isinstance(m, dict) and tb._ge(m.get("agreement"), MIN_MARK_AGREEMENT)
            and _is_int(m.get("positives")) and m["positives"] >= MARK_POSITIVE_FLOOR
            and _is_int(m.get("positive_docs")) and m["positive_docs"] >= MARK_POSITIVE_DOC_FLOOR)


def evaluate_verdicts(metrics: dict) -> dict[str, str]:
    """The pre-registered verdicts; every missing, non-finite or wrongly typed value fails."""
    def count(key: str) -> int | None:
        return metrics.get(key) if _is_int(metrics.get(key)) else None

    spend, cap = (tb._valid_float(metrics.get(k)) for k in ("actual_spend_usd", "run_cap_usd"))
    valid = (
        tb._ge(metrics.get("role_read_coverage"), MIN_READ_COVERAGE)
        and tb._ge(metrics.get("mark_read_coverage"), MIN_READ_COVERAGE)
        and count("i9_violations") == 0 and count("eval_sentence_overlap") == 0
        and spend is not None and cap is not None and 0.0 <= spend <= cap <= 10.0
        and metrics.get("smoke_passed") is True and metrics.get("budget_halted") is False
    )
    if not valid:
        return {"run_integrity_verdict": "invalid_run", "role_topup_verdict": "blocked_by_invalid_run",
                "mark_topup_verdict": "blocked_by_invalid_run", "topup_gate_verdict": "topup_gate_failed"}
    floors = role_floors(metrics.get("n_role_candidates"))
    accepted, heads_at_floor = count("n_role_accepted"), count("n_role_heads_at_floor")
    roles_ok = (tb._ge(metrics.get("role_acceptance_rate"), MIN_ROLE_ACCEPTANCE)
                and floors is not None and accepted is not None and accepted >= floors[0]
                and heads_at_floor is not None and heads_at_floor >= MIN_ROLE_HEADS_AT_FLOOR)
    if _mark_ready(metrics.get("mark_heads"), "epistemic_certainty"):
        marks = "epistemic_certainty_ready"
    elif _mark_ready(metrics.get("mark_heads"), "boosted"):
        marks = "boosted_only_ready"
    else:
        marks = "rare_marks_masked"
    return {"run_integrity_verdict": "valid_run",
            "role_topup_verdict": "role_topup_sufficient" if roles_ok else "role_topup_insufficient",
            "mark_topup_verdict": marks,
            "topup_gate_verdict": "topup_gate_passed" if roles_ok else "topup_gate_failed"}


def _load_reads(journal: Path, batches: list[dict]) -> dict[tuple[str, int], dict[str, dict]]:
    """Decisions per (kind, read) from complete replies whose payload matches the manifest."""
    by_id = {b["batch_id"]: b for b in batches}
    reads: dict[tuple[str, int], dict[str, dict]] = {(k, r): {} for k in STRATA for r in (1, 2)}
    for row in tb._read_jsonl(journal) if journal.is_file() else []:
        b = by_id.get(row["batch_id"])
        if b is None or row["payload_sha256"] != b["payload_sha256"]:
            raise SystemExit("refused: a journal row does not belong to the batch manifest")
        if row["status"] == "ok":
            if {d["sent_id"] for d in row["decisions"]} != set(b["sent_ids"]):
                raise SystemExit("refused: a complete journal row does not cover its batch")
            reads[(b["kind"], b["read"])].update({d["sent_id"]: d for d in row["decisions"]})
    return reads


def _write_rows(path: Path, rows: list[dict]) -> str:
    """Replace `path` with one JSON object per line; returns its SHA-256."""
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)
    return tb._sha256_file(path)


def _section_rows(rows: list[dict], docs: dict, sections: dict) -> list[dict]:
    """MV-122's row format: whole sections from the pinned pool with their accepted labels."""
    labels: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["doc"], r["section"], r["index"])):
        marks = {h: r["marks"][h] for h in DATASET_MARKS if r["marks"][h] is not None}
        if r["role"] is not None or marks:
            labels[(r["doc"], r["section"])].append({"sentence": r["index"], "role": r["role"], "marks": marks})
    return [{"doc": doc, "section": sec, "area": sections[(doc, sec)]["domain"], "source": topup_source(docs[doc]),
             "heading": sections[(doc, sec)]["heading"], "paragraphs": sections[(doc, sec)]["paragraphs"],
             "labels": found} for (doc, sec), found in labels.items()]


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def evaluate(*, ood_dir: Path = DEFAULT_OOD_DIR, out_dir: Path = DEFAULT_OUT,
             record_path: Path = DEFAULT_RECORD) -> dict:
    """Apply the filter, write the section rows, the audit rows and results.json, and give the verdicts."""
    vf = verify_freeze(ood_dir=ood_dir, out_dir=out_dir, record_path=record_path, step1_only=False)
    ood, out = _assert_public_paths(ood_dir, out_dir)
    for name in ("batches_manifest.json", "adjudicate_summary.json"):
        if not (out / name).is_file():
            raise SystemExit(f"refused: {name} is missing")
    manifest = json.loads((out / "batches_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out / "adjudicate_summary.json").read_text(encoding="utf-8"))
    if summary["batches_manifest_sha256"] != tb._sha256_file(out / "batches_manifest.json"):
        raise SystemExit("refused: the run used another batch manifest")
    docs, sections = _load_pool(ood)
    eval_pos = _eval_positions(ood)
    reads = _load_reads(out / "journal.jsonl", manifest["batches"])

    candidates = manifest["candidates"]
    ids = {k: [s for s, c in candidates.items() if f"{k}_stratum" in c] for k in STRATA}
    both = {k: [s for s in ids[k] if s in reads[(k, 1)] and s in reads[(k, 2)]] for k in STRATA}
    role_pairs = [(reads[("role", 1)][s]["primary_role"], reads[("role", 2)][s]["primary_role"]) for s in both["role"]]
    roles = {s: accept_role(reads[("role", 1)].get(s), reads[("role", 2)].get(s)) for s in ids["role"]}
    marks = {s: accept_marks(reads[("mark", 1)].get(s), reads[("mark", 2)].get(s)) for s in ids["mark"]}
    head_counts = {h: sum(r == h for r in roles.values()) for h in ROLE_HEADS}

    mark_heads = {}
    for h in MARK_HEADS:
        pairs = [(reads[("mark", 1)][s][h], reads[("mark", 2)][s][h]) for s in both["mark"]]
        positives = [s for s, m in marks.items() if m[h] == "yes"]
        mark_heads[h] = {"agreement": _ratio(sum(a == b for a, b in pairs), len(pairs)),
                         "kappa": tb._cohen_kappa([a for a, _ in pairs], [b for _, b in pairs]),
                         "positives": len(positives), "negatives": sum(m[h] == "no" for m in marks.values()),
                         "positive_docs": len({candidates[s]["doc"] for s in positives})}
    ready = [h for h in MARK_HEADS if _mark_ready(mark_heads, h)]

    rows, i9_violations, overlap = [], 0, 0
    for sid, c in sorted(candidates.items()):
        doc = docs.get(c["doc"])
        section = sections.get((c["doc"], c["section"]))
        if doc is None or section is None or topup_source(doc) is None \
                or sid != tb._sent_id(c["doc"], c["section"], c["index"]):
            i9_violations += 1
            continue
        overlap += (c["doc"], c["section"], c["index"]) in eval_pos
        role = roles.get(sid)
        row_marks = {h: marks[sid][h] if sid in marks and h in ready else None for h in MARK_HEADS}
        if role is None and not any(row_marks.values()):
            continue
        text = section["sents"][c["index"]]
        rows.append({
            "sent_id": sid, "doc": c["doc"], "section": c["section"], "index": c["index"],
            "domain": c["domain"], "super_domain": section["super_domain"],
            "license": doc["license"], "source_url": doc.get("source_url") or doc["url"],
            "text": text, "text_sha256": tb._sha256_bytes(text.encode()),
            "role": role,
            "role_ambiguous_boundary": None if role is None else any(
                reads[("role", r)][sid]["ambiguous_boundary"] for r in (1, 2)),
            "marks": row_marks, "role_stratum": c.get("role_stratum"), "mark_stratum": c.get("mark_stratum"),
        })
    section_rows = _section_rows(rows, docs, sections)
    dataset_sha = _write_rows(out / "topup_dataset.jsonl", section_rows)
    sentences_sha = _write_rows(out / "topup_sentences.jsonl", rows)
    used = {(r["doc"], r["section"]) for r in section_rows}

    n_candidates = manifest.get("counts", {}).get("candidates", {}).get("role")
    if _is_int(n_candidates) and n_candidates != len(ids["role"]):
        raise SystemExit("refused: counts.candidates.role differs from the candidates in the manifest")
    floors = role_floors(n_candidates)
    metrics = {
        "role_read_coverage": _ratio(len(both["role"]), len(ids["role"])),
        "mark_read_coverage": _ratio(len(both["mark"]), len(ids["mark"])),
        "role_acceptance_rate": _ratio(sum(a == b for a, b in role_pairs), len(role_pairs)),
        "role_kappa_between_reads": tb._cohen_kappa([a for a, _ in role_pairs], [b for _, b in role_pairs]),
        "n_role_agreed_other": sum(a == b == "other" for a, b in role_pairs),
        "n_role_accepted": sum(head_counts.values()), "role_head_counts": head_counts,
        "n_role_candidates": n_candidates,
        "n_role_heads_at_floor": None if floors is None else sum(n >= floors[1] for n in head_counts.values()),
        "mark_heads": mark_heads, "i9_violations": i9_violations, "eval_sentence_overlap": overlap,
        # The ledger, not the summary, is the spend record.
        "actual_spend_usd": round(SpendLedger(out / "spend_ledger.jsonl").spent, 6), "run_cap_usd": RUN_CAP_USD,
        "smoke_passed": summary["smoke_passed"], "budget_halted": summary["budget_halted"],
    }
    verdicts = evaluate_verdicts(metrics)
    results = {
        "row": ROW, "decision": DECISION, "version": VERSION, "disclaimer": DISCLAIMER,
        "freeze_sha256": vf["freeze_sha256"], "batches_manifest_sha256": summary["batches_manifest_sha256"],
        "journal_sha256": tb._sha256_file(out / "journal.jsonl") if (out / "journal.jsonl").is_file() else None,
        "topup_dataset_sha256": dataset_sha, "n_dataset_rows": len(section_rows),
        "topup_sentences_sha256": sentences_sha, "n_sentence_rows": len(rows),
        # MV-122 reads these two at top level.
        "topup_gate_verdict": verdicts["topup_gate_verdict"], "i9_violations": metrics["i9_violations"],
        "role_floors": {
            "n_role_candidates": n_candidates, "planned_role_candidates": PLANNED_ROLE_CANDIDATES,
            "min_role_accepted": {"planned": MIN_ROLE_ACCEPTED, "effective": floors and floors[0]},
            "role_head_floor": {"planned": ROLE_HEAD_FLOOR, "effective": floors and floors[1]},
            "min_role_heads_at_floor": MIN_ROLE_HEADS_AT_FLOOR,
        },
        "eligible_mark_heads": ready, "metrics": metrics, "verdicts": verdicts,
        "use_limits": {
            "ood01_documents_in_topup": sorted({r["doc"] for r in rows}),
            "ood01_eval_sentences_as_unlabelled_context": sum((d, s) in used for d, s, _ in eval_pos),
            "note": "No OOD-01 eval sentence carries a label here, but section rows hold whole sections, so eval "
                    "sentences can stand in them as unlabelled context, and OOD-01's documents are in the set. A "
                    "model trained on this set must not report OOD-01 as document-disjoint. Candidates are "
                    "cue-enriched: never fit calibration or thresholds on them.",
        },
    }
    tb._atomic_json(out / "results.json", results)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OOD-05 self-consistency-filtered public top-up set (D-119)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    commands = {"freeze": freeze, "verify-freeze": verify_freeze, "build-batches": build_batches,
                "adjudicate": adjudicate, "evaluate": evaluate}
    for name in commands:
        p = sub.add_parser(name)
        p.add_argument("--ood-dir", type=Path, default=DEFAULT_OOD_DIR)
        p.add_argument("--out", dest="out_dir", type=Path, default=DEFAULT_OUT)
        p.add_argument("--record", dest="record_path", type=Path, default=DEFAULT_RECORD)
        if name == "adjudicate":
            p.add_argument("--allow-cloud", action="store_true", help="opt in to sending public text to DeepSeek")
            p.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
            p.add_argument("--timeout", type=float, default=120.0)
    args = vars(parser.parse_args(argv))
    result = commands[args.pop("cmd")](**args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result.get("budget_halted") else 0


if __name__ == "__main__":
    raise SystemExit(main())
