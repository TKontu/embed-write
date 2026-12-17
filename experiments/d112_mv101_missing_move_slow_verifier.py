"""MV-105: D-112 Two-Layer MV-101 Missing-Move Funnel (hybrid_mv84_large_cooc_oof) -> Strong Local LLM Verifier
(qwen4-35b-a3b-iq4 + qwen3.8-27b-hq) for G-05 Missing-Move Detection.

Tests whether a two-layer fast-to-slow architecture — using MV-101's strictly OOF
``hybrid_mv84_large_cooc_oof`` as a high-recall Stage-1 funnel (``r85`` -> ``r80`` -> ``r75``
deterministic cap fallback at ``<= 1,800`` candidates) followed by two strong local reasoning LLMs
(``qwen4-35b-a3b-iq4`` + ``qwen3.8-27b-hq``, 100% offline I9, ``$0.00`` USD, card-agnostic D-089
conditional unload) scoring blinded section deletion views — operationally rescues G-05
missing-move flagging (``precision_at_r50 >= 0.70``, ``recall_at_r50 >= 0.50``,
``unperturbed_ff_per_doc_at_r50 <= 1.0``) or decisively beats MV-101's ``hybrid_mv84_large_cooc_oof``
on MV-91/MV-93/MV-98/MV-101's exact 293-section / 2,344-pair ``full_denominator`` (1,121 deleted
positives + 1,223 naturally absent negatives across 24 non-MV-33 discovery docs / 5 verbatim folds,
private ``test_half`` untouched) and 206-section / 1,648-pair ``len_gated_ge8`` subset (883 pos +
765 neg).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-091, D-102,
D-108, D-110, D-112, D-115, I9) — NOT a G-05 pass, NOT MV-46's final operator-edited scheme,
carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 20 pinned
upstream files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ/NPY file, NEVER call
``numpy.load``, run 0 GPU fits, and send 0 LLM requests (``$0.00`` USD). Step 1 writes strictly 1
private file: ``/work/embed-write/output/moves/mv105-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_mv101_missing_move_slow_verifier freeze --out /work/embed-write/output/moves/mv105-r313
    python -m experiments.d112_mv101_missing_move_slow_verifier verify-freeze --out /work/embed-write/output/moves/mv105-r313
    python -m experiments.d112_mv101_missing_move_slow_verifier build-funnel --out /work/embed-write/output/moves/mv105-r313
    python -m experiments.d112_mv101_missing_move_slow_verifier verify --model-arm qwen4_35b --out /work/embed-write/output/moves/mv105-r313
    python -m experiments.d112_mv101_missing_move_slow_verifier verify --model-arm qwen38_27b --out /work/embed-write/output/moves/mv105-r313
    python -m experiments.d112_mv101_missing_move_slow_verifier evaluate --out /work/embed-write/output/moves/mv105-r313
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_mv84_init_missing_move_detector as m101
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_trained_missing_move_detector as m98
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-105'
GATE = 'd112_mv101_missing_move_slow_verifier'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-mv101-missing-move-slow-verifier-v1'

MV84_DIR = m101.MV84_DIR
MV91_DIR = m101.MV91_RESULTS_PATH.parent
MV93_DIR = m101.MV93_RESULTS_PATH.parent
MV98_DIR = m101.MV98_DIR
MV101_DIR = m101.OUT
UNITS_PATH = m101.UNITS_PATH
VECTORS_DIR = m101.VECTORS_DIR
OUT = Path('/work/embed-write/output/moves/mv105-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = mv100.MODEL_ARMS  # ('qwen4_35b', 'qwen38_27b')
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'estimate': '120m',
        'max_tokens': 16384,
    },
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'estimate': '150m',
        'max_tokens': 8192,
    },
}

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'funnel_manifest.json',
    'missing_qwen4_35b.jsonl',
    'verify_summary_qwen4_35b.json',
    'missing_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'freeze.json',
    'plan.json',
    'config.json',
    'predictions.npz',
    'predictions.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
)
MV91_PINNED_FILES = ('freeze.json', 'results.json')
MV93_PINNED_FILES = ('freeze.json', 'results.json')
MV98_PINNED_FILES = ('freeze.json', 'results.json', 'oof_predictions.npz')
MV101_PINNED_FILES = ('freeze.json', 'results.json', 'oof_predictions.npz')
V3_UNITS_PINNED_FILES = ('units-sentence.jsonl',)
V3_VECTORS_PINNED_FILES = ('vectors-sentence.npy', 'vectors-sentence.json')

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {
        'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
        'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
        'config.json': '27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527',
        'predictions.npz': '8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8',
        'predictions.json': '4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0',
        'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
        'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    },
    'mv91': {
        'freeze.json': 'a912d6ebd5e110198508f3add9f13813e0fd16d049aa01ba5c2fad4b5ebe342e',
        'results.json': 'cd19afd4859fbd49650d76fbd0f33dfb45f7b05b1bbda1b6e98cfc48cd6a3b02',
    },
    'mv93': {
        'freeze.json': 'f12954de08f748257624b031a3e142601d3bc32d5bccd6d3f4eb78b7ce1b533c',
        'results.json': '4c98a76306ab91c23fb77436b49e5f51f67762ece55aac75c43fe48c1979c5ff',
    },
    'mv98': {
        'freeze.json': 'ed773a790624f80c0fa06b1e745dea282febfdee00fc9c341d4c0d26283bf3b7',
        'results.json': '3c6a122f9e5c0eb7b680440630e3b086c26e0a87e2f64c5215683701f0f88035',
        'oof_predictions.npz': 'd1b29eb564330bbbcd82df40bb95231d10d61d6bc73c74c63229d6322d607c55',
    },
    'mv101': {
        'freeze.json': '042768ad02ca2f1ac59f387db61ecb43b5c81e33c959c4590d2a9623097a404a',
        'results.json': '8b5d78e00195fd68f9d3054bdac7c418981d27a0fc428d0ee7dbc5a5574abeb6',
        'oof_predictions.npz': '02cb3b3cca3212b023273b87d623833b910d4a8ad7d0414e1216f6bafff859fd',
    },
    'v3_units': dict(mv100.DEFAULT_EXPECTED_SHA256['v3_units']),
    'v3_vectors': dict(mv100.DEFAULT_EXPECTED_SHA256['v3_vectors']),
}

SUBSTANTIVE_ROLES = g05.SUBSTANTIVE_ROLES  # 8
N_FOLDS = rescue.N_FOLDS  # 5

SUBSTANTIVE_ROLE_DEFINITIONS: dict[str, str] = {
    'propose_or_recommend': (
        'Proposes a new method, hypothesis, framework, design, policy, or actionable '
        'recommendation for practice or future work.'
    ),
    'state_limitation_or_caveat': (
        'Identifies a limitation, boundary condition, threat to validity, failure mode, '
        'or caveat restricting the scope or generality of the study or results.'
    ),
    'compare_or_contrast': (
        'Explicitly compares or contrasts two or more named methods, conditions, groups, '
        'baselines, time periods, or prior studies in similarity or difference.'
    ),
    'define_or_classify': (
        'Defines a key term, concept, construct, or variable, or classifies items into '
        'explicit categories or types.'
    ),
    'describe_method_or_procedure': (
        'Describes a concrete research step, experimental setup, apparatus, data source, '
        'sample selection, model configuration, or analytical procedure.'
    ),
    'report_finding_or_observation': (
        'Reports an empirical finding, measurement, statistical outcome, trend, or direct '
        'observation obtained by the study.'
    ),
    'explain_mechanism_or_cause': (
        'Explains why or how an observed pattern or effect occurs, providing a causal '
        'mechanism, theoretical rationale, or interpretive significance.'
    ),
    'provide_background_or_context': (
        'Provides established background knowledge, literature context, historical framing, '
        'or motivation situating the topic before presenting the study\'s own methods or findings.'
    ),
}

FUNNEL_RECALL_TARGETS = (0.85, 0.80, 0.75)
FUNNEL_MAX_CANDIDATES = 1800
QUERY_SHUFFLE_SEED = 105001
BOOT_SEED = 105100
BOOTSTRAP_DRAWS = 2000

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS_BY_ARM: dict[str, int] = {
    arm: int(spec['max_tokens']) for arm, spec in MODEL_ARM_SPECS.items()
}
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

TWO_LAYER_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
PARITY_ATOL = rescue.PARITY_ATOL  # 1e-12
STD_ATOL = rescue.STD_ATOL

G05_MIN_PRECISION = rescue.G05_MIN_PRECISION  # 0.70
G05_MIN_RECALL = rescue.G05_MIN_RECALL  # 0.50
G05_MAX_FF_PER_DOC = rescue.G05_MAX_FF_PER_DOC  # 1.0

MISSING_MOVE_REASON_CODES = (
    'clear_gap_expected',
    'partial_gap_helpful',
    'already_covered',
    'out_of_scope_for_section',
    'too_short_or_unclear',
)

MISSING_MOVE_SYSTEM_PROMPT = (
    'You are an academic writing editor auditing whether a specific rhetorical move is missing '
    'from an academic paper section. You will be given ONLY:\n'
    '1. An optional section heading (or "(no heading)" if absent),\n'
    '2. The section text wrapped in <<<SECTION_TEXT>>> ... <<</SECTION_TEXT>>>,\n'
    '3. A single candidate rhetorical move and its definition wrapped in '
    '<<<CANDIDATE_MISSING_MOVE>>> ... <<</CANDIDATE_MISSING_MOVE>>>.\n'
    'Evaluate strictly from this text alone:\n'
    '- "role_expected_in_section" (boolean): Would a well-written section of this kind and topic '
    'normally be expected to include this rhetorical move?\n'
    '- "role_already_present" (boolean): Is this rhetorical move already adequately covered in '
    '<<<SECTION_TEXT>>>?\n'
    '- "missing_severity" (integer 0..10): How strongly does this candidate move appear to be '
    'missing from this section? 0 = clearly already present or completely out of scope; '
    '1..3 = unlikely to be missing; 4..6 = moderate or partial gap; '
    '7..9 = strong expected gap that weakens the section; '
    '10 = unmistakable, essential missing move.\n'
    '- "missing_flag" (boolean): True if this move should be flagged as missing from the section.\n'
    '- "reason_code": one of ' + ', '.join(MISSING_MOVE_REASON_CODES) + '.\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"role_expected_in_section": <boolean>, "role_already_present": <boolean>, '
    '"missing_severity": <integer 0..10>, "missing_flag": <boolean>, '
    '"reason_code": "clear_gap_expected"|"partial_gap_helpful"|"already_covered"|'
    '"out_of_scope_for_section"|"too_short_or_unclear"}'
)

MISSING_MOVE_USER_TEMPLATE = (
    'Section heading: {heading}\n\n'
    '<<<SECTION_TEXT>>>\n{section_text}\n<<</SECTION_TEXT>>>\n\n'
    '<<<CANDIDATE_MISSING_MOVE>>>\n{role_name}: {role_definition}\n<<</CANDIDATE_MISSING_MOVE>>>\n\n'
    'Return ONLY the JSON object with keys "role_expected_in_section", "role_already_present", '
    '"missing_severity", "missing_flag", and "reason_code".'
)

MISSING_MOVE_JSON_SCHEMA = {
    'name': 'mv105_missing_move_verdict',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'role_expected_in_section': {'type': 'boolean'},
            'role_already_present': {'type': 'boolean'},
            'missing_severity': {'type': 'integer', 'minimum': 0, 'maximum': 10},
            'missing_flag': {'type': 'boolean'},
            'reason_code': {'type': 'string', 'enum': list(MISSING_MOVE_REASON_CODES)},
        },
        'required': [
            'role_expected_in_section',
            'role_already_present',
            'missing_severity',
            'missing_flag',
            'reason_code',
        ],
        'additionalProperties': False,
    },
}

BASELINE_ARMS = m101.ALL_EVAL_ARMS  # 10 audited baseline arms
MV105_ARMS = (
    'mv105_funnel_qwen4',
    'mv105_funnel_qwen38',
    'mv105_funnel_2m_qwen',
    'two_layer_mv101_qwen4_oof',
    'two_layer_mv101_qwen38_oof',
    'two_layer_mv101_qwen2m_oof',
)
ALL_EVAL_ARMS = (*BASELINE_ARMS, *MV105_ARMS)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 two-layer MV-101 hybrid_mv84_large_cooc_oof missing-move '
    'funnel (r85 -> r80 -> r75 deterministic cap <= 1,800) -> strong local LLM verifier '
    '(qwen4-35b-a3b-iq4 + qwen3.8-27b-hq, 100% offline I9, $0.00 USD, Round 209, D-023, D-034, '
    'D-039, D-069, D-074, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9) on '
    'MV-91/MV-93/MV-98/MV-101 exact 293-section / 2,344-pair full_denominator (1,121 deleted '
    'positives + 1,223 naturally absent negatives across 24 docs / 5 verbatim folds) and '
    'len_gated_ge8 206-section / 1,648-pair subset (883 pos + 765 neg). NOT a G-05 pass and NOT '
    'MV-46 final operator-edited scheme; carries zero expert/operator judgment; keeps private '
    'test_half completely untouched; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-105 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 verify for qwen4_35b and qwen38_27b must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'mv105_missing_g05_verdict': {
        'target': (
            '6 primary MV-105 arms {mv105_funnel_qwen4, mv105_funnel_qwen38, mv105_funnel_2m_qwen, '
            'two_layer_mv101_qwen4_oof, two_layer_mv101_qwen38_oof, two_layer_mv101_qwen2m_oof} vs '
            'hybrid_mv84_large_cooc_oof on exact 293-section / 2,344-pair full_denominator'
        ),
        'rescues_missing_move_to_g05_bar': (
            'any of the 6 MV-105 arms simultaneously clears precision_at_r50 >= 0.70 AND '
            'recall_at_r50 >= 0.50 AND unperturbed_ff_per_doc_at_r50 <= 1.0 on full_denominator'
        ),
        'beats_mv101_hybrid_below_g05_bar': (
            'none clears G-05 bar, AND any of the 6 MV-105 arms achieves delta_pr_auc.ci_lo > 0.0 '
            'OR delta_recall_at_1ff.ci_lo > 0.0 vs hybrid_mv84_large_cooc_oof on full_denominator'
        ),
        'no_gain_over_mv101_hybrid': 'otherwise',
    },
    'mv105_missing_len_gated_verdict': {
        'target': (
            '6 primary MV-105 arms vs hybrid_mv84_large_cooc_oof on exact 206-section / 1,648-pair '
            'len_gated_ge8 subset (no refitting)'
        ),
        'clears_g05_bar_on_len_gated': (
            'any of the 6 MV-105 arms simultaneously clears precision_at_r50 >= 0.70 AND '
            'recall_at_r50 >= 0.50 AND unperturbed_ff_per_doc_at_r50 <= 1.0 on len_gated_ge8'
        ),
        'beats_mv101_on_len_gated_below_bar': (
            'none clears G-05 bar on len_gated_ge8, AND any of the 6 MV-105 arms achieves '
            'delta_pr_auc.ci_lo > 0.0 OR delta_recall_at_1ff.ci_lo > 0.0 vs '
            'hybrid_mv84_large_cooc_oof on len_gated_ge8'
        ),
        'no_gain_on_len_gated': 'otherwise',
    },
    'mv105_two_layer_vs_funnel_only_verdict': {
        'target': (
            'two_layer_mv101_qwen2m_oof and mv105_funnel_2m_qwen vs hybrid_mv84_large_cooc_oof '
            'on full_denominator'
        ),
        'two_layer_beats_funnel_only_and_fast': (
            'two_layer_mv101_qwen2m_oof achieves delta_pr_auc.ci_lo > 0.0 vs BOTH '
            'mv105_funnel_2m_qwen AND hybrid_mv84_large_cooc_oof on full_denominator'
        ),
        'slow_verifier_helps_in_either_form': (
            'not above, AND either two_layer_mv101_qwen2m_oof OR mv105_funnel_2m_qwen achieves '
            'delta_pr_auc.ci_lo > 0.0 OR delta_recall_at_1ff.ci_lo > 0.0 vs '
            'hybrid_mv84_large_cooc_oof on full_denominator'
        ),
        'slow_verifier_no_gain': 'otherwise',
    },
}

# Re-export verified helpers from audited MV-98 / MV-101
render_section_prose = m101.render_section_prose
_load_mv84_sections_for_part_b = m101._load_mv84_sections_for_part_b
_compute_part_b_base_scores = m101._compute_part_b_base_scores
_load_verified_part_b_npz = m101._load_verified_part_b_npz
fit_per_role_platt_oof = m101.fit_per_role_platt_oof
_fit_oof_logistic = m101._fit_oof_logistic


# --- Helpers ------------------------------------------------------------------------------------------------------

def _is_finite_num(val: object) -> bool:
    """Strictly finite numeric check rejecting bool, None, NaN, and inf."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(m101.__file__).name: mtm._sha256_file(m101.__file__),
        Path(m98.__file__).name: mtm._sha256_file(m98.__file__),
        Path(mv103.__file__).name: mtm._sha256_file(mv103.__file__),
        Path(mv100.__file__).name: mtm._sha256_file(mv100.__file__),
        Path(mv96.__file__).name: mtm._sha256_file(mv96.__file__),
        Path(slow.__file__).name: mtm._sha256_file(slow.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'query_shuffle': QUERY_SHUFFLE_SEED,
        'boot': BOOT_SEED,
    }


def _escape_ere(text: str) -> str:
    return re.sub(r'([.[\\*^$()+?{}|])', r'\\\1', text)


def build_d089_unload_command(
    arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
) -> str:
    """Return card-agnostic, placement-safe D-089 conditional unload command with escaped ERE regex."""
    if arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model arm {arm!r}')
    spec = MODEL_ARM_SPECS[arm]
    plain_claim = str(spec['claim']).removeprefix('llm=')
    plain_claim_re = _escape_ere(plain_claim)
    note = f'embed-write MV-105 {arm} unload'
    if model_id is None:
        summary_path = Path(out) / f'verify_summary_{arm}.json'
        prefix = (
            'MODEL_ID=$(/work/embed-write/.venv/bin/python -c '
            f'"import json, pathlib; p = pathlib.Path(\'{summary_path}\'); '
            f'print((json.loads(p.read_text()) if p.is_file() else {{}}).get(\'model\') or \'{plain_claim}\')") && '
            '[ -n "$MODEL_ID" ] && '
        )
        target = '"$MODEL_ID"'
    else:
        prefix = ''
        target = model_id
    inner = (
        'base="${1#c[02].}"; '
        f'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\\.)?{plain_claim_re}(->c[02]\\.{plain_claim_re})?( |$)"); '
        '[ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; '
        '. /work/gpuqueue/.env; '
        'running_json=$(printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
        'curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && '
        'cids=$(/work/embed-write/.venv/bin/python -c '
        '"import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); '
        'items = data.get(\\"running\\", data) if isinstance(data, dict) else data; '
        'pat = re.compile(r\\"^(c[02]\\.)?\\" + re.escape(base) + r\\"\\Z\\"); '
        'ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) '
        'for m in (it.get(\\"model\\") or it.get(\\"id\\"),) if isinstance(m, str) and pat.match(m)]; '
        'print(\\"\\n\\".join(dict.fromkeys(ids)))" "$base" "$running_json") || '
        '{ case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; '
        '[ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; '
        'for cid in $cids; do '
        'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
        'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; '
        'done'
    )
    return (
        f'{prefix}'
        f'/work/gpuqueue/bin/gq run -c llm={target} -e 1m -n "{note}" -- bash -c \'{inner}\' _ '
        f'{target}'
    )


def _step2_commands(out: Path, record_path: Path | None) -> dict[str, str]:
    rec_flag = ''
    if record_path is not None:
        rp = Path(record_path)
        try:
            rp_display = rp.resolve().relative_to(mtm.REPO)
        except ValueError:
            rp_display = rp
        rec_flag = f' --record {rp_display}'
    cmds = {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-105 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_funnel': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-105 build-funnel" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier build-funnel '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'verify_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-105 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-105 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_mv101_missing_move_slow_verifier evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Prompt Formatting & Strict Schema Validation -----------------------------------------------------------------

def format_missing_move_prompt(item: dict) -> str:
    """Format strictly blinded missing-move prompt (ONLY heading, <<<SECTION_TEXT>>>, <<<CANDIDATE_MISSING_MOVE>>>)."""
    raw_heading = str(item.get('heading') or '').strip()
    heading = raw_heading if raw_heading else '(no heading)'
    section_text = str(item['section_text']).strip()
    if not section_text:
        raise SystemExit(f'refused: empty blinded section_text for {item.get("item_id")!r}')
    role_name = str(item['role_name'])
    role_def = str(item.get('role_definition') or SUBSTANTIVE_ROLE_DEFINITIONS.get(role_name) or '').strip()
    if not role_def:
        raise SystemExit(f'refused: missing role definition for {role_name!r}')
    prompt = MISSING_MOVE_USER_TEMPLATE.format(
        heading=heading,
        section_text=section_text,
        role_name=role_name,
        role_definition=role_def,
    )
    slow._assert_prompt_within_cap(MISSING_MOVE_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def _prompt_sha256(item: dict) -> str:
    txt = MISSING_MOVE_SYSTEM_PROMPT + '\n---\n' + format_missing_move_prompt(item)
    return hashlib.sha256(txt.encode('utf-8')).hexdigest()


def validate_missing_move_response(obj: dict) -> dict | None:
    """Strictly validate missing-move verifier JSON response (fail-closed on bool-as-int, range, enum)."""
    if not isinstance(obj, dict):
        return None
    req_keys = (
        'role_expected_in_section',
        'role_already_present',
        'missing_severity',
        'missing_flag',
        'reason_code',
    )
    if any(k not in obj for k in req_keys):
        return None
    expected = obj['role_expected_in_section']
    present = obj['role_already_present']
    sev = obj['missing_severity']
    flag = obj['missing_flag']
    rc = obj['reason_code']
    if not (isinstance(expected, bool) and isinstance(present, bool) and isinstance(flag, bool)):
        return None
    if not slow._is_strict_int(sev) or sev < 0 or sev > 10:
        return None
    if not isinstance(rc, str) or rc not in MISSING_MOVE_REASON_CODES:
        return None
    return {
        'role_expected_in_section': expected,
        'role_already_present': present,
        'missing_severity': int(sev),
        'missing_flag': flag,
        'reason_code': rc,
    }


def _synthetic_smoke_items() -> list[dict]:
    """2-item synthetic smoke batch run before any real corpus prompt."""
    return [
        {
            'item_id': 'smoke_missing_limitation',
            'heading': 'Discussion',
            'section_text': (
                'Our synthetic smoke widget experiment showed a 12% increase in throughput across '
                'three laboratory trials. These results suggest that the revised manifold geometry '
                'reduces turbulent drag under steady-state flow conditions.'
            ),
            'role_name': 'state_limitation_or_caveat',
            'role_definition': SUBSTANTIVE_ROLE_DEFINITIONS['state_limitation_or_caveat'],
        },
        {
            'item_id': 'smoke_present_method',
            'heading': 'Experimental Procedure',
            'section_text': (
                'We prepared forty synthetic smoke widget samples using CNC milling and measured '
                'mass loss after twenty-four hours of thermal cycling at 80 degrees Celsius.'
            ),
            'role_name': 'describe_method_or_procedure',
            'role_definition': SUBSTANTIVE_ROLE_DEFINITIONS['describe_method_or_procedure'],
        },
    ]


# --- Stage-1 OOF 3-Tier Funnel Selection --------------------------------------------------------------------------

def select_oof_funnel_3tier(
    scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    recall_targets: tuple[float, ...] = FUNNEL_RECALL_TARGETS,
    funnel_max_candidates: int = FUNNEL_MAX_CANDIDATES,
) -> tuple[list[bool], list[float], float, bool]:
    """Strictly OOF per-fold threshold selection with deterministic 3-tier fallback (r85 -> r80 -> r75)."""
    sc = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    f_arr = np.asarray(folds, dtype=np.int64)
    if not (sc.ndim == 1 and len(sc) == len(yv) == len(f_arr)):
        raise ValueError('shape mismatch in select_oof_funnel_3tier')
    if not recall_targets:
        raise ValueError('recall_targets must be non-empty')

    def _run_target(target_r: float) -> tuple[list[bool], list[float]]:
        taus: list[float] = []
        mask = np.zeros(len(sc), dtype=bool)
        for k in range(n_folds):
            tr = f_arr != k
            va = f_arr == k
            tau_k = rescue._select_tau_for_recall_safe(sc[tr], yv[tr], target_recall=target_r)
            taus.append(float(tau_k))
            mask[va] = sc[va] >= tau_k
        return [bool(x) for x in mask], taus

    chosen_mask: list[bool] = []
    chosen_taus: list[float] = []
    chosen_target = float(recall_targets[0])
    for idx, target_r in enumerate(recall_targets):
        mask, taus = _run_target(float(target_r))
        chosen_mask, chosen_taus, chosen_target = mask, taus, float(target_r)
        if sum(mask) <= funnel_max_candidates or idx == len(recall_targets) - 1:
            fallback_triggered = idx > 0
            return chosen_mask, chosen_taus, chosen_target, fallback_triggered

    return chosen_mask, chosen_taus, chosen_target, len(recall_targets) > 1


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ READS) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv91_dir: Path = MV91_DIR,
    mv93_dir: Path = MV93_DIR,
    mv98_dir: Path = MV98_DIR,
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 20 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load)."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv91', Path(mv91_dir), MV91_PINNED_FILES),
        ('mv93', Path(mv93_dir), MV93_PINNED_FILES),
        ('mv98', Path(mv98_dir), MV98_PINNED_FILES),
        ('mv101', Path(mv101_dir), MV101_PINNED_FILES),
        ('v3_units', Path(units_path).parent, (Path(units_path).name,)),
        ('v3_vectors', Path(vectors_dir), V3_VECTORS_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv91_dir: Path = MV91_DIR,
    mv93_dir: Path = MV93_DIR,
    mv98_dir: Path = MV98_DIR,
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 20 upstream files as raw bytes ONLY and writes strictly freeze.json."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    for fname in STEP2_ONLY_FILES:
        if (out / fname).exists():
            raise SystemExit(f'refused: Step 2 output already exists at {out / fname}')
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_dir=mv91_dir,
        mv93_dir=mv93_dir,
        mv98_dir=mv98_dir,
        mv101_dir=mv101_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        expected_sha256=expected_sha256,
    )
    code_sha = _code_hashes()
    step2_cmds = _step2_commands(out, record_path)

    freeze_obj = {
        'gate': GATE,
        'row': ROW,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'model_arms': MODEL_ARM_SPECS,
        'llm_spec': {
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'max_tokens_by_arm': MAX_TOKENS_BY_ARM,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 2,
            'strip_think_before_json': True,
            'd089_unload_required': True,
        },
        'prompts': {
            'blinded_section_view_only': True,
            'system': MISSING_MOVE_SYSTEM_PROMPT,
            'user_template': MISSING_MOVE_USER_TEMPLATE,
            'json_schema': MISSING_MOVE_JSON_SCHEMA,
            'reason_codes': list(MISSING_MOVE_REASON_CODES),
            'substantive_role_definitions': SUBSTANTIVE_ROLE_DEFINITIONS,
        },
        'evaluation_spec': {
            'denominator': 'exact_mv91_mv93_mv98_mv101_293_sections_2344_pairs',
            'expected_n_sections': 293,
            'expected_n_total': 2344,
            'expected_n_pos': 1121,
            'expected_n_neg': 1223,
            'expected_n_docs': 24,
            'len_gated_ge8_expected': {
                'n_sections': 206,
                'n_total': 1648,
                'n_pos': 883,
                'n_neg': 765,
            },
            'funnel_score_source': (
                'recomputed strictly OOF MV-101 hybrid_mv84_large_cooc_oof '
                '(parity <= 1e-12 vs mv101-r313/results.json)'
            ),
            'funnel_recall_targets': list(FUNNEL_RECALL_TARGETS),
            'funnel_max_candidates': FUNNEL_MAX_CANDIDATES,
            'query_shuffle_seed': QUERY_SHUFFLE_SEED,
            'slow_score_rule': 'missing_severity / 10.0 inside funnel, 0.0 outside funnel',
            'slow_2m_rule': '0.5 * (slow_qwen4 + slow_qwen38)',
            'two_layer_oof_features': {
                'two_layer_mv101_qwen4_oof': [
                    'hybrid_mv84_large_cooc_oof', 'mv84_init_missing_large_cal_oof',
                    'funnel_indicator', 'slow_qwen4',
                ],
                'two_layer_mv101_qwen38_oof': [
                    'hybrid_mv84_large_cooc_oof', 'mv84_init_missing_large_cal_oof',
                    'funnel_indicator', 'slow_qwen38',
                ],
                'two_layer_mv101_qwen2m_oof': [
                    'hybrid_mv84_large_cooc_oof', 'mv84_init_missing_large_cal_oof',
                    'funnel_indicator', 'slow_2m_qwen',
                ],
            },
            'len_gated_ge8_no_refit': True,
            'two_layer_logistic_lambda': TWO_LAYER_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'parity_atol': PARITY_ATOL,
            'baseline_arms': list(BASELINE_ARMS),
            'primary_arms': list(MV105_ARMS),
            'g05_bars': {
                'min_precision': G05_MIN_PRECISION,
                'min_recall': G05_MIN_RECALL,
                'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
            },
        },
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': _seeds_dict(),
        'verdict_rules': VERDICT_RULES,
        'step2_preconditions': STEP2_PRECONDITIONS,
        'step2_commands': step2_cmds,
        'code_sha256': code_sha,
        'upstream_sha256': verified['upstream_sha256'],
    }

    frz_path = out / 'freeze.json'
    ood._atomic_json(frz_path, freeze_obj)
    frz_sha = mtm._sha256_file(frz_path)

    if record_path is not None:
        rec_obj = {
            'status': 'frozen',
            'freeze_sha256': frz_sha,
            **freeze_obj,
        }
        ood._atomic_json(Path(record_path), rec_obj)

    return freeze_obj


def verify_freeze(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_dir: Path = MV91_DIR,
    mv93_dir: Path = MV93_DIR,
    mv98_dir: Path = MV98_DIR,
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-105 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ reads, 0 np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv105/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called'):
        if frz.get(flag) is not False:
            raise SystemExit(f'refused: Step 1 freeze.json must record {flag}=false')
    if frz.get('gpu_fits_run') != 0 or frz.get('requests_sent') != 0 or frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json must record gpu_fits_run=0, requests_sent=0, cloud_spend_usd=0.0')
    if frz.get('bootstrap_draws') != BOOTSTRAP_DRAWS:
        raise SystemExit('refused: Step 1 freeze.json bootstrap_draws mismatch')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv84', 'mv91', 'mv93', 'mv98', 'mv101', 'v3_units', 'v3_vectors'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_dir=mv91_dir,
        mv93_dir=mv93_dir,
        mv98_dir=mv98_dir,
        mv101_dir=mv101_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        expected_sha256=check_expected,
    )
    if pinned_upstream != verified['upstream_sha256']:
        raise SystemExit('refused: upstream_sha256 in freeze.json does not match disk')

    frz_sha = mtm._sha256_file(frz_path)
    record_sha = None
    if record_path is not None:
        rec = mtm._load_json(Path(record_path), 'preregistration record')
        if rec.get('freeze_sha256') != frz_sha:
            raise SystemExit('refused: preregistration record freeze_sha256 mismatch')
        if rec.get('code_sha256') != cur_code:
            raise SystemExit('refused: preregistration record code_sha256 mismatch')
        if rec.get('upstream_sha256') != pinned_upstream:
            raise SystemExit('refused: preregistration record upstream_sha256 mismatch')
        rec_body = {k: v for k, v in rec.items() if k not in ('status', 'freeze_sha256')}
        if rec_body != frz:
            raise SystemExit('refused: preregistration record body does not match freeze.json')
        record_sha = mtm._sha256_file(Path(record_path))

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'freeze': frz,
    }


# --- Step 2 Shared Recompute & 10-Arm Parity Check ----------------------------------------------------------------

def _load_section_headings(mv84_dir: Path) -> dict[tuple[str, str], str]:
    headings: dict[tuple[str, str], str] = {}
    with (Path(mv84_dir) / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            h = obj.get('heading')
            headings[(obj['doc'], obj['section'])] = str(h).strip() if isinstance(h, str) else ''
    return headings


def _recompute_all_10_baselines(
    mv84_dir: Path,
    mv98_dir: Path,
    mv101_dir: Path,
    units_path: Path,
    vectors_dir: Path,
) -> dict:
    """Recompute all 10 audited MV-91/93/98/101 baseline arms on exact Part B denominator."""
    sections_mv84, substantive_roles, all_docs, fold_of_doc = _load_mv84_sections_for_part_b(
        mv84_dir, units_path, vectors_dir,
    )
    if len(substantive_roles) != SUBSTANTIVE_ROLES or set(substantive_roles) != set(SUBSTANTIVE_ROLE_DEFINITIONS):
        raise SystemExit(
            f'refused: substantive_roles mismatch vs frozen MV-84 8-role inventory: {substantive_roles!r}'
        )
    part_b = _compute_part_b_base_scores(
        sections_mv84, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=N_FOLDS,
    )
    _, mv98_probs = _load_verified_part_b_npz(
        Path(mv98_dir) / 'oof_predictions.npz', 'mv98/oof_predictions.npz', part_b,
    )
    mv101_logits, mv101_probs = _load_verified_part_b_npz(
        Path(mv101_dir) / 'oof_predictions.npz', 'mv101/oof_predictions.npz', part_b,
    )

    y_arr = part_b['y']
    folds_arr = part_b['folds']
    roles_arr = part_b['roles']
    hyb_base = part_b['raw_scores']['hybrid_oof']

    mv98_hybrid_oof, _ = _fit_oof_logistic(
        [hyb_base, mv98_probs], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=m101.HYBRID_LOGISTIC_LAMBDA, arm_name='mv98_hybrid_trained_cooc_oof',
    )
    mv101_cal_oof, _ = fit_per_role_platt_oof(
        mv101_logits, y_arr, roles_arr, folds_arr,
        n_folds=N_FOLDS, n_roles=SUBSTANTIVE_ROLES, lam=m101.PLATT_LOGISTIC_LAMBDA,
    )
    hybrid_2feat_oof, _ = _fit_oof_logistic(
        [hyb_base, mv101_cal_oof], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=m101.HYBRID_LOGISTIC_LAMBDA, arm_name='hybrid_mv84_large_cooc_oof',
    )
    hybrid_3feat_oof, _ = _fit_oof_logistic(
        [hyb_base, mv98_probs, mv101_cal_oof], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=m101.HYBRID_LOGISTIC_LAMBDA, arm_name='hybrid_mv84_large_mv98_cooc_oof',
    )

    baseline_scores = {
        'length_base_rate': part_b['raw_scores']['length_base_rate'],
        'mv84_move_cooc': part_b['raw_scores']['mv84_move_cooc'],
        'bge_topic': part_b['raw_scores']['bge_topic'],
        'hybrid_oof': hyb_base,
        'mv98_trained_modernbert_base': mv98_probs,
        'mv98_hybrid_trained_cooc_oof': mv98_hybrid_oof,
        'mv84_init_missing_large': mv101_probs,
        'mv84_init_missing_large_cal_oof': mv101_cal_oof,
        'hybrid_mv84_large_cooc_oof': hybrid_2feat_oof,
        'hybrid_mv84_large_mv98_cooc_oof': hybrid_3feat_oof,
    }
    return {
        'sections_mv84': sections_mv84,
        'substantive_roles': substantive_roles,
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'part_b': part_b,
        'baseline_scores': baseline_scores,
    }


def _verify_parity(
    full_arms: dict,
    ge8_arms: dict,
    mv91_results_path: Path,
    mv93_results_path: Path,
    mv98_results_path: Path,
    mv101_results_path: Path,
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    """Assert <= 1e-12 parity on all 10 baseline arms vs mv91/mv93/mv98/mv101 across full_denominator & len_gated_ge8."""
    p_base = m101._verify_parity(
        full_arms, ge8_arms, mv91_results_path, mv93_results_path, mv98_results_path, atol=atol,
    )
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    mv101_ref = mtm._load_json(Path(mv101_results_path), 'mv101/results.json')
    checks: list[tuple[str, dict, dict]] = []
    for arm in BASELINE_ARMS:
        checks.append((f'mv101.full.{arm}', full_arms[arm], mv101_ref['full_denominator']['arms'][arm]))
        checks.append((f'mv101.len_gated_ge8.{arm}', ge8_arms[arm], mv101_ref['len_gated_ge8']['arms'][arm]))

    max_diff = float(p_base['max_abs_diff'])
    checked = int(p_base['checked_fields'])
    for label, cur_m, ref_m in checks:
        for mk in metric_keys:
            a_val = cur_m[mk]['figure']
            b_val = ref_m[mk]['figure']
            if a_val is None and b_val is None:
                checked += 1
                continue
            if not _is_finite_num(a_val) or not _is_finite_num(b_val):
                raise SystemExit(f'refused: {label} parity non-finite mismatch on {mk}: {a_val!r} vs {b_val!r}')
            d = abs(float(a_val) - float(b_val))
            max_diff = max(max_diff, d)
            checked += 1
            if d > atol:
                raise SystemExit(f'refused: {label} parity failed on {mk}: {a_val} vs {b_val} (diff={d} > {atol})')
    return {'ok': True, 'checked_fields': checked, 'max_abs_diff': max_diff, 'atol': atol}


# --- Step 2a: build-funnel (pure CPU) -----------------------------------------------------------------------------

def build_funnel(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_dir: Path = MV91_DIR,
    mv93_dir: Path = MV93_DIR,
    mv98_dir: Path = MV98_DIR,
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    funnel_max_candidates: int = FUNNEL_MAX_CANDIDATES,
    check_parity: bool = True,
) -> dict:
    """Step 2a: Recompute MV-101 10-arm baselines, verify parity <= 1e-12, build OOF 3-tier funnel & blinded views."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_dir=mv91_dir,
        mv93_dir=mv93_dir,
        mv98_dir=mv98_dir,
        mv101_dir=mv101_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    recomp = _recompute_all_10_baselines(mv84_dir, mv98_dir, mv101_dir, units_path, vectors_dir)
    sections_mv84 = recomp['sections_mv84']
    substantive_roles = recomp['substantive_roles']
    all_docs = recomp['all_docs']
    fold_of_doc = recomp['fold_of_doc']
    part_b = recomp['part_b']
    baseline_scores = recomp['baseline_scores']

    y_arr = part_b['y']
    folds_arr = part_b['folds']
    roles_arr = part_b['roles']
    orig_len_arr = part_b['orig_len']
    docs_list = part_b['docs']
    secs_list = part_b['sections']
    item_ids = part_b['item_ids']

    if check_parity:
        full_arms_fast = {
            name: rescue.evaluate_oof_operational_metrics_safe(
                sc, y_arr, docs_list, folds_arr,
                all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED,
            )
            for name, sc in baseline_scores.items()
        }
        ge8_mask = orig_len_arr >= 8
        ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]
        ge8_arms_fast = {
            name: rescue.evaluate_oof_operational_metrics_safe(
                sc[ge8_mask], y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
                all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED,
            )
            for name, sc in baseline_scores.items()
        }
        build_parity = _verify_parity(
            full_arms_fast,
            ge8_arms_fast,
            Path(mv91_dir) / 'results.json',
            Path(mv93_dir) / 'results.json',
            Path(mv98_dir) / 'results.json',
            Path(mv101_dir) / 'results.json',
        )
    else:
        build_parity = {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}

    funnel_scores = baseline_scores['hybrid_mv84_large_cooc_oof']
    in_funnel, fold_taus, selected_target, fallback_triggered = select_oof_funnel_3tier(
        funnel_scores,
        y_arr,
        folds_arr,
        n_folds=N_FOLDS,
        recall_targets=FUNNEL_RECALL_TARGETS,
        funnel_max_candidates=funnel_max_candidates,
    )

    sec_by_key = {(s['doc'], s['section']): s for s in sections_mv84}
    sec_headings = _load_section_headings(mv84_dir)

    funnel_items: list[dict] = []
    all_items_meta: list[dict] = []
    for i, iid in enumerate(item_ids):
        doc = docs_list[i]
        sec_id = secs_list[i]
        r_idx = int(roles_arr[i])
        r_name = substantive_roles[r_idx]
        is_pos = int(y_arr[i])
        keep = bool(in_funnel[i])

        meta_row = {
            'item_id': iid,
            'doc': doc,
            'section': sec_id,
            'fold': int(folds_arr[i]),
            'role': r_idx,
            'role_name': r_name,
            'y': is_pos,
            'orig_len': int(orig_len_arr[i]),
            'in_funnel': keep,
        }
        for arm_name in BASELINE_ARMS:
            meta_row[arm_name] = float(baseline_scores[arm_name][i])
        all_items_meta.append(meta_row)

        if not keep:
            continue
        sec = sec_by_key[(doc, sec_id)]
        blinded_text = render_section_prose(
            sec['paragraphs'], sec['sent_roles'], delete_role=(r_idx if is_pos == 1 else None),
        )
        if not blinded_text.strip():
            raise SystemExit(f'refused: empty blinded section prose for {iid}')
        heading = sec_headings.get((doc, sec_id), '').strip() or '(no heading)'
        cand = {
            'item_id': iid,
            'doc': doc,
            'section': sec_id,
            'fold': int(folds_arr[i]),
            'role': r_idx,
            'role_name': r_name,
            'orig_len': int(orig_len_arr[i]),
            'y': is_pos,
            'heading': heading,
            'section_text': blinded_text,
            'role_definition': SUBSTANTIVE_ROLE_DEFINITIONS[r_name],
        }
        cand['prompt_sha256'] = _prompt_sha256(cand)
        funnel_items.append(cand)

    query_order = [it['item_id'] for it in funnel_items]
    rng = random.Random(QUERY_SHUFFLE_SEED)
    rng.shuffle(query_order)

    n_total = len(item_ids)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    n_funnel = len(funnel_items)
    n_funnel_pos = sum(1 for it in funnel_items if it['y'] == 1)
    n_funnel_neg = sum(1 for it in funnel_items if it['y'] == 0)

    ge8_mask_all = orig_len_arr >= 8
    ge8_n_total = int(np.sum(ge8_mask_all))
    ge8_n_pos = int(np.sum((y_arr == 1) & ge8_mask_all))
    ge8_n_neg = int(np.sum((y_arr == 0) & ge8_mask_all))
    ge8_funnel = [it for it in funnel_items if it['orig_len'] >= 8]
    ge8_funnel_pos = sum(1 for it in ge8_funnel if it['y'] == 1)
    ge8_funnel_neg = sum(1 for it in ge8_funnel if it['y'] == 0)

    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'substantive_roles': substantive_roles,
        'eligible_sections_all': part_b['eligible_sections_all'],
        'eligible_sections_ge8': part_b['eligible_sections_ge8'],
        'build_parity_check': build_parity,
        'selected_recall_target': selected_target,
        'fallback_triggered': fallback_triggered,
        'per_fold_thresholds': [rescue._json_safe_tau(t) for t in fold_taus],
        'n_total': n_total,
        'n_pos': n_pos,
        'n_neg': n_neg,
        'n_funnel_candidates': n_funnel,
        'n_funnel_pos': n_funnel_pos,
        'n_funnel_neg': n_funnel_neg,
        'funnel_oof_recall': (n_funnel_pos / n_pos) if n_pos > 0 else None,
        'len_gated_n_total': ge8_n_total,
        'len_gated_n_pos': ge8_n_pos,
        'len_gated_n_neg': ge8_n_neg,
        'len_gated_funnel_candidates': len(ge8_funnel),
        'len_gated_funnel_pos': ge8_funnel_pos,
        'len_gated_funnel_neg': ge8_funnel_neg,
        'len_gated_funnel_oof_recall': (ge8_funnel_pos / ge8_n_pos) if ge8_n_pos > 0 else None,
        'query_shuffle_seed': QUERY_SHUFFLE_SEED,
        'query_order': query_order,
        'all_items_meta': all_items_meta,
        'funnel_items': funnel_items,
    }
    ood._atomic_json(out / 'funnel_manifest.json', manifest)
    return manifest


# --- Step 2b: Local LLM Verifier per Model Arm --------------------------------------------------------------------

def verify(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_dir: Path = MV91_DIR,
    mv93_dir: Path = MV93_DIR,
    mv98_dir: Path = MV98_DIR,
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2b: Query local reasoning LLM on blinded missing-move funnel items with resumable JSONL journal."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_dir=mv91_dir,
        mv93_dir=mv93_dir,
        mv98_dir=mv98_dir,
        mv101_dir=mv101_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    resolved_url, api_key, is_loopback = slow._resolve_gateway_config(base_url)
    lease_id = slow._active_lease_id()
    env_model = (os.environ.get('GQ_MODEL') or '').strip()
    expected_base = str(MODEL_ARM_SPECS[model_arm]['claim']).removeprefix('llm=')
    allowed_models = (expected_base, f'c0.{expected_base}', f'c2.{expected_base}')
    if not (allow_loopback_test and is_loopback):
        if not lease_id:
            raise SystemExit('refused: active gq lease required (GQ_LEASE_ID/GQ_LEASE missing)')
        if not env_model:
            raise SystemExit('refused: GQ_MODEL environment variable missing')
        if model is not None and model != env_model:
            raise SystemExit(f'refused: --model {model!r} does not match GQ_MODEL {env_model!r}')
        resolved_model = env_model
        if resolved_model not in allowed_models:
            raise SystemExit(
                f'refused: GQ_MODEL {resolved_model!r} does not match arm {model_arm!r} '
                f'(expected one of {list(allowed_models)})'
            )
    else:
        resolved_model = model or env_model or str(MODEL_ARM_SPECS[model_arm]['default_alias'])
    arm_max_tokens = int(MODEL_ARM_SPECS[model_arm]['max_tokens'])

    manifest = mtm._load_json(out / 'funnel_manifest.json', 'mv105/funnel_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: funnel_manifest.json freeze_sha256 mismatch')

    items_by_id = {it['item_id']: it for it in manifest['funnel_items']}
    ordered_items = [items_by_id[iid] for iid in manifest['query_order']]

    journal_path = out / f'missing_{model_arm}.jsonl'
    done_ids: set[str] = set()
    if journal_path.is_file():
        for row in ood._read_jsonl(journal_path, journal_path.name):
            if row.get('status') == 'ok' and validate_missing_move_response(row.get('parsed')) is not None:
                done_ids.add(row['item_id'])

    pending = [it for it in ordered_items if it['item_id'] not in done_ids]
    skipped_resume = len(ordered_items) - len(pending)

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
        'truncated_max_tokens': 0,
        'items_ok': 0,
        'items_failed': 0,
        'items_skipped_resume': skipped_resume,
    }
    smoke_ok = True
    client = slow._LocalVerifierClient(resolved_url, api_key)

    def _query_one(item: dict) -> tuple[dict | None, dict]:
        usr_p = format_missing_move_prompt(item)
        prompt_chars = slow._assert_prompt_within_cap(MISSING_MOVE_SYSTEM_PROMPT, usr_p, cap=PROMPT_MAX_CHARS)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                MISSING_MOVE_SYSTEM_PROMPT,
                usr_p,
                json_schema=MISSING_MOVE_JSON_SCHEMA,
                max_tokens=arm_max_tokens,
                timeout=HTTP_TIMEOUT,
            )
            if fb:
                counters['schema_fallbacks'] += 1
                used_fallback = True
            if resp is None:
                counters['http_errors'] += 1
                last_err = err
                if attempt < MAX_ATTEMPTS and backoff_base > 0:
                    time.sleep(backoff_base * (2 ** (attempt - 1)))
                continue
            last_finish = resp.get('finish_reason')
            last_latency = float(resp.get('latency_s') or 0.0)
            if last_finish == 'length':
                counters['truncated_max_tokens'] += 1
            obj, repaired = slow._extract_json_object(resp.get('text', ''))
            if repaired:
                counters['parse_repairs'] += 1
                repaired_any = True
            validated = validate_missing_move_response(obj) if obj is not None else None
            if validated is not None:
                return validated, {
                    'item_id': item['item_id'],
                    'model_arm': model_arm,
                    'status': 'ok',
                    'parsed': validated,
                    'attempts': attempt,
                    'schema_fallback': used_fallback,
                    'parse_repaired': repaired_any,
                    'finish_reason': last_finish,
                    'error': None,
                    'model': resolved_model,
                    'lease_id': lease_id,
                    'prompt_chars': prompt_chars,
                    'latency_s': last_latency,
                }
            last_err = 'truncated_max_tokens' if last_finish == 'length' else 'schema_validation_failed'

        return None, {
            'item_id': item['item_id'],
            'model_arm': model_arm,
            'status': 'error',
            'parsed': None,
            'attempts': MAX_ATTEMPTS,
            'schema_fallback': used_fallback,
            'parse_repaired': repaired_any,
            'finish_reason': last_finish,
            'error': last_err,
            'model': resolved_model,
            'lease_id': lease_id,
            'prompt_chars': prompt_chars,
            'latency_s': last_latency,
        }

    # Synthetic smoke batch before any real corpus prompt
    if pending:
        for s_item in _synthetic_smoke_items():
            parsed, meta = _query_one(s_item)
            if parsed is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic smoke item {s_item["item_id"]} failed for {model_arm} ({meta["error"]})'
                )

    with journal_path.open('a', encoding='utf-8') as jf:
        for it in pending:
            parsed, entry = _query_one(it)
            if parsed is not None:
                counters['items_ok'] += 1
            else:
                counters['items_failed'] += 1
            jf.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jf.flush()

    summary = {
        'row': ROW,
        'gate': GATE,
        'model_arm': model_arm,
        'model': resolved_model,
        'max_tokens': arm_max_tokens,
        'lease_id': lease_id,
        'smoke_ok': smoke_ok,
        'total_funnel_items': len(ordered_items),
        'queried_this_run': len(pending),
        **counters,
    }
    ood._atomic_json(out / f'verify_summary_{model_arm}.json', summary)
    return summary


# --- Step 2c: Evaluation, Verdicts & Telemetry --------------------------------------------------------------------

def _arm_clears_g05_bar(arm_metrics: dict) -> bool:
    p50 = arm_metrics['precision_at_r50']['figure']
    r50 = arm_metrics['recall_at_r50']['figure']
    ff50 = arm_metrics['unperturbed_ff_per_doc_at_r50']['figure']
    return (
        _is_finite_num(p50)
        and _is_finite_num(r50)
        and _is_finite_num(ff50)
        and float(p50) >= G05_MIN_PRECISION
        and float(r50) >= G05_MIN_RECALL
        and float(ff50) <= G05_MAX_FF_PER_DOC
    )


def evaluate_verdicts(full_eval: dict, ge8_eval: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-105 (fail-closed on None/NaN/inf/bool)."""
    def _beats_pr_auc(diffs: dict, key: str) -> bool:
        ci_lo = diffs[key]['delta_pr_auc']['ci_lo']
        return _is_finite_num(ci_lo) and float(ci_lo) > 0.0

    def _beats_pr_or_r1(diffs: dict, key: str) -> bool:
        d = diffs[key]
        pr_lo = d['delta_pr_auc']['ci_lo']
        r1_lo = d['delta_recall_at_1ff']['ci_lo']
        return (
            (_is_finite_num(pr_lo) and float(pr_lo) > 0.0)
            or (_is_finite_num(r1_lo) and float(r1_lo) > 0.0)
        )

    # 1. mv105_missing_g05_verdict (full_denominator)
    full_arms = full_eval['arms']
    full_diffs = full_eval['paired_diffs']
    if any(_arm_clears_g05_bar(full_arms[a]) for a in MV105_ARMS):
        v_full = 'rescues_missing_move_to_g05_bar'
    elif any(_beats_pr_or_r1(full_diffs, f'{a}_minus_hybrid_mv84_large_cooc_oof') for a in MV105_ARMS):
        v_full = 'beats_mv101_hybrid_below_g05_bar'
    else:
        v_full = 'no_gain_over_mv101_hybrid'

    # 2. mv105_missing_len_gated_verdict (len_gated_ge8)
    ge8_arms = ge8_eval['arms']
    ge8_diffs = ge8_eval['paired_diffs']
    if any(_arm_clears_g05_bar(ge8_arms[a]) for a in MV105_ARMS):
        v_ge8 = 'clears_g05_bar_on_len_gated'
    elif any(_beats_pr_or_r1(ge8_diffs, f'{a}_minus_hybrid_mv84_large_cooc_oof') for a in MV105_ARMS):
        v_ge8 = 'beats_mv101_on_len_gated_below_bar'
    else:
        v_ge8 = 'no_gain_on_len_gated'

    # 3. mv105_two_layer_vs_funnel_only_verdict (full_denominator)
    if (
        _beats_pr_auc(full_diffs, 'two_layer_mv101_qwen2m_oof_minus_mv105_funnel_2m_qwen')
        and _beats_pr_auc(full_diffs, 'two_layer_mv101_qwen2m_oof_minus_hybrid_mv84_large_cooc_oof')
    ):
        v_2l = 'two_layer_beats_funnel_only_and_fast'
    elif (
        _beats_pr_or_r1(full_diffs, 'two_layer_mv101_qwen2m_oof_minus_hybrid_mv84_large_cooc_oof')
        or _beats_pr_or_r1(full_diffs, 'mv105_funnel_2m_qwen_minus_hybrid_mv84_large_cooc_oof')
    ):
        v_2l = 'slow_verifier_helps_in_either_form'
    else:
        v_2l = 'slow_verifier_no_gain'

    return {
        'mv105_missing_g05_verdict': v_full,
        'mv105_missing_len_gated_verdict': v_ge8,
        'mv105_two_layer_vs_funnel_only_verdict': v_2l,
    }


def _evaluate_denominator_slice(
    arm_scores: dict[str, np.ndarray],
    binary_vecs: dict[str, np.ndarray],
    y_arr: np.ndarray,
    docs_list: list[str],
    folds_arr: np.ndarray,
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    arms = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_arr, docs_list, folds_arr,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        for name, sc in arm_scores.items()
    }
    paired_specs: list[tuple[str, str, str]] = []
    for a_name in MV105_ARMS:
        paired_specs.append((f'{a_name}_minus_hybrid_mv84_large_cooc_oof', a_name, 'hybrid_mv84_large_cooc_oof'))
        paired_specs.append((f'{a_name}_minus_hybrid_oof', a_name, 'hybrid_oof'))
    paired_specs.extend([
        ('two_layer_mv101_qwen4_oof_minus_mv105_funnel_qwen4', 'two_layer_mv101_qwen4_oof', 'mv105_funnel_qwen4'),
        ('two_layer_mv101_qwen38_oof_minus_mv105_funnel_qwen38', 'two_layer_mv101_qwen38_oof', 'mv105_funnel_qwen38'),
        ('two_layer_mv101_qwen2m_oof_minus_mv105_funnel_2m_qwen', 'two_layer_mv101_qwen2m_oof', 'mv105_funnel_2m_qwen'),
    ])
    paired_diffs = {
        key: rescue.paired_operational_diff_bootstrap(
            arm_scores[a_name], arm_scores[b_name], y_arr, docs_list, folds_arr,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        for key, a_name, b_name in paired_specs
    }
    binary_ops = {
        label: slow._evaluate_binary_op_point(
            bn_vec, y_arr, docs_list, all_docs, draws=bootstrap_draws, seed=bootstrap_seed + 50 + idx * 10,
        )
        for idx, (label, bn_vec) in enumerate(binary_vecs.items())
    }
    return {
        'n_total': int(len(y_arr)),
        'n_pos': int(np.sum(y_arr == 1)),
        'n_neg': int(np.sum(y_arr == 0)),
        'arms': arms,
        'paired_diffs': paired_diffs,
        'binary_operating_points': binary_ops,
    }


def _compute_arm_telemetry(
    all_meta: list[dict],
    jmap: dict[str, dict],
    journal_path: Path,
) -> dict:
    raw_rows = ood._read_jsonl(journal_path, journal_path.name)
    raw_telemetry = {
        'total_journal_rows': len(raw_rows),
        'ok_rows': sum(1 for r in raw_rows if r.get('status') == 'ok'),
        'error_rows': sum(1 for r in raw_rows if r.get('status') != 'ok'),
        'parse_repairs': sum(1 for r in raw_rows if r.get('parse_repaired')),
        'schema_fallbacks': sum(1 for r in raw_rows if r.get('schema_fallback')),
        'truncated_max_tokens': sum(1 for r in raw_rows if r.get('finish_reason') == 'length'),
    }

    def _summarize(subset: list[dict]) -> dict:
        n = len(subset)
        if n == 0:
            return {
                'n': 0,
                'role_expected_rate': None,
                'role_already_present_rate': None,
                'expected_and_not_present_rate': None,
                'missing_flag_rate': None,
                'mean_missing_severity': None,
                'reason_code_counts': {rc: 0 for rc in MISSING_MOVE_REASON_CODES},
            }
        parsed = [jmap[m['item_id']] for m in subset]
        rc_counts = Counter(p['reason_code'] for p in parsed)
        return {
            'n': n,
            'role_expected_rate': sum(1 for p in parsed if p['role_expected_in_section']) / n,
            'role_already_present_rate': sum(1 for p in parsed if p['role_already_present']) / n,
            'expected_and_not_present_rate': sum(
                1 for p in parsed if p['role_expected_in_section'] and not p['role_already_present']
            ) / n,
            'missing_flag_rate': sum(1 for p in parsed if p['missing_flag']) / n,
            'mean_missing_severity': sum(int(p['missing_severity']) for p in parsed) / n,
            'reason_code_counts': {rc: int(rc_counts.get(rc, 0)) for rc in MISSING_MOVE_REASON_CODES},
        }

    funnel_meta = [m for m in all_meta if m['in_funnel']]
    return {
        'journal': raw_telemetry,
        'funnel_all': _summarize(funnel_meta),
        'funnel_pos': _summarize([m for m in funnel_meta if m['y'] == 1]),
        'funnel_neg': _summarize([m for m in funnel_meta if m['y'] == 0]),
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_dir: Path = MV91_DIR,
    mv93_dir: Path = MV93_DIR,
    mv98_dir: Path = MV98_DIR,
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2c: Offline evaluation on exact 293-section / 2,344-pair full_denominator + len_gated_ge8."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_dir=mv91_dir,
        mv93_dir=mv93_dir,
        mv98_dir=mv98_dir,
        mv101_dir=mv101_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest = mtm._load_json(out / 'funnel_manifest.json', 'mv105/funnel_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: funnel_manifest.json freeze_sha256 mismatch')

    recomp = _recompute_all_10_baselines(mv84_dir, mv98_dir, mv101_dir, units_path, vectors_dir)
    substantive_roles = recomp['substantive_roles']
    all_docs = recomp['all_docs']
    fold_of_doc = recomp['fold_of_doc']
    part_b = recomp['part_b']
    baseline_scores = recomp['baseline_scores']

    all_meta = manifest['all_items_meta']
    if [m['item_id'] for m in all_meta] != part_b['item_ids']:
        raise SystemExit('refused: funnel_manifest.json all_items_meta item_ids mismatch vs Part B denominator')

    y_arr = part_b['y']
    folds_arr = part_b['folds']
    roles_arr = part_b['roles']
    orig_len_arr = part_b['orig_len']
    docs_list = part_b['docs']

    # Load and strictly validate both LLM journals on all funnel items
    j_q4_path = out / 'missing_qwen4_35b.jsonl'
    j_q38_path = out / 'missing_qwen38_27b.jsonl'
    j_q4_raw = mv96._load_ok_journal(j_q4_path, 'mv105/missing_qwen4_35b.jsonl')
    j_q38_raw = mv96._load_ok_journal(j_q38_path, 'mv105/missing_qwen38_27b.jsonl')

    def _extract_arm_arrays(jmap: dict[str, dict], label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict]]:
        n = len(all_meta)
        scores = np.zeros(n, dtype=np.float64)
        flag_bin = np.zeros(n, dtype=np.int8)
        exp_not_pres_bin = np.zeros(n, dtype=np.int8)
        validated_map: dict[str, dict] = {}
        for i, m in enumerate(all_meta):
            if not m['in_funnel']:
                continue
            iid = m['item_id']
            if iid not in jmap:
                raise SystemExit(f'refused: missing ok journal entry for funnel item {iid} in {label}')
            v = validate_missing_move_response(jmap[iid])
            if v is None:
                raise SystemExit(f'refused: invalid parsed schema for funnel item {iid} in {label}')
            validated_map[iid] = v
            scores[i] = float(v['missing_severity']) / 10.0
            flag_bin[i] = 1 if v['missing_flag'] else 0
            exp_not_pres_bin[i] = 1 if (v['role_expected_in_section'] and not v['role_already_present']) else 0
        return scores, flag_bin, exp_not_pres_bin, validated_map

    slow_q4, flag_q4, enp_q4, val_q4 = _extract_arm_arrays(j_q4_raw, 'qwen4_35b')
    slow_q38, flag_q38, enp_q38, val_q38 = _extract_arm_arrays(j_q38_raw, 'qwen38_27b')
    slow_2m = 0.5 * (slow_q4 + slow_q38)
    funnel_ind = np.asarray([1.0 if m['in_funnel'] else 0.0 for m in all_meta], dtype=np.float64)

    hyb_mv101 = baseline_scores['hybrid_mv84_large_cooc_oof']
    cal_mv101 = baseline_scores['mv84_init_missing_large_cal_oof']

    # Strictly OOF 5-fold doc-held-out 4-feature L2-logistic (standardized strictly inside each training fold)
    oof_q4, folds_q4 = mv100._fit_multi_feature_oof_logistic(
        [hyb_mv101, cal_mv101, funnel_ind, slow_q4], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )
    oof_q38, folds_q38 = mv100._fit_multi_feature_oof_logistic(
        [hyb_mv101, cal_mv101, funnel_ind, slow_q38], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )
    oof_2m, folds_2m = mv100._fit_multi_feature_oof_logistic(
        [hyb_mv101, cal_mv101, funnel_ind, slow_2m], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )

    full_arm_scores = {
        **baseline_scores,
        'mv105_funnel_qwen4': slow_q4,
        'mv105_funnel_qwen38': slow_q38,
        'mv105_funnel_2m_qwen': slow_2m,
        'two_layer_mv101_qwen4_oof': oof_q4,
        'two_layer_mv101_qwen38_oof': oof_q38,
        'two_layer_mv101_qwen2m_oof': oof_2m,
    }
    full_binary_vecs = {
        'missing_flag_qwen4_35b': flag_q4,
        'missing_flag_qwen38_27b': flag_q38,
        'missing_flag_2m_both': (flag_q4 & flag_q38).astype(np.int8),
        'missing_flag_2m_either': (flag_q4 | flag_q38).astype(np.int8),
        'expected_not_present_qwen4_35b': enp_q4,
        'expected_not_present_qwen38_27b': enp_q38,
        'expected_not_present_2m_both': (enp_q4 & enp_q38).astype(np.int8),
        'expected_not_present_2m_either': (enp_q4 | enp_q38).astype(np.int8),
    }

    full_eval = _evaluate_denominator_slice(
        full_arm_scores, full_binary_vecs, y_arr, docs_list, folds_arr,
        all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
    )

    # Exact same OOF scores restricted to len_gated_ge8 (no refitting)
    ge8_mask = orig_len_arr >= 8
    ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]
    ge8_arm_scores = {name: sc[ge8_mask] for name, sc in full_arm_scores.items()}
    ge8_binary_vecs = {name: bn[ge8_mask] for name, bn in full_binary_vecs.items()}
    ge8_eval = _evaluate_denominator_slice(
        ge8_arm_scores, ge8_binary_vecs, y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
        all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
    )

    parity = (
        _verify_parity(
            full_eval['arms'],
            ge8_eval['arms'],
            Path(mv91_dir) / 'results.json',
            Path(mv93_dir) / 'results.json',
            Path(mv98_dir) / 'results.json',
            Path(mv101_dir) / 'results.json',
        )
        if check_parity
        else {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}
    )

    # Per-role breakdown across all 8 substantive roles on full_denominator
    per_role_arms = ('hybrid_oof', 'hybrid_mv84_large_cooc_oof', *MV105_ARMS)
    per_role_breakdown: dict[str, dict[str, dict]] = {}
    for arm in per_role_arms:
        per_role_breakdown[arm] = {}
        for r in range(SUBSTANTIVE_ROLES):
            r_name = substantive_roles[r]
            rmask = roles_arr == r
            r_docs = [d for d, keep in zip(docs_list, rmask) if keep]
            m_r = rescue.evaluate_oof_operational_metrics_safe(
                full_arm_scores[arm][rmask], y_arr[rmask], r_docs, folds_arr[rmask],
                all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
            )
            if arm in MV105_ARMS:
                m_r['delta_pr_auc_vs_mv101_hybrid'] = rescue.paired_pr_auc_diff_bootstrap_safe(
                    full_arm_scores[arm][rmask], full_arm_scores['hybrid_mv84_large_cooc_oof'][rmask],
                    y_arr[rmask], r_docs,
                    all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
                )
            per_role_breakdown[arm][r_name] = m_r

    verifier_telemetry = {
        'qwen4_35b': _compute_arm_telemetry(all_meta, val_q4, j_q4_path),
        'qwen38_27b': _compute_arm_telemetry(all_meta, val_q38, j_q38_path),
    }

    verdicts = evaluate_verdicts(full_eval, ge8_eval)

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': ver['freeze_sha256'],
        'record_sha256': ver['record_sha256'],
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'n_docs': len(all_docs),
        'eligible_sections_all': part_b['eligible_sections_all'],
        'eligible_sections_ge8': part_b['eligible_sections_ge8'],
        'substantive_roles': substantive_roles,
        'funnel_summary': {
            'selected_recall_target': manifest['selected_recall_target'],
            'fallback_triggered': manifest['fallback_triggered'],
            'per_fold_thresholds': manifest['per_fold_thresholds'],
            'n_funnel_candidates': manifest['n_funnel_candidates'],
            'n_funnel_pos': manifest['n_funnel_pos'],
            'n_funnel_neg': manifest['n_funnel_neg'],
            'funnel_oof_recall': manifest['funnel_oof_recall'],
            'len_gated_funnel_candidates': manifest['len_gated_funnel_candidates'],
            'len_gated_funnel_pos': manifest['len_gated_funnel_pos'],
            'len_gated_funnel_neg': manifest['len_gated_funnel_neg'],
            'len_gated_funnel_oof_recall': manifest['len_gated_funnel_oof_recall'],
        },
        'parity_check': parity,
        'full_denominator': full_eval,
        'len_gated_ge8': ge8_eval,
        'per_role_breakdown': per_role_breakdown,
        'two_layer_oof_folds': {
            'two_layer_mv101_qwen4_oof': folds_q4,
            'two_layer_mv101_qwen38_oof': folds_q38,
            'two_layer_mv101_qwen2m_oof': folds_2m,
        },
        'verifier_telemetry': verifier_telemetry,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-105: D-112 Two-Layer MV-101 Missing-Move Funnel -> Strong Local LLM Verifier',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-dir', type=Path, default=MV91_DIR)
        p.add_argument('--mv93-dir', type=Path, default=MV93_DIR)
        p.add_argument('--mv98-dir', type=Path, default=MV98_DIR)
        p.add_argument('--mv101-dir', type=Path, default=MV101_DIR)
        p.add_argument('--units-path', type=Path, default=UNITS_PATH)
        p.add_argument('--vectors-dir', type=Path, default=VECTORS_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'build-funnel', 'verify', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'verify':
            sp.add_argument('--model-arm', required=True, choices=list(MODEL_ARMS))
            sp.add_argument('--base-url', default=None)
            sp.add_argument('--model', default=None)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv91_dir=args.mv91_dir,
        mv93_dir=args.mv93_dir,
        mv98_dir=args.mv98_dir,
        mv101_dir=args.mv101_dir,
        units_path=args.units_path,
        vectors_dir=args.vectors_dir,
        record_path=rec,
    )

    if args.cmd == 'freeze':
        res = freeze(**common)
        print(json.dumps({'ok': True, 'row': ROW, 'step2_run': res['step2_run'], 'out': str(args.out)}))
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(**common, allow_step2_outputs=args.allow_step2_outputs)
        print(json.dumps({
            'ok': res['ok'],
            'row': res['row'],
            'freeze_sha256': res['freeze_sha256'],
            'record_sha256': res['record_sha256'],
            'files': res['files'],
        }))
    elif args.cmd == 'build-funnel':
        res = build_funnel(**common)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'selected_recall_target': res['selected_recall_target'],
            'fallback_triggered': res['fallback_triggered'],
            'n_funnel_candidates': res['n_funnel_candidates'],
            'funnel_oof_recall': res['funnel_oof_recall'],
            'build_parity_check': res['build_parity_check'],
        }))
    elif args.cmd == 'verify':
        res = verify(args.model_arm, **common, base_url=args.base_url, model=args.model)
        print(json.dumps({
            'ok': res['items_failed'] == 0,
            'row': ROW,
            'model_arm': res['model_arm'],
            'model': res['model'],
            'items_ok': res['items_ok'],
            'items_failed': res['items_failed'],
            'items_skipped_resume': res['items_skipped_resume'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
