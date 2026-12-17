"""MV-111: D-112 G-05 Placement Contrastive Stage-2 Verifier Rescue (MV-108 989-Candidate r85 Funnel ->
Contrastive Fit-Margin & Counterfactual-Removal Local-LLM Verifier qwen4-35b-a3b-iq4 + qwen3.8-27b-hq
& Two-Layer OOF Fusion).

Directly targets the ~0.33-0.38 FF/doc Stage-2 verifier precision gap isolated by audited MV-108 (PR #1602)
on MV-108's exact frozen 989-candidate zero-truncation r85 funnel (207 planted positives, 782 unperturbed
negatives across MV-91..MV-108's exact 5,208-item placement denominator / 246 positives / 24 non-MV-33
discovery docs / 5 verbatim folds; private test_half completely untouched; 100% offline/local $0.00 USD
cloud spend under ``gq`` with card-agnostic placement-safe D-089 conditional unload).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112,
D-115, I9) — NOT a G-05 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment,
and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 9 pinned upstream files
(mv108 5 + mv103 4) as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ/NPY file, NEVER call
``numpy.load``, run 0 GPU fits, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv111-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_g05_contrastive_placement_verifier freeze --out /work/embed-write/output/moves/mv111-r313
    python -m experiments.d112_g05_contrastive_placement_verifier verify-freeze --out /work/embed-write/output/moves/mv111-r313
    python -m experiments.d112_g05_contrastive_placement_verifier verify --model-arm qwen4_35b --out /work/embed-write/output/moves/mv111-r313
    python -m experiments.d112_g05_contrastive_placement_verifier verify --model-arm qwen38_27b --out /work/embed-write/output/moves/mv111-r313
    python -m experiments.d112_g05_contrastive_placement_verifier evaluate --out /work/embed-write/output/moves/mv111-r313
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import d112_mv102_zero_trunc_funnel_placement as mv108
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-111'
GATE = 'd112_g05_contrastive_placement_verifier'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g05-contrastive-placement-verifier-v1'

MV108_DIR = mv108.OUT
MV103_DIR = mv103.OUT
OUT = Path('/work/embed-write/output/moves/mv111-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = mv100.MODEL_ARMS
MODEL_ARM_SPECS: dict[str, dict[str, object]] = {
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'estimate': '120m',
        'max_tokens': 16384,
    },
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'estimate': '180m',
        'max_tokens': 8192,
    },
}

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'contrastive_qwen4_35b.jsonl',
    'verify_summary_qwen4_35b.json',
    'contrastive_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'results.json',
)

AMENDMENT1_INTACT_FILES = (
    'freeze-superseded-a533.json',
    'contrastive_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'verify_summary_qwen4_35b_pre_amendment.json',
)
AMENDMENT1_PREFIX_FILE = 'contrastive_qwen4_35b.jsonl'
AMENDMENT1_STEP1_FILES = (
    'contrastive_qwen38_27b.jsonl',
    'contrastive_qwen4_35b.jsonl',
    'freeze-superseded-a533.json',
    'freeze.json',
    'verify_summary_qwen38_27b.json',
    'verify_summary_qwen4_35b.json',
    'verify_summary_qwen4_35b_pre_amendment.json',
)
DEFAULT_AMENDMENT1_EXPECTED: dict[str, object] = {
    'intact_sha256': {
        'freeze-superseded-a533.json': '66c5cdb2642948205cbae7c3d2542ef2cd4f08490b60496c13df113395ff0dee',
        'contrastive_qwen38_27b.jsonl': '077e5d8f1999a9301ac2a4224856d13d18de4111ce5815b953969b251237edb0',
        'verify_summary_qwen38_27b.json': '7580fd18d1384bf8376b63de03885d64f94e26b208d0c3bc8b2870b95a7cfd11',
        'verify_summary_qwen4_35b_pre_amendment.json': '0ce6b4f2684e2caa5b7507b210b7b32b808d7fcb62ed445e1c4175f89327c840',
    },
    'prefix': {
        'file': AMENDMENT1_PREFIX_FILE,
        'n_bytes': 501002,
        'prefix_sha256': 'eff5f0146a4045ba5f92cea64ec165ac9eef4d9f463672261567aadf302f7dfc',
    },
}

MV108_PINNED_FILES = (
    'freeze.json',
    'funnel_manifest.json',
    'part_a_qwen4_35b.jsonl',
    'part_a_qwen38_27b.jsonl',
    'results.json',
)
MV103_PINNED_FILES = (
    'freeze.json',
    'part_a_qwen4_35b.jsonl',
    'part_a_qwen38_27b.jsonl',
    'results.json',
)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv108': {
        'freeze.json': '45ab82618024723f3cf7a15b8b5c6ef33a8d5e2a78e26b6d55a1ed8a8e796655',
        'funnel_manifest.json': '18b09bb5f896af2927efa6b924b9b4ae1c7cc50fbb4d3e9b83c4b89bf8b023c1',
        'part_a_qwen4_35b.jsonl': '5d892d791ff6ad7c4fece2210aaa7ba1eca6bd3c2d3b91f89d565a904d51ea07',
        'part_a_qwen38_27b.jsonl': 'bf3c6010dd288e4e7a418a5519f7801beb682a8ec8f9968fec2f74c9df6559a3',
        'results.json': 'c20f34b6e3227c04bada7887718c6c63555cc2489c5d21bd36e6c8fe1a82e3be',
    },
    'mv103': {
        'freeze.json': 'd17179c630237c8bf6051a3135e4e0c84f1ca79cab26d0e0c9a3296dcdc8bd60',
        'part_a_qwen4_35b.jsonl': '62009c8df73ef648d40853ec1a757beb252273fb2eec47790b306852f4a281fc',
        'part_a_qwen38_27b.jsonl': 'e2f71b27c0334b69c2a39bd983493f9bb934293b7bc12fc01f74edb74e68f29f',
        'results.json': '91d029cd7392db7387157a1fe2e3fefc0e13bf6338bfbbfa23de28ec4d00e074',
    },
}

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS_BY_ARM = {arm: int(MODEL_ARM_SPECS[arm]['max_tokens']) for arm in MODEL_ARMS}
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

N_FOLDS = slow.N_FOLDS
BOOTSTRAP_DRAWS = 2000
BOOT_SEED = 111100

TWO_LAYER_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = slow.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = slow.LOGISTIC_MAX_ITER
PARITY_ATOL = slow.PARITY_ATOL  # 1e-12
STD_ATOL = slow.STD_ATOL
SLOW_TIEBREAK_EPS = slow.SLOW_TIEBREAK_EPS  # 1e-6

G05_MIN_PRECISION = slow.G05_MIN_PRECISION  # 0.70
G05_MIN_RECALL = slow.G05_MIN_RECALL  # 0.50
G05_MAX_FF_PER_DOC = slow.G05_MAX_FF_PER_DOC  # 1.0
TARGET_PARA_HIT_BAR = 0.80

BASELINE_ARMS = (
    'hybrid_mv102_mv97_bge_oof',
    'mv108_mv102_funnel_2m_qwen',
    'two_layer_mv102_qwen2m_oof',
    'mv103_mv99_funnel_2m_qwen',
    'two_layer_mv99_qwen2m_oof',
)

PRIMARY_PLACEMENT_ARMS = (
    'contrastive_funnel_qwen4',
    'contrastive_funnel_qwen38',
    'contrastive_funnel_2m_qwen',
    'two_layer_contrastive_qwen4_oof',
    'two_layer_contrastive_qwen38_oof',
    'two_layer_contrastive_2m_oof',
    'two_layer_combined_generic_plus_contrastive_oof',
)

CONTRASTIVE_REASON_CODES = (
    'belongs_in_current_paragraph',
    'clear_topic_mismatch_better_alt',
    'disrupts_local_flow_and_fits_alt',
    'method_or_result_out_of_place',
    'borderline_or_transitional',
)

CONTRASTIVE_SYSTEM_PROMPT = (
    'You are an academic writing editor evaluating sentence placement via contrastive paragraph fit '
    'and counterfactual removal. You will be given a section divided into 0-based numbered paragraphs '
    'P0..P(m-1). Exactly one sentence is wrapped in <<<TARGET>>> ... <<</TARGET>>> inside its current '
    'paragraph. Perform two explicit tests:\n'
    '1. Contrastive fit: rate how coherently the target sentence fits in its CURRENT paragraph (0..10), '
    'identify the single BEST alternative paragraph index (0-based integer != current paragraph, or -1 '
    'if no alternative paragraph fits better), and rate how coherently the target sentence would fit '
    'in that best alternative paragraph (0..10; if best_alt_para_idx is -1, rate the best alternative '
    'paragraph fit 0..10 anyway).\n'
    '2. Counterfactual removal: rate how much REMOVING the target sentence improves the coherence and '
    'logical flow of its current paragraph (0 = removing it breaks flow or leaves an obvious gap; '
    '10 = removing it makes the current paragraph clearly smoother and more coherent).\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"current_para_fit": <integer 0..10>, "best_alt_para_idx": <integer -1 or 0..m-1 != current>, '
    '"best_alt_para_fit": <integer 0..10>, "removal_improves_current_para": <integer 0..10>, '
    '"misplaced_flag": <boolean>, "reason_code": <string>}\n'
    'Allowed reason_code values: ' + ', '.join(CONTRASTIVE_REASON_CODES) + '.'
)

CONTRASTIVE_USER_TEMPLATE = (
    'Section paragraphs (0-based indices P0..P{max_para_idx}; target sentence is currently in P{target_para_idx}):\n\n'
    '{paragraphs_block}\n\n'
    'Return ONLY the JSON object with keys "current_para_fit", "best_alt_para_idx", "best_alt_para_fit", '
    '"removal_improves_current_para", "misplaced_flag", and "reason_code".'
)

CONTRASTIVE_JSON_SCHEMA = {
    'name': 'mv111_contrastive_placement_verdict',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'current_para_fit': {'type': 'integer', 'minimum': 0, 'maximum': 10},
            'best_alt_para_idx': {'type': 'integer', 'minimum': -1},
            'best_alt_para_fit': {'type': 'integer', 'minimum': 0, 'maximum': 10},
            'removal_improves_current_para': {'type': 'integer', 'minimum': 0, 'maximum': 10},
            'misplaced_flag': {'type': 'boolean'},
            'reason_code': {'type': 'string', 'enum': list(CONTRASTIVE_REASON_CODES)},
        },
        'required': [
            'current_para_fit',
            'best_alt_para_idx',
            'best_alt_para_fit',
            'removal_improves_current_para',
            'misplaced_flag',
            'reason_code',
        ],
        'additionalProperties': False,
    },
}


def build_contrastive_json_schema(n_paragraphs: int, target_para_idx: int) -> dict:
    """Build a fresh per-item JSON schema constraining best_alt_para_idx to {-1} U ({0..n-1} \\ {target})."""
    if not slow._is_strict_int(n_paragraphs) or n_paragraphs < 2:
        raise ValueError(f'n_paragraphs must be an int >= 2, got {n_paragraphs!r}')
    if not slow._is_strict_int(target_para_idx) or not (0 <= target_para_idx < n_paragraphs):
        raise ValueError(f'target_para_idx must be an int in [0, {n_paragraphs}), got {target_para_idx!r}')
    schema = copy.deepcopy(CONTRASTIVE_JSON_SCHEMA)
    schema['schema']['properties']['best_alt_para_idx'] = {
        'type': 'integer',
        'enum': [-1] + [i for i in range(n_paragraphs) if i != target_para_idx],
    }
    return schema

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-05 placement contrastive Stage-2 verifier rescue '
    '(MV-108 exact 989-candidate zero-truncation r85 funnel -> contrastive fit-margin & counterfactual-removal '
    'local-LLM verifier qwen4-35b-a3b-iq4 + qwen3.8-27b-hq & two-layer OOF fusion; Round 222, D-023, D-034, '
    'D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9) on MV-91..MV-108 exact '
    '5,208-item placement denominator (246 planted positives + 4,962 unperturbed negatives across 246 '
    'multi-paragraph sections / 24 non-MV-33 discovery docs / 5 verbatim folds; private test_half completely '
    'untouched; 100% offline/local $0.00 USD cloud spend). NOT a G-05 pass and NOT MV-46 final operator-edited '
    'scheme; carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-111 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 verify for qwen4_35b and qwen38_27b must run in parallel on both RTX 3090s under '
        'gq -c llm=<model> using $GQ_MODEL and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'mv111_placement_g05_rescue_verdict': {
        'target': (
            '7 primary MV-111 arms vs two_layer_mv102_qwen2m_oof (MV-108) and '
            'two_layer_mv99_qwen2m_oof (MV-103) on exact 5,208-item denominator'
        ),
        'rescues_placement_to_g05_bar': (
            'any of the 7 primary arms achieves precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'beats_mv108_and_mv103_below_g05_bar': (
            'no primary arm clears G-05 bar, AND any primary arm has strictly positive '
            'delta_pr_auc.ci_lo > 0.0 vs BOTH two_layer_mv102_qwen2m_oof and two_layer_mv99_qwen2m_oof, '
            'OR strictly positive delta_recall_at_1ff.ci_lo > 0.0 vs BOTH'
        ),
        'no_gain_over_mv108_and_mv103': 'otherwise',
    },
    'mv111_contrastive_vs_generic_prompt_verdict': {
        'target': (
            'contrastive_funnel_2m_qwen vs mv108_mv102_funnel_2m_qwen AND '
            'two_layer_contrastive_2m_oof vs two_layer_mv102_qwen2m_oof on exact 5,208-item denominator'
        ),
        'contrastive_beats_generic_verifier': (
            '(contrastive_funnel_2m_qwen - mv108_mv102_funnel_2m_qwen) delta_pr_auc.ci_lo > 0.0 '
            'OR (two_layer_contrastive_2m_oof - two_layer_mv102_qwen2m_oof) delta_pr_auc.ci_lo > 0.0'
        ),
        'contrastive_neutral_or_worse_than_generic': 'otherwise',
    },
    'mv111_target_para_hit_verdict': {
        'target': 'Target-paragraph hit rate among detected positives for contrastive_qwen4_35b and contrastive_qwen38_27b',
        'target_para_hit_ge_80pct': (
            'either contrastive_qwen4_35b or contrastive_qwen38_27b binary flags achieves '
            'target-paragraph hit rate >= 0.80 among detected positives'
        ),
        'target_para_hit_below_80pct': 'otherwise',
    },
}


# --- Helpers, Prompting, Validation, Derived Score & D-089 Unload -----------------------------------------------

_extract_json_object = slow._extract_json_object
_escape_ere = mv103._escape_ere


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        **mv108._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'boot': BOOT_SEED,
    }


def _synthetic_smoke_items() -> list[dict]:
    """2-item synthetic smoke batch run before any live corpus prompt."""
    return [item for _part, item in slow._synthetic_smoke_items()[:2]]


def format_contrastive_prompt(item: dict) -> str:
    """Format strictly blinded contrastive user prompt: 0-based P0..P(m-1) with <<<TARGET>>>...<<</TARGET>>>."""
    paras: list[list[str]] = item['paragraphs']
    t_p = int(item['target_para_idx'])
    t_s = int(item['target_sent_idx'])
    rendered: list[str] = []
    for p_i, sents in enumerate(paras):
        parts: list[str] = []
        for s_i, text in enumerate(sents):
            if p_i == t_p and s_i == t_s:
                parts.append(f'<<<TARGET>>> {text} <<</TARGET>>>')
            else:
                parts.append(text)
        rendered.append(f'P{p_i}: ' + ' '.join(parts))
    return slow._trim_paragraphs_to_cap(
        rendered,
        t_p,
        template=CONTRASTIVE_USER_TEMPLATE,
        sys_prompt=CONTRASTIVE_SYSTEM_PROMPT,
        extra_fmt={
            'max_para_idx': len(paras) - 1,
            'target_para_idx': t_p,
        },
        cap=PROMPT_MAX_CHARS,
    )


def validate_contrastive_response(
    obj: dict,
    n_paragraphs: int,
    target_para_idx: int,
) -> dict | None:
    """Fail-closed validator for contrastive placement JSON response (rejects bool-for-int and out-of-range)."""
    if not isinstance(obj, dict):
        return None
    cur_fit = obj.get('current_para_fit')
    alt_idx = obj.get('best_alt_para_idx')
    alt_fit = obj.get('best_alt_para_fit')
    rem_imp = obj.get('removal_improves_current_para')
    flag = obj.get('misplaced_flag')
    reason = obj.get('reason_code')

    if not slow._is_strict_int(cur_fit) or cur_fit < 0 or cur_fit > 10:
        return None
    if not slow._is_strict_int(alt_fit) or alt_fit < 0 or alt_fit > 10:
        return None
    if not slow._is_strict_int(rem_imp) or rem_imp < 0 or rem_imp > 10:
        return None
    if not slow._is_strict_int(alt_idx):
        return None
    if alt_idx != -1:
        if alt_idx < 0 or alt_idx >= n_paragraphs or alt_idx == target_para_idx:
            return None
    if not isinstance(flag, bool):
        return None
    if not isinstance(reason, str) or reason not in CONTRASTIVE_REASON_CODES:
        return None

    return {
        'current_para_fit': int(cur_fit),
        'best_alt_para_idx': int(alt_idx),
        'best_alt_para_fit': int(alt_fit),
        'removal_improves_current_para': int(rem_imp),
        'misplaced_flag': flag,
        'reason_code': reason,
    }


def compute_contrastive_score(parsed: dict) -> float:
    """Derived continuous score in [0.0, 1.0]:
    ((best_alt_para_fit - current_para_fit + 10.0) / 20.0 + (removal_improves_current_para / 10.0)) / 2.0
    """
    fit_margin_norm = (float(parsed['best_alt_para_fit']) - float(parsed['current_para_fit']) + 10.0) / 20.0
    removal_norm = float(parsed['removal_improves_current_para']) / 10.0
    score = 0.5 * (fit_margin_norm + removal_norm)
    return float(min(1.0, max(0.0, score)))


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
    note = f'embed-write MV-111 {arm} unload'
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-111 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier verify-freeze '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'verify_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-111 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-111 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_g05_contrastive_placement_verifier evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ READS) -----------

def verify_inputs(
    mv108_dir: Path = MV108_DIR,
    mv103_dir: Path = MV103_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 9 pinned upstream files (mv108 5 + mv103 4) strictly by raw-byte SHA-256."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv108', Path(mv108_dir), MV108_PINNED_FILES),
        ('mv103', Path(mv103_dir), MV103_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def _sha256_prefix(path: Path, n_bytes: int | None = None) -> tuple[int, str]:
    """Stream raw bytes of ``path`` (never parses JSON/JSONL) and return (total_size, sha256_of_prefix)."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: missing required preserved file {p}')
    total_size = p.stat().st_size
    if n_bytes is not None and total_size < n_bytes:
        raise SystemExit(
            f'refused: {p.name} truncated to {total_size} bytes (expected >= {n_bytes} preserved prefix bytes)'
        )
    remaining = total_size if n_bytes is None else n_bytes
    h = hashlib.sha256()
    with p.open('rb') as fh:
        while remaining > 0:
            chunk = fh.read(min(65536, remaining))
            if not chunk:
                raise SystemExit(f'refused: unexpected EOF while hashing prefix of {p.name}')
            h.update(chunk)
            remaining -= len(chunk)
    return total_size, h.hexdigest()


def _build_amendment1_manifest(
    out: Path,
    expected_amendment1: dict[str, object] | None,
) -> dict:
    """Hash preserved A533 files as raw bytes ONLY (0 JSON/JSONL parsing) for D-034 Amendment 1."""
    if (out / 'results.json').exists():
        raise SystemExit('refused: Step 2 evaluate output results.json already exists; Amendment 1 must precede evaluate()')
    present = sorted(p.name for p in out.iterdir())
    unexpected = [name for name in present if name not in AMENDMENT1_STEP1_FILES]
    if unexpected:
        raise SystemExit(f'refused: unexpected files in Amendment 1 out dir: {unexpected}')

    exp_intact = (
        expected_amendment1.get('intact_sha256')
        if isinstance(expected_amendment1, dict)
        else None
    )
    intact_hashes: dict[str, str] = {}
    for fname in AMENDMENT1_INTACT_FILES:
        fpath = out / fname
        if not fpath.is_file():
            raise SystemExit(f'refused: missing required Amendment 1 preserved file {fpath}')
        digest = mtm._sha256_file(fpath)
        if isinstance(exp_intact, dict) and fname in exp_intact and digest != exp_intact[fname]:
            raise SystemExit(
                f'refused: Amendment 1 preserved file {fname} sha256 mismatch '
                f'(got {digest}, expected {exp_intact[fname]})'
            )
        intact_hashes[fname] = digest

    cur_q4_sum = out / 'verify_summary_qwen4_35b.json'
    if not cur_q4_sum.is_file():
        raise SystemExit(f'refused: missing {cur_q4_sum} before Amendment 1 freeze')
    if mtm._sha256_file(cur_q4_sum) != intact_hashes['verify_summary_qwen4_35b_pre_amendment.json']:
        raise SystemExit(
            'refused: verify_summary_qwen4_35b.json does not match verify_summary_qwen4_35b_pre_amendment.json'
        )

    prefix_bytes, prefix_sha = _sha256_prefix(out / AMENDMENT1_PREFIX_FILE, n_bytes=None)
    exp_prefix = expected_amendment1.get('prefix') if isinstance(expected_amendment1, dict) else None
    if isinstance(exp_prefix, dict):
        if prefix_bytes != exp_prefix.get('n_bytes') or prefix_sha != exp_prefix.get('prefix_sha256'):
            raise SystemExit(
                f'refused: Amendment 1 preserved prefix {AMENDMENT1_PREFIX_FILE} mismatch '
                f'(got {prefix_bytes} bytes {prefix_sha}, expected {exp_prefix.get("n_bytes")} bytes '
                f'{exp_prefix.get("prefix_sha256")})'
            )

    return {
        'version': f'{VERSION}-amendment1',
        'pre_evaluate': True,
        'evaluate_run': False,
        'amendment_1_resume_pending': True,
        'reason': (
            'Per-item enum JSON schema for best_alt_para_idx '
            '({-1} U ({0..n_paragraphs-1} \\ {target_para_idx})) '
            'to prevent deterministic out-of-range/self-index schema_validation_failed '
            'on 1/989 qwen4_35b item observed in R313/A533 before any evaluate() call.'
        ),
        'per_item_schema_builder': 'build_contrastive_json_schema(n_paragraphs, target_para_idx)',
        'superseded_freeze_file': 'freeze-superseded-a533.json',
        'superseded_freeze_sha256': intact_hashes['freeze-superseded-a533.json'],
        'a533_completed_items_preserved': {
            'qwen38_27b_ok': 989,
            'qwen4_35b_ok': 988,
            'qwen4_35b_failed': 1,
        },
        'preserved_intact_sha256': intact_hashes,
        'preserved_prefix': {
            'file': AMENDMENT1_PREFIX_FILE,
            'n_bytes': prefix_bytes,
            'prefix_sha256': prefix_sha,
        },
    }


def _verify_amendment1_manifest(
    out: Path,
    am1: object,
    *,
    present: list[str],
    allow_step2_outputs: bool,
) -> None:
    """Fail-closed raw-byte verification of D-034 Amendment 1 preserved files & prefix."""
    if not isinstance(am1, dict):
        raise SystemExit('refused: freeze.json amendment_1 must be a dict')
    intact_map = am1.get('preserved_intact_sha256')
    if not isinstance(intact_map, dict) or set(intact_map) != set(AMENDMENT1_INTACT_FILES):
        raise SystemExit('refused: freeze.json amendment_1 missing preserved_intact_sha256 entries')
    pref = am1.get('preserved_prefix')
    if (
        not isinstance(pref, dict)
        or pref.get('file') != AMENDMENT1_PREFIX_FILE
        or not slow._is_strict_int(pref.get('n_bytes'))
        or pref['n_bytes'] < 0
        or not isinstance(pref.get('prefix_sha256'), str)
    ):
        raise SystemExit('refused: freeze.json amendment_1 malformed preserved_prefix')

    if not allow_step2_outputs and present != sorted(AMENDMENT1_STEP1_FILES):
        raise SystemExit(
            f'refused: Amendment 1 Step 1 out dir must contain strictly {list(AMENDMENT1_STEP1_FILES)}, '
            f'found {present}'
        )

    for fname in AMENDMENT1_INTACT_FILES:
        exp_sha = intact_map.get(fname)
        fpath = out / fname
        if not isinstance(exp_sha, str) or not fpath.is_file():
            raise SystemExit(f'refused: missing Amendment 1 preserved file {fpath}')
        actual_sha = mtm._sha256_file(fpath)
        if actual_sha != exp_sha:
            raise SystemExit(
                f'refused: Amendment 1 preserved file {fname} sha256 mismatch '
                f'(got {actual_sha}, expected {exp_sha})'
            )

    n_bytes = int(pref['n_bytes'])
    actual_bytes, actual_prefix_sha = _sha256_prefix(out / AMENDMENT1_PREFIX_FILE, n_bytes=n_bytes)
    if not allow_step2_outputs and actual_bytes != n_bytes:
        raise SystemExit(
            f'refused: {AMENDMENT1_PREFIX_FILE} has {actual_bytes} bytes before Step 2 resume '
            f'(expected exact {n_bytes} bytes)'
        )
    if actual_prefix_sha != pref['prefix_sha256']:
        raise SystemExit(
            f'refused: {AMENDMENT1_PREFIX_FILE} preserved {n_bytes}-byte prefix sha256 mismatch '
            f'(got {actual_prefix_sha}, expected {pref["prefix_sha256"]})'
        )
    if not allow_step2_outputs:
        cur_q4_sum = out / 'verify_summary_qwen4_35b.json'
        if not cur_q4_sum.is_file() or mtm._sha256_file(cur_q4_sum) != intact_map['verify_summary_qwen4_35b_pre_amendment.json']:
            raise SystemExit(
                'refused: verify_summary_qwen4_35b.json diverged from pre-amendment snapshot before Step 2 resume'
            )


def freeze(
    mv108_dir: Path = MV108_DIR,
    mv103_dir: Path = MV103_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    amendment_1: bool = False,
    expected_amendment1: dict[str, object] | None = DEFAULT_AMENDMENT1_EXPECTED,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 9 upstream files as raw bytes ONLY and writes strictly freeze.json."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    amendment1_manifest: dict | None = None
    if amendment_1:
        if not out.is_dir():
            raise SystemExit(f'refused: Amendment 1 out dir does not exist: {out}')
        amendment1_manifest = _build_amendment1_manifest(out, expected_amendment1)
    else:
        for fname in STEP2_ONLY_FILES:
            if (out / fname).exists():
                raise SystemExit(f'refused: Step 2 output already exists at {out / fname}')
        out.mkdir(mode=0o700, parents=True, exist_ok=True)

    verified = verify_inputs(
        mv108_dir=mv108_dir,
        mv103_dir=mv103_dir,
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
            'contrastive_system': CONTRASTIVE_SYSTEM_PROMPT,
            'contrastive_user_template': CONTRASTIVE_USER_TEMPLATE,
            'contrastive_json_schema': CONTRASTIVE_JSON_SCHEMA,
            'contrastive_reason_codes': list(CONTRASTIVE_REASON_CODES),
            'derived_score_formula': (
                '((best_alt_para_fit - current_para_fit + 10.0) / 20.0 + '
                '(removal_improves_current_para / 10.0)) / 2.0 (clamped to [0.0, 1.0]; 0.0 outside funnel)'
            ),
        },
        'evaluation_spec': {
            'denominator': 'exact_mv91_through_mv108_5208_items',
            'funnel_source': 'exact_frozen_mv108_989_candidate_r85_funnel',
            'baseline_arms': list(BASELINE_ARMS),
            'primary_arms': list(PRIMARY_PLACEMENT_ARMS),
            'contrastive_tiebreak': 'SLOW_TIEBREAK_EPS * hybrid_mv102_mv97_bge_oof',
            'two_layer_oof_features': {
                'two_layer_contrastive_qwen4_oof': [
                    'hybrid_mv102_mv97_bge_oof', 'funnel_indicator',
                    'fit_margin_q4', 'removal_q4', 'current_fit_q4', 'best_alt_fit_q4',
                ],
                'two_layer_contrastive_qwen38_oof': [
                    'hybrid_mv102_mv97_bge_oof', 'funnel_indicator',
                    'fit_margin_q38', 'removal_q38', 'current_fit_q38', 'best_alt_fit_q38',
                ],
                'two_layer_contrastive_2m_oof': [
                    'hybrid_mv102_mv97_bge_oof', 'funnel_indicator',
                    'fit_margin_q4', 'removal_q4', 'current_fit_q4', 'best_alt_fit_q4',
                    'fit_margin_q38', 'removal_q38', 'current_fit_q38', 'best_alt_fit_q38',
                ],
                'two_layer_combined_generic_plus_contrastive_oof': [
                    'hybrid_mv102_mv97_bge_oof', 'funnel_indicator',
                    'generic_q4', 'generic_q38',
                    'fit_margin_q4', 'removal_q4', 'current_fit_q4', 'best_alt_fit_q4',
                    'fit_margin_q38', 'removal_q38', 'current_fit_q38', 'best_alt_fit_q38',
                ],
            },
            'two_layer_logistic_lambda': TWO_LAYER_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'parity_atol': PARITY_ATOL,
            'slow_tiebreak_eps': SLOW_TIEBREAK_EPS,
            'g05_bars': {
                'min_precision': G05_MIN_PRECISION,
                'min_recall': G05_MIN_RECALL,
                'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
                'target_para_hit_bar': TARGET_PARA_HIT_BAR,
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
    if amendment1_manifest is not None:
        freeze_obj['amendment_1'] = amendment1_manifest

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
    mv108_dir: Path = MV108_DIR,
    mv103_dir: Path = MV103_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-111 Step 1 freeze (raw-byte hashes ONLY, 0 upstream JSON/NPZ reads, 0 np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv111/freeze.json')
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
    if 'amendment_1' in frz:
        _verify_amendment1_manifest(
            out,
            frz['amendment_1'],
            present=present,
            allow_step2_outputs=allow_step2_outputs,
        )
    else:
        if not allow_step2_outputs and present != sorted(STEP1_FILES):
            raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv108', 'mv103'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv108_dir=mv108_dir,
        mv103_dir=mv103_dir,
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


# --- Step 2a: Contrastive Local LLM Verifier (per model arm, resumable JSONL) -----------------------------------

def verify(
    model_arm: str,
    out: Path = OUT,
    mv108_dir: Path = MV108_DIR,
    mv103_dir: Path = MV103_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2a: Query contrastive fit-margin & counterfactual-removal verifier on all MV-108 funnel items."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    mv108_dir = Path(mv108_dir)
    verify_freeze(
        out=out,
        mv108_dir=mv108_dir,
        mv103_dir=mv103_dir,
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

    manifest108 = mtm._load_json(mv108_dir / 'funnel_manifest.json', 'mv108/funnel_manifest.json')
    funnel_items = manifest108['part_a']['funnel_items']

    journal_path = out / f'contrastive_{model_arm}.jsonl'

    def _done_ids(path: Path) -> set[str]:
        if not path.is_file():
            return set()
        return {row['item_id'] for row in ood._read_jsonl(path, path.name) if row.get('status') == 'ok'}

    done = _done_ids(journal_path)
    pending = [it for it in funnel_items if it['item_id'] not in done]
    skipped_resume = len(funnel_items) - len(pending)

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
        sys_p = CONTRASTIVE_SYSTEM_PROMPT
        usr_p = format_contrastive_prompt(item)
        n_paras = int(item['n_paragraphs'])
        t_p = int(item['target_para_idx'])
        item_schema = build_contrastive_json_schema(n_paras, t_p)
        prompt_chars = slow._assert_prompt_within_cap(sys_p, usr_p, cap=PROMPT_MAX_CHARS)

        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                sys_p,
                usr_p,
                json_schema=item_schema,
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
            obj, repaired = _extract_json_object(resp.get('text', ''))
            if repaired:
                counters['parse_repairs'] += 1
                repaired_any = True
            validated = validate_contrastive_response(obj, n_paras, t_p) if obj is not None else None
            if validated is not None:
                return validated, {
                    'item_id': item['item_id'],
                    'model_arm': model_arm,
                    'status': 'ok',
                    'parsed': validated,
                    'contrastive_score': compute_contrastive_score(validated),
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
            'contrastive_score': None,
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

    # 2-item synthetic smoke check before main pass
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
        'total_funnel_items': len(funnel_items),
        'queried_this_run': len(pending),
        **counters,
    }
    ood._atomic_json(out / f'verify_summary_{model_arm}.json', summary)
    return summary


# --- Step 2b: Offline Evaluation, Parity, 7 Primary Arms, Bootstrap & 3-Axis Verdicts ---------------------------

def _extract_contrastive_features_and_hits(
    pa_all_meta: list[dict],
    funnel_item_by_id: dict[str, dict],
    jmap: dict[str, dict],
    *,
    label: str,
) -> dict[str, object]:
    """Extract contrastive continuous score, OOF features, binary flags, and target-paragraph hit rates."""
    n = len(pa_all_meta)
    score = np.zeros(n, dtype=np.float64)
    fit_margin = np.zeros(n, dtype=np.float64)
    removal = np.zeros(n, dtype=np.float64)
    current_fit = np.zeros(n, dtype=np.float64)
    best_alt_fit = np.zeros(n, dtype=np.float64)
    binary = np.zeros(n, dtype=np.int8)

    det_pos_total = 0
    det_pos_hits = 0
    funnel_pos_total = 0
    funnel_pos_hits = 0

    for i, m in enumerate(pa_all_meta):
        if not m['in_funnel']:
            continue
        iid = m['item_id']
        if iid not in jmap:
            raise SystemExit(f'refused: missing contrastive ok entry for {label} on {iid}')
        f_it = funnel_item_by_id.get(iid)
        if f_it is None:
            raise SystemExit(f'refused: missing funnel item metadata for {iid}')
        n_paras = int(f_it['n_paragraphs'])
        t_p = int(f_it['target_para_idx'])
        parsed = validate_contrastive_response(jmap[iid], n_paras, t_p)
        if parsed is None:
            raise SystemExit(f'refused: invalid contrastive parsed entry for {label} on {iid}')

        score[i] = compute_contrastive_score(parsed)
        fit_margin[i] = (float(parsed['best_alt_para_fit']) - float(parsed['current_para_fit'])) / 10.0
        removal[i] = float(parsed['removal_improves_current_para']) / 10.0
        current_fit[i] = float(parsed['current_para_fit']) / 10.0
        best_alt_fit[i] = float(parsed['best_alt_para_fit']) / 10.0
        binary[i] = 1 if parsed['misplaced_flag'] else 0

        if m['y'] == 1:
            funnel_pos_total += 1
            # true_home_paragraph in MV-94..MV-108 is 1-based; best_alt_para_idx is 0-based
            home_0 = int(m['true_home_paragraph']) - 1
            hit = parsed['best_alt_para_idx'] == home_0
            if hit:
                funnel_pos_hits += 1
            if parsed['misplaced_flag']:
                det_pos_total += 1
                if hit:
                    det_pos_hits += 1

    hit_rate = {
        'detected_positives': {
            'hits': det_pos_hits,
            'total': det_pos_total,
            'rate': (det_pos_hits / det_pos_total) if det_pos_total > 0 else None,
        },
        'all_funnel_positives': {
            'hits': funnel_pos_hits,
            'total': funnel_pos_total,
            'rate': (funnel_pos_hits / funnel_pos_total) if funnel_pos_total > 0 else None,
        },
    }
    return {
        'score': score,
        'fit_margin': fit_margin,
        'removal': removal,
        'current_fit': current_fit,
        'best_alt_fit': best_alt_fit,
        'binary': binary,
        'hit_rate': hit_rate,
    }


def evaluate_verdicts(part_a: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-111 (fail-closed on None/NaN/inf/bool)."""
    arms_a = part_a['arms']

    # 1. mv111_placement_g05_rescue_verdict
    clears_g05 = False
    for arm_name in PRIMARY_PLACEMENT_ARMS:
        m = arms_a[arm_name]
        p50 = m['precision_at_r50']['figure']
        r50 = m['recall_at_r50']['figure']
        ff50 = m['unperturbed_ff_per_doc_at_r50']['figure']
        if (
            g05._is_finite_num(p50)
            and g05._is_finite_num(r50)
            and g05._is_finite_num(ff50)
            and float(p50) >= G05_MIN_PRECISION
            and float(r50) >= G05_MIN_RECALL
            and float(ff50) <= G05_MAX_FF_PER_DOC
        ):
            clears_g05 = True
            break

    def _ci_pos(diff_block: dict, key: str) -> bool:
        val = diff_block[key]['ci_lo']
        return g05._is_finite_num(val) and float(val) > 0.0

    diffs_108 = part_a['paired_diffs_vs_mv108_two_layer']
    diffs_103 = part_a['paired_diffs_vs_mv103_two_layer']
    beats_both = False
    for arm in PRIMARY_PLACEMENT_ARMS:
        d108 = diffs_108[f'{arm}_minus_two_layer_mv102_qwen2m_oof']
        d103 = diffs_103[f'{arm}_minus_two_layer_mv99_qwen2m_oof']
        beats_pr = _ci_pos(d108, 'delta_pr_auc') and _ci_pos(d103, 'delta_pr_auc')
        beats_r1 = _ci_pos(d108, 'delta_recall_at_1ff') and _ci_pos(d103, 'delta_recall_at_1ff')
        if beats_pr or beats_r1:
            beats_both = True
            break

    if clears_g05:
        v_rescue = 'rescues_placement_to_g05_bar'
    elif beats_both:
        v_rescue = 'beats_mv108_and_mv103_below_g05_bar'
    else:
        v_rescue = 'no_gain_over_mv108_and_mv103'

    # 2. mv111_contrastive_vs_generic_prompt_verdict
    d_fun = part_a['paired_diffs_vs_mv108_funnel']['contrastive_funnel_2m_qwen_minus_mv108_mv102_funnel_2m_qwen']
    d_tl = diffs_108['two_layer_contrastive_2m_oof_minus_two_layer_mv102_qwen2m_oof']
    if _ci_pos(d_fun, 'delta_pr_auc') or _ci_pos(d_tl, 'delta_pr_auc'):
        v_prompt = 'contrastive_beats_generic_verifier'
    else:
        v_prompt = 'contrastive_neutral_or_worse_than_generic'

    # 3. mv111_target_para_hit_verdict
    hit_rates = part_a['target_paragraph_hit_rate']
    hit_ge_80 = False
    for arm_key in ('contrastive_qwen4_35b', 'contrastive_qwen38_27b'):
        rate = hit_rates[arm_key]['detected_positives']['rate']
        if g05._is_finite_num(rate) and float(rate) >= TARGET_PARA_HIT_BAR:
            hit_ge_80 = True
            break
    v_hit = 'target_para_hit_ge_80pct' if hit_ge_80 else 'target_para_hit_below_80pct'

    return {
        'mv111_placement_g05_rescue_verdict': v_rescue,
        'mv111_contrastive_vs_generic_prompt_verdict': v_prompt,
        'mv111_target_para_hit_verdict': v_hit,
    }


def evaluate(
    out: Path = OUT,
    mv108_dir: Path = MV108_DIR,
    mv103_dir: Path = MV103_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2b: Offline 5-fold doc-held-out evaluation with MV-108 & MV-103 parity, 7 primary arms & 3-axis verdicts."""
    out = Path(out)
    mv108_dir = Path(mv108_dir)
    mv103_dir = Path(mv103_dir)
    ver = verify_freeze(
        out=out,
        mv108_dir=mv108_dir,
        mv103_dir=mv103_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest108 = mtm._load_json(mv108_dir / 'funnel_manifest.json', 'mv108/funnel_manifest.json')
    all_docs: list[str] = list(manifest108['all_docs'])
    fold_of_doc: dict[str, int] = {k: int(v) for k, v in manifest108['fold_of_doc'].items()}
    pa_all_meta = manifest108['part_a']['all_items_meta']
    funnel_item_by_id = {it['item_id']: it for it in manifest108['part_a']['funnel_items']}

    bge = np.asarray([float(m['bge_centred_loo']) for m in pa_all_meta], dtype=np.float64)
    mv97_mb = np.asarray([float(m['mv97_trained_modernbert_base']) for m in pa_all_meta], dtype=np.float64)
    mv99_mb = np.asarray([float(m['mv99_mv84_init_modernbert_large']) for m in pa_all_meta], dtype=np.float64)
    mv99_hyb = np.asarray([float(m['mv99_hybrid_mv84_large_mv97_bge_oof']) for m in pa_all_meta], dtype=np.float64)
    mv102_ens3 = np.asarray([float(m['mv102_longctx_large_ens3']) for m in pa_all_meta], dtype=np.float64)
    mv102_hyb = np.asarray([float(m['hybrid_mv102_mv97_bge_oof']) for m in pa_all_meta], dtype=np.float64)
    funnel_ind = np.asarray([1.0 if m['in_funnel'] else 0.0 for m in pa_all_meta], dtype=np.float64)
    y_a = np.asarray([int(m['y']) for m in pa_all_meta], dtype=np.int8)
    folds_a = np.asarray([int(m['fold']) for m in pa_all_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_all_meta]

    mv103_tiebreak = SLOW_TIEBREAK_EPS * mv99_hyb
    mv108_tiebreak = SLOW_TIEBREAK_EPS * mv102_hyb

    # Baseline MV-103 and MV-108 generic journals
    j_mv103_q4 = mv96._load_ok_journal(mv103_dir / 'part_a_qwen4_35b.jsonl', 'mv103/part_a_qwen4_35b.jsonl')
    j_mv103_q38 = mv96._load_ok_journal(mv103_dir / 'part_a_qwen38_27b.jsonl', 'mv103/part_a_qwen38_27b.jsonl')
    j_mv108_q4 = mv96._load_ok_journal(mv108_dir / 'part_a_qwen4_35b.jsonl', 'mv108/part_a_qwen4_35b.jsonl')
    j_mv108_q38 = mv96._load_ok_journal(mv108_dir / 'part_a_qwen38_27b.jsonl', 'mv108/part_a_qwen38_27b.jsonl')

    raw_mv103_q4, _, _ = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv103_q4, funnel_key='in_mv103_funnel', label='mv103_qwen4_35b',
    )
    raw_mv103_q38, _, _ = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv103_q38, funnel_key='in_mv103_funnel', label='mv103_qwen38_27b',
    )
    raw_mv108_q4, bin_mv108_q4, hit_mv108_q4 = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv108_q4, funnel_key='in_funnel', label='mv108_generic_qwen4_35b',
    )
    raw_mv108_q38, bin_mv108_q38, hit_mv108_q38 = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv108_q38, funnel_key='in_funnel', label='mv108_generic_qwen38_27b',
    )

    raw_mv103_2m = 0.5 * (raw_mv103_q4 + raw_mv103_q38)
    raw_mv108_2m = 0.5 * (raw_mv108_q4 + raw_mv108_q38)

    # Exact baseline two-layer OOF logistic reconstructions (MV-103 and MV-108 parity)
    oof_mv99_2m, _ = mv100._fit_multi_feature_oof_logistic(
        [bge, mv97_mb, mv99_mb, raw_mv103_2m], y_a, folds_a,
    )
    oof_mv102_2m, _ = mv100._fit_multi_feature_oof_logistic(
        [bge, mv97_mb, mv102_ens3, raw_mv108_2m], y_a, folds_a,
    )

    # MV-111 contrastive journals
    j_con_q4 = mv96._load_ok_journal(out / 'contrastive_qwen4_35b.jsonl', 'mv111/contrastive_qwen4_35b.jsonl')
    j_con_q38 = mv96._load_ok_journal(out / 'contrastive_qwen38_27b.jsonl', 'mv111/contrastive_qwen38_27b.jsonl')

    con_q4 = _extract_contrastive_features_and_hits(
        pa_all_meta, funnel_item_by_id, j_con_q4, label='contrastive_qwen4_35b',
    )
    con_q38 = _extract_contrastive_features_and_hits(
        pa_all_meta, funnel_item_by_id, j_con_q38, label='contrastive_qwen38_27b',
    )

    raw_con_q4 = con_q4['score']
    raw_con_q38 = con_q38['score']
    raw_con_2m = 0.5 * (raw_con_q4 + raw_con_q38)

    # 4 strictly OOF L2-logistic two-layer arms (lam=1.0, gtol=1e-12, standardized inside each training fold)
    oof_con_q4, folds_con_q4 = mv100._fit_multi_feature_oof_logistic(
        [mv102_hyb, funnel_ind, con_q4['fit_margin'], con_q4['removal'], con_q4['current_fit'], con_q4['best_alt_fit']],
        y_a,
        folds_a,
        n_folds=N_FOLDS,
        lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )
    oof_con_q38, folds_con_q38 = mv100._fit_multi_feature_oof_logistic(
        [mv102_hyb, funnel_ind, con_q38['fit_margin'], con_q38['removal'], con_q38['current_fit'], con_q38['best_alt_fit']],
        y_a,
        folds_a,
        n_folds=N_FOLDS,
        lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )
    oof_con_2m, folds_con_2m = mv100._fit_multi_feature_oof_logistic(
        [
            mv102_hyb, funnel_ind,
            con_q4['fit_margin'], con_q4['removal'], con_q4['current_fit'], con_q4['best_alt_fit'],
            con_q38['fit_margin'], con_q38['removal'], con_q38['current_fit'], con_q38['best_alt_fit'],
        ],
        y_a,
        folds_a,
        n_folds=N_FOLDS,
        lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )
    oof_combined, folds_combined = mv100._fit_multi_feature_oof_logistic(
        [
            mv102_hyb, funnel_ind,
            raw_mv108_q4, raw_mv108_q38,
            con_q4['fit_margin'], con_q4['removal'], con_q4['current_fit'], con_q4['best_alt_fit'],
            con_q38['fit_margin'], con_q38['removal'], con_q38['current_fit'], con_q38['best_alt_fit'],
        ],
        y_a,
        folds_a,
        n_folds=N_FOLDS,
        lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )

    arm_scores_a = {
        # 5 parity-checked baseline arms
        'hybrid_mv102_mv97_bge_oof': mv102_hyb,
        'mv108_mv102_funnel_2m_qwen': raw_mv108_2m + mv108_tiebreak,
        'two_layer_mv102_qwen2m_oof': oof_mv102_2m,
        'mv103_mv99_funnel_2m_qwen': raw_mv103_2m + mv103_tiebreak,
        'two_layer_mv99_qwen2m_oof': oof_mv99_2m,
        # 7 primary MV-111 arms
        'contrastive_funnel_qwen4': raw_con_q4 + mv108_tiebreak,
        'contrastive_funnel_qwen38': raw_con_q38 + mv108_tiebreak,
        'contrastive_funnel_2m_qwen': raw_con_2m + mv108_tiebreak,
        'two_layer_contrastive_qwen4_oof': oof_con_q4,
        'two_layer_contrastive_qwen38_oof': oof_con_q38,
        'two_layer_contrastive_2m_oof': oof_con_2m,
        'two_layer_combined_generic_plus_contrastive_oof': oof_combined,
    }
    arms_a = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name, sc in arm_scores_a.items()
    }

    paired_diffs_vs_mv108_two_layer = {
        f'{name}_minus_two_layer_mv102_qwen2m_oof': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['two_layer_mv102_qwen2m_oof'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }
    paired_diffs_vs_mv103_two_layer = {
        f'{name}_minus_two_layer_mv99_qwen2m_oof': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['two_layer_mv99_qwen2m_oof'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }
    paired_diffs_vs_mv108_funnel = {
        f'{name}_minus_mv108_mv102_funnel_2m_qwen': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['mv108_mv102_funnel_2m_qwen'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }
    paired_diffs_vs_mv102_hybrid = {
        f'{name}_minus_hybrid_mv102_mv97_bge_oof': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['hybrid_mv102_mv97_bge_oof'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }

    binary_ops_a = {
        label: slow._evaluate_binary_op_point(
            bn_vec, y_a, docs_a, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 50 + idx * 10,
        )
        for idx, (label, bn_vec) in enumerate((
            ('mv108_generic_qwen4_35b', bin_mv108_q4),
            ('mv108_generic_qwen38_27b', bin_mv108_q38),
            ('contrastive_qwen4_35b', con_q4['binary']),
            ('contrastive_qwen38_27b', con_q38['binary']),
        ))
    }

    if check_parity:
        metric_keys = (
            'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
            'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
        )
        mv108_ref = mtm._load_json(mv108_dir / 'results.json', 'mv108/results.json')
        mv103_ref = mtm._load_json(mv103_dir / 'results.json', 'mv103/results.json')
        parity = mv100._check_metric_parity_pairs(
            [
                ('mv108.hybrid_mv102_mv97_bge_oof', arms_a['hybrid_mv102_mv97_bge_oof'], mv108_ref['part_a_placement']['arms']['hybrid_mv102_mv97_bge_oof']),
                ('mv108.mv108_mv102_funnel_2m_qwen', arms_a['mv108_mv102_funnel_2m_qwen'], mv108_ref['part_a_placement']['arms']['mv108_mv102_funnel_2m_qwen']),
                ('mv108.two_layer_mv102_qwen2m_oof', arms_a['two_layer_mv102_qwen2m_oof'], mv108_ref['part_a_placement']['arms']['two_layer_mv102_qwen2m_oof']),
                ('mv108.mv103_mv99_funnel_2m_qwen', arms_a['mv103_mv99_funnel_2m_qwen'], mv108_ref['part_a_placement']['arms']['mv103_mv99_funnel_2m_qwen']),
                ('mv108.two_layer_mv99_qwen2m_oof', arms_a['two_layer_mv99_qwen2m_oof'], mv108_ref['part_a_placement']['arms']['two_layer_mv99_qwen2m_oof']),
                ('mv103.mv103_mv99_funnel_2m_qwen', arms_a['mv103_mv99_funnel_2m_qwen'], mv103_ref['part_a_placement']['arms']['mv103_mv99_funnel_2m_qwen']),
                ('mv103.two_layer_mv99_qwen2m_oof', arms_a['two_layer_mv99_qwen2m_oof'], mv103_ref['part_a_placement']['arms']['two_layer_mv99_qwen2m_oof']),
            ],
            metric_keys,
        )
    else:
        parity = {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}

    part_a_res = {
        'funnel_summary': {
            'source': 'mv108-r313/funnel_manifest.json',
            'n_total': manifest108['part_a']['n_total'],
            'n_pos': manifest108['part_a']['n_pos'],
            'n_neg': manifest108['part_a']['n_neg'],
            'n_funnel_candidates': manifest108['part_a']['n_funnel_candidates'],
            'n_funnel_pos': manifest108['part_a']['n_funnel_pos'],
            'n_funnel_neg': manifest108['part_a']['n_funnel_neg'],
            'funnel_recall_target_used': manifest108['part_a']['funnel_recall_target_used'],
        },
        'arms': arms_a,
        'paired_diffs_vs_mv108_two_layer': paired_diffs_vs_mv108_two_layer,
        'paired_diffs_vs_mv103_two_layer': paired_diffs_vs_mv103_two_layer,
        'paired_diffs_vs_mv108_funnel': paired_diffs_vs_mv108_funnel,
        'paired_diffs_vs_mv102_hybrid': paired_diffs_vs_mv102_hybrid,
        'binary_misplaced_operating_points': binary_ops_a,
        'two_layer_oof_folds': {
            'two_layer_contrastive_qwen4_oof': folds_con_q4,
            'two_layer_contrastive_qwen38_oof': folds_con_q38,
            'two_layer_contrastive_2m_oof': folds_con_2m,
            'two_layer_combined_generic_plus_contrastive_oof': folds_combined,
        },
        'target_paragraph_hit_rate': {
            'mv108_generic_qwen4_35b': hit_mv108_q4,
            'mv108_generic_qwen38_27b': hit_mv108_q38,
            'contrastive_qwen4_35b': con_q4['hit_rate'],
            'contrastive_qwen38_27b': con_q38['hit_rate'],
        },
    }
    verdicts = evaluate_verdicts(part_a_res)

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
        'parity_check': parity,
        'part_a_placement': part_a_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-111: D-112 G-05 Placement Contrastive Stage-2 Verifier Rescue',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv108-dir', type=Path, default=MV108_DIR)
        p.add_argument('--mv103-dir', type=Path, default=MV103_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'verify', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'freeze':
            sp.add_argument('--amendment-1', action='store_true')
        elif name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'verify':
            sp.add_argument('--model-arm', choices=MODEL_ARMS, required=True)
            sp.add_argument('--base-url', type=str, default=None)
            sp.add_argument('--model', type=str, default=None)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv108_dir=args.mv108_dir,
        mv103_dir=args.mv103_dir,
        record_path=rec,
    )

    if args.cmd == 'freeze':
        res = freeze(**common, amendment_1=args.amendment_1)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'step2_run': res['step2_run'],
            'amendment_1': 'amendment_1' in res,
            'out': str(args.out),
        }))
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(**common, allow_step2_outputs=args.allow_step2_outputs)
        print(json.dumps({
            'ok': res['ok'],
            'row': res['row'],
            'freeze_sha256': res['freeze_sha256'],
            'record_sha256': res['record_sha256'],
            'files': res['files'],
        }))
    elif args.cmd == 'verify':
        res = verify(args.model_arm, **common, base_url=args.base_url, model=args.model)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'model_arm': res['model_arm'],
            'total_funnel_items': res['total_funnel_items'],
            'queried_this_run': res['queried_this_run'],
            'items_ok': res['items_ok'],
            'items_failed': res['items_failed'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
