"""MV-100: D-112 Two-Layer Fast-Trained Funnel (MV-97 hybrid_trained_bge_oof, r80) -> Strong Local LLM Verifier
(qwen4-35b-a3b-iq4 + qwen3.8-27b-hq) & G-07.3 Local-Evidence Structured Grounding Prompt.

Tests two cleanly separated questions in one 100% offline/local Step 2 run ($0.00 USD cloud spend, under ``gq``
with card-agnostic placement-safe D-089 conditional unload, private ``test_half`` completely untouched):

1. **Part A — G-05 Placement Rescue via MV-97 Trained-Hybrid High-Recall Funnel (r80 -> r75 fallback):**
   Uses strictly OOF per-fold thresholds on ``mv97-r313/oof_predictions.npz``'s ``hybrid_trained_bge_oof``
   targeting ``>= 0.80`` training recall (deterministic fallback to ``0.75`` if ``> 2,500`` candidates) on
   MV-91/MV-94/MV-96/MV-97's exact 5,208-item denominator (246 planted cross-paragraph positives + 4,962
   unperturbed negatives across 246 multi-paragraph sections / 24 docs / 5 verbatim folds). Uses the exact
   verbatim blinded MV-94/MV-96 Part A prompt, reusing pinned MV-96 scores verbatim on overlapping items
   after fail-closed prompt SHA-256 identity and ``status == 'ok'`` verification, and querying local LLMs
   ONLY on newly admitted delta items.
2. **Part B — G-07.3 Unsupported-Claim Evidence-Ablation Rescue via Local-Evidence Grounding Prompt:**
   Uses a strictly blinded paragraph-only prompt (ONLY ``<<<TARGET_PARAGRAPH>>>`` — zero surrounding section
   paragraphs, zero ablation/metadata hints) on MV-94's verbatim 374 ``C5_high_conf`` paragraphs + 74
   intact/ablated pairs (= 522 items) with structured local-evidence JSON output.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, D-110, D-112,
D-115, I9) — NOT a G-05 or G-07 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator
judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 26 pinned upstream
files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ/NPY file, NEVER call ``numpy.load``,
run 0 GPU fits, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv100-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 / G-07 pass::

    python -m experiments.d112_mv97_funnel_and_local_grounding freeze --out /work/embed-write/output/moves/mv100-r313
    python -m experiments.d112_mv97_funnel_and_local_grounding verify-freeze --out /work/embed-write/output/moves/mv100-r313
    python -m experiments.d112_mv97_funnel_and_local_grounding build-funnel --out /work/embed-write/output/moves/mv100-r313
    python -m experiments.d112_mv97_funnel_and_local_grounding verify --model-arm qwen4_35b --out /work/embed-write/output/moves/mv100-r313
    python -m experiments.d112_mv97_funnel_and_local_grounding verify --model-arm qwen38_27b --out /work/embed-write/output/moves/mv100-r313
    python -m experiments.d112_mv97_funnel_and_local_grounding evaluate --out /work/embed-write/output/moves/mv100-r313
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_trained_misplacement_detector as mv97
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-100'
GATE = 'd112_mv97_funnel_and_local_grounding'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-mv97-funnel-and-local-grounding-v1'

MV84_DIR = slow.MV84_DIR
MV91_RESULTS_PATH = slow.MV91_RESULTS_PATH
MV93_RESULTS_PATH = slow.MV93_RESULTS_PATH
MV94_DIR = slow.OUT
MV96_DIR = mv96.OUT
MV97_DIR = mv97.OUT
UNITS_PATH = slow.UNITS_PATH
VECTORS_DIR = slow.VECTORS_DIR
OUT = Path('/work/embed-write/output/moves/mv100-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = ('qwen4_35b', 'qwen38_27b')
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'estimate': '90m',
        'max_tokens': 16384,
    },
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'estimate': '120m',
        'max_tokens': 8192,
    },
}

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'funnel_manifest.json',
    'part_a_qwen4_35b.jsonl',
    'part_b_qwen4_35b.jsonl',
    'verify_summary_qwen4_35b.json',
    'part_a_qwen38_27b.jsonl',
    'part_b_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'freeze.json',
    'plan.json',
    'predictions.npz',
    'predictions.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
    'slice_map.json',
)
MV94_PINNED_FILES = (
    'freeze.json',
    'funnel_manifest.json',
    'part_a_journal.jsonl',
    'part_b_journal.jsonl',
    'results.json',
)
MV96_PINNED_FILES = (
    'freeze.json',
    'part_a_qwen4_35b.jsonl',
    'part_b_qwen4_35b.jsonl',
    'part_a_qwen38_27b.jsonl',
    'part_b_qwen38_27b.jsonl',
    'results.json',
)
MV97_PINNED_FILES = (
    'freeze.json',
    'oof_predictions.npz',
    'results.json',
)
V3_VECTORS_PINNED_FILES = (
    'vectors-sentence.npy',
    'vectors-sentence.json',
)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {
        'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
        'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
        'predictions.npz': '8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8',
        'predictions.json': '4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0',
        'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
        'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
        'slice_map.json': '534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3',
    },
    'mv91': {
        'results.json': 'cd19afd4859fbd49650d76fbd0f33dfb45f7b05b1bbda1b6e98cfc48cd6a3b02',
    },
    'mv93': {
        'results.json': '4c98a76306ab91c23fb77436b49e5f51f67762ece55aac75c43fe48c1979c5ff',
    },
    'mv94': {
        'freeze.json': '7e2147df42fcb8ffa5006969a6decdc47b8d79a364dd542bce95c544eba22533',
        'funnel_manifest.json': '94953bc0336696171cd32b240e5ac043a473278147b631063b4ed23d5af413a9',
        'part_a_journal.jsonl': 'f454cce26e0e5457687e1654c84a449186c7522ece038f9047987cadd14eb205',
        'part_b_journal.jsonl': 'b0a951b3506d6fade08559c126912d452733082a6610a724862df99e7b2a9fad',
        'results.json': '065673e9f44a640e3c2185a37ac01aaf6119bede39d1c015c16f878abf2d185c',
    },
    'mv96': {
        'freeze.json': '218787ef52b5380a85bd289085276eefb4cc968e718c3e6f23f7bee8afc092ef',
        'part_a_qwen4_35b.jsonl': '02c3e32566ec0087ec93deac50e710bfe52236db750b5db1e16615a3a540a2b5',
        'part_b_qwen4_35b.jsonl': '53417d9d8b288aac2a21c613d0f729f6de0519ff672e0f86a7f5352e296837fa',
        'part_a_qwen38_27b.jsonl': 'c6177df572ce185126986ff514bce5d5640b460d6c85a5739442bbc4b4cdbb15',
        'part_b_qwen38_27b.jsonl': '2fbde8c1461f9929be0efe8056bdcf821a013b85eb78bc1935c83a5b1c72dab6',
        'results.json': 'db43abcd2940b662cf26e7023af184591dec8486e8abb79d551abde378748ed7',
    },
    'mv97': {
        'freeze.json': '9b2bbf16eeed3d6eb13077cc498de75facf95f28ead986d36b61ed6dcecfce37',
        'oof_predictions.npz': '494e149ccf2ff1dee81b9e2fbef05a843df69e8f25eb458949d528f1e0d8505e',
        'results.json': 'e8184d93b359c425c3a6db9cd8ac06925b7181cd365b903211dd2b4fe314a07b',
    },
    'v3_units': {
        'units-sentence.jsonl': '67bd4ab68d2532bbf0ba43cee13457fc74c76cb06b9cd1a15234d91c7737cdef',
    },
    'v3_vectors': {
        'vectors-sentence.npy': '5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d',
        'vectors-sentence.json': '40ab7e3f577043a7b23ceff0f5717d9f399d8a0b796cda9a92caae4fb3695d14',
    },
}

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS_BY_ARM: dict[str, int] = {
    arm: int(spec['max_tokens']) for arm, spec in MODEL_ARM_SPECS.items()
}
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

N_FOLDS = slow.N_FOLDS
PART_A_PERTURB_SEED = slow.PART_A_PERTURB_SEED  # 91001 verbatim MV-91/MV-94/MV-97
PART_A_INSERT_SEED = slow.PART_A_INSERT_SEED    # 93001 verbatim MV-93/MV-94/MV-97
PART_A_PRIMARY_RECALL_TARGET = 0.80
PART_A_FALLBACK_RECALL_TARGET = 0.75
PART_A_FUNNEL_MAX_ITEMS = 2500

BOOTSTRAP_DRAWS = 2000
BOOT_SEED_A = 100100
BOOT_SEED_B = 100200

TWO_LAYER_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = slow.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = slow.LOGISTIC_MAX_ITER
PARITY_ATOL = slow.PARITY_ATOL  # 1e-12
STD_ATOL = slow.STD_ATOL
SLOW_TIEBREAK_EPS = slow.SLOW_TIEBREAK_EPS  # 1e-6

G05_MIN_PRECISION = slow.G05_MIN_PRECISION  # 0.70
G05_MIN_RECALL = slow.G05_MIN_RECALL  # 0.50
G05_MAX_FF_PER_DOC = slow.G05_MAX_FF_PER_DOC  # 1.0
ABLATION_MIN_ROC_AUC = slow.ABLATION_MIN_ROC_AUC  # 0.65
ABLATION_MIN_ROC_AUC_CI_LO = slow.ABLATION_MIN_ROC_AUC_CI_LO  # 0.55
UNSUPPORTED_MAX_FLAGS_PER_DOC = slow.UNSUPPORTED_MAX_FLAGS_PER_DOC  # 10.0

PART_B_LOCAL_REASON_CODES = (
    'no_local_evidence',
    'partial_evidence',
    'grounded',
    'no_empirical_claim',
)

PART_B_LOCAL_SYSTEM_PROMPT = (
    'You are an academic writing editor auditing local evidential grounding inside a single paragraph. '
    'You will be given ONLY one target paragraph wrapped in <<<TARGET_PARAGRAPH>>> ... <<</TARGET_PARAGRAPH>>> '
    '(with no surrounding section context). Determine strictly from THIS paragraph alone:\n'
    '1. Whether this paragraph makes an empirical finding, mechanism, quantitative, or causal claim '
    '("has_empirical_claim": boolean).\n'
    '2. Whether this paragraph itself explicitly states supporting local evidence — a concrete measurement, '
    'number with units, test/observation result, figure/table reference, or cited source '
    '("local_evidence_present": boolean, "evidence_count": integer >= 0 counting distinct local evidence items).\n'
    '3. Whether the paragraph is therefore an unsupported empirical claim ("unsupported": boolean), a severity '
    'score ("severity": integer 0..5, where 0 = grounded or no empirical claim, 1 = well grounded locally, '
    '2 = minor local gap, 3 = partial local evidence only, 4 = clear empirical claim with weak/missing local '
    'evidence, 5 = strong empirical claim with zero local evidence in this paragraph), and "reason_code" from: '
    + ', '.join(PART_B_LOCAL_REASON_CODES)
    + '.\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"has_empirical_claim": <boolean>, "local_evidence_present": <boolean>, '
    '"evidence_count": <integer >= 0>, "unsupported": <boolean>, "severity": <integer 0..5>, '
    '"reason_code": "no_local_evidence"|"partial_evidence"|"grounded"|"no_empirical_claim"}'
)

PART_B_LOCAL_USER_TEMPLATE = (
    'Target paragraph:\n\n'
    '<<<TARGET_PARAGRAPH>>> {target_paragraph} <<</TARGET_PARAGRAPH>>>\n\n'
    'Return ONLY the JSON object with keys "has_empirical_claim", "local_evidence_present", '
    '"evidence_count", "unsupported", "severity", and "reason_code".'
)

PART_B_LOCAL_JSON_SCHEMA = {
    'name': 'mv100_part_b_local_grounding_verdict',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'has_empirical_claim': {'type': 'boolean'},
            'local_evidence_present': {'type': 'boolean'},
            'evidence_count': {'type': 'integer', 'minimum': 0},
            'unsupported': {'type': 'boolean'},
            'severity': {'type': 'integer', 'minimum': 0, 'maximum': 5},
            'reason_code': {'type': 'string', 'enum': list(PART_B_LOCAL_REASON_CODES)},
        },
        'required': [
            'has_empirical_claim',
            'local_evidence_present',
            'evidence_count',
            'unsupported',
            'severity',
            'reason_code',
        ],
        'additionalProperties': False,
    },
}

PRIMARY_PLACEMENT_ARMS = (
    'mv100_mv97_funnel_qwen4',
    'mv100_mv97_funnel_qwen38',
    'mv100_mv97_funnel_2m_qwen',
    'two_layer_mv97_qwen4_oof',
    'two_layer_mv97_qwen38_oof',
    'two_layer_mv97_qwen2m_oof',
)
PRIMARY_PART_B_ARMS = (
    'grounded_qwen4_35b',
    'grounded_qwen38_27b',
    'grounded_2m_qwen',
)
PART_B_GENERIC_BASELINES = (
    'mv96_generic_qwen4_35b',
    'mv96_generic_qwen38_27b',
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 two-layer fast-trained funnel (MV-97 hybrid_trained_bge_oof, r80) '
    '-> strong local LLM verifier (qwen4-35b-a3b-iq4 + qwen3.8-27b-hq) & G-07.3 local-evidence structured '
    'grounding prompt discovery (Round 197, D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, '
    'D-110, D-112, D-115, I9) on MV-91/MV-94/MV-96/MV-97 exact 5,208-item placement denominator and verbatim '
    'MV-94 Part B items (374 C5_high_conf + 74 ablation pairs = 522 items; private test_half completely '
    'untouched; $0.00 USD cloud spend). NOT a G-05 or G-07 pass and NOT MV-46 final operator-edited scheme; '
    'carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-100 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 verify for qwen4_35b and qwen38_27b must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'mv97_funnel_placement_verdict': {
        'target': (
            'Primary MV-100 Part A arms {mv100_mv97_funnel_qwen4, mv100_mv97_funnel_qwen38, '
            'mv100_mv97_funnel_2m_qwen, two_layer_mv97_qwen4_oof, two_layer_mv97_qwen38_oof, '
            'two_layer_mv97_qwen2m_oof} vs mv96_bge_funnel_2m_qwen'
        ),
        'rescues_placement_to_g05_bar': (
            'any primary MV-100 arm achieves precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'beats_mv96_bge_funnel_below_g05_bar': (
            'no primary MV-100 arm clears G-05 bar, AND any primary MV-100 arm beats '
            'mv96_bge_funnel_2m_qwen on BOTH delta_pr_auc (ci_lo > 0.0) AND delta_recall_at_1ff (ci_lo > 0.0)'
        ),
        'no_gain_over_mv96_bge_funnel': 'otherwise',
    },
    'local_grounding_ablation_verdict': {
        'target': (
            'Primary MV-100 Part B local-grounding arms {grounded_qwen4_35b, grounded_qwen38_27b, '
            'grounded_2m_qwen} vs generic-prompt MV-96 baselines {mv96_generic_qwen4_35b, mv96_generic_qwen38_27b}'
        ),
        'ablation_signal_verified': (
            'any primary Part B arm achieves delta_flag_rate ci_lo > 0.0 AND ablation_roc_auc >= 0.65 '
            'AND ablation_roc_auc ci_lo > 0.55'
        ),
        'ablation_improved_below_bar': (
            'no primary Part B arm clears ablation_signal_verified, AND any primary Part B arm beats '
            'BOTH mv96_generic_qwen4_35b AND mv96_generic_qwen38_27b on delta_ablation_roc_auc (ci_lo > 0.0)'
        ),
        'ablation_signal_weak_or_null': 'otherwise',
    },
    'local_grounding_unsupported_verdict': {
        'target': (
            'Primary MV-100 Part B Sub-task B1 unperturbed C5_high_conf paragraphs gated on the SAME arm '
            'clearing ablation_signal_verified'
        ),
        'reduces_unsupported_to_actionable_bar': (
            'any primary Part B arm clears ablation_signal_verified AND its binary unsupported==true '
            'flags_per_doc mean <= 10.0'
        ),
        'severity_gating_reduces_to_actionable_bar': (
            'otherwise, if any primary Part B arm clears ablation_signal_verified AND its severity >= 4 '
            'flags_per_doc mean <= 10.0'
        ),
        'unsupported_unrescued_or_insensitive': 'otherwise',
    },
}


# --- Helpers & Placement-Safe Card-Agnostic D-089 Unload ----------------------------------------------------------

_extract_json_object = slow._extract_json_object


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mv96.__file__).name: mtm._sha256_file(mv96.__file__),
        Path(mv97.__file__).name: mtm._sha256_file(mv97.__file__),
        **slow._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_perturb': PART_A_PERTURB_SEED,
        'part_a_insert': PART_A_INSERT_SEED,
        'part_a_boot': BOOT_SEED_A,
        'part_b_boot': BOOT_SEED_B,
    }


def _part_a_prompt_sha256(item: dict) -> str:
    """Exact SHA-256 of the verbatim blinded MV-94/MV-96 Part A system+user prompt for an item."""
    usr = slow.format_part_a_prompt(item)
    payload = slow.PART_A_SYSTEM_PROMPT + '\n\n' + usr
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def format_part_b_local_prompt(item: dict) -> str:
    """Format strictly blinded paragraph-only Part B prompt (ONLY <<<TARGET_PARAGRAPH>>>, zero other paragraphs/metadata)."""
    paras: list[list[str]] = item['paragraphs']
    t_p = int(item['target_para_idx'])
    if t_p < 0 or t_p >= len(paras):
        raise SystemExit(f'refused: invalid target_para_idx {t_p} for {len(paras)} paragraphs')
    target_text = ' '.join(paras[t_p])
    prompt = PART_B_LOCAL_USER_TEMPLATE.format(target_paragraph=target_text)
    slow._assert_prompt_within_cap(PART_B_LOCAL_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def validate_part_b_local_response(obj: dict) -> dict | None:
    """Strictly validate Part B local-evidence grounding JSON response."""
    if not isinstance(obj, dict):
        return None
    has_claim = obj.get('has_empirical_claim')
    has_ev = obj.get('local_evidence_present')
    ev_cnt = obj.get('evidence_count')
    unsup = obj.get('unsupported')
    sev = obj.get('severity')
    rc = obj.get('reason_code')
    if not (isinstance(has_claim, bool) and isinstance(has_ev, bool) and isinstance(unsup, bool)):
        return None
    if not slow._is_strict_int(ev_cnt) or ev_cnt < 0:
        return None
    if not slow._is_strict_int(sev) or sev < 0 or sev > 5:
        return None
    if not isinstance(rc, str) or rc not in PART_B_LOCAL_REASON_CODES:
        return None
    return {
        'has_empirical_claim': has_claim,
        'local_evidence_present': has_ev,
        'evidence_count': int(ev_cnt),
        'unsupported': unsup,
        'severity': int(sev),
        'reason_code': rc,
    }


def _synthetic_smoke_items() -> list[tuple[str, dict]]:
    """3-item synthetic smoke batch (2 Part A + 1 Part B local-grounding) run before any live corpus prompt."""
    base_smoke = slow._synthetic_smoke_items()
    return [
        base_smoke[0],
        base_smoke[1],
        ('B', {
            'item_id': 'smoke_b_local_unsupported',
            'target_para_idx': 0,
            'paragraphs': [
                [
                    'The proposed algorithm completely eliminates measurement bias across every domain.',
                    'This improvement directly causes higher retention in all user populations.',
                ],
            ],
        }),
    ]


def build_d089_unload_command(
    arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
) -> str:
    """Return card-agnostic, placement-safe D-089 conditional unload command handling gq status ->c0./->c2. routing."""
    if arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model arm {arm!r}')
    spec = MODEL_ARM_SPECS[arm]
    plain_claim = str(spec['claim']).removeprefix('llm=')
    note = f'embed-write MV-100 {arm} unload'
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
        'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\\.)?${base}(->c[02]\\.${base})?( |$)"); '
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-100 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_funnel': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-100 build-funnel" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding build-funnel '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'verify_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-100 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-100 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_mv97_funnel_and_local_grounding evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ READS) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 26 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load)."""
    mv84_dir = Path(mv84_dir)
    mv91_results_path = Path(mv91_results_path)
    mv93_results_path = Path(mv93_results_path)
    mv94_dir = Path(mv94_dir)
    mv96_dir = Path(mv96_dir)
    mv97_dir = Path(mv97_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)

    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', mv84_dir, MV84_PINNED_FILES),
        ('mv91', mv91_results_path.parent, (mv91_results_path.name,)),
        ('mv93', mv93_results_path.parent, (mv93_results_path.name,)),
        ('mv94', mv94_dir, MV94_PINNED_FILES),
        ('mv96', mv96_dir, MV96_PINNED_FILES),
        ('mv97', mv97_dir, MV97_PINNED_FILES),
        ('v3_units', units_path.parent, (units_path.name,)),
        ('v3_vectors', vectors_dir, V3_VECTORS_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)

    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 26 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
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
        'not_g07_pass': True,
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
            'smoke_items': 3,
            'strip_think_before_json': True,
            'd089_unload_required': True,
        },
        'prompts': {
            'part_a_controlled_verbatim_from': 'MV-94/MV-96 (experiments/d112_two_layer_slow_verifier.py)',
            'part_a_system': slow.PART_A_SYSTEM_PROMPT,
            'part_a_user_template': slow.PART_A_USER_TEMPLATE,
            'part_a_json_schema': slow.PART_A_JSON_SCHEMA,
            'part_b_local_blinded_paragraph_only': True,
            'part_b_local_system': PART_B_LOCAL_SYSTEM_PROMPT,
            'part_b_local_user_template': PART_B_LOCAL_USER_TEMPLATE,
            'part_b_local_json_schema': PART_B_LOCAL_JSON_SCHEMA,
            'part_b_local_reason_codes': list(PART_B_LOCAL_REASON_CODES),
        },
        'evaluation_spec': {
            'denominator': 'exact_mv91_mv94_mv96_mv97_5208_items',
            'funnel_score_source': 'mv97-r313/oof_predictions.npz -> strictly OOF hybrid_trained_bge_oof',
            'funnel_primary_recall_target': PART_A_PRIMARY_RECALL_TARGET,
            'funnel_fallback_recall_target': PART_A_FALLBACK_RECALL_TARGET,
            'funnel_max_items': PART_A_FUNNEL_MAX_ITEMS,
            'mv96_overlap_reuse_policy': (
                'exact prompt_sha256 identity vs mv94/funnel_manifest.json + status==ok in mv96/part_a_<arm>.jsonl '
                '(fail-closed on mismatch or non-ok); delta items queried fresh; non-funnel items receive slow_score=0.0'
            ),
            'mv100_part_a_tiebreak': 'SLOW_TIEBREAK_EPS * hybrid_trained_bge_oof',
            'mv96_part_a_tiebreak': 'SLOW_TIEBREAK_EPS * sigmoid(bge_centred_loo) (exact MV-96 parity)',
            'part_a_two_layer_oof_features': {
                'two_layer_mv97_qwen4_oof': ['bge_centred_loo', 'mv97_trained_modernbert_base', 'slow_qwen4_mv100'],
                'two_layer_mv97_qwen38_oof': ['bge_centred_loo', 'mv97_trained_modernbert_base', 'slow_qwen38_mv100'],
                'two_layer_mv97_qwen2m_oof': [
                    'bge_centred_loo', 'mv97_trained_modernbert_base', 'slow_qwen4_mv100', 'slow_qwen38_mv100',
                ],
            },
            'part_b_source': 'verbatim mv94-r313/funnel_manifest.json (374 C5_high_conf + 74 ablation pairs = 522 items)',
            'part_b_2m_rule': (
                'equal-weight mean of severity/5.0 for ablation_roc_auc; '
                'binary unsupported = (both unsupported==true) OR (mean_severity >= 3.0); '
                'severity_ge_4 = mean_severity >= 4.0; severity_eq_5 = mean_severity >= 5.0; '
                'unanimous and union rates reported as diagnostics'
            ),
            'two_layer_logistic_lambda': TWO_LAYER_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'parity_atol': PARITY_ATOL,
            'slow_tiebreak_eps': SLOW_TIEBREAK_EPS,
            'g05_bars': {
                'min_precision': G05_MIN_PRECISION,
                'min_recall': G05_MIN_RECALL,
                'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
            },
            'ablation_bars': {
                'min_roc_auc': ABLATION_MIN_ROC_AUC,
                'min_roc_auc_ci_lo': ABLATION_MIN_ROC_AUC_CI_LO,
            },
            'volume_bar': {
                'max_flags_per_doc': UNSUPPORTED_MAX_FLAGS_PER_DOC,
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
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-100 Step 1 freeze (raw-byte hashes ONLY, 0 upstream JSON/NPZ reads, 0 np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv100/freeze.json')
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
    req_groups = {'mv84', 'mv91', 'mv93', 'mv94', 'mv96', 'mv97', 'v3_units', 'v3_vectors'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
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


# --- Step 2a: build-funnel (MV-97 hybrid_trained_bge_oof OOF r80 funnel + r75 fallback) ---------------------------

def _select_oof_funnel_by_scores(
    scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    primary_recall: float = PART_A_PRIMARY_RECALL_TARGET,
    fallback_recall: float = PART_A_FALLBACK_RECALL_TARGET,
    funnel_max_items: int = PART_A_FUNNEL_MAX_ITEMS,
) -> tuple[list[bool], list[float], float, bool]:
    """Select strictly OOF per-fold thresholds tau_k on fold != k targeting primary_recall (fallback if > cap)."""
    def _run_target(target_r: float) -> tuple[list[bool], list[float]]:
        taus: list[float] = []
        mask = np.zeros(len(scores), dtype=bool)
        for k in range(n_folds):
            tr = folds != k
            va = folds == k
            tau_k = rescue._select_tau_for_recall_safe(scores[tr], y[tr], target_recall=target_r)
            taus.append(float(tau_k))
            mask[va] = scores[va] >= tau_k
        return [bool(x) for x in mask], taus

    mask, taus = _run_target(primary_recall)
    if sum(mask) > funnel_max_items:
        mask, taus = _run_target(fallback_recall)
        return mask, taus, float(fallback_recall), True
    return mask, taus, float(primary_recall), False


def _check_metric_parity_pairs(
    checks: list[tuple[str, dict, dict]],
    metric_keys: tuple[str, ...],
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    max_diff = 0.0
    checked = 0
    for label, cur_m, ref_m in checks:
        for mk in metric_keys:
            a_val = cur_m[mk]['figure']
            b_val = ref_m[mk]['figure']
            if a_val is None and b_val is None:
                checked += 1
                continue
            if not g05._is_finite_num(a_val) or not g05._is_finite_num(b_val):
                raise SystemExit(f'refused: {label} parity non-finite mismatch on {mk}: {a_val!r} vs {b_val!r}')
            d = abs(float(a_val) - float(b_val))
            max_diff = max(max_diff, d)
            checked += 1
            if d > atol:
                raise SystemExit(f'refused: {label} parity failed on {mk}: {a_val} vs {b_val} (diff={d} > {atol})')
    return {'ok': True, 'checked_fields': checked, 'max_abs_diff': max_diff, 'atol': atol}


def build_funnel(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    funnel_max_items: int = PART_A_FUNNEL_MAX_ITEMS,
    check_parity: bool = True,
) -> dict:
    """Step 2a: Build OOF r80 funnel on MV-97 hybrid_trained_bge_oof (r75 fallback) & copy verbatim MV-94 Part B."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    mv94_dir = Path(mv94_dir)
    mv97_dir = Path(mv97_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest94 = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    pa_meta94 = manifest94['part_a']['all_items_meta']
    mv94_funnel_by_id = {it['item_id']: it for it in manifest94['part_a']['funnel_items']}

    plan = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    role_classes = pd._extract_role_classes(plan, 'mv84')
    mark_names = pd._extract_mark_names(plan, 'mv84')
    records, all_docs, fold_of_doc = rescue._load_mv84_aligned_records_with_p_role_max(
        mv84_dir, units_path, vectors_dir, role_classes, mark_names,
    )
    sec_texts = slow._load_section_texts(mv84_dir)
    a_all = slow._build_part_a_records(
        records, sec_texts, fold_of_doc=fold_of_doc,
        perturb_seed=PART_A_PERTURB_SEED, insert_seed=PART_A_INSERT_SEED,
    )

    # Verify 1-to-1 identity between reconstructed a_all, mv94 funnel_manifest, and mv97 oof_predictions.npz
    with np.load(mv97_dir / 'oof_predictions.npz', allow_pickle=False) as npz:
        pred_ids = [str(x) for x in npz['item_ids'].tolist()]
        pred_logits = np.asarray(npz['logits'], dtype=np.float64)
        pred_y = np.asarray(npz['y'], dtype=np.int8)
        pred_folds = np.asarray(npz['folds'], dtype=np.int64)
        pred_bge = np.asarray(npz['bge_centred_loo'], dtype=np.float64)

    all_ids = [str(it['item_id']) for it in a_all]
    meta94_ids = [str(m['item_id']) for m in pa_meta94]
    if all_ids != meta94_ids or pred_ids != meta94_ids:
        raise SystemExit('refused: item_ids mismatch across reconstructed Part A, mv94 funnel_manifest, and mv97 npz')
    if all_docs != list(manifest94['all_docs']):
        raise SystemExit('refused: all_docs mismatch vs mv94 funnel_manifest')

    bge = np.asarray([float(it['bge_centred_loo']) for it in a_all], dtype=np.float64)
    bge94 = np.asarray([float(m['bge_centred_loo']) for m in pa_meta94], dtype=np.float64)
    y_a = np.asarray([int(it['y']) for it in a_all], dtype=np.int8)
    folds_a = np.asarray([int(it['fold']) for it in a_all], dtype=np.int64)
    docs_a = [it['doc'] for it in a_all]

    if not np.array_equal(pred_y, y_a) or not np.array_equal(pred_folds, folds_a):
        raise SystemExit('refused: mv97 oof_predictions.npz y/folds mismatch')
    if float(np.max(np.abs(pred_bge - bge))) > PARITY_ATOL or float(np.max(np.abs(bge94 - bge))) > PARITY_ATOL:
        raise SystemExit('refused: bge_centred_loo mismatch across mv84/mv94/mv97')
    if not np.all(np.isfinite(pred_logits)):
        raise SystemExit('refused: non-finite logits in mv97 oof_predictions.npz')

    hybrid_oof, hybrid_folds = mv97._fit_hybrid_oof(bge, pred_logits, y_a, folds_a, n_folds=N_FOLDS)

    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    if check_parity:
        bge_m = rescue.evaluate_oof_operational_metrics_safe(
            bge, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED_A,
        )
        tr_m = rescue.evaluate_oof_operational_metrics_safe(
            pred_logits, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED_A,
        )
        hy_m = rescue.evaluate_oof_operational_metrics_safe(
            hybrid_oof, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=10, bootstrap_seed=BOOT_SEED_A,
        )
        mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
        mv94_ref = mtm._load_json(mv94_dir / 'results.json', 'mv94/results.json')
        mv97_ref = mtm._load_json(mv97_dir / 'results.json', 'mv97/results.json')
        build_parity = _check_metric_parity_pairs(
            [
                ('mv91.bge_centred_loo', bge_m, mv91_ref['part_a_placement']['task_a1_1to1']['arms']['bge_centred_loo']),
                ('mv94.fast_bge_centred_loo', bge_m, mv94_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
                ('mv97.fast_bge_centred_loo', bge_m, mv97_ref['arms']['fast_bge_centred_loo']),
                ('mv97.trained_modernbert_base', tr_m, mv97_ref['arms']['trained_modernbert_base']),
                ('mv97.hybrid_trained_bge_oof', hy_m, mv97_ref['arms']['hybrid_trained_bge_oof']),
            ],
            metric_keys,
        )
    else:
        build_parity = {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}

    in_funnel, fold_taus, recall_used, fallback_triggered = _select_oof_funnel_by_scores(
        hybrid_oof, y_a, folds_a, n_folds=N_FOLDS, funnel_max_items=funnel_max_items,
    )

    a_funnel_items: list[dict] = []
    n_overlap_mv94 = 0
    for it, keep in zip(a_all, in_funnel):
        if not keep:
            continue
        p_sha = _part_a_prompt_sha256(it)
        in_mv94 = it['item_id'] in mv94_funnel_by_id
        if in_mv94:
            mv94_sha = _part_a_prompt_sha256(mv94_funnel_by_id[it['item_id']])
            if p_sha != mv94_sha:
                raise SystemExit(
                    f'refused: Part A prompt SHA-256 mismatch vs mv94 funnel_manifest on {it["item_id"]}'
                )
            n_overlap_mv94 += 1
        a_funnel_items.append({
            **it,
            'prompt_sha256': p_sha,
            'in_mv94_funnel': in_mv94,
        })

    a_all_meta = [
        {
            'item_id': it['item_id'],
            'doc': it['doc'],
            'fold': int(it['fold']),
            'y': int(it['y']),
            'bge_centred_loo': float(bge[i]),
            'mv97_trained_modernbert_base': float(pred_logits[i]),
            'mv97_hybrid_trained_bge_oof': float(hybrid_oof[i]),
            'true_home_paragraph': int(it['true_home_paragraph']),
            'in_mv94_funnel': bool(pa_meta94[i]['in_funnel']),
            'in_funnel': bool(keep),
        }
        for i, (it, keep) in enumerate(zip(a_all, in_funnel))
    ]

    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'build_parity_check': build_parity,
        'hybrid_oof_folds': hybrid_folds,
        'part_a': {
            'perturb_seed': PART_A_PERTURB_SEED,
            'insert_seed': PART_A_INSERT_SEED,
            'n_total': len(a_all),
            'n_pos': int(np.sum(y_a == 1)),
            'n_neg': int(np.sum(y_a == 0)),
            'n_funnel_candidates': len(a_funnel_items),
            'n_funnel_pos': sum(1 for it in a_funnel_items if it['y'] == 1),
            'n_funnel_neg': sum(1 for it in a_funnel_items if it['y'] == 0),
            'n_overlap_with_mv94_funnel': n_overlap_mv94,
            'n_delta_new_candidates': len(a_funnel_items) - n_overlap_mv94,
            'funnel_recall_target_used': recall_used,
            'fallback_triggered': fallback_triggered,
            'fold_taus': [rescue._json_safe_tau(t) for t in fold_taus],
            'all_items_meta': a_all_meta,
            'funnel_items': a_funnel_items,
        },
        'part_b': manifest94['part_b'],
    }
    ood._atomic_json(out / 'funnel_manifest.json', manifest)
    return manifest


# --- Step 2b: Local LLM verifier per model arm (MV-96 Part A reuse + delta Part A + fresh local Part B) ----------

def verify(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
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
    """Step 2b: Reuse pinned MV-96 Part A scores on overlap (fail-closed) and query local LLM on delta A + local B."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    mv94_dir = Path(mv94_dir)
    mv96_dir = Path(mv96_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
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

    manifest = mtm._load_json(out / 'funnel_manifest.json', 'mv100/funnel_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: funnel_manifest.json freeze_sha256 mismatch')
    manifest94 = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    mv94_prompt_hashes = {
        it['item_id']: _part_a_prompt_sha256(it)
        for it in manifest94['part_a']['funnel_items']
    }

    mv96_pa_rows = ood._read_jsonl(mv96_dir / f'part_a_{model_arm}.jsonl', f'mv96/part_a_{model_arm}.jsonl')
    mv96_ok_by_id: dict[str, dict] = {}
    for row in mv96_pa_rows:
        if row.get('status') == 'ok' and isinstance(row.get('parsed'), dict):
            mv96_ok_by_id[row['item_id']] = row

    pa_journal = out / f'part_a_{model_arm}.jsonl'
    pb_journal = out / f'part_b_{model_arm}.jsonl'

    def _done_ids(path: Path) -> set[str]:
        if not path.is_file():
            return set()
        return {row['item_id'] for row in ood._read_jsonl(path, path.name) if row.get('status') == 'ok'}

    done_a = _done_ids(pa_journal)
    done_b = _done_ids(pb_journal)

    a_items = manifest['part_a']['funnel_items']
    b_by_id = {it['item_id']: it for it in manifest['part_b']['b1_items'] + manifest['part_b']['b2_items']}
    b_items = [b_by_id[iid] for iid in manifest['part_b']['query_order']]

    # Partition Part A funnel items into MV-96 reusable overlaps (fail-closed) vs delta fresh queries
    reusable_entries_to_write: list[dict] = []
    reused_total = 0
    delta_a_items: list[dict] = []
    for it in a_items:
        iid = it['item_id']
        if iid in mv94_prompt_hashes:
            cur_sha = _part_a_prompt_sha256(it)
            if cur_sha != mv94_prompt_hashes[iid]:
                raise SystemExit(f'refused: Part A prompt SHA-256 mismatch vs mv94 on {iid}')
            mv96_row = mv96_ok_by_id.get(iid)
            if mv96_row is None:
                raise SystemExit(f'refused: MV-96 Part A entry missing or non-ok for overlapping item {iid}')
            validated_mv96 = slow.validate_part_a_response(mv96_row['parsed'], int(it['n_paragraphs']))
            if validated_mv96 is None:
                raise SystemExit(f'refused: MV-96 Part A parsed response invalid for overlapping item {iid}')
            reused_total += 1
            if iid not in done_a:
                reusable_entries_to_write.append({
                    'item_id': iid,
                    'part': 'A',
                    'model_arm': model_arm,
                    'status': 'ok',
                    'reused_from_mv96': True,
                    'prompt_sha256': cur_sha,
                    'parsed': validated_mv96,
                    'attempts': 0,
                    'schema_fallback': False,
                    'parse_repaired': False,
                    'finish_reason': 'reused_mv96',
                    'error': None,
                    'model': mv96_row.get('model') or resolved_model,
                    'lease_id': lease_id,
                    'prompt_chars': mv96_row.get('prompt_chars'),
                    'latency_s': 0.0,
                })
        else:
            delta_a_items.append(it)

    if reusable_entries_to_write:
        with pa_journal.open('a', encoding='utf-8') as jfa:
            for entry in reusable_entries_to_write:
                jfa.write(json.dumps(entry, ensure_ascii=False) + '\n')
                jfa.flush()
                done_a.add(entry['item_id'])

    pending_a = [it for it in delta_a_items if it['item_id'] not in done_a]
    pending_b = [it for it in b_items if it['item_id'] not in done_b]
    skipped_resume = (len(delta_a_items) - len(pending_a)) + (len(b_items) - len(pending_b))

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

    def _query_one(part: str, item: dict) -> tuple[dict | None, dict]:
        if part == 'A':
            sys_p = slow.PART_A_SYSTEM_PROMPT
            usr_p = slow.format_part_a_prompt(item)
            schema = slow.PART_A_JSON_SCHEMA
            n_paras = int(item['n_paragraphs'])
        else:
            sys_p = PART_B_LOCAL_SYSTEM_PROMPT
            usr_p = format_part_b_local_prompt(item)
            schema = PART_B_LOCAL_JSON_SCHEMA
            n_paras = 0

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
                json_schema=schema,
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
            validated = (
                slow.validate_part_a_response(obj, n_paras)
                if part == 'A'
                else validate_part_b_local_response(obj)
            ) if obj is not None else None
            if validated is not None:
                return validated, {
                    'item_id': item['item_id'],
                    'part': part,
                    'model_arm': model_arm,
                    'status': 'ok',
                    'reused_from_mv96': False,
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
            'part': part,
            'model_arm': model_arm,
            'status': 'error',
            'reused_from_mv96': False,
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

    # 3-item synthetic smoke before any live corpus prompt
    if pending_a or pending_b:
        for s_part, s_item in _synthetic_smoke_items():
            parsed, meta = _query_one(s_part, s_item)
            if parsed is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic smoke item {s_item["item_id"]} failed for {model_arm} ({meta["error"]})'
                )

    with pa_journal.open('a', encoding='utf-8') as jfa:
        for it in pending_a:
            parsed, entry = _query_one('A', it)
            if parsed is not None:
                counters['items_ok'] += 1
            else:
                counters['items_failed'] += 1
            jfa.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jfa.flush()

    with pb_journal.open('a', encoding='utf-8') as jfb:
        for it in pending_b:
            parsed, entry = _query_one('B', it)
            if parsed is not None:
                counters['items_ok'] += 1
            else:
                counters['items_failed'] += 1
            jfb.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jfb.flush()

    summary = {
        'row': ROW,
        'gate': GATE,
        'model_arm': model_arm,
        'model': resolved_model,
        'max_tokens': arm_max_tokens,
        'lease_id': lease_id,
        'smoke_ok': smoke_ok,
        'total_funnel_items': len(a_items),
        'reused_from_mv96_count': reused_total,
        'fresh_queried_count': len(delta_a_items),
        'fresh_queried_this_run': len(pending_a),
        'part_b_total_items': len(b_items),
        'part_b_queried_this_run': len(pending_b),
        **counters,
    }
    ood._atomic_json(out / f'verify_summary_{model_arm}.json', summary)
    return summary


# --- Step 2c: Offline evaluation, multi-feature OOF logistic, parity, bootstrap & 3-axis verdicts -----------------

def _fit_multi_feature_oof_logistic(
    features: list[np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    lam: float = TWO_LAYER_LOGISTIC_LAMBDA,
) -> tuple[np.ndarray, dict[str, dict]]:
    """Strictly OOF k-feature Newton-IRLS L2 logistic (standardized strictly on fold != k, lam=1.0, gtol=1e-12)."""
    X = np.column_stack([np.asarray(f, dtype=np.float64) for f in features])
    yv = np.asarray(y, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    oof_probs = np.zeros(len(X), dtype=np.float64)
    fold_info: dict[str, dict] = {}
    lam_vec = np.full(X.shape[1], float(lam), dtype=np.float64)

    for k in range(n_folds):
        tr = f_arr != k
        va = f_arr == k
        X_tr = X[tr]
        y_tr = yv[tr]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0, ddof=0)
        sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
        X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
        model = g05.fit_logistic_l2(
            X_tr_s, y_tr, lam=lam_vec, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto',
        )
        if not model['converged'] or float(model['grad_norm']) > LOGISTIC_GTOL:
            raise SystemExit(
                f'refused: OOF logistic did not converge on fold {k} (grad_norm={model["grad_norm"]})'
            )
        if np.any(va):
            X_va_s = (X[va] - mu[None, :]) / sd[None, :]
            oof_probs[va] = g05._sigmoid(g05.predict_logistic_l2(model, X_va_s))
        fold_info[str(k)] = {
            'converged': bool(model['converged']),
            'grad_norm': float(model['grad_norm']),
            'intercept': float(model['b']),
            'weights': [float(w) for w in model['w']],
            'mu': [float(m) for m in mu],
            'sigma': [float(s) for s in sd],
        }
    return oof_probs, fold_info


def _arm_ablation_verified(arm_b: dict) -> bool:
    b2 = arm_b['b2_ablation']
    d_flag_lo = b2['delta_flag_rate']['ci_lo']
    auc = b2['ablation_roc_auc']['figure']
    auc_lo = b2['ablation_roc_auc']['ci_lo']
    return (
        g05._is_finite_num(d_flag_lo)
        and g05._is_finite_num(auc)
        and g05._is_finite_num(auc_lo)
        and float(d_flag_lo) > 0.0
        and float(auc) >= ABLATION_MIN_ROC_AUC
        and float(auc_lo) > ABLATION_MIN_ROC_AUC_CI_LO
    )


def evaluate_verdicts(part_a: dict, part_b: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-100."""
    arms_a = part_a['arms']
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

    beats_mv96_place = False
    diffs_a = part_a['paired_diffs_vs_mv96_bge_funnel']
    for arm_name in PRIMARY_PLACEMENT_ARMS:
        d = diffs_a[f'{arm_name}_minus_mv96_bge_funnel_2m_qwen']
        d_pr_lo = d['delta_pr_auc']['ci_lo']
        d_r1_lo = d['delta_recall_at_1ff']['ci_lo']
        if (
            g05._is_finite_num(d_pr_lo)
            and g05._is_finite_num(d_r1_lo)
            and float(d_pr_lo) > 0.0
            and float(d_r1_lo) > 0.0
        ):
            beats_mv96_place = True
            break

    if clears_g05:
        v_place = 'rescues_placement_to_g05_bar'
    elif beats_mv96_place:
        v_place = 'beats_mv96_bge_funnel_below_g05_bar'
    else:
        v_place = 'no_gain_over_mv96_bge_funnel'

    arms_b = part_b['arms']
    diffs_b = part_b['paired_diffs_vs_generic']
    verified_b_arms = [arm for arm in PRIMARY_PART_B_ARMS if _arm_ablation_verified(arms_b[arm])]
    improves_ablation = any(
        all(
            g05._is_finite_num(diffs_b[f'{arm}_minus_{base}']['delta_ablation_roc_auc']['ci_lo'])
            and float(diffs_b[f'{arm}_minus_{base}']['delta_ablation_roc_auc']['ci_lo']) > 0.0
            for base in PART_B_GENERIC_BASELINES
        )
        for arm in PRIMARY_PART_B_ARMS
    )

    if verified_b_arms:
        v_ablation = 'ablation_signal_verified'
    elif improves_ablation:
        v_ablation = 'ablation_improved_below_bar'
    else:
        v_ablation = 'ablation_signal_weak_or_null'

    bin_rescued = any(
        g05._is_finite_num(arms_b[arm]['b1_unperturbed']['unsupported_binary']['flags_per_doc']['mean'])
        and float(arms_b[arm]['b1_unperturbed']['unsupported_binary']['flags_per_doc']['mean'])
        <= UNSUPPORTED_MAX_FLAGS_PER_DOC
        for arm in verified_b_arms
    )
    sev4_rescued = any(
        g05._is_finite_num(arms_b[arm]['b1_unperturbed']['severity_ge_4']['flags_per_doc']['mean'])
        and float(arms_b[arm]['b1_unperturbed']['severity_ge_4']['flags_per_doc']['mean'])
        <= UNSUPPORTED_MAX_FLAGS_PER_DOC
        for arm in verified_b_arms
    )
    if bin_rescued:
        v_unsup = 'reduces_unsupported_to_actionable_bar'
    elif sev4_rescued:
        v_unsup = 'severity_gating_reduces_to_actionable_bar'
    else:
        v_unsup = 'unsupported_unrescued_or_insensitive'

    return {
        'mv97_funnel_placement_verdict': v_place,
        'local_grounding_ablation_verdict': v_ablation,
        'local_grounding_unsupported_verdict': v_unsup,
    }


def _extract_part_a_scores_and_hits(
    pa_all_meta: list[dict],
    jmap: dict[str, dict],
    *,
    funnel_key: str,
    label: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    sc = np.zeros(len(pa_all_meta), dtype=np.float64)
    bn = np.zeros(len(pa_all_meta), dtype=np.int8)
    det_pos_total = 0
    det_pos_hits = 0
    funnel_pos_total = 0
    funnel_pos_hits = 0
    for i, m in enumerate(pa_all_meta):
        if m[funnel_key]:
            iid = m['item_id']
            if iid not in jmap:
                raise SystemExit(f'refused: missing Part A ok entry for {label} on {iid}')
            parsed = jmap[iid]
            sc[i] = float(parsed['score']) / 5.0
            bn[i] = 1 if parsed['misplaced'] else 0
            if m['y'] == 1:
                funnel_pos_total += 1
                hit = parsed['better_paragraph'] == m['true_home_paragraph']
                if hit:
                    funnel_pos_hits += 1
                if parsed['misplaced']:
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
    return sc, bn, hit_rate


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv96_dir: Path = MV96_DIR,
    mv97_dir: Path = MV97_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2c: Offline evaluation with MV-91/94/96/97 parity checks, OOF logistic, bootstrap & 3-axis verdicts."""
    out = Path(out)
    mv94_dir = Path(mv94_dir)
    mv96_dir = Path(mv96_dir)
    mv97_dir = Path(mv97_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv94_dir=mv94_dir,
        mv96_dir=mv96_dir,
        mv97_dir=mv97_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest = mtm._load_json(out / 'funnel_manifest.json', 'mv100/funnel_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: funnel_manifest.json freeze_sha256 mismatch')

    all_docs: list[str] = list(manifest['all_docs'])
    fold_of_doc: dict[str, int] = {k: int(v) for k, v in manifest['fold_of_doc'].items()}
    pa_all_meta = manifest['part_a']['all_items_meta']

    bge = np.asarray([float(m['bge_centred_loo']) for m in pa_all_meta], dtype=np.float64)
    trained_mb = np.asarray([float(m['mv97_trained_modernbert_base']) for m in pa_all_meta], dtype=np.float64)
    hybrid_oof = np.asarray([float(m['mv97_hybrid_trained_bge_oof']) for m in pa_all_meta], dtype=np.float64)
    y_a = np.asarray([int(m['y']) for m in pa_all_meta], dtype=np.int8)
    folds_a = np.asarray([int(m['fold']) for m in pa_all_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_all_meta]

    mv96_tiebreak = SLOW_TIEBREAK_EPS * g05._sigmoid(bge)
    mv100_tiebreak = SLOW_TIEBREAK_EPS * hybrid_oof

    # Load Part A journals (MV-96 BGE funnel + MV-100 MV-97 funnel)
    j_mv96_a_q4 = mv96._load_ok_journal(mv96_dir / 'part_a_qwen4_35b.jsonl', 'mv96/part_a_qwen4_35b.jsonl')
    j_mv96_a_q38 = mv96._load_ok_journal(mv96_dir / 'part_a_qwen38_27b.jsonl', 'mv96/part_a_qwen38_27b.jsonl')
    j_mv100_a_q4 = mv96._load_ok_journal(out / 'part_a_qwen4_35b.jsonl', 'mv100/part_a_qwen4_35b.jsonl')
    j_mv100_a_q38 = mv96._load_ok_journal(out / 'part_a_qwen38_27b.jsonl', 'mv100/part_a_qwen38_27b.jsonl')

    raw_mv96_q4, bin_mv96_q4, hit_mv96_q4 = _extract_part_a_scores_and_hits(
        pa_all_meta, j_mv96_a_q4, funnel_key='in_mv94_funnel', label='mv96_qwen4_35b',
    )
    raw_mv96_q38, bin_mv96_q38, hit_mv96_q38 = _extract_part_a_scores_and_hits(
        pa_all_meta, j_mv96_a_q38, funnel_key='in_mv94_funnel', label='mv96_qwen38_27b',
    )
    raw_mv100_q4, bin_mv100_q4, hit_mv100_q4 = _extract_part_a_scores_and_hits(
        pa_all_meta, j_mv100_a_q4, funnel_key='in_funnel', label='mv100_qwen4_35b',
    )
    raw_mv100_q38, bin_mv100_q38, hit_mv100_q38 = _extract_part_a_scores_and_hits(
        pa_all_meta, j_mv100_a_q38, funnel_key='in_funnel', label='mv100_qwen38_27b',
    )

    raw_mv96_2m = 0.5 * (raw_mv96_q4 + raw_mv96_q38)
    raw_mv100_2m = 0.5 * (raw_mv100_q4 + raw_mv100_q38)

    oof_q4, folds_q4 = _fit_multi_feature_oof_logistic([bge, trained_mb, raw_mv100_q4], y_a, folds_a)
    oof_q38, folds_q38 = _fit_multi_feature_oof_logistic([bge, trained_mb, raw_mv100_q38], y_a, folds_a)
    oof_2m, folds_2m = _fit_multi_feature_oof_logistic([bge, trained_mb, raw_mv100_q4, raw_mv100_q38], y_a, folds_a)

    arm_scores_a = {
        'fast_bge_centred_loo': bge,
        'mv97_trained_modernbert_base': trained_mb,
        'mv97_hybrid_trained_bge_oof': hybrid_oof,
        'mv96_bge_funnel_qwen4': raw_mv96_q4 + mv96_tiebreak,
        'mv96_bge_funnel_qwen38': raw_mv96_q38 + mv96_tiebreak,
        'mv96_bge_funnel_2m_qwen': raw_mv96_2m + mv96_tiebreak,
        'mv100_mv97_funnel_qwen4': raw_mv100_q4 + mv100_tiebreak,
        'mv100_mv97_funnel_qwen38': raw_mv100_q38 + mv100_tiebreak,
        'mv100_mv97_funnel_2m_qwen': raw_mv100_2m + mv100_tiebreak,
        'two_layer_mv97_qwen4_oof': oof_q4,
        'two_layer_mv97_qwen38_oof': oof_q38,
        'two_layer_mv97_qwen2m_oof': oof_2m,
    }
    arms_a = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_A,
        )
        for name, sc in arm_scores_a.items()
    }

    paired_diffs_vs_mv96_a = {
        f'{name}_minus_mv96_bge_funnel_2m_qwen': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['mv96_bge_funnel_2m_qwen'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_A,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }
    for cand_name, ref_name in (
        ('mv100_mv97_funnel_qwen4', 'mv96_bge_funnel_qwen4'),
        ('mv100_mv97_funnel_qwen38', 'mv96_bge_funnel_qwen38'),
    ):
        paired_diffs_vs_mv96_a[f'{cand_name}_minus_{ref_name}'] = rescue.paired_operational_diff_bootstrap(
            arm_scores_a[cand_name], arm_scores_a[ref_name], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_A,
        )

    paired_diffs_vs_hybrid_a = {
        f'{name}_minus_mv97_hybrid_trained_bge_oof': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], hybrid_oof, y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_A,
        )
        for name in PRIMARY_PLACEMENT_ARMS
    }

    binary_ops_a = {
        label: slow._evaluate_binary_op_point(
            bn_vec, y_a, docs_a, all_docs, draws=bootstrap_draws, seed=BOOT_SEED_A + 50 + idx * 10,
        )
        for idx, (label, bn_vec) in enumerate((
            ('mv96_qwen4_35b', bin_mv96_q4),
            ('mv96_qwen38_27b', bin_mv96_q38),
            ('mv100_qwen4_35b', bin_mv100_q4),
            ('mv100_qwen38_27b', bin_mv100_q38),
        ))
    }

    part_a_res = {
        'funnel_summary': {
            'n_total': manifest['part_a']['n_total'],
            'n_pos': manifest['part_a']['n_pos'],
            'n_neg': manifest['part_a']['n_neg'],
            'n_funnel_candidates': manifest['part_a']['n_funnel_candidates'],
            'n_funnel_pos': manifest['part_a']['n_funnel_pos'],
            'n_funnel_neg': manifest['part_a']['n_funnel_neg'],
            'n_overlap_with_mv94_funnel': manifest['part_a']['n_overlap_with_mv94_funnel'],
            'n_delta_new_candidates': manifest['part_a']['n_delta_new_candidates'],
            'funnel_recall_target_used': manifest['part_a']['funnel_recall_target_used'],
            'fallback_triggered': manifest['part_a']['fallback_triggered'],
        },
        'arms': arms_a,
        'paired_diffs_vs_mv96_bge_funnel': paired_diffs_vs_mv96_a,
        'paired_diffs_vs_mv97_hybrid': paired_diffs_vs_hybrid_a,
        'binary_misplaced_operating_points': binary_ops_a,
        'two_layer_oof_folds': {
            'two_layer_mv97_qwen4_oof': folds_q4,
            'two_layer_mv97_qwen38_oof': folds_q38,
            'two_layer_mv97_qwen2m_oof': folds_2m,
        },
        'target_paragraph_hit_rate': {
            'mv96_qwen4_35b': hit_mv96_q4,
            'mv96_qwen38_27b': hit_mv96_q38,
            'mv100_qwen4_35b': hit_mv100_q4,
            'mv100_qwen38_27b': hit_mv100_q38,
        },
    }

    # Part B evaluation (baselines + new local-grounding arms + 2m mean)
    pb_by_arm = {
        'mv94_gemma_26b': mv96._load_ok_journal(mv94_dir / 'part_b_journal.jsonl', 'mv94/part_b_journal.jsonl'),
        'mv96_generic_qwen4_35b': mv96._load_ok_journal(mv96_dir / 'part_b_qwen4_35b.jsonl', 'mv96/part_b_qwen4_35b.jsonl'),
        'mv96_generic_qwen38_27b': mv96._load_ok_journal(mv96_dir / 'part_b_qwen38_27b.jsonl', 'mv96/part_b_qwen38_27b.jsonl'),
        'grounded_qwen4_35b': mv96._load_ok_journal(out / 'part_b_qwen4_35b.jsonl', 'mv100/part_b_qwen4_35b.jsonl'),
        'grounded_qwen38_27b': mv96._load_ok_journal(out / 'part_b_qwen38_27b.jsonl', 'mv100/part_b_qwen38_27b.jsonl'),
    }
    b1_items = manifest['part_b']['b1_items']
    b2_items = manifest['part_b']['b2_items']
    all_b_ids = [it['item_id'] for it in b1_items + b2_items]
    for arm_name, jmap in pb_by_arm.items():
        missing = [iid for iid in all_b_ids if iid not in jmap]
        if missing:
            raise SystemExit(f'refused: {len(missing)} Part B items missing ok entries for {arm_name}')

    b1_docs = [it['doc'] for it in b1_items]
    pairs: dict[str, dict[str, dict]] = {}
    for it in b2_items:
        pairs.setdefault(it['pair_id'], {})[it['condition']] = it
    pair_ids = sorted(pairs)
    pair_docs = [pairs[pid]['intact']['doc'] for pid in pair_ids]
    b2_y = np.asarray([0] * len(pair_ids) + [1] * len(pair_ids), dtype=np.int8)
    b2_docs = pair_docs + pair_docs

    b1_bin_m: dict[str, np.ndarray] = {}
    b1_sev_m: dict[str, np.ndarray] = {}
    b2_intact_m: dict[str, np.ndarray] = {}
    b2_abl_m: dict[str, np.ndarray] = {}
    b2_intact_sev_m: dict[str, np.ndarray] = {}
    b2_abl_sev_m: dict[str, np.ndarray] = {}
    b2_scores_m: dict[str, np.ndarray] = {}
    arms_b: dict[str, dict] = {}
    local_grounding_telemetry: dict[str, dict] = {}

    for arm_name, jmap in pb_by_arm.items():
        b1_bin_m[arm_name] = np.asarray(
            [1 if jmap[it['item_id']]['unsupported'] else 0 for it in b1_items], dtype=np.int8,
        )
        b1_sev_m[arm_name] = np.asarray(
            [float(jmap[it['item_id']]['severity']) for it in b1_items], dtype=np.float64,
        )
        b1_reasons = dict(sorted(Counter(jmap[it['item_id']]['reason_code'] for it in b1_items).items()))
        b2_intact_m[arm_name] = np.asarray(
            [1.0 if jmap[pairs[pid]['intact']['item_id']]['unsupported'] else 0.0 for pid in pair_ids],
            dtype=np.float64,
        )
        b2_abl_m[arm_name] = np.asarray(
            [1.0 if jmap[pairs[pid]['ablated']['item_id']]['unsupported'] else 0.0 for pid in pair_ids],
            dtype=np.float64,
        )
        b2_intact_sev_m[arm_name] = np.asarray(
            [float(jmap[pairs[pid]['intact']['item_id']]['severity']) for pid in pair_ids],
            dtype=np.float64,
        )
        b2_abl_sev_m[arm_name] = np.asarray(
            [float(jmap[pairs[pid]['ablated']['item_id']]['severity']) for pid in pair_ids],
            dtype=np.float64,
        )
        b2_scores_m[arm_name] = np.concatenate(
            [b2_intact_sev_m[arm_name] / 5.0, b2_abl_sev_m[arm_name] / 5.0],
        )
        arms_b[arm_name] = mv96._eval_part_b_arm(
            b1_bin=b1_bin_m[arm_name],
            b1_sev4=(b1_sev_m[arm_name] >= 4.0).astype(np.int8),
            b1_sev5=(b1_sev_m[arm_name] >= 5.0).astype(np.int8),
            b1_docs=b1_docs,
            b1_reasons=b1_reasons,
            intact_flag=b2_intact_m[arm_name],
            ablated_flag=b2_abl_m[arm_name],
            b2_scores=b2_scores_m[arm_name],
            b2_y=b2_y,
            pair_docs=pair_docs,
            all_docs=all_docs,
            draws=bootstrap_draws,
            seed=BOOT_SEED_B,
        )
        if arm_name.startswith('grounded_'):
            def _tele(items_subset: list[dict]) -> dict:
                n = max(1, len(items_subset))
                return {
                    'n': len(items_subset),
                    'has_empirical_claim_rate': sum(1 for it in items_subset if jmap[it['item_id']]['has_empirical_claim']) / n,
                    'local_evidence_present_rate': sum(1 for it in items_subset if jmap[it['item_id']]['local_evidence_present']) / n,
                    'mean_evidence_count': sum(float(jmap[it['item_id']]['evidence_count']) for it in items_subset) / n,
                }
            local_grounding_telemetry[arm_name] = {
                'b1_unperturbed': _tele(b1_items),
                'b2_intact': _tele([pairs[pid]['intact'] for pid in pair_ids]),
                'b2_ablated': _tele([pairs[pid]['ablated'] for pid in pair_ids]),
            }

    # 2-model local-grounding mean arm: grounded_2m_qwen
    # Pre-registered binary rule: (both unsupported == true) OR (mean_severity >= 3.0)
    b1_sev_2m = 0.5 * (b1_sev_m['grounded_qwen4_35b'] + b1_sev_m['grounded_qwen38_27b'])
    b1_both_2m = ((b1_bin_m['grounded_qwen4_35b'] == 1) & (b1_bin_m['grounded_qwen38_27b'] == 1))
    b1_either_2m = ((b1_bin_m['grounded_qwen4_35b'] == 1) | (b1_bin_m['grounded_qwen38_27b'] == 1))
    b1_bin_2m = (b1_both_2m | (b1_sev_2m >= 3.0)).astype(np.int8)

    b2_int_sev_2m = 0.5 * (b2_intact_sev_m['grounded_qwen4_35b'] + b2_intact_sev_m['grounded_qwen38_27b'])
    b2_abl_sev_2m = 0.5 * (b2_abl_sev_m['grounded_qwen4_35b'] + b2_abl_sev_m['grounded_qwen38_27b'])
    b2_int_both = (b2_intact_m['grounded_qwen4_35b'] + b2_intact_m['grounded_qwen38_27b']) >= 2.0
    b2_abl_both = (b2_abl_m['grounded_qwen4_35b'] + b2_abl_m['grounded_qwen38_27b']) >= 2.0
    b2_int_2m = (b2_int_both | (b2_int_sev_2m >= 3.0)).astype(np.float64)
    b2_abl_2m = (b2_abl_both | (b2_abl_sev_2m >= 3.0)).astype(np.float64)
    b2_sc_2m = 0.5 * (b2_scores_m['grounded_qwen4_35b'] + b2_scores_m['grounded_qwen38_27b'])

    b2_intact_m['grounded_2m_qwen'] = b2_int_2m
    b2_abl_m['grounded_2m_qwen'] = b2_abl_2m
    b2_scores_m['grounded_2m_qwen'] = b2_sc_2m
    arms_b['grounded_2m_qwen'] = mv96._eval_part_b_arm(
        b1_bin=b1_bin_2m,
        b1_sev4=(b1_sev_2m >= 4.0).astype(np.int8),
        b1_sev5=(b1_sev_2m >= 5.0).astype(np.int8),
        b1_docs=b1_docs,
        b1_reasons=None,
        intact_flag=b2_int_2m,
        ablated_flag=b2_abl_2m,
        b2_scores=b2_sc_2m,
        b2_y=b2_y,
        pair_docs=pair_docs,
        all_docs=all_docs,
        draws=bootstrap_draws,
        seed=BOOT_SEED_B,
    )
    grounded_2m_diagnostics = {
        'b1_unanimous_flags_per_doc_mean': float(np.sum(b1_both_2m)) / max(1.0, float(len(all_docs))),
        'b1_union_flags_per_doc_mean': float(np.sum(b1_either_2m)) / max(1.0, float(len(all_docs))),
        'b2_unanimous_intact_rate': float(np.mean(b2_int_both)) if len(pair_ids) else 0.0,
        'b2_unanimous_ablated_rate': float(np.mean(b2_abl_both)) if len(pair_ids) else 0.0,
        'b2_union_intact_rate': float(np.mean((b2_intact_m['grounded_qwen4_35b'] + b2_intact_m['grounded_qwen38_27b']) >= 1.0)) if len(pair_ids) else 0.0,
        'b2_union_ablated_rate': float(np.mean((b2_abl_m['grounded_qwen4_35b'] + b2_abl_m['grounded_qwen38_27b']) >= 1.0)) if len(pair_ids) else 0.0,
    }

    # Paired Part B deltas vs generic baselines (mv94_gemma_26b, mv96_generic_qwen4_35b, mv96_generic_qwen38_27b)
    paired_diffs_vs_generic_b: dict[str, dict] = {}
    for cand_arm in PRIMARY_PART_B_ARMS:
        cand_sc = b2_scores_m[cand_arm]
        cand_delta = b2_abl_m[cand_arm] - b2_intact_m[cand_arm]
        for base_arm in ('mv94_gemma_26b', 'mv96_generic_qwen4_35b', 'mv96_generic_qwen38_27b'):
            base_sc = b2_scores_m[base_arm]
            base_delta = b2_abl_m[base_arm] - b2_intact_m[base_arm]

            def _delta_auc(w: np.ndarray, a_sc=cand_sc, b_sc=base_sc) -> float | None:
                va = g05.compute_roc_auc(a_sc, b2_y, weights=w)
                vb = g05.compute_roc_auc(b_sc, b2_y, weights=w)
                if va is None or vb is None or not (math.isfinite(va) and math.isfinite(vb)):
                    return None
                return float(va - vb)

            def _delta_dflag(w: np.ndarray, a_d=cand_delta, b_d=base_delta) -> float | None:
                tot = float(np.sum(w))
                return float(np.sum(w * (a_d - b_d))) / tot if tot > 0.0 else None

            paired_diffs_vs_generic_b[f'{cand_arm}_minus_{base_arm}'] = {
                'delta_ablation_roc_auc': slow._cluster_boot_stat(
                    b2_docs, all_docs, _delta_auc, draws=bootstrap_draws, seed=BOOT_SEED_B + 80,
                ),
                'delta_b2_delta_flag_rate': slow._cluster_boot_stat(
                    pair_docs, all_docs, _delta_dflag, draws=bootstrap_draws, seed=BOOT_SEED_B + 81,
                ),
            }

    # Fail-closed <= 1e-12 parity check across MV-91, MV-94, MV-96, MV-97
    if check_parity:
        metric_keys = (
            'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
            'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
        )
        mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
        mv94_ref = mtm._load_json(mv94_dir / 'results.json', 'mv94/results.json')
        mv96_ref = mtm._load_json(mv96_dir / 'results.json', 'mv96/results.json')
        mv97_ref = mtm._load_json(mv97_dir / 'results.json', 'mv97/results.json')

        p_a = _check_metric_parity_pairs(
            [
                ('mv91.bge_centred_loo', arms_a['fast_bge_centred_loo'], mv91_ref['part_a_placement']['task_a1_1to1']['arms']['bge_centred_loo']),
                ('mv94.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv94_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
                ('mv96.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv96_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
                ('mv97.fast_bge_centred_loo', arms_a['fast_bge_centred_loo'], mv97_ref['arms']['fast_bge_centred_loo']),
                ('mv97.trained_modernbert_base', arms_a['mv97_trained_modernbert_base'], mv97_ref['arms']['trained_modernbert_base']),
                ('mv97.hybrid_trained_bge_oof', arms_a['mv97_hybrid_trained_bge_oof'], mv97_ref['arms']['hybrid_trained_bge_oof']),
                ('mv96.slow_qwen4_35b', arms_a['mv96_bge_funnel_qwen4'], mv96_ref['part_a_placement']['arms']['slow_qwen4_35b']),
                ('mv96.slow_qwen38_27b', arms_a['mv96_bge_funnel_qwen38'], mv96_ref['part_a_placement']['arms']['slow_qwen38_27b']),
            ],
            metric_keys,
        )
        max_diff = p_a['max_abs_diff']
        checked = p_a['checked_fields']

        def _check_scalar(label: str, a_val, b_val) -> None:
            nonlocal max_diff, checked
            if a_val is None and b_val is None:
                checked += 1
                return
            if not g05._is_finite_num(a_val) or not g05._is_finite_num(b_val):
                raise SystemExit(f'refused: parity non-finite mismatch on {label}: {a_val!r} vs {b_val!r}')
            d = abs(float(a_val) - float(b_val))
            max_diff = max(max_diff, d)
            checked += 1
            if d > PARITY_ATOL:
                raise SystemExit(f'refused: parity failed on {label}: {a_val} vs {b_val} (diff={d} > {PARITY_ATOL})')

        for loc_name, ref_block in (
            ('mv94_gemma_26b', mv94_ref['part_b_unsupported']),
            ('mv96_generic_qwen4_35b', mv96_ref['part_b_unsupported']['arms']['qwen4_35b']),
            ('mv96_generic_qwen38_27b', mv96_ref['part_b_unsupported']['arms']['qwen38_27b']),
        ):
            loc = arms_b[loc_name]
            for k in ('unsupported_binary', 'severity_ge_4', 'severity_eq_5'):
                _check_scalar(
                    f'part_b.{loc_name}.b1.{k}.mean',
                    loc['b1_unperturbed'][k]['flags_per_doc']['mean'],
                    ref_block['b1_unperturbed'][k]['flags_per_doc']['mean'],
                )
            for k in (
                'intact_flag_rate', 'ablated_flag_rate', 'delta_flag_rate',
                'paired_flip_rate', 'reverse_flip_rate', 'ablation_roc_auc',
            ):
                _check_scalar(
                    f'part_b.{loc_name}.b2.{k}',
                    loc['b2_ablation'][k]['figure'],
                    ref_block['b2_ablation'][k]['figure'],
                )
        parity = {'ok': True, 'checked_fields': checked, 'max_abs_diff': max_diff, 'atol': PARITY_ATOL}
    else:
        parity = {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}

    part_b_res = {
        'arms': arms_b,
        'paired_diffs_vs_generic': paired_diffs_vs_generic_b,
        'local_grounding_telemetry': local_grounding_telemetry,
        'grounded_2m_qwen_diagnostics': grounded_2m_diagnostics,
    }
    verdicts = evaluate_verdicts(part_a_res, part_b_res)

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
        'part_b_unsupported': part_b_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-100: D-112 MV-97 Trained-Hybrid Funnel & G-07.3 Local-Evidence Grounding Prompt',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv93-results', type=Path, default=MV93_RESULTS_PATH)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv96-dir', type=Path, default=MV96_DIR)
        p.add_argument('--mv97-dir', type=Path, default=MV97_DIR)
        p.add_argument('--units-path', type=Path, default=UNITS_PATH)
        p.add_argument('--vectors-dir', type=Path, default=VECTORS_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'build-funnel', 'verify', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'build-funnel':
            sp.add_argument('--funnel-max-items', type=int, default=PART_A_FUNNEL_MAX_ITEMS)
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
        mv84_dir=args.mv84_dir,
        mv91_results_path=args.mv91_results,
        mv93_results_path=args.mv93_results,
        mv94_dir=args.mv94_dir,
        mv96_dir=args.mv96_dir,
        mv97_dir=args.mv97_dir,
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
        res = build_funnel(**common, funnel_max_items=args.funnel_max_items)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_funnel_candidates': res['part_a']['n_funnel_candidates'],
            'n_overlap_with_mv94_funnel': res['part_a']['n_overlap_with_mv94_funnel'],
            'n_delta_new_candidates': res['part_a']['n_delta_new_candidates'],
            'recall_target_used': res['part_a']['funnel_recall_target_used'],
            'fallback_triggered': res['part_a']['fallback_triggered'],
        }))
    elif args.cmd == 'verify':
        res = verify(args.model_arm, **common, base_url=args.base_url, model=args.model)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'model_arm': res['model_arm'],
            'reused_from_mv96_count': res['reused_from_mv96_count'],
            'fresh_queried_count': res['fresh_queried_count'],
            'total_funnel_items': res['total_funnel_items'],
            'items_ok': res['items_ok'],
            'items_failed': res['items_failed'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
