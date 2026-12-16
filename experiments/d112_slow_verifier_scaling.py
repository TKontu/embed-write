"""MV-96: D-112 Slow-Layer Local LLM Verifier Scaling & Two-Model Ensemble Discovery.

Tests whether stronger local reasoning models (``llm=qwen3.8-27b-hq`` and ``llm=qwen4-35b-a3b-iq4``,
temperature 0.0, $0.00 USD, 100% offline/local under ``gq`` + card-agnostic D-089 unload) or a 2-model
slow-layer ensemble (``qwen3.8-27b-hq + gemma-26b``, plus 3-model diagnostic) operationally rescue MV-94's
two shortfalls (G-05 placement ``precision_at_r50 >= 0.70``, ``recall_at_r50 >= 0.50``,
``unperturbed_ff_per_doc_at_r50 <= 1.0`` and G-07.3 ablation ``ROC-AUC >= 0.65`` with ``ci_lo > 0.55``) on
MV-94's exact pinned ``funnel_manifest.json`` (1,421 Part A funnel items + 374 Part B1 ``C5_high_conf``
paragraphs + 74 Part B2 evidence-ablation pairs (= 148 items) = 1,943 items, zero funnel changes, exact MV-94
``gemma-26b`` parity <= 1e-12, private ``test_half`` completely untouched).

Strictly LLM-built/provisional (D-012, D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108,
D-110, D-112, D-115, I9) — NOT a G-05 or G-07 pass, NOT MV-46's final operator-edited scheme, carries zero
expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 13 pinned upstream
files as raw bytes. They NEVER parse ``funnel_manifest.json``, ``results.json``, or any other upstream JSON,
JSONL, or NPZ/NPY file, NEVER call ``numpy.load``, and send 0 LLM requests ($0.00 USD). Step 1 writes
strictly 1 private file: ``/work/embed-write/output/moves/mv96-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 / G-07 pass::

    python -m experiments.d112_slow_verifier_scaling freeze --out /work/embed-write/output/moves/mv96-r313
    python -m experiments.d112_slow_verifier_scaling verify-freeze --out /work/embed-write/output/moves/mv96-r313
    python -m experiments.d112_slow_verifier_scaling verify --model-arm qwen38_27b --out /work/embed-write/output/moves/mv96-r313
    python -m experiments.d112_slow_verifier_scaling verify --model-arm qwen4_35b --out /work/embed-write/output/moves/mv96-r313
    python -m experiments.d112_slow_verifier_scaling evaluate --out /work/embed-write/output/moves/mv96-r313
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_placement_discovery as pd
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-96'
GATE = 'd112_slow_verifier_scaling'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-slow-verifier-scaling-v1'

MV94_DIR = slow.OUT
MV84_DIR = slow.MV84_DIR
MV91_RESULTS_PATH = slow.MV91_RESULTS_PATH
MV93_RESULTS_PATH = slow.MV93_RESULTS_PATH
OUT = Path('/work/embed-write/output/moves/mv96-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = ('qwen38_27b', 'qwen4_35b')
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'estimate': '120m',
        'max_tokens': 4096,
    },
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'estimate': '90m',
        'max_tokens': 16384,
    },
}

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'part_a_qwen38_27b.jsonl',
    'part_b_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'part_a_qwen4_35b.jsonl',
    'part_b_qwen4_35b.jsonl',
    'verify_summary_qwen4_35b.json',
    'results.json',
)

MV94_PINNED_FILES = (
    'freeze.json',
    'funnel_manifest.json',
    'part_a_journal.jsonl',
    'part_b_journal.jsonl',
    'verify_summary.json',
    'results.json',
)
MV84_PINNED_FILES = (
    'freeze.json',
    'plan.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
    'slice_map.json',
)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv94': {
        'freeze.json': '7e2147df42fcb8ffa5006969a6decdc47b8d79a364dd542bce95c544eba22533',
        'funnel_manifest.json': '94953bc0336696171cd32b240e5ac043a473278147b631063b4ed23d5af413a9',
        'part_a_journal.jsonl': 'f454cce26e0e5457687e1654c84a449186c7522ece038f9047987cadd14eb205',
        'part_b_journal.jsonl': 'b0a951b3506d6fade08559c126912d452733082a6610a724862df99e7b2a9fad',
        'verify_summary.json': 'd2d4e16c53c561f41035cb4e1df50aa8959001f7702b3a2fad01a433871ddcf5',
        'results.json': '065673e9f44a640e3c2185a37ac01aaf6119bede39d1c015c16f878abf2d185c',
    },
    'mv84': {
        'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
        'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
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
}

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS = 4096  # default baseline; per-arm budgets in MODEL_ARM_SPECS / MAX_TOKENS_BY_ARM (D-074)
MAX_TOKENS_BY_ARM: dict[str, int] = {
    arm: int(spec['max_tokens']) for arm, spec in MODEL_ARM_SPECS.items()
}
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

N_FOLDS = slow.N_FOLDS
BOOTSTRAP_DRAWS = 2000
PART_A_SEED = 96100
PART_B_SEED = 96200

TWO_LAYER_LOGISTIC_LAMBDA = slow.TWO_LAYER_LOGISTIC_LAMBDA  # 1.0
LOGISTIC_GTOL = slow.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = slow.LOGISTIC_MAX_ITER
PARITY_ATOL = slow.PARITY_ATOL  # 1e-12
SLOW_TIEBREAK_EPS = slow.SLOW_TIEBREAK_EPS  # 1e-6

G05_MIN_PRECISION = slow.G05_MIN_PRECISION  # 0.70
G05_MIN_RECALL = slow.G05_MIN_RECALL  # 0.50
G05_MAX_FF_PER_DOC = slow.G05_MAX_FF_PER_DOC  # 1.0
ABLATION_MIN_ROC_AUC = slow.ABLATION_MIN_ROC_AUC  # 0.65
ABLATION_MIN_ROC_AUC_CI_LO = slow.ABLATION_MIN_ROC_AUC_CI_LO  # 0.55
UNSUPPORTED_MAX_FLAGS_PER_DOC = slow.UNSUPPORTED_MAX_FLAGS_PER_DOC  # 10.0

PRIMARY_PLACEMENT_ARMS = (
    'slow_qwen38_27b',
    'slow_qwen4_35b',
    'ensemble_2m_qwen38_gemma',
    'two_layer_qwen38_27b_oof',
    'two_layer_qwen4_35b_oof',
    'two_layer_ensemble_2m_qwen38_gemma_oof',
)
PRIMARY_PART_B_ARMS = (
    'qwen38_27b',
    'qwen4_35b',
    'ensemble_2m_qwen38_gemma',
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 slow-layer local LLM verifier scaling & two-model ensemble '
    'discovery (Round 187, D-012, D-115; D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, '
    'D-110, D-112, I9) on audited MV-94 exact pinned funnel_manifest.json (1,421 Part A funnel items + '
    '374 Part B1 C5_high_conf paragraphs + 74 Part B2 ablation pairs (= 148 items) = 1,943 items; zero funnel changes; '
    'private test_half completely untouched). NOT a G-05 or G-07 pass and NOT MV-46 final operator-edited '
    'scheme; carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-96 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 verify for qwen38_27b and qwen4_35b must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'slow_scaling_placement_verdict': {
        'target': (
            'Primary Part A scaling arms {slow_qwen38_27b, slow_qwen4_35b, ensemble_2m_qwen38_gemma, '
            'two_layer_qwen38_27b_oof, two_layer_qwen4_35b_oof, two_layer_ensemble_2m_qwen38_gemma_oof} '
            'vs MV-94 slow_gemma_score (ensemble_3m & two_layer_ensemble_3m_oof reported as diagnostic)'
        ),
        'rescues_placement_to_g05_bar': (
            'any primary scaling arm achieves precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'improves_over_gemma_below_g05_bar': (
            'no primary scaling arm clears G-05 bar, AND any primary scaling arm beats slow_gemma_score on '
            'BOTH delta_pr_auc (ci_lo > 0.0) AND delta_recall_at_1ff (ci_lo > 0.0)'
        ),
        'no_gain_over_gemma_placement': 'otherwise',
    },
    'slow_scaling_ablation_verdict': {
        'target': (
            'Primary Part B Sub-task B2 arms {qwen38_27b, qwen4_35b, ensemble_2m_qwen38_gemma} '
            '(ensemble_3m reported as diagnostic)'
        ),
        'ablation_signal_verified': (
            'any primary Part B arm achieves delta_flag_rate ci_lo > 0.0 AND ablation_roc_auc >= 0.65 '
            'AND ablation_roc_auc ci_lo > 0.55'
        ),
        'ablation_improved_below_bar': (
            'no primary Part B arm clears ablation_signal_verified, AND any primary Part B arm beats '
            'gemma_26b on delta_ablation_roc_auc (ci_lo > 0.0)'
        ),
        'ablation_signal_weak_or_null': 'otherwise',
    },
    'slow_scaling_unsupported_verdict': {
        'target': (
            'Primary Part B Sub-task B1 unperturbed C5_high_conf paragraphs gated on the SAME arm '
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


# --- Helpers & D-089 unload snippet -------------------------------------------------------------------------------

_extract_json_object = slow._extract_json_object


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        **slow._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_boot': PART_A_SEED,
        'part_b_boot': PART_B_SEED,
    }


def build_d089_unload_command(
    arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
) -> str:
    """Return the card-agnostic, placement-safe D-089 conditional llama-swap unload command for a model arm."""
    if arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model arm {arm!r}')
    spec = MODEL_ARM_SPECS[arm]
    plain_claim = str(spec['claim']).removeprefix('llm=')
    note = f'embed-write MV-96 {arm} unload'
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
        'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\\.)?${base}( |$)"); '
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-96 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_slow_verifier_scaling verify-freeze '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'verify_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-96 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_slow_verifier_scaling verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-96 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_slow_verifier_scaling evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ READS) -----------

def verify_inputs(
    mv94_dir: Path = MV94_DIR,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 13 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads)."""
    mv94_dir = Path(mv94_dir)
    mv84_dir = Path(mv84_dir)
    mv91_results_path = Path(mv91_results_path)
    mv93_results_path = Path(mv93_results_path)
    exp = expected_sha256 or {}

    mv94_sha = pd._verify_file_hashes(mv94_dir, MV94_PINNED_FILES, exp.get('mv94'), 'mv94')
    mv84_sha = pd._verify_file_hashes(mv84_dir, MV84_PINNED_FILES, exp.get('mv84'), 'mv84')
    mv91_sha = pd._verify_file_hashes(
        mv91_results_path.parent, (mv91_results_path.name,), exp.get('mv91'), 'mv91',
    )
    mv93_sha = pd._verify_file_hashes(
        mv93_results_path.parent, (mv93_results_path.name,), exp.get('mv93'), 'mv93',
    )

    return {
        'upstream_sha256': {
            'mv94': mv94_sha,
            'mv84': mv84_sha,
            'mv91': {mv91_results_path.name: mv91_sha[mv91_results_path.name]},
            'mv93': {mv93_results_path.name: mv93_sha[mv93_results_path.name]},
        },
    }


def freeze(
    mv94_dir: Path = MV94_DIR,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 13 upstream files as raw bytes ONLY and writes strictly freeze.json."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    for fname in STEP2_ONLY_FILES:
        if (out / fname).exists():
            raise SystemExit(f'refused: Step 2 output already exists at {out / fname}')
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    verified = verify_inputs(
        mv94_dir=mv94_dir,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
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
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'model_arms': MODEL_ARM_SPECS,
        'llm_spec': {
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'max_tokens': MAX_TOKENS,
            'max_tokens_by_arm': MAX_TOKENS_BY_ARM,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 3,
            'strip_think_before_json': True,
            'd089_unload_required': True,
        },
        'prompts': {
            'controlled_verbatim_from': 'MV-94 (experiments/d112_two_layer_slow_verifier.py)',
            'part_a_system': slow.PART_A_SYSTEM_PROMPT,
            'part_a_user_template': slow.PART_A_USER_TEMPLATE,
            'part_a_json_schema': slow.PART_A_JSON_SCHEMA,
            'part_b_system': slow.PART_B_SYSTEM_PROMPT,
            'part_b_user_template': slow.PART_B_USER_TEMPLATE,
            'part_b_json_schema': slow.PART_B_JSON_SCHEMA,
            'part_b_reason_codes': list(slow.PART_B_REASON_CODES),
        },
        'evaluation_spec': {
            'funnel_source': 'pinned mv94-r313/funnel_manifest.json (zero funnel changes)',
            'parity_reference': 'pinned mv94-r313/results.json',
            'parity_atol': PARITY_ATOL,
            'slow_tiebreak_eps': SLOW_TIEBREAK_EPS,
            'ensemble_2m_members': ['qwen38_27b', 'gemma_26b'],
            'ensemble_3m_members': ['qwen38_27b', 'qwen4_35b', 'gemma_26b'],
            'ensemble_part_a_rule': 'equal-weight mean of normalized score/5.0 + tiebreak by bge_centred_loo',
            'ensemble_part_b_rule': (
                'equal-weight mean of severity/5.0 for ablation_roc_auc; '
                'binary unsupported = unanimous (2-model) / majority >=2 of 3 (3-model); '
                'severity_ge_4 = mean_severity >= 4.0; severity_eq_5 = mean_severity >= 5.0'
            ),
            'two_layer_features': ['bge_centred_loo', 'slow_score_raw'],
            'two_layer_logistic_lambda': TWO_LAYER_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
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
    mv94_dir: Path = MV94_DIR,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-96 Step 1 freeze (raw-byte hashes ONLY, 0 upstream JSON/NPZ reads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv96/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called'):
        if frz.get(flag) is not False:
            raise SystemExit(f'refused: Step 1 freeze.json must record {flag}=false')
    if frz.get('requests_sent') != 0 or frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json must record requests_sent=0 and cloud_spend_usd=0.0')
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
    req_groups = {'mv94', 'mv84', 'mv91', 'mv93'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv94_dir=mv94_dir,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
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
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'freeze': frz,
    }


# --- Step 2a: Local LLM verifier per model arm --------------------------------------------------------------------

def verify(
    model_arm: str,
    out: Path = OUT,
    mv94_dir: Path = MV94_DIR,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2a: Query local LLM arm on MV-94's exact pinned funnel_manifest.json with resumable journals."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    mv94_dir = Path(mv94_dir)
    verify_freeze(
        out=out,
        mv94_dir=mv94_dir,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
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
            raise SystemExit(
                f'refused: --model {model!r} does not match GQ_MODEL {env_model!r}'
            )
        resolved_model = env_model
        if resolved_model not in allowed_models:
            raise SystemExit(
                f'refused: GQ_MODEL {resolved_model!r} does not match arm {model_arm!r} '
                f'(expected one of {list(allowed_models)})'
            )
    else:
        resolved_model = model or env_model or str(MODEL_ARM_SPECS[model_arm]['default_alias'])
    arm_max_tokens = int(MODEL_ARM_SPECS[model_arm]['max_tokens'])

    manifest = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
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

    pending_a = [it for it in a_items if it['item_id'] not in done_a]
    pending_b = [it for it in b_items if it['item_id'] not in done_b]
    skipped_resume = (len(a_items) - len(pending_a)) + (len(b_items) - len(pending_b))

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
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
            sys_p = slow.PART_B_SYSTEM_PROMPT
            usr_p = slow.format_part_b_prompt(item)
            schema = slow.PART_B_JSON_SCHEMA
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
            obj, repaired = _extract_json_object(resp.get('text', ''))
            if repaired:
                counters['parse_repairs'] += 1
                repaired_any = True
            validated = (
                slow.validate_part_a_response(obj, n_paras)
                if part == 'A'
                else slow.validate_part_b_response(obj)
            ) if obj is not None else None
            if validated is not None:
                return validated, {
                    'item_id': item['item_id'],
                    'part': part,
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
            'part': part,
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

    # 3-item synthetic smoke before any real corpus prompt
    if pending_a or pending_b:
        for s_part, s_item in slow._synthetic_smoke_items():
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
        **counters,
    }
    ood._atomic_json(out / f'verify_summary_{model_arm}.json', summary)
    return summary


# --- Step 2b: Offline evaluation, MV-94 parity, ensembles, OOF logistic, bootstrap & 3-axis verdicts -------------

def _verify_mv94_parity(
    fast_metrics: dict,
    gemma_part_a_metrics: dict,
    two_layer_gemma_metrics: dict,
    gemma_part_b_metrics: dict,
    mv94_results_path: Path,
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    """Assert <= 1e-12 parity of recomputed MV-94 fast_bge_centred_loo, slow_gemma_score, two_layer_oof & Part B."""
    ref = mtm._load_json(Path(mv94_results_path), 'mv94/results.json')
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    max_diff = 0.0
    checked = 0

    def _check_pair(label: str, a_val, b_val) -> None:
        nonlocal max_diff, checked
        if a_val is None and b_val is None:
            checked += 1
            return
        if not g05._is_finite_num(a_val) or not g05._is_finite_num(b_val):
            raise SystemExit(f'refused: mv94 parity non-finite mismatch on {label}: {a_val!r} vs {b_val!r}')
        d = abs(float(a_val) - float(b_val))
        max_diff = max(max_diff, d)
        checked += 1
        if d > atol:
            raise SystemExit(f'refused: mv94 parity failed on {label}: {a_val} vs {b_val} (diff={d} > {atol})')

    for arm_name, local_m in (
        ('fast_bge_centred_loo', fast_metrics),
        ('slow_gemma_score', gemma_part_a_metrics),
        ('two_layer_oof', two_layer_gemma_metrics),
    ):
        ref_m = ref['part_a_placement']['arms'][arm_name]
        for mk in metric_keys:
            _check_pair(f'part_a.{arm_name}.{mk}', local_m[mk]['figure'], ref_m[mk]['figure'])

    ref_b1 = ref['part_b_unsupported']['b1_unperturbed']
    loc_b1 = gemma_part_b_metrics['b1_unperturbed']
    for k in ('unsupported_binary', 'severity_ge_4', 'severity_eq_5'):
        _check_pair(f'part_b.b1.{k}.mean', loc_b1[k]['flags_per_doc']['mean'], ref_b1[k]['flags_per_doc']['mean'])

    ref_b2 = ref['part_b_unsupported']['b2_ablation']
    loc_b2 = gemma_part_b_metrics['b2_ablation']
    for k in (
        'intact_flag_rate', 'ablated_flag_rate', 'delta_flag_rate',
        'paired_flip_rate', 'reverse_flip_rate', 'ablation_roc_auc',
    ):
        _check_pair(f'part_b.b2.{k}', loc_b2[k]['figure'], ref_b2[k]['figure'])

    return {'ok': True, 'checked_fields': checked, 'max_abs_diff': max_diff, 'atol': atol}


def _load_ok_journal(path: Path, label: str) -> dict[str, dict]:
    rows = ood._read_jsonl(path, label)
    return {
        r['item_id']: r['parsed']
        for r in rows
        if r.get('status') == 'ok' and isinstance(r.get('parsed'), dict)
    }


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
    """Exhaustive 3-axis pre-registered verdicts for MV-96."""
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

    improves_gemma_place = False
    diffs_a = part_a['paired_diffs_vs_gemma']
    for arm_name in PRIMARY_PLACEMENT_ARMS:
        d = diffs_a[f'{arm_name}_minus_slow_gemma_score']
        d_pr_lo = d['delta_pr_auc']['ci_lo']
        d_r1_lo = d['delta_recall_at_1ff']['ci_lo']
        if (
            g05._is_finite_num(d_pr_lo)
            and g05._is_finite_num(d_r1_lo)
            and float(d_pr_lo) > 0.0
            and float(d_r1_lo) > 0.0
        ):
            improves_gemma_place = True
            break

    if clears_g05:
        v_place = 'rescues_placement_to_g05_bar'
    elif improves_gemma_place:
        v_place = 'improves_over_gemma_below_g05_bar'
    else:
        v_place = 'no_gain_over_gemma_placement'

    arms_b = part_b['arms']
    diffs_b = part_b['paired_diffs_vs_gemma']
    verified_b_arms = [arm for arm in PRIMARY_PART_B_ARMS if _arm_ablation_verified(arms_b[arm])]
    improves_gemma_ablation = any(
        g05._is_finite_num(diffs_b[f'{arm}_minus_gemma_26b']['delta_ablation_roc_auc']['ci_lo'])
        and float(diffs_b[f'{arm}_minus_gemma_26b']['delta_ablation_roc_auc']['ci_lo']) > 0.0
        for arm in PRIMARY_PART_B_ARMS
    )

    if verified_b_arms:
        v_ablation = 'ablation_signal_verified'
    elif improves_gemma_ablation:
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
        'slow_scaling_placement_verdict': v_place,
        'slow_scaling_ablation_verdict': v_ablation,
        'slow_scaling_unsupported_verdict': v_unsup,
    }


def _eval_part_b_arm(
    b1_bin: np.ndarray,
    b1_sev4: np.ndarray,
    b1_sev5: np.ndarray,
    b1_docs: list[str],
    b1_reasons: dict[str, int] | None,
    intact_flag: np.ndarray,
    ablated_flag: np.ndarray,
    b2_scores: np.ndarray,
    b2_y: np.ndarray,
    pair_docs: list[str],
    all_docs: list[str],
    *,
    draws: int,
    seed: int,
) -> dict:
    n_docs_f = float(len(all_docs))

    def _b1_block(flags: np.ndarray, seed_off: int) -> dict:
        summary = rescue._summarize_unit_rates(flags, b1_docs, all_docs, unit_name='paragraphs')
        mean_ci = slow._cluster_boot_stat(
            b1_docs,
            all_docs,
            lambda w: float(np.sum(w[flags == 1])) / n_docs_f if len(flags) > 0 and n_docs_f > 0 else 0.0,
            draws=draws,
            seed=seed + seed_off,
        )
        return {**summary, 'flags_per_doc_mean_ci': mean_ci}

    b1_res = {
        'n_candidates': len(b1_docs),
        'unsupported_binary': _b1_block(b1_bin, 0),
        'severity_ge_4': _b1_block(b1_sev4, 10),
        'severity_eq_5': _b1_block(b1_sev5, 20),
    }
    if b1_reasons is not None:
        b1_res['reason_code_counts'] = b1_reasons

    flip_pos = ((intact_flag == 0.0) & (ablated_flag == 1.0)).astype(np.float64)
    flip_rev = ((intact_flag == 1.0) & (ablated_flag == 0.0)).astype(np.float64)

    def _wmean(arr: np.ndarray):
        def _fn(w: np.ndarray) -> float | None:
            tot = float(np.sum(w))
            return float(np.sum(w * arr)) / tot if tot > 0.0 else None
        return _fn

    b2_docs = pair_docs + pair_docs
    b2_res = {
        'n_pairs': len(pair_docs),
        'intact_flag_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(intact_flag), draws=draws, seed=seed + 30,
        ),
        'ablated_flag_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(ablated_flag), draws=draws, seed=seed + 31,
        ),
        'delta_flag_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(ablated_flag - intact_flag), draws=draws, seed=seed + 32,
        ),
        'paired_flip_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(flip_pos), draws=draws, seed=seed + 33,
        ),
        'reverse_flip_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(flip_rev), draws=draws, seed=seed + 34,
        ),
        'ablation_roc_auc': slow._cluster_boot_stat(
            b2_docs,
            all_docs,
            lambda w: g05.compute_roc_auc(b2_scores, b2_y, weights=w),
            draws=draws,
            seed=seed + 35,
        ),
    }
    return {'b1_unperturbed': b1_res, 'b2_ablation': b2_res}


def evaluate(
    out: Path = OUT,
    mv94_dir: Path = MV94_DIR,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2b: Offline evaluation of MV-96 arms + ensembles with MV-94 parity check, OOF logistic & verdicts."""
    out = Path(out)
    mv94_dir = Path(mv94_dir)
    ver = verify_freeze(
        out=out,
        mv94_dir=mv94_dir,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    all_docs: list[str] = manifest['all_docs']
    fold_of_doc: dict[str, int] = {k: int(v) for k, v in manifest['fold_of_doc'].items()}

    # Load Part A journals for gemma_26b (pinned MV-94) and new arms
    pa_by_arm = {
        'gemma_26b': _load_ok_journal(mv94_dir / 'part_a_journal.jsonl', 'mv94/part_a_journal.jsonl'),
        'qwen38_27b': _load_ok_journal(out / 'part_a_qwen38_27b.jsonl', 'part_a_qwen38_27b.jsonl'),
        'qwen4_35b': _load_ok_journal(out / 'part_a_qwen4_35b.jsonl', 'part_a_qwen4_35b.jsonl'),
    }
    pa_all_meta = manifest['part_a']['all_items_meta']
    for arm_name, jmap in pa_by_arm.items():
        missing = [m['item_id'] for m in pa_all_meta if m['in_funnel'] and m['item_id'] not in jmap]
        if missing:
            raise SystemExit(f'refused: {len(missing)} Part A funnel items missing ok entries for {arm_name}')

    bge = np.asarray([m['bge_centred_loo'] for m in pa_all_meta], dtype=np.float64)
    y_a = np.asarray([m['y'] for m in pa_all_meta], dtype=np.int8)
    folds_a = np.asarray([m['fold'] for m in pa_all_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_all_meta]
    tiebreak = SLOW_TIEBREAK_EPS * g05._sigmoid(bge)

    raw_a: dict[str, np.ndarray] = {}
    bin_a: dict[str, np.ndarray] = {}
    hit_rates: dict[str, dict] = {}
    for arm_name in ('gemma_26b', 'qwen38_27b', 'qwen4_35b'):
        jmap = pa_by_arm[arm_name]
        sc = np.zeros(len(pa_all_meta), dtype=np.float64)
        bn = np.zeros(len(pa_all_meta), dtype=np.int8)
        det_pos_total = 0
        det_pos_hits = 0
        funnel_pos_total = 0
        funnel_pos_hits = 0
        for i, m in enumerate(pa_all_meta):
            if m['in_funnel']:
                parsed = jmap[m['item_id']]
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
        raw_a[arm_name] = sc
        bin_a[arm_name] = bn
        hit_rates[arm_name] = {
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

    ens_2m_raw = 0.5 * (raw_a['qwen38_27b'] + raw_a['gemma_26b'])
    ens_3m_raw = (raw_a['qwen38_27b'] + raw_a['qwen4_35b'] + raw_a['gemma_26b']) / 3.0

    oof_sources = {
        'two_layer_gemma_26b_oof': raw_a['gemma_26b'],
        'two_layer_qwen38_27b_oof': raw_a['qwen38_27b'],
        'two_layer_qwen4_35b_oof': raw_a['qwen4_35b'],
        'two_layer_ensemble_2m_qwen38_gemma_oof': ens_2m_raw,
        'two_layer_ensemble_3m_oof': ens_3m_raw,
    }
    oof_scores: dict[str, np.ndarray] = {}
    oof_folds_all: dict[str, dict[str, dict]] = {}
    for oof_name, slow_vec in oof_sources.items():
        probs, f_info = slow._fit_two_layer_oof(
            bge, slow_vec, y_a, folds_a, n_folds=N_FOLDS, lam=TWO_LAYER_LOGISTIC_LAMBDA,
        )
        oof_scores[oof_name] = probs
        oof_folds_all[oof_name] = f_info

    arm_scores_a = {
        'fast_bge_centred_loo': bge,
        'slow_gemma_score': raw_a['gemma_26b'] + tiebreak,
        'slow_qwen38_27b': raw_a['qwen38_27b'] + tiebreak,
        'slow_qwen4_35b': raw_a['qwen4_35b'] + tiebreak,
        'ensemble_2m_qwen38_gemma': ens_2m_raw + tiebreak,
        'ensemble_3m': ens_3m_raw + tiebreak,
        **oof_scores,
    }
    arms_a = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=PART_A_SEED,
        )
        for name, sc in arm_scores_a.items()
    }

    gemma_a_ref = arm_scores_a['slow_gemma_score']
    paired_diffs_vs_gemma_a = {
        f'{name}_minus_slow_gemma_score': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], gemma_a_ref, y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=PART_A_SEED,
        )
        for name in (
            'slow_qwen38_27b',
            'slow_qwen4_35b',
            'ensemble_2m_qwen38_gemma',
            'ensemble_3m',
            'two_layer_qwen38_27b_oof',
            'two_layer_qwen4_35b_oof',
            'two_layer_ensemble_2m_qwen38_gemma_oof',
            'two_layer_ensemble_3m_oof',
        )
    }
    paired_diffs_vs_fast_a = {
        f'{name}_minus_fast_bge_centred_loo': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], bge, y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=PART_A_SEED,
        )
        for name in (
            'slow_gemma_score',
            'slow_qwen38_27b',
            'slow_qwen4_35b',
            'ensemble_2m_qwen38_gemma',
            'ensemble_3m',
            'two_layer_gemma_26b_oof',
            'two_layer_qwen38_27b_oof',
            'two_layer_qwen4_35b_oof',
            'two_layer_ensemble_2m_qwen38_gemma_oof',
            'two_layer_ensemble_3m_oof',
        )
    }
    binary_ops_a = {
        arm_name: slow._evaluate_binary_op_point(
            bin_a[arm_name], y_a, docs_a, all_docs, draws=bootstrap_draws, seed=PART_A_SEED + 50 + idx * 10,
        )
        for idx, arm_name in enumerate(('gemma_26b', 'qwen38_27b', 'qwen4_35b'))
    }

    part_a_res = {
        'funnel_summary': {
            'n_total': manifest['part_a']['n_total'],
            'n_pos': manifest['part_a']['n_pos'],
            'n_neg': manifest['part_a']['n_neg'],
            'n_funnel_candidates': manifest['part_a']['n_funnel_candidates'],
            'n_funnel_pos': manifest['part_a']['n_funnel_pos'],
            'n_funnel_neg': manifest['part_a']['n_funnel_neg'],
        },
        'arms': arms_a,
        'paired_diffs_vs_gemma': paired_diffs_vs_gemma_a,
        'paired_diffs_vs_fast': paired_diffs_vs_fast_a,
        'binary_misplaced_operating_points': binary_ops_a,
        'two_layer_oof_folds': oof_folds_all,
        'target_paragraph_hit_rate': hit_rates,
    }

    # Load Part B journals for gemma_26b (pinned MV-94) and new arms
    pb_by_arm = {
        'gemma_26b': _load_ok_journal(mv94_dir / 'part_b_journal.jsonl', 'mv94/part_b_journal.jsonl'),
        'qwen38_27b': _load_ok_journal(out / 'part_b_qwen38_27b.jsonl', 'part_b_qwen38_27b.jsonl'),
        'qwen4_35b': _load_ok_journal(out / 'part_b_qwen4_35b.jsonl', 'part_b_qwen4_35b.jsonl'),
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
    b2_scores_m: dict[str, np.ndarray] = {}
    arms_b: dict[str, dict] = {}

    for arm_name in ('gemma_26b', 'qwen38_27b', 'qwen4_35b'):
        jmap = pb_by_arm[arm_name]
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
        b2_scores_m[arm_name] = np.asarray(
            [
                *[float(jmap[pairs[pid]['intact']['item_id']]['severity']) / 5.0 for pid in pair_ids],
                *[float(jmap[pairs[pid]['ablated']['item_id']]['severity']) / 5.0 for pid in pair_ids],
            ],
            dtype=np.float64,
        )
        arms_b[arm_name] = _eval_part_b_arm(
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
            seed=PART_B_SEED,
        )

    # Ensembles for Part B: 2-model (qwen38_27b + gemma_26b) and 3-model diagnostic
    for ens_name, members, min_votes in (
        ('ensemble_2m_qwen38_gemma', ('qwen38_27b', 'gemma_26b'), 2),
        ('ensemble_3m', ('qwen38_27b', 'qwen4_35b', 'gemma_26b'), 2),
    ):
        b1_bin_e = (sum(b1_bin_m[m] for m in members) >= min_votes).astype(np.int8)
        b1_sev_e = sum(b1_sev_m[m] for m in members) / float(len(members))
        b2_int_e = (sum(b2_intact_m[m] for m in members) >= float(min_votes)).astype(np.float64)
        b2_abl_e = (sum(b2_abl_m[m] for m in members) >= float(min_votes)).astype(np.float64)
        b2_sc_e = sum(b2_scores_m[m] for m in members) / float(len(members))
        b2_intact_m[ens_name] = b2_int_e
        b2_abl_m[ens_name] = b2_abl_e
        b2_scores_m[ens_name] = b2_sc_e
        arms_b[ens_name] = _eval_part_b_arm(
            b1_bin=b1_bin_e,
            b1_sev4=(b1_sev_e >= 4.0).astype(np.int8),
            b1_sev5=(b1_sev_e >= 5.0).astype(np.int8),
            b1_docs=b1_docs,
            b1_reasons=None,
            intact_flag=b2_int_e,
            ablated_flag=b2_abl_e,
            b2_scores=b2_sc_e,
            b2_y=b2_y,
            pair_docs=pair_docs,
            all_docs=all_docs,
            draws=bootstrap_draws,
            seed=PART_B_SEED,
        )

    # Paired Part B deltas vs gemma_26b
    gemma_b2_sc = b2_scores_m['gemma_26b']
    gemma_b2_delta = b2_abl_m['gemma_26b'] - b2_intact_m['gemma_26b']
    paired_diffs_vs_gemma_b: dict[str, dict] = {}
    for arm_name in ('qwen38_27b', 'qwen4_35b', 'ensemble_2m_qwen38_gemma', 'ensemble_3m'):
        cand_sc = b2_scores_m[arm_name]
        cand_delta = b2_abl_m[arm_name] - b2_intact_m[arm_name]

        def _delta_auc(w: np.ndarray, a_sc=cand_sc, b_sc=gemma_b2_sc) -> float | None:
            va = g05.compute_roc_auc(a_sc, b2_y, weights=w)
            vb = g05.compute_roc_auc(b_sc, b2_y, weights=w)
            if va is None or vb is None or not (math.isfinite(va) and math.isfinite(vb)):
                return None
            return float(va - vb)

        def _delta_dflag(w: np.ndarray, a_d=cand_delta, b_d=gemma_b2_delta) -> float | None:
            tot = float(np.sum(w))
            return float(np.sum(w * (a_d - b_d))) / tot if tot > 0.0 else None

        paired_diffs_vs_gemma_b[f'{arm_name}_minus_gemma_26b'] = {
            'delta_ablation_roc_auc': slow._cluster_boot_stat(
                b2_docs, all_docs, _delta_auc, draws=bootstrap_draws, seed=PART_B_SEED + 80,
            ),
            'delta_b2_delta_flag_rate': slow._cluster_boot_stat(
                pair_docs, all_docs, _delta_dflag, draws=bootstrap_draws, seed=PART_B_SEED + 81,
            ),
        }

    parity = (
        _verify_mv94_parity(
            arms_a['fast_bge_centred_loo'],
            arms_a['slow_gemma_score'],
            arms_a['two_layer_gemma_26b_oof'],
            arms_b['gemma_26b'],
            mv94_dir / 'results.json',
        )
        if check_parity
        else {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}
    )

    part_b_res = {
        'arms': arms_b,
        'paired_diffs_vs_gemma': paired_diffs_vs_gemma_b,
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
        description='MV-96: D-112 Slow-Layer Local LLM Verifier Scaling & Two-Model Ensemble',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv93-results', type=Path, default=MV93_RESULTS_PATH)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'verify', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'verify':
            sp.add_argument('--model-arm', choices=MODEL_ARMS, required=True)
            sp.add_argument('--base-url', type=str, default=None)
            sp.add_argument('--model', type=str, default=None)
            sp.add_argument('--allow-loopback-test', action='store_true')
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv94_dir=args.mv94_dir,
        mv84_dir=args.mv84_dir,
        mv91_results_path=args.mv91_results,
        mv93_results_path=args.mv93_results,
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
    elif args.cmd == 'verify':
        res = verify(
            model_arm=args.model_arm,
            **common,
            base_url=args.base_url,
            model=args.model,
            allow_loopback_test=args.allow_loopback_test,
        )
        print(json.dumps(res))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
