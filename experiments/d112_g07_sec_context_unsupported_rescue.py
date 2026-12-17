"""MV-118: D-112 G-07.3 Section-Context & Length-Debiased Fine-Tuned MV-84-Init ModernBERT-large
Unsupported-Claim & Evidence-Ablation Rescue.

Synthesizes audited MV-114 (PR #1622: 0.9339 fast AUC at 23.15 ms/para, blocked on 14.46 FF/doc B1
volume by local-paragraph-only input + 1-sentence prior) and audited MV-116 (PR #1625: zero-shot
section NLI near-chance 0.4853-0.5187) on MV-104/MV-103/MV-114/MV-116's exact frozen 250
all_eligible_250 grounded claim+evidence paragraphs (500 paired intact vs ablated items, 203
len_ge2_both pairs, 74 mv94_b2_74_slice pairs, plus 374 unperturbed B1 C5_high_conf paragraphs
stratified into b1_len1 and b1_len_ge2 across 24 non-MV-33 discovery docs / 5 verbatim MV-84 folds;
zero new LLM calls; private test_half untouched; 100% offline I9; $0.00 USD).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115,
I9) — NOT a G-07 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator
judgment, keeps private test_half completely untouched, and decides nothing for MV-33, MV-43,
MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 29 pinned
upstream files as raw bytes (resolving symlinks via ``os.path.realpath``). They NEVER parse any
upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER load model weights, run 0 GPU fits,
and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv118-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-07 passes::

    python -m experiments.d112_g07_sec_context_unsupported_rescue freeze --out /work/embed-write/output/moves/mv118-r313
    python -m experiments.d112_g07_sec_context_unsupported_rescue verify-freeze --out /work/embed-write/output/moves/mv118-r313
    python -m experiments.d112_g07_sec_context_unsupported_rescue fit --out /work/embed-write/output/moves/mv118-r313
    python -m experiments.d112_g07_sec_context_unsupported_rescue evaluate --out /work/embed-write/output/moves/mv118-r313
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g07_fast_unsupported_ablation as mv114
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_g07_zeroshot_nli_ablation_rescue as mv116
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-118'
GATE = 'd112_g07_sec_context_unsupported_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g07-sec-context-unsupported-rescue-v1'

MV84_DIR = mv99.MV84_DIR
MV94_DIR = slow.OUT
MV103_DIR = mv103.OUT
MV104_DIR = mv104.OUT
MV114_DIR = mv114.OUT
UNITS_PATH = slow.UNITS_PATH
MODEL_DIR = mv99.MODEL_DIR
TRAIN_PYTHON = mv99.TRAIN_PYTHON
OUT = Path('/work/embed-write/output/moves/mv118-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MV84_INIT_SEED = mv99.MV84_INIT_SEED  # 84001
EXPECTED_MV84_ENCODER_KEYS_COUNT = mv114.EXPECTED_MV84_ENCODER_KEYS_COUNT  # 170

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'oof_predictions.npz',
    'fit_summary.json',
    'latency.json',
    'results.json',
)

MV84_PINNED_FILES = mv114.MV84_PINNED_FILES
MV94_PINNED_FILES = mv114.MV94_PINNED_FILES
MV103_PINNED_FILES = mv114.MV103_PINNED_FILES
MV104_PINNED_FILES = mv114.MV104_PINNED_FILES
MV114_PINNED_FILES = ('results.json',)
V3_UNITS_FILENAME = mv114.V3_UNITS_FILENAME
MODERNBERT_LARGE_PINNED_FILES = mv114.MODERNBERT_LARGE_PINNED_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': dict(mv114.DEFAULT_EXPECTED_SHA256['mv84']),
    'mv94': dict(mv114.DEFAULT_EXPECTED_SHA256['mv94']),
    'mv103': dict(mv114.DEFAULT_EXPECTED_SHA256['mv103']),
    'mv104': dict(mv114.DEFAULT_EXPECTED_SHA256['mv104']),
    'mv114': {
        'results.json': '97f448ad228bc0f3fdc616ce576ec35b77b0b5b188b07e2a04e1beba52b8b749',
    },
    'v3_units': dict(mv114.DEFAULT_EXPECTED_SHA256['v3_units']),
    'modernbert_large': dict(mv114.DEFAULT_EXPECTED_SHA256['modernbert_large']),
}

N_FOLDS = rescue.N_FOLDS  # 5
FIT_SEED_SEC_ONLY_BASE = 118000
FIT_SEED_DEBIASED_BASE = 118500
BOOT_SEED = 118100
BOOTSTRAP_DRAWS = 2000

# Full-section ModernBERT-large hyperparameters
HIDDEN_SIZE = mv99.HIDDEN_SIZE  # 1024
MAX_LENGTH = 4096
EPOCHS = 4
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.10
DROPOUT = 0.10
MAX_GRAD_NORM = 1.0
LATENCY_WARMUP_SECTIONS = 10
LATENCY_BUDGET_MS = 100.0
TIMING_SCOPE = 'gpu_forward_pass_with_h2d_copy_after_pretokenization_batch_size_1_full_section'

# Length-debiased intact negative selection
EVIDENCE_MARKS = ('cites_source', 'quantified')
EVIDENCE_MARK_THRESHOLD = 0.50
MAX_DEBIASED_NEGATIVES_PER_FOLD = 200

# Evaluation constants & arms
PARITY_ATOL = 1e-12
LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
STD_ATOL = rescue.STD_ATOL
TIE_ATOL = 1e-12
SCORE_GATE_050 = 0.50
SCORE_GATE_070 = 0.70
SCORE_EPS = 1e-12

ABLATION_MIN_ROC_AUC = 0.65
ABLATION_MIN_ROC_AUC_CI_LO = 0.55
FAST_VS_SLOW_DELTA_CI_LO_BAR = -0.05
B1_MAX_FLAGS_PER_DOC = 10.0

TARGET_PARA_START = '[TARGET_PARA]'
TARGET_PARA_END = '[/TARGET_PARA]'

PRIMARY_ARMS = (
    'mv118_sec_only_oof',
    'mv118_sec_debiased_oof',
    'mv118_sec_debiased_cal_oof',
    'two_layer_mv118_decoupled_qwen38_oof',
    'two_layer_mv118_decoupled_qwen2m_oof',
)

FAST_SEC_ARMS = (
    'mv118_sec_only_oof',
    'mv118_sec_debiased_oof',
    'mv118_sec_debiased_cal_oof',
)

TWO_LAYER_ARMS = (
    'two_layer_mv118_decoupled_qwen38_oof',
    'two_layer_mv118_decoupled_qwen2m_oof',
)

MV103_BASELINE_ARMS = mv114.MV103_BASELINE_ARMS

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-07.3 section-context & length-debiased fine-tuned '
    'MV-84-init ModernBERT-large (395M) unsupported-claim & evidence-ablation rescue + '
    'zero-new-LLM-cost two-layer decoupled-grounding fusion (100% offline I9, $0.00 USD, Round 241, '
    'D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9) on MV-104/MV-114/MV-116 '
    'exact frozen 250 all_eligible_250 grounded claim+evidence paragraphs (500 paired intact vs ablated '
    'items, 203 len_ge2_both pairs, 74 mv94_b2_74_slice pairs) and MV-94/MV-103 374 unperturbed B1 '
    'C5_high_conf paragraphs (stratified into b1_len1 and b1_len_ge2) across 24 non-MV-33 discovery '
    'docs / 5 verbatim MV-84 folds (private test_half completely untouched). NOT a G-07 pass and NOT '
    'MV-46 final operator-edited scheme; carries zero expert/operator judgment; decides nothing for '
    'MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-118 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_and_cpu_leases_zero_llm_calls': (
        'Step 2 fit must run under gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python '
        '(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO, thread-capped at 4 per D-081); '
        'Step 2 evaluate runs on CPU under gq -c cpu:4 (thread-capped at 4). ZERO LLM calls.'
    ),
}

VERDICT_RULES = {
    'g07_3_sec_ablation_verdict': {
        'target': (
            'FAST_SEC_ARMS (mv118_sec_only_oof, mv118_sec_debiased_oof, mv118_sec_debiased_cal_oof) '
            'ablation_roc_auc across all_eligible_250, len_ge2_both, and mv94_b2_74_slice'
        ),
        'fast_sec_clears_ablation_and_len_ctrl_bar': (
            'any arm in FAST_SEC_ARMS achieves ablation_roc_auc >= 0.65 AND ci_lo > 0.55 across ALL '
            'THREE of all_eligible_250, len_ge2_both, and mv94_b2_74_slice'
        ),
        'fast_sec_clears_all_eligible_only': (
            'else if any arm in FAST_SEC_ARMS achieves ablation_roc_auc >= 0.65 AND ci_lo > 0.55 on all_eligible_250'
        ),
        'fast_sec_ablation_weak_or_null': 'otherwise',
    },
    'g07_3_sec_b1_volume_verdict': {
        'target': (
            'FAST_SEC_ARMS B1 374 C5_high_conf flags_per_doc gated on the same arm clearing ALL THREE '
            'ablation & len_ge2_both bars'
        ),
        'fast_sec_rescues_b1_to_actionable_bar': (
            'exists arm in FAST_SEC_ARMS clearing ALL THREE ablation bars AND finite 0.0 <= b1_flags_per_doc <= 10.0 at p >= 0.50'
        ),
        'fast_sec_high_conf_rescues_b1': (
            'else if exists arm in FAST_SEC_ARMS clearing ALL THREE ablation bars AND finite 0.0 <= b1_flags_per_doc_at_07 <= 10.0 at p >= 0.70'
        ),
        'fast_sec_b1_still_unrescued': 'otherwise',
    },
    'g07_3_sec_vs_mv103_and_mv114_verdict': {
        'target': (
            'FAST_SEC_ARMS clearing ALL THREE ablation bars compared against MV-114 b1_flags_per_doc '
            'and MV-103 mv103_decoupled_qwen38_27b on mv94_b2_74_slice'
        ),
        'beats_mv103_and_cuts_mv114_b1': (
            'exists arm in FAST_SEC_ARMS clearing ALL THREE ablation bars AND finite 0.0 <= b1_flags_per_doc < mv114_b1_flags_per_doc '
            'AND on mv94_b2_74_slice (ablation_roc_auc >= mv103_decoupled_qwen38_27b OR paired delta_ablation_roc_auc.ci_lo >= -0.05)'
        ),
        'cuts_mv114_b1_below_mv103_auc': (
            'else if exists arm in FAST_SEC_ARMS clearing ALL THREE ablation bars AND finite 0.0 <= b1_flags_per_doc < mv114_b1_flags_per_doc'
        ),
        'no_b1_reduction_over_mv114': 'otherwise',
    },
    'trained_latency_viability_verdict': {
        'target': 'Fold-0 ModernBERT-large full-section single-section pure-inference median_ms_per_section',
        'under_100ms_per_section': 'strictly finite non-bool 0.0 < median_ms_per_section <= 100.0',
        'above_100ms_per_section': 'otherwise',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _is_finite_num(val: object) -> bool:
    """Strictly finite numeric check rejecting bool, None, NaN, and inf."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mv116.__file__).name: mtm._sha256_file(mv116.__file__),
        Path(mv114.__file__).name: mtm._sha256_file(mv114.__file__),
        Path(mv104.__file__).name: mtm._sha256_file(mv104.__file__),
        Path(mv103.__file__).name: mtm._sha256_file(mv103.__file__),
        Path(mv100.__file__).name: mtm._sha256_file(mv100.__file__),
        Path(mv99.__file__).name: mtm._sha256_file(mv99.__file__),
        Path(mv96.__file__).name: mtm._sha256_file(mv96.__file__),
        Path(slow.__file__).name: mtm._sha256_file(slow.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(preregistration.__file__).name: mtm._sha256_file(preregistration.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'fit_sec_only_base': FIT_SEED_SEC_ONLY_BASE,
        'fit_debiased_base': FIT_SEED_DEBIASED_BASE,
        'boot': BOOT_SEED,
        'mv84_init': MV84_INIT_SEED,
    }


def _step2_commands(out: Path, record_path: Path | None) -> dict[str, str]:
    rec_flag = ''
    if record_path is not None:
        rp = Path(record_path)
        try:
            rp_display = rp.resolve().relative_to(mtm.REPO)
        except ValueError:
            rp_display = rp
        rec_flag = f' --record {rp_display}'
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-118 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 60m -n "embed-write MV-118 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.{GATE} fit '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-118 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


def _verify_file_hashes_realpath(
    base_dir: Path,
    filenames: tuple[str, ...],
    expected: dict[str, str] | None,
    group_name: str,
) -> dict[str, str]:
    """Hash pinned files strictly as raw bytes after resolving symlinks via os.path.realpath."""
    base_dir = Path(base_dir)
    out_hashes: dict[str, str] = {}
    for fname in filenames:
        fpath = base_dir / fname
        real_p = Path(os.path.realpath(fpath))
        if not real_p.is_file():
            raise SystemExit(f'refused: missing pinned file {group_name}/{fname} (resolved={real_p})')
        digest = mtm._sha256_file(real_p)
        if expected is not None:
            exp_hex = expected.get(fname)
            if exp_hex is None:
                raise SystemExit(f'refused: missing expected sha256 for {group_name}/{fname}')
            if digest != exp_hex:
                raise SystemExit(
                    f'refused: sha256 mismatch on {group_name}/{fname}: got {digest} != expected {exp_hex}'
                )
        out_hashes[fname] = digest
    return out_hashes


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    mv114_dir: Path = MV114_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 29 pinned upstream files strictly by raw-byte SHA-256 via os.path.realpath (0 JSON/NPZ/weight loads)."""
    exp = expected_sha256 or {}
    units_p = Path(units_path)
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv94', Path(mv94_dir), MV94_PINNED_FILES),
        ('mv103', Path(mv103_dir), MV103_PINNED_FILES),
        ('mv104', Path(mv104_dir), MV104_PINNED_FILES),
        ('mv114', Path(mv114_dir), MV114_PINNED_FILES),
        ('v3_units', units_p.parent, (units_p.name,)),
        ('modernbert_large', Path(model_dir), MODERNBERT_LARGE_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = _verify_file_hashes_realpath(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    mv114_dir: Path = MV114_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 29 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
        mv114_dir=mv114_dir,
        units_path=units_path,
        model_dir=model_dir,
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
        'not_g07_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'model_weights_loaded': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'fast_layer_spec': {
            'backbone': 'ModernBERT-large (395M)',
            'mv84_fold_matched_init': True,
            'mv84_init_seed': MV84_INIT_SEED,
            'expected_mv84_encoder_keys': EXPECTED_MV84_ENCODER_KEYS_COUNT,
            'ignored_key_prefix': 'heads.',
            'input_format': 'full_section_with_TARGET_PARA_brackets_zero_oracle_peeking',
            'target_para_markers': [TARGET_PARA_START, TARGET_PARA_END],
            'pooling': 'mean_non_pad_tokens',
            'hidden_size': HIDDEN_SIZE,
            'max_length': MAX_LENGTH,
            'gradient_checkpointing_train': True,
            'gradient_checkpointing_inference': False,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'grad_accum_steps': GRAD_ACCUM_STEPS,
            'effective_batch_size': BATCH_SIZE * GRAD_ACCUM_STEPS,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_share': WARMUP_SHARE,
            'dropout': DROPOUT,
            'max_grad_norm': MAX_GRAD_NORM,
            'loss': 'unweighted_bce_with_logits',
            'precision_cuda': 'bfloat16_autocast',
            'n_folds': N_FOLDS,
            'arm1_name': 'mv118_sec_only_oof',
            'arm1_seed_formula': '118000 + fold_id',
            'arm2_name': 'mv118_sec_debiased_oof',
            'arm2_seed_formula': '118500 + fold_id',
            'debiased_negative_spec': {
                'source': 'train_fold_non_b1_non_all_eligible_paragraphs_with_other_para_mv84_oof_evidence',
                'evidence_marks': list(EVIDENCE_MARKS),
                'evidence_mark_threshold': EVIDENCE_MARK_THRESHOLD,
                'max_negatives_per_fold': MAX_DEBIASED_NEGATIVES_PER_FOLD,
                'stratification': '50pct_len1_50pct_len_ge2_fill_shortfall_deterministic_seed_118500_plus_fold',
                'zero_val_doc_overlap_asserted': True,
                'zero_b1_overlap_asserted': True,
                'zero_all_eligible_overlap_asserted': True,
            },
            'latency_spec': {
                'checkpoint_fold': 0,
                'checkpoint_arm': 'mv118_sec_debiased_oof',
                'batch_size': 1,
                'cuda_synchronize': True,
                'warmup_sections': LATENCY_WARMUP_SECTIONS,
                'budget_ms': LATENCY_BUDGET_MS,
                'pure_inference_mode': True,
                'gradient_checkpointing_disabled_for_inference': True,
                'timing_scope': TIMING_SCOPE,
            },
        },
        'evaluation_spec': {
            'n_folds': N_FOLDS,
            'primary_arms': list(PRIMARY_ARMS),
            'fast_sec_arms': list(FAST_SEC_ARMS),
            'two_layer_arms': list(TWO_LAYER_ARMS),
            'mv103_baseline_arms': list(MV103_BASELINE_ARMS),
            'parity_atol': PARITY_ATOL,
            'logistic_lambda': LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'platt_calibration_features': ['mv118_sec_debiased_logit'],
            'two_layer_qwen38_features': ['mv118_sec_debiased_logit', 'mv103_decoupled_qwen38_score'],
            'two_layer_qwen2m_features': [
                'mv118_sec_debiased_logit',
                'mv103_decoupled_qwen4_score',
                'mv103_decoupled_qwen38_score',
            ],
            'mv103_score_definition': 'evidence_absence = (10 - evidence_support_score) / 10.0',
            'b1_thresholds': [SCORE_GATE_050, SCORE_GATE_070],
            'b1_strata': ['b1_len1', 'b1_len_ge2'],
            'slices': ['all_eligible_250', 'len_ge2_both', 'mv94_b2_74_slice', 'b1_unperturbed_374'],
            'metrics': [
                'ablation_roc_auc',
                'ablation_pr_auc',
                'within_pair_acc',
                'intact_flag_rate',
                'ablated_flag_rate',
                'delta_flag_rate',
                'paired_flip_rate',
                'reverse_flip_rate',
                'b1_flags_per_doc',
                'b1_flags_per_doc_at_07',
            ],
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
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    mv114_dir: Path = MV114_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-118 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ/weight loads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv118/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called', 'model_weights_loaded'):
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
    req_groups = {'mv84', 'mv94', 'mv103', 'mv104', 'mv114', 'v3_units', 'modernbert_large'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
        mv114_dir=mv114_dir,
        units_path=units_path,
        model_dir=model_dir,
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
        'model_weights_loaded': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'freeze': frz,
    }


# --- Full-Section Formatting, MV-84 Schema Helpers & Zero-Leakage Dataset Loader (Step 2 ONLY) -------------------

def format_section_with_target_para(
    section_paragraphs: list[list[str]],
    target_para_idx: int,
    *,
    target_override_sentences: list[str] | None = None,
) -> str:
    """Render full containing section with target paragraph bracketed by [TARGET_PARA] ... [/TARGET_PARA].

    Preserves all non-eval frame sentences cleanly and replaces ONLY target_para_idx when
    target_override_sentences is provided (for ablated items), leaving all other paragraphs intact.
    Zero oracle markers are included.
    """
    if not isinstance(section_paragraphs, list) or not section_paragraphs:
        raise SystemExit('refused: section_paragraphs must be a non-empty list of sentence lists')
    if target_para_idx < 0 or target_para_idx >= len(section_paragraphs):
        raise SystemExit(
            f'refused: target_para_idx={target_para_idx} out of range for section with {len(section_paragraphs)} paragraphs'
        )
    parts: list[str] = []
    for p_idx, para_sents in enumerate(section_paragraphs):
        if p_idx == target_para_idx:
            sents = target_override_sentences if target_override_sentences is not None else para_sents
            body = ' '.join(str(s) for s in sents).strip()
            if not body:
                raise SystemExit(f'refused: empty target paragraph at para_idx={target_para_idx}')
            parts.append(f'{TARGET_PARA_START} {body} {TARGET_PARA_END}')
        else:
            body = ' '.join(str(s) for s in para_sents).strip()
            if body:
                parts.append(body)
    return '\n\n'.join(parts)


def _extract_mv84_role_classes(plan: dict[str, Any]) -> list[str]:
    """Extract role classes from mv84/plan.json, supporting both top-level roles and legacy heads.role.classes."""
    return mv116._extract_mv84_role_classes(plan)


def _extract_mv84_mark_yes_idx(
    plan: dict[str, Any],
    required_marks: tuple[str, ...] = EVIDENCE_MARKS,
) -> dict[str, int]:
    """Extract binary mark 'yes' class indices from mv84/plan.json (supports top-level marks & heads.marks)."""
    if not isinstance(plan, dict):
        raise SystemExit('refused: mv84/plan.json must be a JSON object')

    top_marks = plan.get('marks')
    heads = plan.get('heads')
    heads_marks = heads.get('marks') if isinstance(heads, dict) else None

    top_list: list[str] | None = None
    if top_marks is not None:
        if not isinstance(top_marks, list) or not top_marks or not all(isinstance(x, str) and x.strip() for x in top_marks):
            raise SystemExit('refused: mv84/plan.json marks must be a non-empty list of strings')
        top_list = list(top_marks)

    leg_list: list[str] | None = None
    if heads_marks is not None:
        if not isinstance(heads_marks, dict) or not heads_marks:
            raise SystemExit('refused: mv84/plan.json heads.marks must be a non-empty dict')
        leg_list = list(heads_marks.keys())

    if top_list is None and leg_list is None:
        raise SystemExit('refused: mv84/plan.json missing marks and heads.marks')
    if top_list is not None and leg_list is not None and top_list != leg_list:
        raise SystemExit('refused: mv84/plan.json marks disagrees with heads.marks')

    mark_names = top_list if top_list is not None else leg_list
    assert mark_names is not None
    mark_set = set(mark_names)
    yes_idx: dict[str, int] = {}
    for m_name in required_marks:
        if m_name not in mark_set:
            raise SystemExit(f'refused: mv84/plan.json missing required evidence mark {m_name}')
        classes = None
        if isinstance(heads_marks, dict) and isinstance(heads_marks.get(m_name), dict):
            classes = heads_marks[m_name].get('classes')
        if classes is None:
            classes = ['no', 'yes']
        if not isinstance(classes, list) or 'yes' not in classes:
            raise SystemExit(f'refused: mv84/plan.json mark {m_name} classes missing "yes": {classes!r}')
        yes_idx[m_name] = list(classes).index('yes')
    return yes_idx


def _load_mv118_dataset(
    mv84_dir: Path,
    mv94_dir: Path,
    mv103_dir: Path,
    mv104_dir: Path,
) -> dict[str, Any]:
    """Reconstruct MV-104/MV-103/MV-94 pairs & B1 items with full-section [TARGET_PARA] context & MV-84 OOF evidence."""
    mv84_dir = Path(mv84_dir)
    mv94_dir = Path(mv94_dir)
    mv103_dir = Path(mv103_dir)
    mv104_dir = Path(mv104_dir)

    plan = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    role_classes = _extract_mv84_role_classes(plan)
    mark_yes_idx = _extract_mv84_mark_yes_idx(plan, EVIDENCE_MARKS)

    table_rows: list[dict] = []
    used_secs: set[tuple[str, str]] = set()
    mv84_fold_of_doc: dict[str, int] = {}
    with (mv84_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc, sec = str(row['doc']), str(row['section'])
            fold = int(row['fold'])
            if doc in mv84_fold_of_doc and mv84_fold_of_doc[doc] != fold:
                raise SystemExit(f'refused: inconsistent fold in mv84/table_compat.jsonl for doc {doc}')
            mv84_fold_of_doc[doc] = fold
            used_secs.add((doc, sec))
            table_rows.append(row)

    sec_meta_by_key: dict[tuple[str, str, int], tuple[int, int, int, str]] = {}
    section_paragraphs: dict[tuple[str, str], list[list[str]]] = {}
    section_global_idxs: dict[tuple[str, str], list[list[int]]] = {}
    global_idx = 0
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc, sec = str(obj['doc']), str(obj['section'])
            if (doc, sec) not in used_secs:
                continue
            local_sent = 0
            sec_paras: list[list[str]] = []
            sec_gidxs: list[list[int]] = []
            for p_idx, para in enumerate(obj['paragraphs']):
                frame = [str(text) for text in para['frame']]
                sec_paras.append(frame)
                p_gidxs: list[int] = []
                for in_p_idx, text in enumerate(frame):
                    sec_meta_by_key[(doc, sec, local_sent)] = (global_idx, int(p_idx), int(in_p_idx), text)
                    p_gidxs.append(global_idx)
                    local_sent += 1
                    global_idx += 1
                sec_gidxs.append(p_gidxs)
            section_paragraphs[(doc, sec)] = sec_paras
            section_global_idxs[(doc, sec)] = sec_gidxs
    total_sec_sents = global_idx

    # Load MV-84 OOF evidence mark probabilities (cites_source, quantified)
    with np.load(mv84_dir / 'predictions.npz', allow_pickle=False) as npz:
        if 'shared__role' not in npz:
            raise SystemExit('refused: mv84/predictions.npz missing shared__role')
        p_role_all = np.asarray(npz['shared__role'], dtype=np.float64)
        if p_role_all.ndim != 3 or p_role_all.shape[1] != total_sec_sents or p_role_all.shape[2] != len(role_classes):
            raise SystemExit(
                f'refused: shared__role shape {p_role_all.shape} != (K, {total_sec_sents}, {len(role_classes)})'
            )
        if not np.all(np.isfinite(p_role_all)):
            raise SystemExit('refused: non-finite values in mv84/predictions.npz shared__role')

        ev_prob_all = np.zeros(total_sec_sents, dtype=np.float64)
        for m_name in EVIDENCE_MARKS:
            k_name = f'shared__{m_name}'
            if k_name not in npz:
                raise SystemExit(f'refused: mv84/predictions.npz missing {k_name}')
            arr = np.asarray(npz[k_name], dtype=np.float64)
            if arr.ndim != 3 or arr.shape[1] != total_sec_sents or arr.shape[2] <= mark_yes_idx[m_name]:
                raise SystemExit(f'refused: {k_name} shape {arr.shape} invalid for total_sec_sents={total_sec_sents}')
            if not np.all(np.isfinite(arr)):
                raise SystemExit(f'refused: non-finite values in mv84/predictions.npz {k_name}')
            ev_prob_all = np.maximum(ev_prob_all, arr.mean(axis=0)[:, mark_yes_idx[m_name]])

    section_para_has_evidence: dict[tuple[str, str], list[bool]] = {
        sec_key: [
            any(float(ev_prob_all[g]) >= EVIDENCE_MARK_THRESHOLD for g in p_gidxs)
            for p_gidxs in sec_gidxs
        ]
        for sec_key, sec_gidxs in section_global_idxs.items()
    }

    eval_rows: list[dict] = []
    for eval_idx, row in enumerate(table_rows):
        doc, sec, sent = str(row['doc']), str(row['section']), int(row['sentence'])
        key = (doc, sec, sent)
        if key not in sec_meta_by_key:
            raise SystemExit(f'refused: mv84 table_compat row {key} missing from sections_compat.jsonl')
        _g_idx, p_idx, in_p_idx, text = sec_meta_by_key[key]
        eval_rows.append({
            'eval_idx': eval_idx,
            'doc': doc,
            'section': sec,
            'sent_idx': sent,
            'para_idx': p_idx,
            'in_para_idx': in_p_idx,
            'fold': int(row['fold']),
            'text': text,
        })

    all_docs = sorted(mv84_fold_of_doc)

    m94 = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    m103 = mtm._load_json(mv103_dir / 'funnel_manifest.json', 'mv103/funnel_manifest.json')
    m104 = mtm._load_json(mv104_dir / 'candidates_manifest.json', 'mv104/candidates_manifest.json')

    for tag, man in (('mv94', m94), ('mv103', m103), ('mv104', m104)):
        if list(man.get('all_docs') or []) != all_docs:
            raise SystemExit(f'refused: all_docs mismatch between mv84 and {tag} manifest')
        fmap = man.get('fold_of_doc')
        if isinstance(fmap, dict):
            if {str(k): int(v) for k, v in fmap.items()} != mv84_fold_of_doc:
                raise SystemExit(f'refused: fold_of_doc mismatch between mv84 and {tag} manifest')

    def _index_b2_pairs(man: dict, tag: str) -> dict[tuple[str, str, int], dict]:
        by_pid: dict[str, dict[str, dict]] = {}
        for it in man['part_b']['b2_items']:
            by_pid.setdefault(str(it['pair_id']), {})[str(it['condition'])] = it
        out_map: dict[tuple[str, str, int], dict] = {}
        for pid, conds in sorted(by_pid.items()):
            if set(conds.keys()) != {'intact', 'ablated'}:
                raise SystemExit(f'refused: incomplete B2 pair {pid} in {tag}')
            it_int = conds['intact']
            it_abl = conds['ablated']
            key_i = (str(it_int['doc']), str(it_int['section']), int(it_int['target_para_idx']))
            key_a = (str(it_abl['doc']), str(it_abl['section']), int(it_abl['target_para_idx']))
            if key_i != key_a:
                raise SystemExit(f'refused: B2 pair {pid} intact/ablated key mismatch in {tag}: {key_i} vs {key_a}')
            intact_txt = ' '.join(it_int['paragraphs'][int(it_int['target_para_idx'])])
            ablated_txt = ' '.join(it_abl['paragraphs'][int(it_abl['target_para_idx'])])
            if key_i in out_map:
                raise SystemExit(f'refused: duplicate B2 paragraph key {key_i} in {tag}')
            out_map[key_i] = {
                'pair_id': pid,
                'intact_item_id': str(it_int['item_id']),
                'ablated_item_id': str(it_abl['item_id']),
                'intact_text': intact_txt,
                'ablated_text': ablated_txt,
            }
        return out_map

    b2_map_94 = _index_b2_pairs(m94, 'mv94')
    b2_map_103 = _index_b2_pairs(m103, 'mv103')
    if b2_map_94 != b2_map_103:
        raise SystemExit('refused: mv94 and mv103 B2 parity items do not match verbatim')

    queries = list(m104['part_a']['queries'])
    if not queries:
        raise SystemExit('refused: mv104/candidates_manifest.json has no part_a queries')

    pairs: list[dict] = []
    seen_b2_keys: set[tuple[str, str, int]] = set()
    for q in queries:
        doc = str(q['doc'])
        sec = str(q['section'])
        p_idx = int(q['para_idx'])
        fold = int(q['fold'])
        if mv84_fold_of_doc.get(doc) != fold:
            raise SystemExit(f'refused: mv104 query {q["query_id"]} fold {fold} != mv84 fold {mv84_fold_of_doc.get(doc)}')
        rem_idxs = [int(i) for i in q['remaining_eval_idxs']]
        pos_idxs = [int(i) for i in q['pos_eval_idxs']]
        if not rem_idxs or not pos_idxs:
            raise SystemExit(f'refused: mv104 query {q["query_id"]} has empty remaining or pos eval_idxs')
        if set(rem_idxs) & set(pos_idxs):
            raise SystemExit(f'refused: mv104 query {q["query_id"]} has overlapping remaining and pos eval_idxs')

        all_para_idxs = sorted(rem_idxs + pos_idxs, key=lambda ei: int(eval_rows[ei]['in_para_idx']))
        rem_sorted = sorted(rem_idxs, key=lambda ei: int(eval_rows[ei]['in_para_idx']))
        for ei in all_para_idxs:
            r = eval_rows[ei]
            if (r['doc'], r['section'], int(r['para_idx'])) != (doc, sec, p_idx):
                raise SystemExit(
                    f'refused: mv104 query {q["query_id"]} eval_idx {ei} belongs to '
                    f'{(r["doc"], r["section"], r["para_idx"])} != {(doc, sec, p_idx)}'
                )
        rem_text = ' '.join(eval_rows[ei]['text'] for ei in rem_sorted)
        if rem_text != str(q['query_text']):
            raise SystemExit(f'refused: reconstructed rem_text mismatch vs mv104 query_text for {q["query_id"]}')

        sec_key = (doc, sec)
        if sec_key not in section_paragraphs or p_idx >= len(section_paragraphs[sec_key]):
            raise SystemExit(f'refused: mv104 query {q["query_id"]} paragraph {(doc, sec, p_idx)} missing from sections_compat.jsonl')
        sec_paras = section_paragraphs[sec_key]
        full_frame = sec_paras[p_idx]
        pos_in_para_set = {int(eval_rows[ei]['in_para_idx']) for ei in pos_idxs}
        ablated_frame = [s for i, s in enumerate(full_frame) if i not in pos_in_para_set]
        intact_para_text = ' '.join(full_frame)
        ablated_para_text = ' '.join(ablated_frame)

        in_b2 = bool(q['in_mv94_b2_slice'])
        mv94_pair_id = None
        mv94_intact_id = None
        mv94_ablated_id = None
        p_key = (doc, sec, p_idx)
        if in_b2:
            if p_key not in b2_map_103:
                raise SystemExit(f'refused: mv104 query {q["query_id"]} tagged in_mv94_b2_slice missing from mv94/mv103')
            b2_ref = b2_map_103[p_key]
            if intact_para_text != b2_ref['intact_text']:
                raise SystemExit(f'refused: B2 intact_text mismatch for {q["query_id"]} ({b2_ref["pair_id"]})')
            if ablated_para_text != b2_ref['ablated_text']:
                raise SystemExit(f'refused: B2 ablated_text mismatch for {q["query_id"]} ({b2_ref["pair_id"]})')
            mv94_pair_id = b2_ref['pair_id']
            mv94_intact_id = b2_ref['intact_item_id']
            mv94_ablated_id = b2_ref['ablated_item_id']
            seen_b2_keys.add(p_key)
        elif p_key in b2_map_103:
            raise SystemExit(f'refused: mv104 query {q["query_id"]} in mv94/mv103 B2 but in_mv94_b2_slice=False')

        intact_sec_text = format_section_with_target_para(sec_paras, p_idx)
        ablated_sec_text = format_section_with_target_para(
            sec_paras,
            p_idx,
            target_override_sentences=ablated_frame,
        )
        pairs.append({
            'query_id': str(q['query_id']),
            'doc': doc,
            'section': sec,
            'para_idx': p_idx,
            'fold': fold,
            'in_mv94_b2_slice': in_b2,
            'mv94_pair_id': mv94_pair_id,
            'mv94_intact_item_id': mv94_intact_id,
            'mv94_ablated_item_id': mv94_ablated_id,
            'intact_n_sents': len(full_frame),
            'ablated_n_sents': len(ablated_frame),
            'intact_text': intact_sec_text,
            'ablated_text': ablated_sec_text,
        })

    if seen_b2_keys != set(b2_map_103.keys()):
        raise SystemExit(
            f'refused: B2 slice parity mismatch (matched {len(seen_b2_keys)} vs expected {len(b2_map_103)})'
        )

    b1_94 = list(m94['part_b']['b1_items'])
    b1_103 = list(m103['part_b']['b1_items'])
    if len(b1_94) != len(b1_103) or not b1_103:
        raise SystemExit(f'refused: B1 item count mismatch mv94={len(b1_94)} vs mv103={len(b1_103)}')
    b1_items: list[dict] = []
    for it94, it103 in zip(b1_94, b1_103):
        t_p94 = int(it94['target_para_idx'])
        t_p103 = int(it103['target_para_idx'])
        txt94 = ' '.join(it94['paragraphs'][t_p94])
        txt103 = ' '.join(it103['paragraphs'][t_p103])
        if (
            str(it94['item_id']) != str(it103['item_id'])
            or str(it94['doc']) != str(it103['doc'])
            or str(it94['section']) != str(it103['section'])
            or t_p94 != t_p103
            or txt94 != txt103
        ):
            raise SystemExit(f'refused: B1 item mismatch between mv94 and mv103 at {it103.get("item_id")}')
        doc = str(it103['doc'])
        sec = str(it103['section'])
        if doc not in mv84_fold_of_doc:
            raise SystemExit(f'refused: B1 item {it103["item_id"]} doc {doc} missing from mv84 folds')
        sec_key = (doc, sec)
        if sec_key in section_paragraphs and t_p103 < len(section_paragraphs[sec_key]):
            sec_paras = section_paragraphs[sec_key]
            if ' '.join(sec_paras[t_p103]) != txt103:
                raise SystemExit(f'refused: B1 item {it103["item_id"]} text mismatch vs sections_compat.jsonl')
        else:
            sec_paras = [[str(s) for s in p] for p in it103['paragraphs']]
        b1_items.append({
            'item_id': str(it103['item_id']),
            'doc': doc,
            'section': sec,
            'para_idx': t_p103,
            'fold': int(mv84_fold_of_doc[doc]),
            'n_sents': len(sec_paras[t_p103]),
            'text': format_section_with_target_para(sec_paras, t_p103),
        })

    return {
        'all_docs': all_docs,
        'fold_of_doc': mv84_fold_of_doc,
        'pairs': pairs,
        'b1_items': b1_items,
        'section_paragraphs': section_paragraphs,
        'section_para_has_evidence': section_para_has_evidence,
    }


def select_length_debiased_intact_negatives(
    ds: dict[str, Any],
    *,
    fold: int,
    train_docs: set[str] | list[str],
    val_docs: set[str] | list[str],
    max_negatives: int = MAX_DEBIASED_NEGATIVES_PER_FOLD,
) -> list[dict[str, Any]]:
    """Select deterministic length-debiased intact negatives (y=0) strictly from train_docs.

    Draws strictly from train-fold non-B1 non-all_eligible paragraphs (including 1-sentence
    paragraphs) whose containing section has at least one MV-84 OOF evidence-bearing sentence in
    *another* paragraph of the same section. Explicitly asserts zero overlap with val_docs,
    zero overlap with B1 items, and zero overlap with all_eligible items.
    """
    train_set = set(train_docs)
    val_set = set(val_docs)
    if train_set & val_set:
        raise SystemExit(f'refused: train_docs and val_docs overlap on fold {fold}: {sorted(train_set & val_set)}')

    b1_keys = {(str(it['doc']), str(it['section']), int(it['para_idx'])) for it in ds['b1_items']}
    ae_keys = {(str(p['doc']), str(p['section']), int(p['para_idx'])) for p in ds['pairs']}
    sec_paras_map: dict[tuple[str, str], list[list[str]]] = ds['section_paragraphs']
    sec_ev_map: dict[tuple[str, str], list[bool]] = ds['section_para_has_evidence']

    len1_pool: list[dict[str, Any]] = []
    len_ge2_pool: list[dict[str, Any]] = []

    for sec_key in sorted(sec_paras_map.keys()):
        doc, sec = sec_key
        if doc not in train_set:
            continue
        if doc in val_set:
            raise SystemExit(f'refused: doc {doc} present in both train_docs and val_docs')
        sec_paras = sec_paras_map[sec_key]
        ev_flags = sec_ev_map.get(sec_key)
        if not ev_flags or len(ev_flags) != len(sec_paras):
            continue
        total_ev_paras = sum(1 for f in ev_flags if f)
        if total_ev_paras == 0:
            continue

        for p_idx, frame in enumerate(sec_paras):
            p_key = (doc, sec, p_idx)
            if p_key in b1_keys or p_key in ae_keys:
                continue
            other_ev_count = total_ev_paras - (1 if ev_flags[p_idx] else 0)
            if other_ev_count <= 0:
                continue
            if not frame or not ' '.join(frame).strip():
                continue
            rec = {
                'doc': doc,
                'section': sec,
                'para_idx': p_idx,
                'n_sents': len(frame),
                'text': format_section_with_target_para(sec_paras, p_idx),
            }
            if len(frame) == 1:
                len1_pool.append(rec)
            else:
                len_ge2_pool.append(rec)

    rng = random.Random(FIT_SEED_DEBIASED_BASE + int(fold))
    rng.shuffle(len1_pool)
    rng.shuffle(len_ge2_pool)

    cap = max(0, int(max_negatives))
    if cap == 0:
        return []
    if (len(len1_pool) + len(len_ge2_pool)) <= cap:
        selected = len1_pool + len_ge2_pool
    else:
        half = cap // 2
        take1 = min(len(len1_pool), half)
        take2 = min(len(len_ge2_pool), cap - take1)
        rem = cap - take1 - take2
        if rem > 0 and len(len1_pool) > take1:
            extra1 = min(len(len1_pool) - take1, rem)
            take1 += extra1
            rem -= extra1
        if rem > 0 and len(len_ge2_pool) > take2:
            extra2 = min(len(len_ge2_pool) - take2, rem)
            take2 += extra2
        selected = len1_pool[:take1] + len_ge2_pool[:take2]

    selected.sort(key=lambda r: (r['doc'], r['section'], int(r['para_idx'])))

    # Explicit post-selection fail-closed zero-leakage assertions
    for r in selected:
        p_key = (r['doc'], r['section'], int(r['para_idx']))
        if r['doc'] in val_set or r['doc'] not in train_set:
            raise SystemExit(f'refused: val-fold doc leakage in length-debiased negative {p_key}')
        if p_key in b1_keys:
            raise SystemExit(f'refused: B1 overlap in length-debiased negative {p_key}')
        if p_key in ae_keys:
            raise SystemExit(f'refused: all_eligible overlap in length-debiased negative {p_key}')
    return selected


# --- Step 2 Fast Layer: Two 5-Fold MV-84-Init ModernBERT-large Arms + Latency Benchmark -------------------------

def _grad_accum_denom(b_num: int, n_batches: int, accum: int) -> int:
    """Return micro-batch count in the gradient-accumulation window containing b_num."""
    a = max(1, int(accum))
    win_start = (int(b_num) // a) * a
    return max(1, min(a, int(n_batches) - win_start))


def _train_and_predict_fold_arm(
    *,
    fold: int,
    seed: int,
    arm_name: str,
    model_dir: Path,
    ckpt_path: Path,
    train_examples: list[tuple[str, float]],
    va_intact: list[str],
    va_ablated: list[str],
    va_b1: list[str],
    device: Any,
    use_bf16: bool,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
    run_latency_bench: bool,
    freeze_sha256: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any] | None]:
    """Train one fold of one ModernBERT-large full-section arm and emit OOF logits (+ optional fold-0 latency)."""
    import torch

    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_bf16:
        torch.cuda.manual_seed_all(seed)

    tokenizer, encoder, n_enc_keys, ignored_heads = mv114._load_mv84_init_modernbert_large(model_dir, ckpt_path)
    if hasattr(encoder, 'gradient_checkpointing_enable'):
        encoder.gradient_checkpointing_enable()
    model = mv114._make_paragraph_classifier(encoder, dropout=DROPOUT).to(device)

    loss_fn = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    accum = max(1, int(grad_accum_steps))
    micro_per_epoch = max(1, math.ceil(len(train_examples) / batch_size))
    updates_per_epoch = max(1, math.ceil(micro_per_epoch / accum))
    total_updates = max(1, updates_per_epoch * epochs)
    warmup_updates = math.ceil(total_updates * WARMUP_SHARE)

    update_done = 0
    epoch_losses: list[float] = []
    ep_rng = random.Random(seed)
    for _ep in range(epochs):
        model.train()
        order = list(range(len(train_examples)))
        ep_rng.shuffle(order)
        ep_loss_vals: list[float] = []
        opt.zero_grad(set_to_none=True)
        n_batches = math.ceil(len(order) / batch_size)
        for b_num, start in enumerate(range(0, len(order), batch_size)):
            b_idx = order[start:start + batch_size]
            b_texts = [train_examples[j][0] for j in b_idx]
            b_y = torch.tensor([train_examples[j][1] for j in b_idx], dtype=torch.float32, device=device)
            enc = tokenizer(
                b_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors='pt',
            )
            logits = model(
                enc['input_ids'].to(device),
                enc['attention_mask'].to(device),
                use_bf16=use_bf16,
            )
            raw_loss = loss_fn(logits, b_y)
            if not torch.isfinite(raw_loss):
                raise RuntimeError(
                    f'non-finite training loss in {arm_name} fold={fold} update={update_done}: {raw_loss.item()}'
                )
            ep_loss_vals.append(float(raw_loss.item()))
            is_accum_boundary = ((b_num + 1) % accum == 0) or ((b_num + 1) == n_batches)
            denom = _grad_accum_denom(b_num, n_batches, accum)
            (raw_loss / float(denom)).backward()
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scale = mv114._cosine_warmup_lr_scale(update_done, total_updates, warmup_updates)
                for pg in opt.param_groups:
                    pg['lr'] = float(LEARNING_RATE) * scale
                opt.step()
                opt.zero_grad(set_to_none=True)
                update_done += 1
            del enc, b_y, logits, raw_loss
        epoch_losses.append(float(np.mean(ep_loss_vals)) if ep_loss_vals else 0.0)

    model.zero_grad(set_to_none=True)
    del opt, loss_fn
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    if hasattr(model.encoder, 'gradient_checkpointing_disable'):
        model.encoder.gradient_checkpointing_disable()
    model.eval()

    def _predict_texts(texts: list[str]) -> np.ndarray:
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                enc = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors='pt',
                )
                logits = model(
                    enc['input_ids'].to(device),
                    enc['attention_mask'].to(device),
                    use_bf16=use_bf16,
                )
                preds.append(logits.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(preds) if preds else np.zeros(0, dtype=np.float64)

    int_logits = _predict_texts(va_intact)
    abl_logits = _predict_texts(va_ablated)
    b1_logits = _predict_texts(va_b1) if va_b1 else np.zeros(0, dtype=np.float64)

    latency_payload: dict[str, Any] | None = None
    if run_latency_bench:
        gc.collect()
        if use_bf16:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        bench_texts = va_intact + va_ablated
        pretok = [
            tokenizer(
                [t],
                padding=False,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors='pt',
            )
            for t in bench_texts
        ]
        with torch.no_grad():
            for enc_w in pretok[:LATENCY_WARMUP_SECTIONS]:
                _ = model(enc_w['input_ids'].to(device), enc_w['attention_mask'].to(device), use_bf16=use_bf16)
            if use_bf16:
                torch.cuda.synchronize(device)
            lat_ms: list[float] = []
            for enc_l in pretok:
                if use_bf16:
                    torch.cuda.synchronize(device)
                lt0 = time.perf_counter()
                _ = model(enc_l['input_ids'].to(device), enc_l['attention_mask'].to(device), use_bf16=use_bf16)
                if use_bf16:
                    torch.cuda.synchronize(device)
                lat_ms.append((time.perf_counter() - lt0) * 1000.0)
        lat_arr = np.asarray(lat_ms, dtype=np.float64)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if use_bf16 else 0.0
        )
        med_ms = float(np.median(lat_arr))
        share_u100 = float(np.mean(lat_arr <= LATENCY_BUDGET_MS))
        latency_payload = {
            'row': ROW,
            'gate': GATE,
            'freeze_sha256': freeze_sha256,
            'checkpoint_fold': fold,
            'checkpoint_arm': arm_name,
            'device': str(device),
            'card': torch.cuda.get_device_name(device) if use_bf16 else None,
            'precision': 'bfloat16_autocast' if use_bf16 else 'float32',
            'batch_size': 1,
            'max_length': MAX_LENGTH,
            'pure_inference_mode': True,
            'gradient_checkpointing_disabled_for_inference': True,
            'timing_scope': TIMING_SCOPE,
            'n_warmup': min(LATENCY_WARMUP_SECTIONS, len(pretok)),
            'n_sections': len(pretok),
            'median_ms': med_ms,
            'median_ms_per_section': med_ms,
            'p95_ms': float(np.percentile(lat_arr, 95)),
            'mean_ms': float(np.mean(lat_arr)),
            'pct_under_100ms': 100.0 * share_u100,
            'share_under_100ms': share_u100,
            'peak_vram_mb': peak_vram_mb,
        }

    arm_summary = {
        'seed': seed,
        'mv84_encoder_keys_loaded': n_enc_keys,
        'mv84_ignored_head_keys': len(ignored_heads),
        'n_train_examples': len(train_examples),
        'epoch_losses': epoch_losses,
        'wall_seconds': time.perf_counter() - t0,
    }

    del model, encoder
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return int_logits, abl_logits, b1_logits, arm_summary, latency_payload


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    mv114_dir: Path = MV114_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    grad_accum_steps: int = GRAD_ACCUM_STEPS,
    max_negatives_per_fold: int = MAX_DEBIASED_NEGATIVES_PER_FOLD,
) -> dict:
    """Step 2 Fast Layer: two 5-fold doc-held-out MV-84-init ModernBERT-large full-section arms + latency benchmark."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
        mv114_dir=mv114_dir,
        units_path=units_path,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    use_bf16 = device_str.startswith('cuda')
    precision = 'bfloat16_autocast' if use_bf16 else 'float32'
    t_start = time.perf_counter()

    ds = _load_mv118_dataset(
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
    )
    pairs = ds['pairs']
    b1_items = ds['b1_items']
    mv84_fold_of_doc = ds['fold_of_doc']
    mv84_plan_sha = ver['freeze']['upstream_sha256']['mv84']['plan.json']

    n_pairs = len(pairs)
    n_b1 = len(b1_items)
    pair_folds = np.asarray([int(p['fold']) for p in pairs], dtype=np.int64)
    b1_folds = np.asarray([int(it['fold']) for it in b1_items], dtype=np.int64)

    so_int_logits = np.full(n_pairs, np.nan, dtype=np.float64)
    so_abl_logits = np.full(n_pairs, np.nan, dtype=np.float64)
    so_b1_logits = np.full(n_b1, np.nan, dtype=np.float64)

    sd_int_logits = np.full(n_pairs, np.nan, dtype=np.float64)
    sd_abl_logits = np.full(n_pairs, np.nan, dtype=np.float64)
    sd_b1_logits = np.full(n_b1, np.nan, dtype=np.float64)

    fold_summaries: dict[str, dict] = {}
    latency_payload: dict | None = None

    for fold in range(N_FOLDS):
        fold_t0 = time.perf_counter()
        tr_idx = np.where(pair_folds != fold)[0]
        va_idx = np.where(pair_folds == fold)[0]
        b1_va_idx = np.where(b1_folds == fold)[0]

        train_docs = sorted({d for d, f in mv84_fold_of_doc.items() if f != fold})
        val_docs = sorted({d for d, f in mv84_fold_of_doc.items() if f == fold})

        ckpt_rel = f'fold-{fold}/shared-s{MV84_INIT_SEED}.safetensors'
        meta_rel = f'fold-{fold}/shared-s{MV84_INIT_SEED}.json'
        ckpt_path = mv84_dir / ckpt_rel
        ckpt_meta = mtm._load_json(mv84_dir / meta_rel, f'mv84/{meta_rel}')
        expected_weights_sha = ver['freeze']['upstream_sha256']['mv84'][ckpt_rel]

        mv114.assert_mv84_fold_match(
            fold=fold,
            train_docs=train_docs,
            val_docs=val_docs,
            mv84_fold_of_doc=mv84_fold_of_doc,
            ckpt_meta=ckpt_meta,
            expected_plan_sha256=mv84_plan_sha,
            expected_weights_sha256=expected_weights_sha,
        )

        va_intact = [pairs[i]['intact_text'] for i in va_idx]
        va_ablated = [pairs[i]['ablated_text'] for i in va_idx]
        va_b1 = [b1_items[i]['text'] for i in b1_va_idx]

        base_train_examples: list[tuple[str, float]] = []
        for i in tr_idx:
            base_train_examples.append((pairs[i]['intact_text'], 0.0))
            base_train_examples.append((pairs[i]['ablated_text'], 1.0))

        # Arm 1: mv118_sec_only_oof
        so_i, so_a, so_b, so_sum, _ = _train_and_predict_fold_arm(
            fold=fold,
            seed=FIT_SEED_SEC_ONLY_BASE + fold,
            arm_name='mv118_sec_only_oof',
            model_dir=model_dir,
            ckpt_path=ckpt_path,
            train_examples=base_train_examples,
            va_intact=va_intact,
            va_ablated=va_ablated,
            va_b1=va_b1,
            device=device,
            use_bf16=use_bf16,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            run_latency_bench=False,
            freeze_sha256=ver['freeze_sha256'],
        )
        so_int_logits[va_idx] = so_i
        so_abl_logits[va_idx] = so_a
        if len(b1_va_idx) > 0:
            so_b1_logits[b1_va_idx] = so_b

        # Arm 2: mv118_sec_debiased_oof (adds deterministic length-debiased intact negatives y=0)
        debiased_negs = select_length_debiased_intact_negatives(
            ds,
            fold=fold,
            train_docs=train_docs,
            val_docs=val_docs,
            max_negatives=max_negatives_per_fold,
        )
        debiased_train_examples = list(base_train_examples) + [(r['text'], 0.0) for r in debiased_negs]

        sd_i, sd_a, sd_b, sd_sum, fold_lat = _train_and_predict_fold_arm(
            fold=fold,
            seed=FIT_SEED_DEBIASED_BASE + fold,
            arm_name='mv118_sec_debiased_oof',
            model_dir=model_dir,
            ckpt_path=ckpt_path,
            train_examples=debiased_train_examples,
            va_intact=va_intact,
            va_ablated=va_ablated,
            va_b1=va_b1,
            device=device,
            use_bf16=use_bf16,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            run_latency_bench=(fold == 0),
            freeze_sha256=ver['freeze_sha256'],
        )
        sd_int_logits[va_idx] = sd_i
        sd_abl_logits[va_idx] = sd_a
        if len(b1_va_idx) > 0:
            sd_b1_logits[b1_va_idx] = sd_b

        if fold == 0 and fold_lat is not None:
            latency_payload = fold_lat
            ood._atomic_json(out / 'latency.json', latency_payload)

        fold_summaries[str(fold)] = {
            'mv84_init_checkpoint': ckpt_rel,
            'n_train_docs': len(train_docs),
            'n_val_docs': len(val_docs),
            'n_train_pairs': int(len(tr_idx)),
            'n_val_pairs': int(len(va_idx)),
            'n_val_b1': int(len(b1_va_idx)),
            'n_debiased_negatives': len(debiased_negs),
            'n_debiased_negatives_len1': sum(1 for r in debiased_negs if r['n_sents'] == 1),
            'n_debiased_negatives_len_ge2': sum(1 for r in debiased_negs if r['n_sents'] >= 2),
            'mv118_sec_only_oof': so_sum,
            'mv118_sec_debiased_oof': sd_sum,
            'wall_seconds': time.perf_counter() - fold_t0,
        }

    for lbl, arr in (
        ('sec_only_intact_logits', so_int_logits),
        ('sec_only_ablated_logits', so_abl_logits),
        ('sec_only_b1_logits', so_b1_logits),
        ('sec_debiased_intact_logits', sd_int_logits),
        ('sec_debiased_ablated_logits', sd_abl_logits),
        ('sec_debiased_b1_logits', sd_b1_logits),
    ):
        if not np.all(np.isfinite(arr)):
            raise SystemExit(f'refused: non-finite OOF logits produced by fit in {lbl}')

    npz_path = out / 'oof_predictions.npz'
    np.savez(
        npz_path,
        pair_ids=np.asarray([p['query_id'] for p in pairs]),
        pair_docs=np.asarray([p['doc'] for p in pairs]),
        pair_folds=pair_folds,
        in_mv94_b2_slice=np.asarray([p['in_mv94_b2_slice'] for p in pairs], dtype=bool),
        mv94_pair_ids=np.asarray([p['mv94_pair_id'] or '' for p in pairs]),
        intact_n_sents=np.asarray([int(p['intact_n_sents']) for p in pairs], dtype=np.int64),
        ablated_n_sents=np.asarray([int(p['ablated_n_sents']) for p in pairs], dtype=np.int64),
        sec_only_intact_logits=so_int_logits,
        sec_only_ablated_logits=so_abl_logits,
        sec_only_intact_probs=g05._sigmoid(so_int_logits),
        sec_only_ablated_probs=g05._sigmoid(so_abl_logits),
        sec_only_b1_logits=so_b1_logits,
        sec_only_b1_probs=g05._sigmoid(so_b1_logits),
        sec_debiased_intact_logits=sd_int_logits,
        sec_debiased_ablated_logits=sd_abl_logits,
        sec_debiased_intact_probs=g05._sigmoid(sd_int_logits),
        sec_debiased_ablated_probs=g05._sigmoid(sd_abl_logits),
        sec_debiased_b1_logits=sd_b1_logits,
        sec_debiased_b1_probs=g05._sigmoid(sd_b1_logits),
        b1_item_ids=np.asarray([it['item_id'] for it in b1_items]),
        b1_docs=np.asarray([it['doc'] for it in b1_items]),
        b1_folds=b1_folds,
        b1_n_sents=np.asarray([int(it['n_sents']) for it in b1_items], dtype=np.int64),
    )

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'oof_predictions_sha256': mtm._sha256_file(npz_path),
        'lease_id': slow._active_lease_id(),
        'device': device_str,
        'precision': precision,
        'zero_doc_leakage_verified': True,
        'mv84_fold_doc_match_verified': True,
        'n_docs': len(ds['all_docs']),
        'n_all_eligible_pairs': n_pairs,
        'n_len_ge2_both_pairs': sum(1 for p in pairs if p['intact_n_sents'] >= 2 and p['ablated_n_sents'] >= 2),
        'n_mv94_b2_pairs': sum(1 for p in pairs if p['in_mv94_b2_slice']),
        'n_b1_paragraphs': n_b1,
        'n_b1_len1': sum(1 for it in b1_items if it['n_sents'] == 1),
        'n_b1_len_ge2': sum(1 for it in b1_items if it['n_sents'] >= 2),
        'n_folds': N_FOLDS,
        'epochs': epochs,
        'batch_size': batch_size,
        'grad_accum_steps': grad_accum_steps,
        'max_length': MAX_LENGTH,
        'learning_rate': LEARNING_RATE,
        'wall_seconds': time.perf_counter() - t_start,
        'fold_summaries': fold_summaries,
        'latency': latency_payload,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2 Evaluation: MV-103/MV-104/MV-114 Parity Lock, B1 Stratification & 4-Axis Verdicts -------------------

def _verify_mv114_parity_and_extract_baseline(
    mv114_results: dict,
    *,
    n_docs: int,
    n_all_eligible: int,
    n_mv94_b2: int,
    n_b1_items: int,
    mv103_q38_b2_auc: float,
    mv103_q38_b1_mean: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify <= 1e-12 parity against pinned mv114/results.json and extract MV-114 baseline headline metrics."""
    max_diff = 0.0
    n_checked = 0

    for k, exp in (
        ('n_docs', n_docs),
        ('n_all_eligible_pairs', n_all_eligible),
        ('n_mv94_b2_pairs', n_mv94_b2),
        ('n_b1_paragraphs', n_b1_items),
    ):
        got = mv114_results.get(k, -1)
        if int(got) != int(exp):
            raise SystemExit(f'refused: MV-114 parity mismatch on {k}: {got} vs {exp}')
        n_checked += 1

    def _chk(label: str, got: object, exp: float) -> None:
        nonlocal max_diff, n_checked
        if not (_is_finite_num(got) and _is_finite_num(exp)):
            raise SystemExit(f'refused: non-finite MV-114 parity value on {label}: got={got!r}, exp={exp!r}')
        d = abs(float(got) - float(exp))
        max_diff = max(max_diff, d)
        n_checked += 1
        if d > PARITY_ATOL:
            raise SystemExit(f'refused: MV-114 parity failed on {label}: got={got}, exp={exp}, diff={d:.3e}')

    mv114_b2_arms = (mv114_results.get('mv94_b2_74_slice') or {}).get('arms') or {}
    mv114_b1_arms = (mv114_results.get('b1_unperturbed') or {}).get('arms') or {}
    mv114_ae_arms = (mv114_results.get('all_eligible_250') or {}).get('arms') or {}

    q38_b2_ref = ((mv114_b2_arms.get('mv103_decoupled_qwen38_27b') or {}).get('ablation_roc_auc') or {}).get('figure')
    q38_b1_ref = (mv114_b1_arms.get('mv103_decoupled_qwen38_27b') or {}).get('b1_flags_per_doc')
    _chk('mv114.mv103_q38.b2.ablation_roc_auc', q38_b2_ref, mv103_q38_b2_auc)
    _chk('mv114.mv103_q38.b1.b1_flags_per_doc', q38_b1_ref, mv103_q38_b1_mean)

    ae_auc = ((mv114_ae_arms.get('mv114_modernbert_large_oof') or {}).get('ablation_roc_auc') or {}).get('figure')
    b2_auc = ((mv114_b2_arms.get('mv114_modernbert_large_oof') or {}).get('ablation_roc_auc') or {}).get('figure')
    b1_050 = (mv114_b1_arms.get('mv114_modernbert_large_oof') or {}).get('b1_flags_per_doc')
    b1_070 = (mv114_b1_arms.get('mv114_modernbert_large_oof') or {}).get('b1_flags_per_doc_at_07')
    for lbl, val in (
        ('mv114.all_eligible.ablation_roc_auc', ae_auc),
        ('mv114.b2.ablation_roc_auc', b2_auc),
        ('mv114.b1_flags_per_doc', b1_050),
        ('mv114.b1_flags_per_doc_at_07', b1_070),
    ):
        if not _is_finite_num(val):
            raise SystemExit(f'refused: missing/non-finite MV-114 baseline metric {lbl}: {val!r}')

    parity_info = {'n_checked': n_checked, 'max_abs_diff': max_diff}
    baseline = {
        'arm': 'mv114_modernbert_large_oof',
        'all_eligible_ablation_roc_auc': float(ae_auc),
        'mv94_b2_ablation_roc_auc': float(b2_auc),
        'b1_flags_per_doc': float(b1_050),
        'b1_flags_per_doc_at_07': float(b1_070),
    }
    return parity_info, baseline


def evaluate_verdicts(
    all_eligible_250: dict,
    len_ge2_both: dict,
    mv94_b2_74_slice: dict,
    b1_unperturbed: dict,
    mv114_baseline: dict | None,
    latency: dict | None,
) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdicts for MV-118 (strictly fail-closed on None/NaN/inf/bool)."""
    ae_arms = all_eligible_250.get('arms', {}) if isinstance(all_eligible_250, dict) else {}
    len_arms = len_ge2_both.get('arms', {}) if isinstance(len_ge2_both, dict) else {}
    b2_arms = mv94_b2_74_slice.get('arms', {}) if isinstance(mv94_b2_74_slice, dict) else {}
    b2_diffs = mv94_b2_74_slice.get('paired_diffs', {}) if isinstance(mv94_b2_74_slice, dict) else {}
    b1_arms = b1_unperturbed.get('arms', {}) if isinstance(b1_unperturbed, dict) else {}

    def _metric_field(arms_dict: dict, arm: str, metric: str, field: str) -> object:
        a = arms_dict.get(arm)
        if not isinstance(a, dict):
            return None
        m = a.get(metric)
        if not isinstance(m, dict):
            return None
        return m.get(field)

    def _diff_ci_lo(key: str) -> object:
        d = b2_diffs.get(key)
        if not isinstance(d, dict):
            return None
        m = d.get('delta_ablation_roc_auc')
        if not isinstance(m, dict):
            return None
        return m.get('ci_lo')

    def _clears_ablation_bar(arms_dict: dict, arm: str) -> bool:
        fig = _metric_field(arms_dict, arm, 'ablation_roc_auc', 'figure')
        lo = _metric_field(arms_dict, arm, 'ablation_roc_auc', 'ci_lo')
        return (
            _is_finite_num(fig) and _is_finite_num(lo)
            and float(fig) >= ABLATION_MIN_ROC_AUC
            and float(lo) > ABLATION_MIN_ROC_AUC_CI_LO
        )

    def _clears_all_three(arm: str) -> bool:
        return (
            _clears_ablation_bar(ae_arms, arm)
            and _clears_ablation_bar(len_arms, arm)
            and _clears_ablation_bar(b2_arms, arm)
        )

    def _b1_val(arm: str, key: str, nested: str) -> object:
        blk = b1_arms.get(arm) if isinstance(b1_arms, dict) else None
        if not isinstance(blk, dict):
            return None
        sub = blk.get(nested)
        if isinstance(sub, dict) and isinstance(sub.get('flags_per_doc'), dict):
            return sub['flags_per_doc'].get('mean')
        return blk.get(key)

    # 1. g07_3_sec_ablation_verdict
    arms_clearing_all_three = [arm for arm in FAST_SEC_ARMS if _clears_all_three(arm)]
    arms_clearing_ae = [arm for arm in FAST_SEC_ARMS if _clears_ablation_bar(ae_arms, arm)]
    if arms_clearing_all_three:
        v_ablation = 'fast_sec_clears_ablation_and_len_ctrl_bar'
    elif arms_clearing_ae:
        v_ablation = 'fast_sec_clears_all_eligible_only'
    else:
        v_ablation = 'fast_sec_ablation_weak_or_null'

    # 2. g07_3_sec_b1_volume_verdict (same arm must clear ALL THREE ablation bars AND B1 bar)
    rescues_050 = False
    rescues_070 = False
    for arm in arms_clearing_all_three:
        b1_050 = _b1_val(arm, 'b1_flags_per_doc', 'p_ge_050')
        b1_070 = _b1_val(arm, 'b1_flags_per_doc_at_07', 'p_ge_070')
        if _is_finite_num(b1_050) and 0.0 <= float(b1_050) <= B1_MAX_FLAGS_PER_DOC:
            rescues_050 = True
        if _is_finite_num(b1_070) and 0.0 <= float(b1_070) <= B1_MAX_FLAGS_PER_DOC:
            rescues_070 = True

    if rescues_050:
        v_b1 = 'fast_sec_rescues_b1_to_actionable_bar'
    elif rescues_070:
        v_b1 = 'fast_sec_high_conf_rescues_b1'
    else:
        v_b1 = 'fast_sec_b1_still_unrescued'

    # 3. g07_3_sec_vs_mv103_and_mv114_verdict
    mv114_b1_ref = mv114_baseline.get('b1_flags_per_doc') if isinstance(mv114_baseline, dict) else None
    slow_b2_auc = _metric_field(b2_arms, 'mv103_decoupled_qwen38_27b', 'ablation_roc_auc', 'figure')
    beats_both = False
    cuts_b1_only = False
    if _is_finite_num(mv114_b1_ref):
        mv114_b1_f = float(mv114_b1_ref)
        for arm in arms_clearing_all_three:
            b1_050 = _b1_val(arm, 'b1_flags_per_doc', 'p_ge_050')
            if not (_is_finite_num(b1_050) and 0.0 <= float(b1_050) < mv114_b1_f):
                continue
            cuts_b1_only = True
            arm_b2_auc = _metric_field(b2_arms, arm, 'ablation_roc_auc', 'figure')
            delta_lo = _diff_ci_lo(f'{arm}_minus_mv103_decoupled_qwen38_27b')
            ge_mv103 = (
                _is_finite_num(arm_b2_auc) and _is_finite_num(slow_b2_auc)
                and float(arm_b2_auc) >= float(slow_b2_auc)
            )
            non_inf_mv103 = _is_finite_num(delta_lo) and float(delta_lo) >= FAST_VS_SLOW_DELTA_CI_LO_BAR
            if ge_mv103 or non_inf_mv103:
                beats_both = True

    if beats_both:
        v_vs = 'beats_mv103_and_cuts_mv114_b1'
    elif cuts_b1_only:
        v_vs = 'cuts_mv114_b1_below_mv103_auc'
    else:
        v_vs = 'no_b1_reduction_over_mv114'

    # 4. trained_latency_viability_verdict
    med_ms = None
    if isinstance(latency, dict):
        med_ms = latency.get('median_ms_per_section')
        if med_ms is None:
            med_ms = latency.get('median_ms')
    if _is_finite_num(med_ms) and 0.0 < float(med_ms) <= LATENCY_BUDGET_MS:
        v_lat = 'under_100ms_per_section'
    else:
        v_lat = 'above_100ms_per_section'

    return {
        'g07_3_sec_ablation_verdict': v_ablation,
        'g07_3_sec_b1_volume_verdict': v_b1,
        'g07_3_sec_vs_mv103_and_mv114_verdict': v_vs,
        'trained_latency_viability_verdict': v_lat,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    mv114_dir: Path = MV114_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 Evaluation: MV-103/MV-104/MV-114 parity lock, 5 primary arms, B1 strata & 4-axis verdicts."""
    out = Path(out)
    mv103_dir = Path(mv103_dir)
    mv104_dir = Path(mv104_dir)
    mv114_dir = Path(mv114_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
        mv114_dir=mv114_dir,
        units_path=units_path,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    frz_sha = ver['freeze_sha256']

    ds = _load_mv118_dataset(
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
    )
    all_docs: list[str] = ds['all_docs']
    pairs = ds['pairs']
    b1_items = ds['b1_items']

    fit_sum = mtm._load_json(out / 'fit_summary.json', 'mv118/fit_summary.json')
    if fit_sum.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    npz_path = out / 'oof_predictions.npz'
    if mtm._sha256_file(npz_path) != fit_sum.get('oof_predictions_sha256'):
        raise SystemExit('refused: oof_predictions.npz sha256 mismatch vs fit_summary.json')
    latency = mtm._load_json(out / 'latency.json', 'mv118/latency.json')
    if latency.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')

    with np.load(npz_path, allow_pickle=False) as npz:
        npz_pair_ids = [str(x) for x in npz['pair_ids'].tolist()]
        npz_b1_ids = [str(x) for x in npz['b1_item_ids'].tolist()]
        if npz_pair_ids != [p['query_id'] for p in pairs]:
            raise SystemExit('refused: oof_predictions.npz pair_ids mismatch vs dataset')
        if npz_b1_ids != [it['item_id'] for it in b1_items]:
            raise SystemExit('refused: oof_predictions.npz b1_item_ids mismatch vs dataset')
        intact_n_sents = np.asarray(npz['intact_n_sents'], dtype=np.int64)
        ablated_n_sents = np.asarray(npz['ablated_n_sents'], dtype=np.int64)
        b1_n_sents = np.asarray(npz['b1_n_sents'], dtype=np.int64)
        pair_folds = np.asarray(npz['pair_folds'], dtype=np.int64)
        b1_folds = np.asarray(npz['b1_folds'], dtype=np.int64)
        if not np.array_equal(intact_n_sents, np.asarray([int(p['intact_n_sents']) for p in pairs], dtype=np.int64)):
            raise SystemExit('refused: oof_predictions.npz intact_n_sents mismatch vs dataset')
        if not np.array_equal(ablated_n_sents, np.asarray([int(p['ablated_n_sents']) for p in pairs], dtype=np.int64)):
            raise SystemExit('refused: oof_predictions.npz ablated_n_sents mismatch vs dataset')
        if not np.array_equal(b1_n_sents, np.asarray([int(it['n_sents']) for it in b1_items], dtype=np.int64)):
            raise SystemExit('refused: oof_predictions.npz b1_n_sents mismatch vs dataset')
        if not np.array_equal(pair_folds, np.asarray([int(p['fold']) for p in pairs], dtype=np.int64)):
            raise SystemExit('refused: oof_predictions.npz pair_folds mismatch vs dataset')
        if not np.array_equal(b1_folds, np.asarray([int(it['fold']) for it in b1_items], dtype=np.int64)):
            raise SystemExit('refused: oof_predictions.npz b1_folds mismatch vs dataset')

        so_int_logits = np.asarray(npz['sec_only_intact_logits'], dtype=np.float64)
        so_abl_logits = np.asarray(npz['sec_only_ablated_logits'], dtype=np.float64)
        so_int_probs = np.asarray(npz['sec_only_intact_probs'], dtype=np.float64)
        so_abl_probs = np.asarray(npz['sec_only_ablated_probs'], dtype=np.float64)
        so_b1_logits = np.asarray(npz['sec_only_b1_logits'], dtype=np.float64)
        so_b1_probs = np.asarray(npz['sec_only_b1_probs'], dtype=np.float64)

        sd_int_logits = np.asarray(npz['sec_debiased_intact_logits'], dtype=np.float64)
        sd_abl_logits = np.asarray(npz['sec_debiased_ablated_logits'], dtype=np.float64)
        sd_int_probs = np.asarray(npz['sec_debiased_intact_probs'], dtype=np.float64)
        sd_abl_probs = np.asarray(npz['sec_debiased_ablated_probs'], dtype=np.float64)
        sd_b1_logits = np.asarray(npz['sec_debiased_b1_logits'], dtype=np.float64)
        sd_b1_probs = np.asarray(npz['sec_debiased_b1_probs'], dtype=np.float64)

    for name, arr in (
        ('sec_only_intact_logits', so_int_logits),
        ('sec_only_ablated_logits', so_abl_logits),
        ('sec_only_intact_probs', so_int_probs),
        ('sec_only_ablated_probs', so_abl_probs),
        ('sec_only_b1_logits', so_b1_logits),
        ('sec_only_b1_probs', so_b1_probs),
        ('sec_debiased_intact_logits', sd_int_logits),
        ('sec_debiased_ablated_logits', sd_abl_logits),
        ('sec_debiased_intact_probs', sd_int_probs),
        ('sec_debiased_ablated_probs', sd_abl_probs),
        ('sec_debiased_b1_logits', sd_b1_logits),
        ('sec_debiased_b1_probs', sd_b1_probs),
    ):
        if not np.all(np.isfinite(arr)):
            raise SystemExit(f'refused: non-finite values in oof_predictions.npz[{name}]')

    pair_docs = [p['doc'] for p in pairs]
    pair_folds = np.asarray([int(p['fold']) for p in pairs], dtype=np.int64)
    b1_docs = [it['doc'] for it in b1_items]
    b1_folds = np.asarray([int(it['fold']) for it in b1_items], dtype=np.int64)

    # Strictly OOF Platt calibration on all_eligible_250 for mv118_sec_debiased_oof
    cal_int_p, cal_abl_p, cal_b1_p, platt_fold_info = mv114._fit_oof_l2_logistic(
        sd_int_logits, sd_abl_logits, pair_folds, sd_b1_logits, b1_folds,
    )

    # Canonical MV-94/MV-103 B2 74-pair slice
    b2_idx_by_pid = {
        str(p['mv94_pair_id']): idx
        for idx, p in enumerate(pairs)
        if p['in_mv94_b2_slice']
    }
    b2_pids = sorted(b2_idx_by_pid)
    b2_sel = np.asarray([b2_idx_by_pid[pid] for pid in b2_pids], dtype=np.int64)
    b2_pair_docs = [pairs[i]['doc'] for i in b2_sel]
    b2_pair_folds = pair_folds[b2_sel]
    b2_y = np.asarray([0] * len(b2_pids) + [1] * len(b2_pids), dtype=np.int8)

    # Load MV-103 Part B decoupled journals
    j_q4 = mv96._load_ok_journal(mv103_dir / 'part_b_qwen4_35b.jsonl', 'mv103/part_b_qwen4_35b.jsonl')
    j_q38 = mv96._load_ok_journal(mv103_dir / 'part_b_qwen38_27b.jsonl', 'mv103/part_b_qwen38_27b.jsonl')

    req_b_ids = [it['item_id'] for it in b1_items]
    for i in b2_sel:
        req_b_ids.append(str(pairs[i]['mv94_intact_item_id']))
        req_b_ids.append(str(pairs[i]['mv94_ablated_item_id']))
    for arm_lbl, jm in (('qwen4_35b', j_q4), ('qwen38_27b', j_q38)):
        missing = [iid for iid in req_b_ids if iid not in jm]
        if missing:
            raise SystemExit(f'refused: {len(missing)} Part B items missing ok entries in mv103 {arm_lbl}')

    # Recompute all 6 MV-103 Part B decoupled arms for exact <= 1e-12 parity verification
    dec_raw: dict[str, dict[str, np.ndarray]] = {}
    mv103_recomputed: dict[str, dict] = {}
    for short_tag, jm in (('qwen4', j_q4), ('qwen38', j_q38)):
        b1_u = np.asarray([1 if jm[it['item_id']]['unsupported'] else 0 for it in b1_items], dtype=np.int8)
        b1_ea = np.asarray([(10.0 - float(jm[it['item_id']]['evidence_support_score'])) / 10.0 for it in b1_items], dtype=np.float64)
        b1_cg = np.asarray([
            ((10.0 - float(jm[it['item_id']]['evidence_support_score'])) / 10.0)
            if jm[it['item_id']]['makes_substantive_claim'] else 0.0
            for it in b1_items
        ], dtype=np.float64)
        b2_iu = np.asarray([1.0 if jm[str(pairs[i]['mv94_intact_item_id'])]['unsupported'] else 0.0 for i in b2_sel], dtype=np.float64)
        b2_au = np.asarray([1.0 if jm[str(pairs[i]['mv94_ablated_item_id'])]['unsupported'] else 0.0 for i in b2_sel], dtype=np.float64)
        b2_iea = np.asarray([(10.0 - float(jm[str(pairs[i]['mv94_intact_item_id'])]['evidence_support_score'])) / 10.0 for i in b2_sel], dtype=np.float64)
        b2_aea = np.asarray([(10.0 - float(jm[str(pairs[i]['mv94_ablated_item_id'])]['evidence_support_score'])) / 10.0 for i in b2_sel], dtype=np.float64)
        b2_icg = np.asarray([
            ((10.0 - float(jm[str(pairs[i]['mv94_intact_item_id'])]['evidence_support_score'])) / 10.0)
            if jm[str(pairs[i]['mv94_intact_item_id'])]['makes_substantive_claim'] else 0.0
            for i in b2_sel
        ], dtype=np.float64)
        b2_acg = np.asarray([
            ((10.0 - float(jm[str(pairs[i]['mv94_ablated_item_id'])]['evidence_support_score'])) / 10.0)
            if jm[str(pairs[i]['mv94_ablated_item_id'])]['makes_substantive_claim'] else 0.0
            for i in b2_sel
        ], dtype=np.float64)
        dec_raw[short_tag] = {
            'b1_u': b1_u, 'b1_ea': b1_ea, 'b1_cg': b1_cg,
            'b2_iu': b2_iu, 'b2_au': b2_au,
            'b2_iea': b2_iea, 'b2_aea': b2_aea,
            'b2_icg': b2_icg, 'b2_acg': b2_acg,
        }
        for fam, b1_sc, b2_isc, b2_asc in (
            (f'decoupled_claim_gated_{short_tag}', b1_cg, b2_icg, b2_acg),
            (f'decoupled_evidence_absence_{short_tag}', b1_ea, b2_iea, b2_aea),
        ):
            mv103_recomputed[fam] = mv103._eval_decoupled_part_b_arm(
                b1_bin=b1_u,
                b1_score_ge_07=(b1_sc >= 0.7 - SCORE_EPS).astype(np.int8),
                b1_score_ge_08=(b1_sc >= 0.8 - SCORE_EPS).astype(np.int8),
                b1_docs=b1_docs,
                b1_reasons=None,
                intact_flag=b2_iu,
                ablated_flag=b2_au,
                b2_scores=np.concatenate([b2_isc, b2_asc]),
                b2_y=b2_y,
                pair_docs=b2_pair_docs,
                all_docs=all_docs,
                draws=bootstrap_draws,
                seed=mv103.BOOT_SEED_B,
            )

    b1_both = (dec_raw['qwen4']['b1_u'] == 1) & (dec_raw['qwen38']['b1_u'] == 1)
    b2_ib = (dec_raw['qwen4']['b2_iu'] + dec_raw['qwen38']['b2_iu']) >= 2.0
    b2_ab = (dec_raw['qwen4']['b2_au'] + dec_raw['qwen38']['b2_au']) >= 2.0
    for fam, k1, ki, ka in (
        ('decoupled_claim_gated_2m_qwen', 'b1_cg', 'b2_icg', 'b2_acg'),
        ('decoupled_evidence_absence_2m_qwen', 'b1_ea', 'b2_iea', 'b2_aea'),
    ):
        b1_sc = 0.5 * (dec_raw['qwen4'][k1] + dec_raw['qwen38'][k1])
        b1_bin = (b1_both | (b1_sc >= 0.7 - SCORE_EPS)).astype(np.int8)
        b2_isc = 0.5 * (dec_raw['qwen4'][ki] + dec_raw['qwen38'][ki])
        b2_asc = 0.5 * (dec_raw['qwen4'][ka] + dec_raw['qwen38'][ka])
        b2_i = (b2_ib | (b2_isc >= 0.7 - SCORE_EPS)).astype(np.float64)
        b2_a = (b2_ab | (b2_asc >= 0.7 - SCORE_EPS)).astype(np.float64)
        mv103_recomputed[fam] = mv103._eval_decoupled_part_b_arm(
            b1_bin=b1_bin,
            b1_score_ge_07=(b1_sc >= 0.7 - SCORE_EPS).astype(np.int8),
            b1_score_ge_08=(b1_sc >= 0.8 - SCORE_EPS).astype(np.int8),
            b1_docs=b1_docs,
            b1_reasons=None,
            intact_flag=b2_i,
            ablated_flag=b2_a,
            b2_scores=np.concatenate([b2_isc, b2_asc]),
            b2_y=b2_y,
            pair_docs=b2_pair_docs,
            all_docs=all_docs,
            draws=bootstrap_draws,
            seed=mv103.BOOT_SEED_B,
        )

    mv103_results = mtm._load_json(mv103_dir / 'results.json', 'mv103/results.json')
    mv104_results = mtm._load_json(mv104_dir / 'results.json', 'mv104/results.json')
    mv114_results = mtm._load_json(mv114_dir / 'results.json', 'mv114/results.json')

    p_103_104 = mv114._verify_upstream_parity(
        mv103_results, mv104_results, len(pairs), len(b2_pids), mv103_recomputed, n_b1_items=len(b1_items),
    )
    q38_b2_auc = float(mv103_recomputed['decoupled_evidence_absence_qwen38']['b2_ablation']['ablation_roc_auc']['figure'])
    q38_b1_mean = float(mv103_recomputed['decoupled_evidence_absence_qwen38']['b1_unperturbed']['unsupported_binary']['flags_per_doc']['mean'])
    p_114, mv114_baseline = _verify_mv114_parity_and_extract_baseline(
        mv114_results,
        n_docs=len(all_docs),
        n_all_eligible=len(pairs),
        n_mv94_b2=len(b2_pids),
        n_b1_items=len(b1_items),
        mv103_q38_b2_auc=q38_b2_auc,
        mv103_q38_b1_mean=q38_b1_mean,
    )
    parity_checks = {
        'ok': True,
        'n_checked': int(p_103_104['n_checked']) + int(p_114['n_checked']),
        'n_checked_mv103_mv104': int(p_103_104['n_checked']),
        'n_checked_mv114': int(p_114['n_checked']),
        'max_abs_diff': max(float(p_103_104['max_abs_diff']), float(p_114['max_abs_diff'])),
        'atol': PARITY_ATOL,
    }

    # Strictly OOF two-layer L2-logistic fusions on mv94_b2_74_slice -> predicts mv94_b2_74_slice & B1
    tl38_int_p, tl38_abl_p, tl38_b1_p, tl38_fold_info = mv114._fit_oof_l2_logistic(
        np.column_stack([sd_int_logits[b2_sel], dec_raw['qwen38']['b2_iea']]),
        np.column_stack([sd_abl_logits[b2_sel], dec_raw['qwen38']['b2_aea']]),
        b2_pair_folds,
        np.column_stack([sd_b1_logits, dec_raw['qwen38']['b1_ea']]),
        b1_folds,
    )
    tl2m_int_p, tl2m_abl_p, tl2m_b1_p, tl2m_fold_info = mv114._fit_oof_l2_logistic(
        np.column_stack([sd_int_logits[b2_sel], dec_raw['qwen4']['b2_iea'], dec_raw['qwen38']['b2_iea']]),
        np.column_stack([sd_abl_logits[b2_sel], dec_raw['qwen4']['b2_aea'], dec_raw['qwen38']['b2_aea']]),
        b2_pair_folds,
        np.column_stack([sd_b1_logits, dec_raw['qwen4']['b1_ea'], dec_raw['qwen38']['b1_ea']]),
        b1_folds,
    )

    fast_arm_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        'mv118_sec_only_oof': (
            so_int_probs, so_abl_probs,
            (so_int_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (so_abl_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'mv118_sec_debiased_oof': (
            sd_int_probs, sd_abl_probs,
            (sd_int_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (sd_abl_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'mv118_sec_debiased_cal_oof': (
            cal_int_p, cal_abl_p,
            (cal_int_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (cal_abl_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
    }

    # 1. all_eligible_250 evaluation
    all_eligible_arms = {
        arm: mv114._eval_b2_arm_metrics(isc, asc, ifl, afl, pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED)
        for arm, (isc, asc, ifl, afl) in fast_arm_arrays.items()
    }
    ae_diffs = {
        'mv118_sec_debiased_oof_minus_mv118_sec_only_oof': mv114._paired_b2_diff(
            *fast_arm_arrays['mv118_sec_debiased_oof'],
            *fast_arm_arrays['mv118_sec_only_oof'],
            pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 25,
        ),
    }
    all_eligible_res = {
        'n_pairs': len(pairs),
        'n_items': 2 * len(pairs),
        'arms': all_eligible_arms,
        'paired_diffs': ae_diffs,
    }

    # 2. len_ge2_both evaluation (strictly length-controlled: intact_n_sents >= 2 & ablated_n_sents >= 2)
    len_ge2_sel = np.where((intact_n_sents >= 2) & (ablated_n_sents >= 2))[0]
    len_ge2_docs = [pair_docs[i] for i in len_ge2_sel]
    len_ge2_arms = (
        {
            arm: mv114._eval_b2_arm_metrics(
                isc[len_ge2_sel], asc[len_ge2_sel], ifl[len_ge2_sel], afl[len_ge2_sel],
                len_ge2_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 50,
            )
            for arm, (isc, asc, ifl, afl) in fast_arm_arrays.items()
        }
        if len(len_ge2_sel) > 0 else {}
    )
    len_ge2_diffs = (
        {
            'mv118_sec_debiased_oof_minus_mv118_sec_only_oof': mv114._paired_b2_diff(
                *(a[len_ge2_sel] for a in fast_arm_arrays['mv118_sec_debiased_oof']),
                *(a[len_ge2_sel] for a in fast_arm_arrays['mv118_sec_only_oof']),
                len_ge2_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 75,
            ),
        }
        if len(len_ge2_sel) > 0 else {}
    )
    len_ge2_res = {
        'n_pairs': int(len(len_ge2_sel)),
        'n_items': int(2 * len(len_ge2_sel)),
        'arms': len_ge2_arms,
        'paired_diffs': len_ge2_diffs,
    }

    # 3. mv94_b2_74_slice evaluation (5 primary arms + 3 MV-103 baselines + paired diffs)
    b2_2m_isc = 0.5 * (dec_raw['qwen4']['b2_iea'] + dec_raw['qwen38']['b2_iea'])
    b2_2m_asc = 0.5 * (dec_raw['qwen4']['b2_aea'] + dec_raw['qwen38']['b2_aea'])
    b2_2m_iflag = (b2_ib | (b2_2m_isc >= 0.7 - SCORE_EPS)).astype(np.float64)
    b2_2m_aflag = (b2_ab | (b2_2m_asc >= 0.7 - SCORE_EPS)).astype(np.float64)

    b2_arm_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        arm: (isc[b2_sel], asc[b2_sel], ifl[b2_sel], afl[b2_sel])
        for arm, (isc, asc, ifl, afl) in fast_arm_arrays.items()
    }
    b2_arm_arrays['two_layer_mv118_decoupled_qwen38_oof'] = (
        tl38_int_p, tl38_abl_p,
        (tl38_int_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        (tl38_abl_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
    )
    b2_arm_arrays['two_layer_mv118_decoupled_qwen2m_oof'] = (
        tl2m_int_p, tl2m_abl_p,
        (tl2m_int_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        (tl2m_abl_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
    )
    b2_arm_arrays['mv103_decoupled_qwen38_27b'] = (
        dec_raw['qwen38']['b2_iea'], dec_raw['qwen38']['b2_aea'],
        dec_raw['qwen38']['b2_iu'], dec_raw['qwen38']['b2_au'],
    )
    b2_arm_arrays['mv103_decoupled_qwen4_35b'] = (
        dec_raw['qwen4']['b2_iea'], dec_raw['qwen4']['b2_aea'],
        dec_raw['qwen4']['b2_iu'], dec_raw['qwen4']['b2_au'],
    )
    b2_arm_arrays['mv103_decoupled_2m_qwen'] = (
        b2_2m_isc, b2_2m_asc, b2_2m_iflag, b2_2m_aflag,
    )

    b2_arms_out = {
        arm: mv114._eval_b2_arm_metrics(isc, asc, ifl, afl, b2_pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 100)
        for arm, (isc, asc, ifl, afl) in b2_arm_arrays.items()
    }

    b2_paired_diffs: dict[str, dict] = {}
    for cand in PRIMARY_ARMS:
        c_i, c_a, c_if, c_af = b2_arm_arrays[cand]
        for base in ('mv103_decoupled_qwen38_27b', 'mv103_decoupled_qwen4_35b'):
            b_i, b_a, b_if, b_af = b2_arm_arrays[base]
            b2_paired_diffs[f'{cand}_minus_{base}'] = mv114._paired_b2_diff(
                c_i, c_a, c_if, c_af, b_i, b_a, b_if, b_af,
                b2_pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 200,
            )

    b2_slice_res = {
        'n_pairs': len(b2_pids),
        'n_items': 2 * len(b2_pids),
        'arms': b2_arms_out,
        'paired_diffs': b2_paired_diffs,
    }

    # 4. B1 unperturbed 374 C5_high_conf paragraphs evaluation + explicit b1_len1 / b1_len_ge2 stratification
    b1_2m_sc = 0.5 * (dec_raw['qwen4']['b1_ea'] + dec_raw['qwen38']['b1_ea'])
    b1_2m_bin = (b1_both | (b1_2m_sc >= 0.7 - SCORE_EPS)).astype(np.int8)

    b1_flag_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {
        'mv118_sec_only_oof': (
            (so_b1_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (so_b1_probs >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
        ),
        'mv118_sec_debiased_oof': (
            (sd_b1_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (sd_b1_probs >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
        ),
        'mv118_sec_debiased_cal_oof': (
            (cal_b1_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (cal_b1_p >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
        ),
        'two_layer_mv118_decoupled_qwen38_oof': (
            (tl38_b1_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (tl38_b1_p >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
        ),
        'two_layer_mv118_decoupled_qwen2m_oof': (
            (tl2m_b1_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (tl2m_b1_p >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
        ),
        # Note: mv103_* baseline arms store MV-103's unsupported_binary decision under p_ge_050
        'mv103_decoupled_qwen38_27b': (
            dec_raw['qwen38']['b1_u'],
            (dec_raw['qwen38']['b1_ea'] >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
        ),
        'mv103_decoupled_qwen4_35b': (
            dec_raw['qwen4']['b1_u'],
            (dec_raw['qwen4']['b1_ea'] >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
        ),
        'mv103_decoupled_2m_qwen': (
            b1_2m_bin,
            (b1_2m_sc >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
        ),
    }

    def _eval_b1_subset(sel_idx: np.ndarray, seed_off: int) -> dict[str, Any]:
        sub_docs = [b1_docs[i] for i in sel_idx]
        arms_sub = {
            arm: mv114._eval_b1_arm_metrics(
                f05[sel_idx], f07[sel_idx], sub_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + seed_off,
            )
            for arm, (f05, f07) in b1_flag_pairs.items()
        }
        return {
            'n_paragraphs': int(len(sel_idx)),
            'arms': arms_sub,
        }

    all_b1_idx = np.arange(len(b1_items), dtype=np.int64)
    b1_len1_idx = np.where(b1_n_sents == 1)[0]
    b1_len_ge2_idx = np.where(b1_n_sents >= 2)[0]

    b1_all = _eval_b1_subset(all_b1_idx, 300)
    b1_res = {
        'n_paragraphs': len(b1_items),
        'arms': b1_all['arms'],
        'b1_len1': _eval_b1_subset(b1_len1_idx, 350),
        'b1_len_ge2': _eval_b1_subset(b1_len_ge2_idx, 400),
    }

    verdicts = evaluate_verdicts(
        all_eligible_res, len_ge2_res, b2_slice_res, b1_res, mv114_baseline, latency,
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': frz_sha,
        'record_sha256': ver['record_sha256'],
        'bootstrap_draws': int(bootstrap_draws),
        'seeds': _seeds_dict(),
        'n_docs': len(all_docs),
        'n_all_eligible_pairs': len(pairs),
        'n_len_ge2_both_pairs': int(len(len_ge2_sel)),
        'n_mv94_b2_pairs': len(b2_pids),
        'n_b1_paragraphs': len(b1_items),
        'n_b1_len1': int(len(b1_len1_idx)),
        'n_b1_len_ge2': int(len(b1_len_ge2_idx)),
        'parity_checks': parity_checks,
        'mv114_baseline': mv114_baseline,
        'latency': latency,
        'oof_logistic_folds': {
            'mv118_sec_debiased_cal_oof': platt_fold_info,
            'two_layer_mv118_decoupled_qwen38_oof': tl38_fold_info,
            'two_layer_mv118_decoupled_qwen2m_oof': tl2m_fold_info,
        },
        'all_eligible_250': all_eligible_res,
        'len_ge2_both': len_ge2_res,
        'mv94_b2_74_slice': b2_slice_res,
        'b1_unperturbed': b1_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-118: D-112 G-07.3 Section-Context & Length-Debiased Fine-Tuned MV-84-Init ModernBERT-large Rescue',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv103-dir', type=Path, default=MV103_DIR)
        p.add_argument('--mv104-dir', type=Path, default=MV104_DIR)
        p.add_argument('--mv114-dir', type=Path, default=MV114_DIR)
        p.add_argument('--units-path', type=Path, default=UNITS_PATH)
        p.add_argument('--model-dir', type=Path, default=MODEL_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'fit', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'fit':
            sp.add_argument('--epochs', type=int, default=EPOCHS)
            sp.add_argument('--batch-size', type=int, default=BATCH_SIZE)
            sp.add_argument('--grad-accum-steps', type=int, default=GRAD_ACCUM_STEPS)
            sp.add_argument('--max-negatives-per-fold', type=int, default=MAX_DEBIASED_NEGATIVES_PER_FOLD)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv94_dir=args.mv94_dir,
        mv103_dir=args.mv103_dir,
        mv104_dir=args.mv104_dir,
        mv114_dir=args.mv114_dir,
        units_path=args.units_path,
        model_dir=args.model_dir,
        record_path=rec,
        expected_sha256=DEFAULT_EXPECTED_SHA256,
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
    elif args.cmd == 'fit':
        res = fit(
            **common,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            max_negatives_per_fold=args.max_negatives_per_fold,
        )
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_all_eligible_pairs': res['n_all_eligible_pairs'],
            'n_len_ge2_both_pairs': res['n_len_ge2_both_pairs'],
            'n_mv94_b2_pairs': res['n_mv94_b2_pairs'],
            'n_b1_paragraphs': res['n_b1_paragraphs'],
            'n_docs': res['n_docs'],
            'latency': res['latency'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_all_eligible_pairs': res['n_all_eligible_pairs'],
            'n_len_ge2_both_pairs': res['n_len_ge2_both_pairs'],
            'n_mv94_b2_pairs': res['n_mv94_b2_pairs'],
            'parity_max_abs_diff': res['parity_checks']['max_abs_diff'],
            'verdicts': res['verdicts'],
        }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
