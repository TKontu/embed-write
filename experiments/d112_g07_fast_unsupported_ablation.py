"""MV-114: D-112 G-07.3 Fast-Layer MV-84-Init ModernBERT-large Unsupported-Claim & Evidence-Ablation
Detector + Two-Layer Decoupled-Grounding Fusion.

Reuses MV-104's exact frozen 250 all_eligible grounded claim+evidence paragraphs (500 paired intact
vs ablated items, including MV-94/MV-103's exact 74-pair B2 parity slice [148 items], plus
MV-94/MV-103's 374 unperturbed B1 C5_high_conf paragraphs across 24 non-MV-33 discovery docs /
5 verbatim MV-84 folds; zero new LLM calls; private test_half untouched; 100% offline I9; $0.00 USD)
to test whether:
  (1) a 5-fold doc-held-out fine-tuned MV-84-init ModernBERT-large (395M) evidence-ablation detector
      (initialized from each fold's own MV-84 encoder checkpoint fold-{k}/shared-s84001.safetensors,
      strictly fold != k training docs only, zero document leakage, max_length=1024, bfloat16,
      gradient_checkpointing during training / disabled during inference) brings MV-103 Part B's
      slow-LLM decoupled-grounding G-07.3 breakthrough into <= 100 ms/paragraph fast-layer inference,
  (2) strictly OOF Platt calibration (mv114_modernbert_large_cal_oof) and zero-new-LLM-cost strictly
      OOF two-layer L2-logistic fusions combining ModernBERT-large logits with reused audited MV-103
      decoupled-grounding scores (two_layer_mv114_decoupled_qwen38_oof,
      two_layer_mv114_decoupled_qwen2m_oof) match or improve upon slow MV-103.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115,
I9) — NOT a G-07 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment,
keeps private test_half completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 28 pinned
upstream files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ file, NEVER call
``numpy.load``, NEVER load model weights, run 0 GPU fits, and send 0 LLM requests ($0.00 USD).
Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv114-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-07 passes::

    python -m experiments.d112_g07_fast_unsupported_ablation freeze --out /work/embed-write/output/moves/mv114-r313
    python -m experiments.d112_g07_fast_unsupported_ablation verify-freeze --out /work/embed-write/output/moves/mv114-r313
    python -m experiments.d112_g07_fast_unsupported_ablation fit --out /work/embed-write/output/moves/mv114-r313
    python -m experiments.d112_g07_fast_unsupported_ablation evaluate --out /work/embed-write/output/moves/mv114-r313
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
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-114'
GATE = 'd112_g07_fast_unsupported_ablation'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g07-fast-unsupported-ablation-v1'

MV84_DIR = mv99.MV84_DIR
MV94_DIR = slow.OUT
MV103_DIR = mv103.OUT
MV104_DIR = mv104.OUT
UNITS_PATH = slow.UNITS_PATH
MODEL_DIR = mv99.MODEL_DIR
TRAIN_PYTHON = mv99.TRAIN_PYTHON
OUT = Path('/work/embed-write/output/moves/mv114-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MV84_INIT_SEED = mv99.MV84_INIT_SEED  # 84001
EXPECTED_MV84_ENCODER_KEYS_COUNT = 170

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'oof_predictions.npz',
    'fit_summary.json',
    'latency.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'plan.json',
    'predictions.npz',
    'sections_compat.jsonl',
    'table_compat.jsonl',
    'fold-0/shared-s84001.safetensors',
    'fold-0/shared-s84001.json',
    'fold-1/shared-s84001.safetensors',
    'fold-1/shared-s84001.json',
    'fold-2/shared-s84001.safetensors',
    'fold-2/shared-s84001.json',
    'fold-3/shared-s84001.safetensors',
    'fold-3/shared-s84001.json',
    'fold-4/shared-s84001.safetensors',
    'fold-4/shared-s84001.json',
)

MV94_PINNED_FILES = (
    'funnel_manifest.json',
    'results.json',
)

MV103_PINNED_FILES = (
    'funnel_manifest.json',
    'part_b_qwen4_35b.jsonl',
    'part_b_qwen38_27b.jsonl',
    'results.json',
)

MV104_PINNED_FILES = (
    'candidates_manifest.json',
    'results.json',
)

V3_UNITS_FILENAME = Path(UNITS_PATH).name
MODERNBERT_LARGE_PINNED_FILES = mv99.MODERNBERT_LARGE_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {k: mv99.DEFAULT_EXPECTED_SHA256['mv84'][k] for k in MV84_PINNED_FILES},
    'mv94': {k: mv100.DEFAULT_EXPECTED_SHA256['mv94'][k] for k in MV94_PINNED_FILES},
    'mv103': {
        'funnel_manifest.json': '7ece51de628d16a2f72ca47e2b668c4cf26bc230304ae5c1b571d22af6900e9c',
        'part_b_qwen4_35b.jsonl': 'edf43e6f6555bbbb19776d7dfd074af83411d9811e7e93bc09bacea760d8acee',
        'part_b_qwen38_27b.jsonl': '137a5437f23d64c8a3a68d4edb958661036ffa42e9b977b490b4e47a926e6b89',
        'results.json': '91d029cd7392db7387157a1fe2e3fefc0e13bf6338bfbbfa23de28ec4d00e074',
    },
    'mv104': {
        'candidates_manifest.json': '0ba9c2e9cb55490e59bcc8944af489c4bcba4be7224ebed6bb4e38d93c792507',
        'results.json': 'cb84c963ac9ac6aa1d0786a29cd2a367dda7ec8e2649c65a93486cd5da083253',
    },
    'v3_units': dict(mv100.DEFAULT_EXPECTED_SHA256['v3_units']),
    'modernbert_large': dict(mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']),
}

N_FOLDS = rescue.N_FOLDS  # 5
FIT_SEED_BASE = 114000
BOOT_SEED = 114100
BOOTSTRAP_DRAWS = 2000

# Fast-layer ModernBERT-large hyperparameters
HIDDEN_SIZE = mv99.HIDDEN_SIZE  # 1024
MAX_LENGTH = 1024
EPOCHS = 4
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.10
DROPOUT = 0.10
MAX_GRAD_NORM = 1.0
LATENCY_WARMUP_PARAGRAPHS = 10
LATENCY_BUDGET_MS = 100.0
TIMING_SCOPE = 'gpu_forward_pass_with_h2d_copy_after_pretokenization_batch_size_1'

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

PRIMARY_ARMS = (
    'mv114_modernbert_large_oof',
    'mv114_modernbert_large_cal_oof',
    'two_layer_mv114_decoupled_qwen38_oof',
    'two_layer_mv114_decoupled_qwen2m_oof',
)

ALL_ELIGIBLE_ARMS = (
    'mv114_modernbert_large_oof',
    'mv114_modernbert_large_cal_oof',
)

TWO_LAYER_ARMS = (
    'two_layer_mv114_decoupled_qwen38_oof',
    'two_layer_mv114_decoupled_qwen2m_oof',
)

MV103_BASELINE_ARMS = (
    'mv103_decoupled_qwen38_27b',
    'mv103_decoupled_qwen4_35b',
    'mv103_decoupled_2m_qwen',
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-07.3 fast-layer MV-84-init ModernBERT-large (395M) '
    'unsupported-claim & evidence-ablation detector + zero-new-LLM-cost two-layer decoupled-grounding '
    'fusion (100% offline I9, $0.00 USD, Round 228, D-023, D-034, D-039, D-069, D-074, D-081, D-102, '
    'D-110, D-112, D-115, I9) on MV-104 exact frozen 250 all_eligible grounded claim+evidence paragraphs '
    '(500 paired intact vs ablated items, including MV-94/MV-103 exact 74-pair B2 parity slice) and '
    'MV-94/MV-103 374 unperturbed B1 C5_high_conf paragraphs across 24 non-MV-33 discovery docs / 5 '
    'verbatim MV-84 folds (private test_half completely untouched). NOT a G-07 pass and NOT MV-46 '
    'final operator-edited scheme; carries zero expert/operator judgment; decides nothing for MV-33, '
    'MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-114 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_and_cpu_leases_zero_llm_calls': (
        'Step 2 fit must run under gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python '
        '(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO, thread-capped at 4 per D-081); '
        'Step 2 evaluate runs on CPU under gq -c cpu:4 (thread-capped at 4). ZERO LLM calls.'
    ),
}

VERDICT_RULES = {
    'g07_3_fast_ablation_verdict': {
        'target': 'mv114_modernbert_large_oof ablation_roc_auc on all_eligible_250 and mv94_b2_74_slice',
        'fast_clears_ablation_bar': (
            'mv114_modernbert_large_oof achieves ablation_roc_auc >= 0.65 AND ci_lo > 0.55 '
            'on BOTH all_eligible_250 and mv94_b2_74_slice'
        ),
        'fast_clears_all_eligible_only': (
            'else if mv114_modernbert_large_oof achieves ablation_roc_auc >= 0.65 AND ci_lo > 0.55 '
            'on all_eligible_250'
        ),
        'fast_ablation_weak_or_null': 'otherwise',
    },
    'g07_3_fast_vs_slow_verdict': {
        'target': 'mv114_modernbert_large_oof and two_layer_mv114_decoupled_*_oof vs mv103_decoupled_qwen38_27b on mv94_b2_74_slice',
        'fast_matches_or_beats_slow_mv103': (
            'on mv94_b2_74_slice, mv114_modernbert_large_oof achieves ablation_roc_auc >= mv103_decoupled_qwen38_27b '
            'OR paired delta_ablation_roc_auc.ci_lo >= -0.05'
        ),
        'two_layer_beats_slow_mv103': (
            'else if either two_layer_mv114_decoupled_qwen38_oof or two_layer_mv114_decoupled_qwen2m_oof '
            'achieves paired delta_ablation_roc_auc.ci_lo > 0.0 vs mv103_decoupled_qwen38_27b on mv94_b2_74_slice'
        ),
        'slow_mv103_remains_superior': 'otherwise',
    },
    'g07_3_b1_volume_verdict': {
        'target': 'mv114_modernbert_large_oof B1 374 C5_high_conf paragraphs flags_per_doc gated on ablation verification',
        'fast_reduces_b1_to_actionable_bar': (
            'g07_3_fast_ablation_verdict != "fast_ablation_weak_or_null" AND '
            'mv114_modernbert_large_oof achieves b1_flags_per_doc <= 10.0 at p >= 0.50'
        ),
        'fast_high_conf_reduces_b1_to_actionable_bar': (
            'else if g07_3_fast_ablation_verdict != "fast_ablation_weak_or_null" AND '
            'mv114_modernbert_large_oof achieves b1_flags_per_doc_at_07 <= 10.0 at p >= 0.70'
        ),
        'fast_b1_unrescued_or_insensitive': 'otherwise',
    },
    'trained_latency_viability_verdict': {
        'target': 'Fold-0 ModernBERT-large single-paragraph pure-inference median_ms_per_paragraph',
        'under_100ms_per_paragraph': 'strictly finite non-bool 0.0 < median_ms_per_paragraph <= 100.0',
        'above_100ms_per_paragraph': 'otherwise',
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
        'fit_base': FIT_SEED_BASE,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-114 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 30m -n "embed-write MV-114 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.{GATE} fit '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-114 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 28 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load, 0 weight loads)."""
    exp = expected_sha256 or {}
    units_p = Path(units_path)
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv94', Path(mv94_dir), MV94_PINNED_FILES),
        ('mv103', Path(mv103_dir), MV103_PINNED_FILES),
        ('mv104', Path(mv104_dir), MV104_PINNED_FILES),
        ('v3_units', units_p.parent, (units_p.name,)),
        ('modernbert_large', Path(model_dir), MODERNBERT_LARGE_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 28 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
            'pooling': 'mean_non_pad_tokens',
            'hidden_size': HIDDEN_SIZE,
            'max_length': MAX_LENGTH,
            'gradient_checkpointing_train': True,
            'gradient_checkpointing_inference': False,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_share': WARMUP_SHARE,
            'dropout': DROPOUT,
            'max_grad_norm': MAX_GRAD_NORM,
            'loss': 'unweighted_bce_with_logits',
            'precision_cuda': 'bfloat16_autocast',
            'n_folds': N_FOLDS,
            'fold_seed_formula': '114000 + fold_id',
            'latency_spec': {
                'checkpoint_fold': 0,
                'batch_size': 1,
                'cuda_synchronize': True,
                'warmup_paragraphs': LATENCY_WARMUP_PARAGRAPHS,
                'budget_ms': LATENCY_BUDGET_MS,
                'pure_inference_mode': True,
                'gradient_checkpointing_disabled_for_inference': True,
                'timing_scope': TIMING_SCOPE,
            },
        },
        'evaluation_spec': {
            'n_folds': N_FOLDS,
            'primary_arms': list(PRIMARY_ARMS),
            'all_eligible_arms': list(ALL_ELIGIBLE_ARMS),
            'two_layer_arms': list(TWO_LAYER_ARMS),
            'mv103_baseline_arms': list(MV103_BASELINE_ARMS),
            'parity_atol': PARITY_ATOL,
            'logistic_lambda': LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'platt_calibration_features': ['mv114_modernbert_large_logit'],
            'two_layer_qwen38_features': ['mv114_modernbert_large_logit', 'mv103_decoupled_qwen38_score'],
            'two_layer_qwen2m_features': [
                'mv114_modernbert_large_logit',
                'mv103_decoupled_qwen4_score',
                'mv103_decoupled_qwen38_score',
            ],
            'mv103_score_definition': 'evidence_absence = (10 - evidence_support_score) / 10.0',
            'b1_thresholds': [SCORE_GATE_050, SCORE_GATE_070],
            'slices': ['all_eligible_250', 'mv94_b2_74_slice', 'b1_unperturbed_374'],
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
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-114 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ reads, 0 np.load, 0 weight loads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv114/freeze.json')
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
    req_groups = {'mv84', 'mv94', 'mv103', 'mv104', 'v3_units', 'modernbert_large'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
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


# --- Fold Alignment, MV-84 Encoder Key Check & Dataset Reconstruction (Step 2 ONLY) -------------------------------

def assert_mv84_fold_match(
    fold: int,
    train_docs: list[str] | set[str],
    val_docs: list[str] | set[str],
    mv84_fold_of_doc: dict[str, int],
    ckpt_meta: dict[str, Any] | None = None,
    *,
    fold_of_doc: dict[str, int] | None = None,
    expected_plan_sha256: str | None = None,
    expected_weights_sha256: str | None = None,
) -> None:
    """Fail-closed check that fold k train/val docs and MV-84 checkpoint metadata align (zero leakage)."""
    mv99.assert_mv84_fold_match(
        fold=fold,
        train_docs=train_docs,
        val_docs=val_docs,
        mv84_fold_of_doc=mv84_fold_of_doc,
        ckpt_meta=ckpt_meta,
        fold_of_doc=fold_of_doc,
        expected_plan_sha256=expected_plan_sha256,
        expected_weights_sha256=expected_weights_sha256,
    )


def extract_mv84_encoder_state_dict(
    state_dict: dict[str, Any],
    expected_encoder_keys: set[str] | list[str] | tuple[str, ...],
    *,
    expected_key_count: int | None = EXPECTED_MV84_ENCODER_KEYS_COUNT,
) -> tuple[dict[str, Any], list[str]]:
    """Extract encoder.* weights from an MV-84 checkpoint, ignoring ONLY heads.* and verifying exact key count."""
    enc_state, ignored = mv99.extract_mv84_encoder_state_dict(state_dict, expected_encoder_keys)
    if expected_key_count is not None and len(enc_state) != int(expected_key_count):
        raise SystemExit(
            f'refused: expected exact {expected_key_count}/{expected_key_count} MV-84 encoder keys, '
            f'got {len(enc_state)}'
        )
    return enc_state, ignored


def _load_mv114_dataset(
    mv84_dir: Path,
    mv94_dir: Path,
    mv103_dir: Path,
    mv104_dir: Path,
) -> dict[str, Any]:
    """Reconstruct MV-104 all_eligible intact/ablated pairs + MV-94/MV-103 B2 parity slice + B1 paragraphs (Step 2 ONLY)."""
    mv84_dir = Path(mv84_dir)
    mv94_dir = Path(mv94_dir)
    mv103_dir = Path(mv103_dir)
    mv104_dir = Path(mv104_dir)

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

    sec_meta_by_key: dict[tuple[str, str, int], tuple[int, int, str]] = {}
    para_frames_by_key: dict[tuple[str, str, int], list[str]] = {}
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc, sec = str(obj['doc']), str(obj['section'])
            if (doc, sec) not in used_secs:
                continue
            local_sent = 0
            for p_idx, para in enumerate(obj['paragraphs']):
                frame = [str(text) for text in para['frame']]
                para_frames_by_key[(doc, sec, int(p_idx))] = frame
                for in_p_idx, text in enumerate(frame):
                    sec_meta_by_key[(doc, sec, local_sent)] = (int(p_idx), int(in_p_idx), text)
                    local_sent += 1

    eval_rows: list[dict] = []
    for eval_idx, row in enumerate(table_rows):
        doc, sec, sent = str(row['doc']), str(row['section']), int(row['sentence'])
        key = (doc, sec, sent)
        if key not in sec_meta_by_key:
            raise SystemExit(f'refused: mv84 table_compat row {key} missing from sections_compat.jsonl')
        p_idx, in_p_idx, text = sec_meta_by_key[key]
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

    # Verify MV-94 and MV-103 B2 parity items align 1-to-1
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

    # Reconstruct MV-104 all_eligible paired (intact, ablated) paragraphs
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

        p_key = (doc, sec, p_idx)
        if p_key not in para_frames_by_key:
            raise SystemExit(f'refused: mv104 query {q["query_id"]} paragraph {p_key} missing from sections_compat.jsonl')
        full_frame = para_frames_by_key[p_key]
        pos_in_para_set = {int(eval_rows[ei]['in_para_idx']) for ei in pos_idxs}
        intact_text = ' '.join(full_frame)
        ablated_text = ' '.join(s for i, s in enumerate(full_frame) if i not in pos_in_para_set)
        in_b2 = bool(q['in_mv94_b2_slice'])
        mv94_pair_id = None
        mv94_intact_id = None
        mv94_ablated_id = None
        if in_b2:
            if p_key not in b2_map_103:
                raise SystemExit(f'refused: mv104 query {q["query_id"]} tagged in_mv94_b2_slice missing from mv94/mv103')
            b2_ref = b2_map_103[p_key]
            if intact_text != b2_ref['intact_text']:
                raise SystemExit(f'refused: B2 intact_text mismatch for {q["query_id"]} ({b2_ref["pair_id"]})')
            if ablated_text != b2_ref['ablated_text']:
                raise SystemExit(f'refused: B2 ablated_text mismatch for {q["query_id"]} ({b2_ref["pair_id"]})')
            mv94_pair_id = b2_ref['pair_id']
            mv94_intact_id = b2_ref['intact_item_id']
            mv94_ablated_id = b2_ref['ablated_item_id']
            seen_b2_keys.add(p_key)
        elif p_key in b2_map_103:
            raise SystemExit(f'refused: mv104 query {q["query_id"]} in mv94/mv103 B2 but in_mv94_b2_slice=False')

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
            'intact_text': intact_text,
            'ablated_text': ablated_text,
        })

    if seen_b2_keys != set(b2_map_103.keys()):
        raise SystemExit(
            f'refused: B2 slice parity mismatch (matched {len(seen_b2_keys)} vs expected {len(b2_map_103)})'
        )

    # Verify B1 C5_high_conf paragraphs align 1-to-1 between MV-94 and MV-103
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
        if doc not in mv84_fold_of_doc:
            raise SystemExit(f'refused: B1 item {it103["item_id"]} doc {doc} missing from mv84 folds')
        b1_items.append({
            'item_id': str(it103['item_id']),
            'doc': doc,
            'section': str(it103['section']),
            'para_idx': t_p103,
            'fold': int(mv84_fold_of_doc[doc]),
            'text': txt103,
        })

    return {
        'all_docs': all_docs,
        'fold_of_doc': mv84_fold_of_doc,
        'pairs': pairs,
        'b1_items': b1_items,
    }


# --- Step 2 Fast Layer: MV-84-Init ModernBERT-large 5-Fold Evidence-Ablation Detector + Latency ------------------

def _load_mv84_init_modernbert_large(model_dir: Path, ckpt_path: Path):
    """Fail-closed offline loader initializing ModernBERT-large encoder from MV-84 fold-{k} checkpoint (170/170 keys)."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    encoder, info = AutoModel.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float32,
        use_kernels=False,
        output_loading_info=True,
    )
    if info.get('missing_keys') or info.get('mismatched_keys'):
        raise SystemExit(f'refused: local ModernBERT-large base config/weights incomplete: {info}')
    if getattr(encoder, 'use_kernels', False):
        raise SystemExit('refused: transformers attempted to use external kernels')
    if int(encoder.config.hidden_size) != HIDDEN_SIZE:
        raise SystemExit(
            f'refused: expected ModernBERT-large hidden_size={HIDDEN_SIZE}, got {encoder.config.hidden_size}'
        )

    raw_state = load_file(str(ckpt_path), device='cpu')
    enc_state, ignored_heads = extract_mv84_encoder_state_dict(
        raw_state,
        set(encoder.state_dict().keys()),
        expected_key_count=EXPECTED_MV84_ENCODER_KEYS_COUNT,
    )
    load_res = encoder.load_state_dict(enc_state, strict=True)
    if load_res.missing_keys or load_res.unexpected_keys:
        raise SystemExit(
            f'refused: mv84 encoder load_state_dict incomplete: '
            f'missing={load_res.missing_keys}, unexpected={load_res.unexpected_keys}'
        )
    n_keys = len(enc_state)
    del raw_state, enc_state
    return tokenizer, encoder, n_keys, ignored_heads


def _make_paragraph_classifier(encoder: Any, dropout: float = DROPOUT):
    """Build single-paragraph mean-pooled binary unsupported-claim classifier on top of ModernBERT-large."""
    import torch
    import torch.nn as nn

    class ModernBertParagraphClassifier(nn.Module):
        def __init__(self, enc: nn.Module, drop_p: float) -> None:
            super().__init__()
            self.encoder = enc
            self.drop = nn.Dropout(drop_p)
            self.head = nn.Linear(int(enc.config.hidden_size), 1)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            *,
            use_bf16: bool = False,
        ) -> torch.Tensor:
            ctx = (
                torch.autocast('cuda', dtype=torch.bfloat16)
                if use_bf16 else torch.autocast('cpu', enabled=False)
            )
            with ctx:
                hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            hs_f = hs.float()
            mask_f = attention_mask.unsqueeze(-1).float()
            pooled = (hs_f * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            return self.head(self.drop(pooled)).squeeze(-1)

    return ModernBertParagraphClassifier(encoder, dropout)


def _cosine_warmup_lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Step 2 Fast Layer: 5-fold doc-held-out MV-84-init ModernBERT-large evidence-ablation detector + latency benchmark."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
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

    ds = _load_mv114_dataset(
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

    intact_logits = np.full(n_pairs, np.nan, dtype=np.float64)
    ablated_logits = np.full(n_pairs, np.nan, dtype=np.float64)
    b1_logits = np.full(n_b1, np.nan, dtype=np.float64)
    fold_summaries: dict[str, dict] = {}
    latency_payload: dict | None = None

    def _predict_texts(model: Any, tokenizer: Any, texts: list[str]) -> np.ndarray:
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

    for fold in range(N_FOLDS):
        fold_t0 = time.perf_counter()
        seed = FIT_SEED_BASE + fold
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if use_bf16:
            torch.cuda.manual_seed_all(seed)

        tr_idx = np.where(pair_folds != fold)[0]
        va_idx = np.where(pair_folds == fold)[0]
        b1_va_idx = np.where(b1_folds == fold)[0]

        train_docs = sorted({pairs[i]['doc'] for i in tr_idx})
        val_docs = sorted({pairs[i]['doc'] for i in va_idx} | {b1_items[i]['doc'] for i in b1_va_idx})

        ckpt_rel = f'fold-{fold}/shared-s{MV84_INIT_SEED}.safetensors'
        meta_rel = f'fold-{fold}/shared-s{MV84_INIT_SEED}.json'
        ckpt_path = mv84_dir / ckpt_rel
        ckpt_meta = mtm._load_json(mv84_dir / meta_rel, f'mv84/{meta_rel}')
        expected_weights_sha = ver['freeze']['upstream_sha256']['mv84'][ckpt_rel]

        assert_mv84_fold_match(
            fold=fold,
            train_docs=train_docs,
            val_docs=val_docs,
            mv84_fold_of_doc=mv84_fold_of_doc,
            ckpt_meta=ckpt_meta,
            expected_plan_sha256=mv84_plan_sha,
            expected_weights_sha256=expected_weights_sha,
        )

        tokenizer, encoder, n_enc_keys, ignored_heads = _load_mv84_init_modernbert_large(model_dir, ckpt_path)
        if hasattr(encoder, 'gradient_checkpointing_enable'):
            encoder.gradient_checkpointing_enable()
        model = _make_paragraph_classifier(encoder, dropout=DROPOUT).to(device)

        train_examples: list[tuple[str, float]] = []
        for i in tr_idx:
            train_examples.append((pairs[i]['intact_text'], 0.0))
            train_examples.append((pairs[i]['ablated_text'], 1.0))

        loss_fn = torch.nn.BCEWithLogitsLoss()
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )
        steps_per_epoch = max(1, math.ceil(len(train_examples) / batch_size))
        total_updates = max(1, steps_per_epoch * epochs)
        warmup_updates = math.ceil(total_updates * WARMUP_SHARE)

        step_done = 0
        epoch_losses: list[float] = []
        ep_rng = random.Random(seed)
        for _ep in range(epochs):
            model.train()
            order = list(range(len(train_examples)))
            ep_rng.shuffle(order)
            ep_loss_vals: list[float] = []
            for start in range(0, len(order), batch_size):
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
                opt.zero_grad(set_to_none=True)
                logits = model(
                    enc['input_ids'].to(device),
                    enc['attention_mask'].to(device),
                    use_bf16=use_bf16,
                )
                loss = loss_fn(logits, b_y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'non-finite training loss at fold={fold} step={step_done}: {loss.item()}')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scale = _cosine_warmup_lr_scale(step_done, total_updates, warmup_updates)
                for pg in opt.param_groups:
                    pg['lr'] = float(LEARNING_RATE) * scale
                opt.step()
                ep_loss_vals.append(float(loss.item()))
                step_done += 1
                del enc, b_y, logits, loss
            epoch_losses.append(float(np.mean(ep_loss_vals)) if ep_loss_vals else 0.0)

        model.zero_grad(set_to_none=True)
        del opt, loss_fn
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        if hasattr(model.encoder, 'gradient_checkpointing_disable'):
            model.encoder.gradient_checkpointing_disable()
        model.eval()

        va_intact = [pairs[i]['intact_text'] for i in va_idx]
        va_ablated = [pairs[i]['ablated_text'] for i in va_idx]
        va_b1 = [b1_items[i]['text'] for i in b1_va_idx]
        intact_logits[va_idx] = _predict_texts(model, tokenizer, va_intact)
        ablated_logits[va_idx] = _predict_texts(model, tokenizer, va_ablated)
        if len(b1_va_idx) > 0:
            b1_logits[b1_va_idx] = _predict_texts(model, tokenizer, va_b1)

        # Single-paragraph pure-inference GPU latency benchmark on fold-0 eval paragraphs
        if fold == 0:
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
                for enc_w in pretok[:LATENCY_WARMUP_PARAGRAPHS]:
                    _ = model(enc_w['input_ids'].to(device), enc_w['attention_mask'].to(device), use_bf16=use_bf16)
                if use_bf16:
                    torch.cuda.synchronize(device)
                lat_ms: list[float] = []
                for enc_l in pretok:
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    _ = model(enc_l['input_ids'].to(device), enc_l['attention_mask'].to(device), use_bf16=use_bf16)
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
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
                'freeze_sha256': ver['freeze_sha256'],
                'checkpoint_fold': 0,
                'device': device_str,
                'card': torch.cuda.get_device_name(device) if use_bf16 else None,
                'precision': precision,
                'batch_size': 1,
                'pure_inference_mode': True,
                'gradient_checkpointing_disabled_for_inference': True,
                'timing_scope': TIMING_SCOPE,
                'n_warmup': min(LATENCY_WARMUP_PARAGRAPHS, len(pretok)),
                'n_paragraphs': len(pretok),
                'median_ms': med_ms,
                'median_ms_per_paragraph': med_ms,
                'p95_ms': float(np.percentile(lat_arr, 95)),
                'mean_ms': float(np.mean(lat_arr)),
                'pct_under_100ms': 100.0 * share_u100,
                'share_under_100ms': share_u100,
                'peak_vram_mb': peak_vram_mb,
            }
            ood._atomic_json(out / 'latency.json', latency_payload)

        fold_summaries[str(fold)] = {
            'seed': seed,
            'mv84_init_checkpoint': ckpt_rel,
            'mv84_encoder_keys_loaded': n_enc_keys,
            'mv84_ignored_head_keys': len(ignored_heads),
            'n_train_docs': len(train_docs),
            'n_val_docs': len(val_docs),
            'n_train_pairs': int(len(tr_idx)),
            'n_val_pairs': int(len(va_idx)),
            'n_val_b1': int(len(b1_va_idx)),
            'epoch_losses': epoch_losses,
            'wall_seconds': time.perf_counter() - fold_t0,
        }

        del model, encoder
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if not (np.all(np.isfinite(intact_logits)) and np.all(np.isfinite(ablated_logits)) and np.all(np.isfinite(b1_logits))):
        raise SystemExit('refused: non-finite OOF logits produced by fit')

    npz_path = out / 'oof_predictions.npz'
    np.savez(
        npz_path,
        pair_ids=np.asarray([p['query_id'] for p in pairs]),
        pair_docs=np.asarray([p['doc'] for p in pairs]),
        pair_folds=pair_folds,
        in_mv94_b2_slice=np.asarray([p['in_mv94_b2_slice'] for p in pairs], dtype=bool),
        mv94_pair_ids=np.asarray([p['mv94_pair_id'] or '' for p in pairs]),
        intact_logits=intact_logits,
        ablated_logits=ablated_logits,
        intact_probs=g05._sigmoid(intact_logits),
        ablated_probs=g05._sigmoid(ablated_logits),
        b1_item_ids=np.asarray([it['item_id'] for it in b1_items]),
        b1_docs=np.asarray([it['doc'] for it in b1_items]),
        b1_folds=b1_folds,
        b1_logits=b1_logits,
        b1_probs=g05._sigmoid(b1_logits),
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
        'n_mv94_b2_pairs': sum(1 for p in pairs if p['in_mv94_b2_slice']),
        'n_b1_paragraphs': n_b1,
        'n_folds': N_FOLDS,
        'epochs': epochs,
        'batch_size': batch_size,
        'max_length': MAX_LENGTH,
        'learning_rate': LEARNING_RATE,
        'wall_seconds': time.perf_counter() - t_start,
        'fold_summaries': fold_summaries,
        'latency': latency_payload,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2 Evaluation: OOF Calibration & Two-Layer Fusion, Parity Lock, Bootstrap & 4-Axis Verdicts --------------

def _fit_oof_l2_logistic(
    intact_feats: np.ndarray,
    ablated_feats: np.ndarray,
    pair_folds: np.ndarray,
    b1_feats: np.ndarray,
    b1_folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    lam: float = LOGISTIC_LAMBDA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict]]:
    """Strictly 5-fold doc-held-out OOF L2-logistic (lambda=1.0, gtol=1e-12, standardized inside each training fold)."""
    X_int = np.asarray(intact_feats, dtype=np.float64)
    X_abl = np.asarray(ablated_feats, dtype=np.float64)
    X_b1 = np.asarray(b1_feats, dtype=np.float64)
    if X_int.ndim == 1:
        X_int = X_int[:, None]
    if X_abl.ndim == 1:
        X_abl = X_abl[:, None]
    if X_b1.ndim == 1:
        X_b1 = X_b1[:, None]

    n_pairs = X_int.shape[0]
    n_b1 = X_b1.shape[0]
    d = X_int.shape[1]
    oof_int = np.full(n_pairs, np.nan, dtype=np.float64)
    oof_abl = np.full(n_pairs, np.nan, dtype=np.float64)
    oof_b1 = np.full(n_b1, np.nan, dtype=np.float64)
    fold_info: dict[str, dict] = {}
    lam_vec = np.full(d, float(lam), dtype=np.float64)

    for k in range(n_folds):
        tr = np.where(pair_folds != k)[0]
        va = np.where(pair_folds == k)[0]
        b1_va = np.where(b1_folds == k)[0]
        if len(tr) == 0:
            raise SystemExit(f'refused: empty training fold {k} in OOF L2-logistic')
        X_tr = np.vstack([X_int[tr], X_abl[tr]])
        y_tr = np.concatenate([np.zeros(len(tr), dtype=np.float64), np.ones(len(tr), dtype=np.float64)])
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0, ddof=0)
        sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
        X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
        model = g05.fit_logistic_l2(
            X_tr_s,
            y_tr,
            lam=lam_vec,
            gtol=LOGISTIC_GTOL,
            max_iter=LOGISTIC_MAX_ITER,
            solver='auto',
        )
        if not model['converged'] or float(model['grad_norm']) > LOGISTIC_GTOL:
            raise SystemExit(
                f'refused: OOF L2-logistic did not converge on fold {k} (grad_norm={model["grad_norm"]})'
            )
        if len(va) > 0:
            oof_int[va] = g05._sigmoid(g05.predict_logistic_l2(model, (X_int[va] - mu[None, :]) / sd[None, :]))
            oof_abl[va] = g05._sigmoid(g05.predict_logistic_l2(model, (X_abl[va] - mu[None, :]) / sd[None, :]))
        if len(b1_va) > 0:
            oof_b1[b1_va] = g05._sigmoid(g05.predict_logistic_l2(model, (X_b1[b1_va] - mu[None, :]) / sd[None, :]))
        fold_info[str(k)] = {
            'converged': bool(model['converged']),
            'grad_norm': float(model['grad_norm']),
            'intercept': float(model['b']),
            'weights': [float(w) for w in model['w']],
            'mu': [float(m) for m in mu],
            'sigma': [float(s) for s in sd],
        }

    if not (np.all(np.isfinite(oof_int)) and np.all(np.isfinite(oof_abl)) and np.all(np.isfinite(oof_b1))):
        raise SystemExit('refused: non-finite OOF predictions in L2-logistic')
    return oof_int, oof_abl, oof_b1, fold_info


def _eval_b2_arm_metrics(
    intact_scores: np.ndarray,
    ablated_scores: np.ndarray,
    intact_flag: np.ndarray,
    ablated_flag: np.ndarray,
    pair_docs: list[str],
    all_docs: list[str],
    *,
    draws: int,
    seed: int,
) -> dict:
    """Evaluate all B2 evidence-ablation metrics with 2,000-draw whole-doc cluster bootstrap."""
    n_pairs = len(pair_docs)
    b2_scores = np.concatenate([intact_scores, ablated_scores])
    b2_y = np.asarray([0] * n_pairs + [1] * n_pairs, dtype=np.int8)
    b2_docs = pair_docs + pair_docs

    diff = ablated_scores - intact_scores
    pair_acc = np.where(diff > TIE_ATOL, 1.0, np.where(np.abs(diff) <= TIE_ATOL, 0.5, 0.0))
    flip_pos = ((intact_flag == 0.0) & (ablated_flag == 1.0)).astype(np.float64)
    flip_rev = ((intact_flag == 1.0) & (ablated_flag == 0.0)).astype(np.float64)

    def _wmean(arr: np.ndarray):
        def _fn(w: np.ndarray) -> float | None:
            tot = float(np.sum(w))
            return float(np.sum(w * arr)) / tot if tot > 0.0 else None
        return _fn

    return {
        'n_pairs': n_pairs,
        'ablation_roc_auc': slow._cluster_boot_stat(
            b2_docs, all_docs, lambda w: g05.compute_roc_auc(b2_scores, b2_y, weights=w), draws=draws, seed=seed + 0,
        ),
        'ablation_pr_auc': slow._cluster_boot_stat(
            b2_docs, all_docs, lambda w: g05.compute_pr_auc(b2_scores, b2_y, weights=w), draws=draws, seed=seed + 1,
        ),
        'within_pair_acc': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(pair_acc), draws=draws, seed=seed + 2,
        ),
        'intact_flag_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(intact_flag), draws=draws, seed=seed + 3,
        ),
        'ablated_flag_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(ablated_flag), draws=draws, seed=seed + 4,
        ),
        'delta_flag_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(ablated_flag - intact_flag), draws=draws, seed=seed + 5,
        ),
        'paired_flip_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(flip_pos), draws=draws, seed=seed + 6,
        ),
        'reverse_flip_rate': slow._cluster_boot_stat(
            pair_docs, all_docs, _wmean(flip_rev), draws=draws, seed=seed + 7,
        ),
    }


def _eval_b1_arm_metrics(
    flags_050: np.ndarray,
    flags_070: np.ndarray,
    b1_docs: list[str],
    all_docs: list[str],
    *,
    draws: int,
    seed: int,
) -> dict:
    """Evaluate B1 unperturbed C5_high_conf paragraph flag volume at p >= 0.50 and p >= 0.70."""
    n_docs_f = float(len(all_docs))

    def _blk(flags: np.ndarray, off: int) -> dict:
        summary = rescue._summarize_unit_rates(flags, b1_docs, all_docs, unit_name='paragraphs')
        mean_ci = slow._cluster_boot_stat(
            b1_docs,
            all_docs,
            lambda w: float(np.sum(w[flags == 1])) / n_docs_f if len(flags) > 0 and n_docs_f > 0 else 0.0,
            draws=draws,
            seed=seed + off,
        )
        return {**summary, 'flags_per_doc_mean_ci': mean_ci}

    p05 = _blk(flags_050, 0)
    p07 = _blk(flags_070, 10)
    return {
        'n_candidates': len(b1_docs),
        'p_ge_050': p05,
        'p_ge_070': p07,
        'b1_flags_per_doc': float(p05['flags_per_doc']['mean']),
        'b1_flags_per_doc_at_07': float(p07['flags_per_doc']['mean']),
    }


def _paired_b2_diff(
    cand_intact: np.ndarray,
    cand_ablated: np.ndarray,
    cand_intact_flag: np.ndarray,
    cand_ablated_flag: np.ndarray,
    base_intact: np.ndarray,
    base_ablated: np.ndarray,
    base_intact_flag: np.ndarray,
    base_ablated_flag: np.ndarray,
    pair_docs: list[str],
    all_docs: list[str],
    *,
    draws: int,
    seed: int,
) -> dict:
    """Paired whole-doc cluster bootstrap diffs (candidate - baseline) on B2 ablation slice."""
    n_pairs = len(pair_docs)
    b2_y = np.asarray([0] * n_pairs + [1] * n_pairs, dtype=np.int8)
    b2_docs = pair_docs + pair_docs
    cand_sc = np.concatenate([cand_intact, cand_ablated])
    base_sc = np.concatenate([base_intact, base_ablated])

    cand_pa = np.where(
        (cand_ablated - cand_intact) > TIE_ATOL, 1.0,
        np.where(np.abs(cand_ablated - cand_intact) <= TIE_ATOL, 0.5, 0.0),
    )
    base_pa = np.where(
        (base_ablated - base_intact) > TIE_ATOL, 1.0,
        np.where(np.abs(base_ablated - base_intact) <= TIE_ATOL, 0.5, 0.0),
    )
    cand_df = cand_ablated_flag - cand_intact_flag
    base_df = base_ablated_flag - base_intact_flag

    def _d_auc(w: np.ndarray) -> float | None:
        va = g05.compute_roc_auc(cand_sc, b2_y, weights=w)
        vb = g05.compute_roc_auc(base_sc, b2_y, weights=w)
        if va is None or vb is None or not (math.isfinite(va) and math.isfinite(vb)):
            return None
        return float(va - vb)

    def _d_pr(w: np.ndarray) -> float | None:
        va = g05.compute_pr_auc(cand_sc, b2_y, weights=w)
        vb = g05.compute_pr_auc(base_sc, b2_y, weights=w)
        if va is None or vb is None or not (math.isfinite(va) and math.isfinite(vb)):
            return None
        return float(va - vb)

    def _d_wmean(arr: np.ndarray):
        def _fn(w: np.ndarray) -> float | None:
            tot = float(np.sum(w))
            return float(np.sum(w * arr)) / tot if tot > 0.0 else None
        return _fn

    return {
        'delta_ablation_roc_auc': slow._cluster_boot_stat(b2_docs, all_docs, _d_auc, draws=draws, seed=seed + 0),
        'delta_ablation_pr_auc': slow._cluster_boot_stat(b2_docs, all_docs, _d_pr, draws=draws, seed=seed + 1),
        'delta_within_pair_acc': slow._cluster_boot_stat(pair_docs, all_docs, _d_wmean(cand_pa - base_pa), draws=draws, seed=seed + 2),
        'delta_b2_delta_flag_rate': slow._cluster_boot_stat(pair_docs, all_docs, _d_wmean(cand_df - base_df), draws=draws, seed=seed + 3),
    }


def _verify_upstream_parity(
    mv103_results: dict,
    mv104_results: dict,
    n_all_eligible: int,
    n_mv94_b2: int,
    mv103_recomputed_arms: dict[str, dict],
    n_b1_items: int | None = None,
) -> dict:
    """Verify exact <= 1e-12 parity against pinned mv103/results.json and mv104/results.json."""
    max_diff = 0.0
    n_checked = 0

    # MV-104 denominator counts (real mv104/results.json schema)
    mv104_pa = mv104_results.get('part_a') or {}
    mv104_ae_n = (mv104_pa.get('all_eligible') or {}).get('n_queries', -1)
    mv104_b2_n = (mv104_pa.get('mv94_b2_74_slice') or {}).get('n_queries', -1)
    if int(mv104_ae_n) != int(n_all_eligible):
        raise SystemExit(
            f'refused: MV-104 parity mismatch part_a.all_eligible.n_queries={mv104_ae_n} vs {n_all_eligible}'
        )
    if int(mv104_b2_n) != int(n_mv94_b2):
        raise SystemExit(
            f'refused: MV-104 parity mismatch part_a.mv94_b2_74_slice.n_queries={mv104_b2_n} vs {n_mv94_b2}'
        )
    n_checked += 2

    mv104_pb = mv104_results.get('part_b') or {}
    if n_b1_items is not None:
        mv104_pb_b1 = mv104_pb.get('n_b1_items', -1)
        if int(mv104_pb_b1) != int(n_b1_items):
            raise SystemExit(
                f'refused: MV-104 parity mismatch part_b.n_b1_items={mv104_pb_b1} vs {n_b1_items}'
            )
        n_checked += 1
    mv104_pb_b2 = mv104_pb.get('n_b2_ablated_items', -1)
    if int(mv104_pb_b2) != int(n_mv94_b2):
        raise SystemExit(
            f'refused: MV-104 parity mismatch part_b.n_b2_ablated_items={mv104_pb_b2} vs {n_mv94_b2}'
        )
    n_checked += 1

    def _chk(label: str, got: object, exp: object) -> None:
        nonlocal max_diff, n_checked
        if not (_is_finite_num(got) and _is_finite_num(exp)):
            raise SystemExit(f'refused: non-finite parity value on {label}: got={got!r}, exp={exp!r}')
        d = abs(float(got) - float(exp))
        max_diff = max(max_diff, d)
        n_checked += 1
        if d > PARITY_ATOL:
            raise SystemExit(f'refused: MV-103 parity failed on {label}: got={got}, exp={exp}, diff={d:.3e} > {PARITY_ATOL:.1e}')

    ref_arms = (mv103_results.get('part_b_unsupported') or {}).get('arms') or {}
    for arm_name, loc in mv103_recomputed_arms.items():
        if arm_name not in ref_arms:
            raise SystemExit(f'refused: mv103/results.json missing arm {arm_name}')
        ref = ref_arms[arm_name]
        for k in ('unsupported_binary', 'score_ge_07', 'score_ge_08'):
            _chk(
                f'mv103.{arm_name}.b1.{k}.mean',
                loc['b1_unperturbed'][k]['flags_per_doc']['mean'],
                ref['b1_unperturbed'][k]['flags_per_doc']['mean'],
            )
        for k in (
            'intact_flag_rate', 'ablated_flag_rate', 'delta_flag_rate',
            'paired_flip_rate', 'reverse_flip_rate', 'ablation_roc_auc',
        ):
            _chk(
                f'mv103.{arm_name}.b2.{k}',
                loc['b2_ablation'][k]['figure'],
                ref['b2_ablation'][k]['figure'],
            )

    return {'ok': True, 'n_checked': n_checked, 'max_abs_diff': max_diff, 'atol': PARITY_ATOL}


def evaluate_verdicts(
    all_eligible_250: dict,
    mv94_b2_74_slice: dict,
    b1_unperturbed: dict,
    latency: dict | None,
) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdicts for MV-114 (strictly fail-closed on None/NaN/inf/bool)."""
    ae_arms = all_eligible_250.get('arms', {}) if isinstance(all_eligible_250, dict) else {}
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

    # 1. g07_3_fast_ablation_verdict
    ae_ok = _clears_ablation_bar(ae_arms, 'mv114_modernbert_large_oof')
    b2_ok = _clears_ablation_bar(b2_arms, 'mv114_modernbert_large_oof')
    if ae_ok and b2_ok:
        v_ablation = 'fast_clears_ablation_bar'
    elif ae_ok:
        v_ablation = 'fast_clears_all_eligible_only'
    else:
        v_ablation = 'fast_ablation_weak_or_null'

    # 2. g07_3_fast_vs_slow_verdict
    fast_b2_auc = _metric_field(b2_arms, 'mv114_modernbert_large_oof', 'ablation_roc_auc', 'figure')
    slow_b2_auc = _metric_field(b2_arms, 'mv103_decoupled_qwen38_27b', 'ablation_roc_auc', 'figure')
    fast_vs_slow_lo = _diff_ci_lo('mv114_modernbert_large_oof_minus_mv103_decoupled_qwen38_27b')
    tl38_lo = _diff_ci_lo('two_layer_mv114_decoupled_qwen38_oof_minus_mv103_decoupled_qwen38_27b')
    tl2m_lo = _diff_ci_lo('two_layer_mv114_decoupled_qwen2m_oof_minus_mv103_decoupled_qwen38_27b')

    fast_ge_slow = (
        _is_finite_num(fast_b2_auc) and _is_finite_num(slow_b2_auc)
        and float(fast_b2_auc) >= float(slow_b2_auc)
    )
    fast_non_inferior = _is_finite_num(fast_vs_slow_lo) and float(fast_vs_slow_lo) >= FAST_VS_SLOW_DELTA_CI_LO_BAR
    two_layer_beats = (
        (_is_finite_num(tl38_lo) and float(tl38_lo) > 0.0)
        or (_is_finite_num(tl2m_lo) and float(tl2m_lo) > 0.0)
    )
    if fast_ge_slow or fast_non_inferior:
        v_fast_slow = 'fast_matches_or_beats_slow_mv103'
    elif two_layer_beats:
        v_fast_slow = 'two_layer_beats_slow_mv103'
    else:
        v_fast_slow = 'slow_mv103_remains_superior'

    # 3. g07_3_b1_volume_verdict
    b1_fast = b1_arms.get('mv114_modernbert_large_oof') if isinstance(b1_arms, dict) else None
    b1_050 = None
    b1_070 = None
    if isinstance(b1_fast, dict):
        p05 = b1_fast.get('p_ge_050')
        p07 = b1_fast.get('p_ge_070')
        if isinstance(p05, dict) and isinstance(p05.get('flags_per_doc'), dict):
            b1_050 = p05['flags_per_doc'].get('mean')
        elif 'b1_flags_per_doc' in b1_fast:
            b1_050 = b1_fast.get('b1_flags_per_doc')
        if isinstance(p07, dict) and isinstance(p07.get('flags_per_doc'), dict):
            b1_070 = p07['flags_per_doc'].get('mean')
        elif 'b1_flags_per_doc_at_07' in b1_fast:
            b1_070 = b1_fast.get('b1_flags_per_doc_at_07')

    if (
        v_ablation != 'fast_ablation_weak_or_null'
        and _is_finite_num(b1_050)
        and 0.0 <= float(b1_050) <= B1_MAX_FLAGS_PER_DOC
    ):
        v_b1 = 'fast_reduces_b1_to_actionable_bar'
    elif (
        v_ablation != 'fast_ablation_weak_or_null'
        and _is_finite_num(b1_070)
        and 0.0 <= float(b1_070) <= B1_MAX_FLAGS_PER_DOC
    ):
        v_b1 = 'fast_high_conf_reduces_b1_to_actionable_bar'
    else:
        v_b1 = 'fast_b1_unrescued_or_insensitive'

    # 4. trained_latency_viability_verdict
    med_ms = None
    if isinstance(latency, dict):
        med_ms = latency.get('median_ms_per_paragraph')
        if med_ms is None:
            med_ms = latency.get('median_ms')
    if _is_finite_num(med_ms) and 0.0 < float(med_ms) <= LATENCY_BUDGET_MS:
        v_lat = 'under_100ms_per_paragraph'
    else:
        v_lat = 'above_100ms_per_paragraph'

    return {
        'g07_3_fast_ablation_verdict': v_ablation,
        'g07_3_fast_vs_slow_verdict': v_fast_slow,
        'g07_3_b1_volume_verdict': v_b1,
        'trained_latency_viability_verdict': v_lat,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    units_path: Path = UNITS_PATH,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 Evaluation: MV-103/MV-104 parity lock, 4 primary arms + baselines, 2,000-draw doc bootstrap & 4-axis verdicts."""
    out = Path(out)
    mv103_dir = Path(mv103_dir)
    mv104_dir = Path(mv104_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
        units_path=units_path,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    frz_sha = ver['freeze_sha256']

    ds = _load_mv114_dataset(
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
    )
    all_docs: list[str] = ds['all_docs']
    pairs = ds['pairs']
    b1_items = ds['b1_items']

    # Verify fit_summary, latency, and oof_predictions.npz
    fit_sum = mtm._load_json(out / 'fit_summary.json', 'mv114/fit_summary.json')
    if fit_sum.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    npz_path = out / 'oof_predictions.npz'
    if mtm._sha256_file(npz_path) != fit_sum.get('oof_predictions_sha256'):
        raise SystemExit('refused: oof_predictions.npz sha256 mismatch vs fit_summary.json')
    latency = mtm._load_json(out / 'latency.json', 'mv114/latency.json')
    if latency.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')

    with np.load(npz_path, allow_pickle=False) as npz:
        npz_pair_ids = [str(x) for x in npz['pair_ids'].tolist()]
        npz_b1_ids = [str(x) for x in npz['b1_item_ids'].tolist()]
        if npz_pair_ids != [p['query_id'] for p in pairs]:
            raise SystemExit('refused: oof_predictions.npz pair_ids mismatch vs dataset')
        if npz_b1_ids != [it['item_id'] for it in b1_items]:
            raise SystemExit('refused: oof_predictions.npz b1_item_ids mismatch vs dataset')
        intact_logits = np.asarray(npz['intact_logits'], dtype=np.float64)
        ablated_logits = np.asarray(npz['ablated_logits'], dtype=np.float64)
        intact_probs = np.asarray(npz['intact_probs'], dtype=np.float64)
        ablated_probs = np.asarray(npz['ablated_probs'], dtype=np.float64)
        b1_logits = np.asarray(npz['b1_logits'], dtype=np.float64)
        b1_probs = np.asarray(npz['b1_probs'], dtype=np.float64)

    for name, arr in (
        ('intact_logits', intact_logits),
        ('ablated_logits', ablated_logits),
        ('intact_probs', intact_probs),
        ('ablated_probs', ablated_probs),
        ('b1_logits', b1_logits),
        ('b1_probs', b1_probs),
    ):
        if not np.all(np.isfinite(arr)):
            raise SystemExit(f'refused: non-finite values in oof_predictions.npz[{name}]')

    pair_docs = [p['doc'] for p in pairs]
    pair_folds = np.asarray([int(p['fold']) for p in pairs], dtype=np.int64)
    b1_docs = [it['doc'] for it in b1_items]
    b1_folds = np.asarray([int(it['fold']) for it in b1_items], dtype=np.int64)

    # Strictly OOF Platt calibration on all_eligible_250 -> predicts all_eligible_250 & B1
    cal_intact_p, cal_ablated_p, cal_b1_p, platt_fold_info = _fit_oof_l2_logistic(
        intact_logits, ablated_logits, pair_folds, b1_logits, b1_folds,
    )

    # Extract MV-94/MV-103 B2 74-pair slice in canonical sorted pair_id order (matching MV-103 verbatim)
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
    parity_checks = _verify_upstream_parity(
        mv103_results, mv104_results, len(pairs), len(b2_pids), mv103_recomputed, n_b1_items=len(b1_items),
    )

    # Strictly OOF two-layer L2-logistic fusions on mv94_b2_74_slice -> predicts mv94_b2_74_slice & B1
    tl38_int_p, tl38_abl_p, tl38_b1_p, tl38_fold_info = _fit_oof_l2_logistic(
        np.column_stack([intact_logits[b2_sel], dec_raw['qwen38']['b2_iea']]),
        np.column_stack([ablated_logits[b2_sel], dec_raw['qwen38']['b2_aea']]),
        b2_pair_folds,
        np.column_stack([b1_logits, dec_raw['qwen38']['b1_ea']]),
        b1_folds,
    )
    tl2m_int_p, tl2m_abl_p, tl2m_b1_p, tl2m_fold_info = _fit_oof_l2_logistic(
        np.column_stack([intact_logits[b2_sel], dec_raw['qwen4']['b2_iea'], dec_raw['qwen38']['b2_iea']]),
        np.column_stack([ablated_logits[b2_sel], dec_raw['qwen4']['b2_aea'], dec_raw['qwen38']['b2_aea']]),
        b2_pair_folds,
        np.column_stack([b1_logits, dec_raw['qwen4']['b1_ea'], dec_raw['qwen38']['b1_ea']]),
        b1_folds,
    )

    # 1. all_eligible_250 evaluation (standalone fast-layer raw & Platt-calibrated)
    all_eligible_arms = {
        'mv114_modernbert_large_oof': _eval_b2_arm_metrics(
            intact_probs, ablated_probs,
            (intact_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (ablated_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED,
        ),
        'mv114_modernbert_large_cal_oof': _eval_b2_arm_metrics(
            cal_intact_p, cal_ablated_p,
            (cal_intact_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (cal_ablated_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED,
        ),
    }
    all_eligible_res = {
        'n_pairs': len(pairs),
        'n_items': 2 * len(pairs),
        'arms': all_eligible_arms,
    }

    # 2. mv94_b2_74_slice evaluation (4 primary arms + 3 MV-103 baselines + paired diffs)
    b2_2m_isc = 0.5 * (dec_raw['qwen4']['b2_iea'] + dec_raw['qwen38']['b2_iea'])
    b2_2m_asc = 0.5 * (dec_raw['qwen4']['b2_aea'] + dec_raw['qwen38']['b2_aea'])
    b2_2m_iflag = (b2_ib | (b2_2m_isc >= 0.7 - SCORE_EPS)).astype(np.float64)
    b2_2m_aflag = (b2_ab | (b2_2m_asc >= 0.7 - SCORE_EPS)).astype(np.float64)

    b2_arm_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        'mv114_modernbert_large_oof': (
            intact_probs[b2_sel], ablated_probs[b2_sel],
            (intact_probs[b2_sel] >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (ablated_probs[b2_sel] >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'mv114_modernbert_large_cal_oof': (
            cal_intact_p[b2_sel], cal_ablated_p[b2_sel],
            (cal_intact_p[b2_sel] >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (cal_ablated_p[b2_sel] >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'two_layer_mv114_decoupled_qwen38_oof': (
            tl38_int_p, tl38_abl_p,
            (tl38_int_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (tl38_abl_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'two_layer_mv114_decoupled_qwen2m_oof': (
            tl2m_int_p, tl2m_abl_p,
            (tl2m_int_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (tl2m_abl_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'mv103_decoupled_qwen38_27b': (
            dec_raw['qwen38']['b2_iea'], dec_raw['qwen38']['b2_aea'],
            dec_raw['qwen38']['b2_iu'], dec_raw['qwen38']['b2_au'],
        ),
        'mv103_decoupled_qwen4_35b': (
            dec_raw['qwen4']['b2_iea'], dec_raw['qwen4']['b2_aea'],
            dec_raw['qwen4']['b2_iu'], dec_raw['qwen4']['b2_au'],
        ),
        'mv103_decoupled_2m_qwen': (
            b2_2m_isc, b2_2m_asc, b2_2m_iflag, b2_2m_aflag,
        ),
    }

    b2_arms_out = {
        arm: _eval_b2_arm_metrics(isc, asc, ifl, afl, b2_pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 100)
        for arm, (isc, asc, ifl, afl) in b2_arm_arrays.items()
    }

    b2_paired_diffs: dict[str, dict] = {}
    for cand in PRIMARY_ARMS:
        c_i, c_a, c_if, c_af = b2_arm_arrays[cand]
        for base in ('mv103_decoupled_qwen38_27b', 'mv103_decoupled_qwen4_35b'):
            b_i, b_a, b_if, b_af = b2_arm_arrays[base]
            b2_paired_diffs[f'{cand}_minus_{base}'] = _paired_b2_diff(
                c_i, c_a, c_if, c_af, b_i, b_a, b_if, b_af,
                b2_pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 200,
            )

    b2_slice_res = {
        'n_pairs': len(b2_pids),
        'n_items': 2 * len(b2_pids),
        'arms': b2_arms_out,
        'paired_diffs': b2_paired_diffs,
    }

    # 3. B1 unperturbed 374 C5_high_conf paragraphs evaluation
    b1_2m_sc = 0.5 * (dec_raw['qwen4']['b1_ea'] + dec_raw['qwen38']['b1_ea'])
    b1_2m_bin = (b1_both | (b1_2m_sc >= 0.7 - SCORE_EPS)).astype(np.int8)

    b1_arms_out = {
        'mv114_modernbert_large_oof': _eval_b1_arm_metrics(
            (b1_probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (b1_probs >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
            b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
        ),
        'mv114_modernbert_large_cal_oof': _eval_b1_arm_metrics(
            (cal_b1_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (cal_b1_p >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
            b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
        ),
        'two_layer_mv114_decoupled_qwen38_oof': _eval_b1_arm_metrics(
            (tl38_b1_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (tl38_b1_p >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
            b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
        ),
        'two_layer_mv114_decoupled_qwen2m_oof': _eval_b1_arm_metrics(
            (tl2m_b1_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (tl2m_b1_p >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
            b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
        ),
        # Note: mv103_* baseline arms store MV-103's `unsupported_binary` decision under the
        # `p_ge_050` key in `b1_unperturbed` (matching headline 9.7500 `b1_flags_per_doc`).
        'mv103_decoupled_qwen38_27b': _eval_b1_arm_metrics(
            dec_raw['qwen38']['b1_u'],
            (dec_raw['qwen38']['b1_ea'] >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
            b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
        ),
        'mv103_decoupled_qwen4_35b': _eval_b1_arm_metrics(
            dec_raw['qwen4']['b1_u'],
            (dec_raw['qwen4']['b1_ea'] >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
            b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
        ),
        'mv103_decoupled_2m_qwen': _eval_b1_arm_metrics(
            b1_2m_bin,
            (b1_2m_sc >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
            b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
        ),
    }
    b1_res = {
        'n_paragraphs': len(b1_items),
        'arms': b1_arms_out,
    }

    verdicts = evaluate_verdicts(all_eligible_res, b2_slice_res, b1_res, latency)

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
        'n_mv94_b2_pairs': len(b2_pids),
        'n_b1_paragraphs': len(b1_items),
        'parity_checks': parity_checks,
        'latency': latency,
        'oof_logistic_folds': {
            'mv114_modernbert_large_cal_oof': platt_fold_info,
            'two_layer_mv114_decoupled_qwen38_oof': tl38_fold_info,
            'two_layer_mv114_decoupled_qwen2m_oof': tl2m_fold_info,
        },
        'all_eligible_250': all_eligible_res,
        'mv94_b2_74_slice': b2_slice_res,
        'b1_unperturbed': b1_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-114: D-112 G-07.3 Fast-Layer MV-84-Init ModernBERT-large Unsupported-Claim & Evidence-Ablation Detector',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv103-dir', type=Path, default=MV103_DIR)
        p.add_argument('--mv104-dir', type=Path, default=MV104_DIR)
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
        res = fit(**common, epochs=args.epochs, batch_size=args.batch_size)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_all_eligible_pairs': res['n_all_eligible_pairs'],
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
            'n_mv94_b2_pairs': res['n_mv94_b2_pairs'],
            'parity_max_abs_diff': res['parity_checks']['max_abs_diff'],
            'verdicts': res['verdicts'],
        }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
