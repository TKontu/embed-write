"""MV-101: D-112 Move-Initialized ModernBERT-large (MV-84 395M, Long-Context 4096, Unweighted BCE + Per-Role OOF Calibration) Section-Level Missing-Move Detector.

Tests whether initializing the self-supervised section-level missing-move detector directly from
MV-84's doc-matched ``fold-{k}/shared-s84001`` move-trained ``ModernBERT-large`` (395M) backbone
(trained strictly on ``fold != k`` only — zero document leakage across all 24 docs / 5 verbatim
folds, zero human labels, 100% offline I9, $0.00 USD) with long-context ``max_length = 4096``
(``gradient_checkpointing`` enabled during training and disabled during inference, ``bfloat16``
autocast, ``4`` epochs, **unweighted BCE ``pos_weight = 1.0``** to fix MV-98's cross-role
base-rate distortion) — along with strictly OOF per-role Platt calibration
(``mv84_init_missing_large_cal_oof``), strictly OOF 2-feature fusion with ``hybrid_oof``
(``hybrid_mv84_large_cooc_oof``), and strictly OOF 3-feature fusion with ``hybrid_oof`` + MV-98
(``hybrid_mv84_large_mv98_cooc_oof``, ``lambda = 1.0``, ``gtol = 1e-12``) — operationally rescue
G-05 missing-move flagging (``precision_at_r50 >= 0.70``, ``recall_at_r50 >= 0.50``,
``unperturbed_ff_per_doc_at_r50 <= 1.0``) or decisively beat audited MV-98 and ``hybrid_oof`` on
MV-91/MV-93/MV-98's exact 293-section / 2,344-pair denominator (1,121 deleted positives + 1,223
naturally absent negatives across 24 docs / 5 verbatim folds, plus ``len_gated_ge8`` 206-section
subset: 883 pos + 765 neg; all 6 baselines parity-checked ``<= 1e-12`` vs mv91/mv93/mv98, private
``test_half`` completely untouched), plus LY-01 (``<= 100 ms/section``) single-section RTX 3090
pure-inference latency & ``peak_vram_mb``.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115,
I9) — NOT a G-05 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator
judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 29 pinned
upstream artifacts as raw bytes. They NEVER parse any upstream JSON/JSONL, NEVER call ``numpy.load``,
NEVER load model weights or safetensors, NEVER read real corpus text, labels, predictions, vectors,
or metrics, and run 0 GPU fits ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv101-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_mv84_init_missing_move_detector freeze --out /work/embed-write/output/moves/mv101-r313
    python -m experiments.d112_mv84_init_missing_move_detector verify-freeze --out /work/embed-write/output/moves/mv101-r313
    python -m experiments.d112_mv84_init_missing_move_detector fit --out /work/embed-write/output/moves/mv101-r313
    python -m experiments.d112_mv84_init_missing_move_detector evaluate --out /work/embed-write/output/moves/mv101-r313
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_mv84_init_misplacement_detector as m99
from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from experiments import d112_trained_missing_move_detector as m98
from experiments import d112_two_layer_slow_verifier as tv
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-101'
GATE = 'd112_mv84_init_missing_move_detector'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-mv84-init-missing-move-detector-v1'

MV84_DIR = rescue.MV84_DIR
MV91_RESULTS_PATH = rescue.MV91_RESULTS_PATH
MV93_RESULTS_PATH = rescue.OUT / 'results.json'
MV98_DIR = m98.OUT
UNITS_PATH = rescue.UNITS_PATH
VECTORS_DIR = rescue.VECTORS_DIR
MODEL_DIR = m99.MODEL_DIR
TRAIN_PYTHON = Path('/work/embed-write-train/venv/bin/python')
OUT = Path('/work/embed-write/output/moves/mv101-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = ('oof_predictions.npz', 'fit_summary.json', 'latency.json', 'results.json')

MV84_INIT_SEED = m99.MV84_INIT_SEED
MV84_FILES = m99.MV84_FILES
MV91_FILES = ('results.json',)
MV93_FILES = ('results.json',)
MV98_FILES = ('results.json', 'oof_predictions.npz')
V3_UNITS_FILES = m99.V3_UNITS_FILES
V3_VECTORS_FILES = m99.V3_VECTORS_FILES
MODERNBERT_LARGE_FILES = m99.MODERNBERT_LARGE_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': dict(m99.DEFAULT_EXPECTED_SHA256['mv84']),
    'mv91': dict(m99.DEFAULT_EXPECTED_SHA256['mv91']),
    'mv93': dict(m98.DEFAULT_EXPECTED_SHA256['mv93']),
    'mv98': {
        'results.json': '3c6a122f9e5c0eb7b680440630e3b086c26e0a87e2f64c5215683701f0f88035',
        'oof_predictions.npz': 'd1b29eb564330bbbcd82df40bb95231d10d61d6bc73c74c63229d6322d607c55',
    },
    'v3_units': dict(m99.DEFAULT_EXPECTED_SHA256['v3_units']),
    'v3_vectors': dict(m99.DEFAULT_EXPECTED_SHA256['v3_vectors']),
    'modernbert_large': dict(m99.DEFAULT_EXPECTED_SHA256['modernbert_large']),
}

SUBSTANTIVE_ROLES = g05.SUBSTANTIVE_ROLES  # 8
N_FOLDS = rescue.N_FOLDS                    # 5
TRAIN_SEED = 101000
BOOT_SEED = 101100
BOOTSTRAP_DRAWS = 2000

# Model & training hyperparameters (K=1 seed per fold: TRAIN_SEED + fold)
HIDDEN_SIZE = 1024
MAX_LENGTH = 4096
EPOCHS = 4
BATCH_SIZE = 1
SECTIONS_PER_UPDATE = 8
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_FRAC = 0.10
DROPOUT = 0.10
MAX_GRAD_NORM = 1.0
POS_WEIGHT = 1.0  # Unweighted BCE to preserve cross-role base-rate calibration
LATENCY_WARMUP_SECTIONS = 10
LATENCY_BUDGET_MS = 100.0
TIMING_SCOPE = 'gpu_forward_pass_with_h2d_copy_after_pretokenization'

HYBRID_LOGISTIC_LAMBDA = 1.0
PLATT_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
PARITY_ATOL = rescue.PARITY_ATOL
STD_ATOL = rescue.STD_ATOL

G05_MIN_PRECISION = rescue.G05_MIN_PRECISION
G05_MIN_RECALL = rescue.G05_MIN_RECALL
G05_MAX_FF_PER_DOC = rescue.G05_MAX_FF_PER_DOC

PART_B_BASE_ARMS = m98.PART_B_BASE_ARMS
MV93_GE8_PARITY_ARMS = m98.MV93_GE8_PARITY_ARMS
MV101_ARMS = (
    'mv84_init_missing_large',
    'mv84_init_missing_large_cal_oof',
    'hybrid_mv84_large_cooc_oof',
    'hybrid_mv84_large_mv98_cooc_oof',
)
ALL_EVAL_ARMS = (
    'length_base_rate',
    'mv84_move_cooc',
    'bge_topic',
    'hybrid_oof',
    'mv98_trained_modernbert_base',
    'mv98_hybrid_trained_cooc_oof',
    *MV101_ARMS,
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 move-initialized ModernBERT-large (MV-84 fold-matched '
    'shared-s84001 395M backbone, max_length=4096, unweighted BCE pos_weight=1.0 + per-role OOF Platt '
    'calibration, 5-fold doc-held-out CV, Round 201, D-023, D-034, D-039, D-069, D-081, D-102, D-108, '
    'D-110, D-112, D-115, I9) section-level missing-move detector on MV-91/MV-93/MV-98 exact '
    '293-section / 2,344-pair denominator (1,121 deleted positives + 1,223 naturally absent negatives '
    'across 24 docs / 5 verbatim folds, plus len_gated_ge8 206-section subset: 883 pos + 765 neg). '
    'NOT a G-05 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator judgment; '
    'keeps private test_half completely untouched; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-101 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_lease_and_offline_env': (
        'Step 2 fit must run under gq -c "gpu.3090:16GB cpu:4" with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        'USE_HUB_KERNELS=NO and matching thread caps (D-069, D-081, I9).'
    ),
}

VERDICT_RULES = {
    'mv84_init_missing_g05_verdict': {
        'target': (
            'arms {mv84_init_missing_large, mv84_init_missing_large_cal_oof, '
            'hybrid_mv84_large_cooc_oof, hybrid_mv84_large_mv98_cooc_oof} vs '
            'mv98_hybrid_trained_cooc_oof & hybrid_oof on exact 293-section / 2,344-pair full_denominator'
        ),
        'rescues_missing_move_to_g05_bar': (
            'any of the 4 MV-101 arms clears precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0 on full_denominator'
        ),
        'beats_mv98_hybrid_below_g05_bar': (
            'none clears G-05 bar, AND any of the 4 MV-101 arms achieves delta_pr_auc.ci_lo > 0.0 '
            'OR delta_recall_at_1ff.ci_lo > 0.0 vs BOTH mv98_hybrid_trained_cooc_oof AND hybrid_oof '
            'on full_denominator'
        ),
        'beats_hybrid_oof_only_below_g05_bar': (
            'not above, AND any of the 4 MV-101 arms achieves delta_pr_auc.ci_lo > 0.0 '
            'OR delta_recall_at_1ff.ci_lo > 0.0 vs hybrid_oof on full_denominator'
        ),
        'fails_to_beat_hybrid_oof': 'otherwise',
    },
    'mv84_init_missing_standalone_verdict': {
        'target': (
            'standalone arms {mv84_init_missing_large, mv84_init_missing_large_cal_oof} vs '
            'mv98_trained_modernbert_base & hybrid_oof on full_denominator'
        ),
        'mv84_large_beats_mv98_base_and_cooc': (
            'either mv84_init_missing_large or mv84_init_missing_large_cal_oof achieves '
            'delta_pr_auc.ci_lo > 0.0 vs BOTH mv98_trained_modernbert_base AND hybrid_oof on full_denominator'
        ),
        'mv84_large_beats_mv98_base_only': (
            'not above, AND either achieves delta_pr_auc.ci_lo > 0.0 vs '
            'mv98_trained_modernbert_base on full_denominator'
        ),
        'no_standalone_gain_over_mv98_base': 'otherwise',
    },
    'trained_latency_viability_verdict': {
        'target': (
            'LY-01 live fold-0 pure-inference CUDA section latency (batch_size=1, torch.cuda.synchronize(), '
            '10 warmup + 293 sections, max_length=4096, bfloat16, gradient_checkpointing disabled)'
        ),
        'fail_closed': (
            'raises ValueError if median_ms_per_section is None, bool, non-numeric, non-finite (NaN/inf), or <= 0.0'
        ),
        'under_100ms_per_section': 'finite median_ms_per_section <= 100.0',
        'above_100ms_per_section': 'finite median_ms_per_section > 100.0',
    },
}

# Re-export verified pure-Python/NumPy helpers from MV-98 and MV-99
assert_zero_doc_leakage = m98.assert_zero_doc_leakage
render_section_prose = m98.render_section_prose
pool_valid_tokens_numpy = m98.pool_valid_tokens_numpy
generate_synthetic_deletion_views = m98.generate_synthetic_deletion_views
measure_pure_inference_latency = m98.measure_pure_inference_latency
_load_mv84_sections_for_part_b = m98._load_mv84_sections_for_part_b
_build_part_b_eval_pairs = m98._build_part_b_eval_pairs
_compute_part_b_base_scores = m98._compute_part_b_base_scores
_tokenize_section_prose = m98._tokenize_section_prose

assert_mv84_fold_match = m99.assert_mv84_fold_match
extract_mv84_encoder_state_dict = m99.extract_mv84_encoder_state_dict
_load_mv84_table_fold_of_doc = m99._load_mv84_table_fold_of_doc
_load_mv84_init_modernbert_large = m99._load_mv84_init_modernbert_large
_fit_oof_logistic = m99._fit_oof_logistic


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(m98.__file__).name: mtm._sha256_file(m98.__file__),
        Path(m99.__file__).name: mtm._sha256_file(m99.__file__),
        Path(tv.__file__).name: mtm._sha256_file(tv.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(pr.__file__).name: mtm._sha256_file(pr.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'mv84_init_seed': MV84_INIT_SEED,
        'train_base': TRAIN_SEED,
        'train_fold_0': TRAIN_SEED + 0,
        'train_fold_1': TRAIN_SEED + 1,
        'train_fold_2': TRAIN_SEED + 2,
        'train_fold_3': TRAIN_SEED + 3,
        'train_fold_4': TRAIN_SEED + 4,
        'boot': BOOT_SEED,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-101 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv84_init_missing_move_detector verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:16GB cpu:4" -e 45m -n "embed-write MV-101 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 '
            f'{TRAIN_PYTHON} -m experiments.d112_mv84_init_missing_move_detector fit '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-101 Step 2 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv84_init_missing_move_detector evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


def _active_lease_id() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


def _is_finite_positive_number(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    f = float(val)
    return math.isfinite(f) and f > 0.0


# --- Step 1: verify_inputs, freeze & verify_freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv98_dir: Path = MV98_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Hash all 29 pinned upstream files as raw bytes ONLY. ZERO JSON/JSONL parsing, ZERO np.load, ZERO weights."""
    mv84_dir = Path(mv84_dir)
    mv91_results_path = Path(mv91_results_path)
    mv93_results_path = Path(mv93_results_path)
    mv98_dir = Path(mv98_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)
    model_dir = Path(model_dir)

    if not model_dir.is_dir():
        raise SystemExit(f'refused: local ModernBERT-large directory missing: {model_dir}')

    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', mv84_dir, MV84_FILES),
        ('mv91', mv91_results_path.parent, (mv91_results_path.name,)),
        ('mv93', mv93_results_path.parent, (mv93_results_path.name,)),
        ('mv98', mv98_dir, MV98_FILES),
        ('v3_units', units_path.parent, (units_path.name,)),
        ('v3_vectors', vectors_dir, V3_VECTORS_FILES),
        ('modernbert_large', model_dir, MODERNBERT_LARGE_FILES),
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
    mv98_dir: Path = MV98_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: raw-byte hashes only; writes strictly freeze.json (+ optional preregistration)."""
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
        mv98_dir=mv98_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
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
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'gpu_fits_run': 0,
        'model_weights_loaded': False,
        'np_load_called': False,
        'upstream_contents_read': False,
        'mv91_results_parsed': False,
        'mv93_results_parsed': False,
        'mv98_results_parsed': False,
        'cloud_spend_usd': 0.0,
        'model_spec': {
            'architecture': 'ModernBERT-large',
            'init_source': 'mv84-r313/fold-{k}/shared-s84001.safetensors (doc-held-out move-trained encoder only)',
            'mv84_init_seed': MV84_INIT_SEED,
            'params_m': 395,
            'hidden_size': HIDDEN_SIZE,
            'head': 'linear_binary_missing_move_head_1024_to_8',
            'n_substantive_roles': SUBSTANTIVE_ROLES,
            'pooling': 'mean_pool_valid_non_pad_non_special_tokens',
            'max_length': MAX_LENGTH,
            'offline_env': {
                'HF_HUB_OFFLINE': '1',
                'TRANSFORMERS_OFFLINE': '1',
                'USE_HUB_KERNELS': 'NO',
            },
            'local_model_dir': str(model_dir),
            'precision_cuda': 'bfloat16_autocast',
        },
        'training_spec': {
            'cv_folds': N_FOLDS,
            'k_seeds_per_fold': 1,
            'zero_doc_leakage_enforced': True,
            'mv84_fold_doc_match_enforced': True,
            'self_supervised_only': True,
            'zero_human_labels': True,
            'views_per_eligible_section': 'all_single_role_deletions_plus_unperturbed_view',
            'eligible_section_role_count_range': [2, 7],
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'sections_per_update': SECTIONS_PER_UPDATE,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_frac': WARMUP_FRAC,
            'lr_schedule': 'linear_warmup_linear_decay',
            'dropout': DROPOUT,
            'max_grad_norm': MAX_GRAD_NORM,
            'loss': 'masked_unweighted_BCEWithLogitsLoss_absent_roles_only',
            'pos_weight': POS_WEIGHT,
            'gradient_checkpointing_train': True,
            'gradient_checkpointing_eval': False,
        },
        'evaluation_spec': {
            'denominator': 'exact_mv91_mv93_mv98_part_b_293_sections_2344_pairs',
            'expected_n_sections': 293,
            'expected_n_total': 2344,
            'expected_n_pos': 1121,
            'expected_n_neg': 1223,
            'expected_n_docs': 24,
            'len_gated_ge8_expected': {
                'n_sections': 206,
                'n_pos': 883,
                'n_neg': 765,
            },
            'arms': list(ALL_EVAL_ARMS),
            'per_role_platt_oof': {
                'features': ['mv84_init_missing_large_logit'],
                'lambda': PLATT_LOGISTIC_LAMBDA,
                'gtol': LOGISTIC_GTOL,
                'scope': 'per_role_strictly_fold_neq_k',
            },
            'hybrid_2feat_features': ['hybrid_oof', 'mv84_init_missing_large_cal_oof'],
            'hybrid_3feat_features': [
                'hybrid_oof',
                'mv98_trained_modernbert_base',
                'mv84_init_missing_large_cal_oof',
            ],
            'hybrid_logistic_lambda': HYBRID_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'parity_atol': PARITY_ATOL,
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'g05_bars': {
                'min_precision': G05_MIN_PRECISION,
                'min_recall': G05_MIN_RECALL,
                'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
            },
        },
        'latency_spec': {
            'benchmark_id': 'LY-01',
            'checkpoint_fold': 0,
            'batch_size': BATCH_SIZE,
            'max_length': MAX_LENGTH,
            'cuda_synchronize': True,
            'warmup_sections': LATENCY_WARMUP_SECTIONS,
            'budget_median_ms': LATENCY_BUDGET_MS,
            'pure_inference_vram_reset': True,
            'gradient_checkpointing_disabled': True,
            'timing_scope': TIMING_SCOPE,
        },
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
    mv98_dir: Path = MV98_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-101 Step 1 freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv101/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in (
        'step2_run',
        'model_weights_loaded',
        'np_load_called',
        'upstream_contents_read',
        'mv91_results_parsed',
        'mv93_results_parsed',
        'mv98_results_parsed',
    ):
        if frz.get(flag) is not False:
            raise SystemExit(f'refused: Step 1 freeze.json must record {flag}=false')
    if frz.get('gpu_fits_run') != 0 or frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json must record gpu_fits_run=0 and cloud_spend_usd=0.0')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv84', 'mv91', 'mv93', 'mv98', 'v3_units', 'v3_vectors', 'modernbert_large'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv98_dir=mv98_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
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
        'gpu_fits_run': 0,
        'model_weights_loaded': False,
        'np_load_called': False,
        'upstream_contents_read': False,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'freeze': frz,
    }


# --- Step 2a: PyTorch MV-84-Initialized ModernBERT-large (4096, Unweighted BCE) + LY-01 Latency Benchmark --------

def _make_missing_move_detector(encoder, dropout: float = DROPOUT):
    import torch

    class ModernBERTLargeMissingMoveDetector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.drop = torch.nn.Dropout(dropout)
            self.head = torch.nn.Linear(int(encoder.config.hidden_size), SUBSTANTIVE_ROLES)

        def gradient_checkpointing_enable(self) -> None:
            self.encoder.gradient_checkpointing_enable()

        def gradient_checkpointing_disable(self) -> None:
            self.encoder.gradient_checkpointing_disable()

        def forward(self, input_ids, attention_mask, special_tokens_mask, *, use_bf16: bool):
            cast = (
                torch.autocast(input_ids.device.type, dtype=torch.bfloat16)
                if use_bf16 else contextlib.nullcontext()
            )
            with cast:
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                states = out.last_hidden_state[0]
            valid = attention_mask[0].bool() & (~special_tokens_mask[0].bool())
            if not bool(valid.any().item()):
                raise ValueError('no valid non-pad, non-special tokens to pool')
            pooled = states[valid].float().mean(dim=0)
            return self.head(self.drop(pooled))

    return ModernBERTLargeMissingMoveDetector()


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv98_dir: Path = MV98_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
) -> dict:
    """Step 2a: 5-fold doc-held-out MV-84-init ModernBERT-large (4096, unweighted BCE) + OOF + LY-01 latency."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv98_dir=mv98_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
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

    sections_mv84, _, all_docs, fold_of_doc = _load_mv84_sections_for_part_b(mv84_dir, units_path, vectors_dir)
    mv84_table_folds = _load_mv84_table_fold_of_doc(mv84_dir)
    if {str(d): int(f) for d, f in fold_of_doc.items()} != mv84_table_folds:
        raise SystemExit(
            f'refused: full corpus fold_of_doc ({len(fold_of_doc)} docs) does not match '
            f'mv84/table_compat.jsonl ({len(mv84_table_folds)} docs)'
        )
    mv84_plan_sha = ver['freeze']['upstream_sha256']['mv84']['plan.json']

    eligible_sections = [s for s in sections_mv84 if 2 <= len(s['m_set']) <= 7]
    eval_pairs = _build_part_b_eval_pairs(sections_mv84, n_folds=N_FOLDS)
    pair_idx_by_key: dict[tuple[str, str, int], int] = {
        (p['doc'], p['section'], int(p['role'])): idx
        for idx, p in enumerate(eval_pairs)
    }

    oof_logits = np.full(len(eval_pairs), np.nan, dtype=np.float64)
    fold_summaries: dict[str, dict] = {}
    total_train_trunc_views = 0
    total_eval_trunc_views = 0
    latency_payload: dict | None = None

    for fold in range(N_FOLDS):
        fold_t0 = time.perf_counter()
        seed = TRAIN_SEED + fold
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if use_bf16:
            torch.cuda.manual_seed_all(seed)

        train_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) != fold})
        val_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) == fold})

        ckpt_rel = f'fold-{fold}/shared-s{MV84_INIT_SEED}.safetensors'
        meta_rel = f'fold-{fold}/shared-s{MV84_INIT_SEED}.json'
        ckpt_path = mv84_dir / ckpt_rel
        ckpt_meta = mtm._load_json(mv84_dir / meta_rel, f'mv84/{meta_rel}')
        expected_weights_sha = ver['freeze']['upstream_sha256']['mv84'][ckpt_rel]

        assert_mv84_fold_match(
            fold=fold,
            train_docs=train_docs,
            val_docs=val_docs,
            mv84_fold_of_doc=mv84_table_folds,
            ckpt_meta=ckpt_meta,
            fold_of_doc=fold_of_doc,
            expected_plan_sha256=mv84_plan_sha,
            expected_weights_sha256=expected_weights_sha,
        )

        tokenizer, encoder, ignored_heads = _load_mv84_init_modernbert_large(model_dir, ckpt_path)
        model = _make_missing_move_detector(encoder, dropout=DROPOUT).to(device)
        model.gradient_checkpointing_enable()

        epoch_views = [
            generate_synthetic_deletion_views(
                eligible_sections, held_out_fold=fold, epoch=ep, seed=seed,
            )
            for ep in range(epochs)
        ]

        opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        total_updates = max(1, sum(math.ceil(len(ep_v) / SECTIONS_PER_UPDATE) for ep_v in epoch_views))
        warmup_updates = math.ceil(total_updates * WARMUP_FRAC)

        def _lr_scale(step_i: int) -> float:
            if warmup_updates > 0 and step_i < warmup_updates:
                return (step_i + 1) / warmup_updates
            return max(0.0, (total_updates - step_i) / max(1, total_updates - warmup_updates))

        step_done = 0
        epoch_losses: list[float] = []
        fold_train_trunc = 0
        fold_eval_trunc = 0
        ids_t = attn_t = spec_t = y_t = mask_t = logits = raw_bce = loss = None

        for ep_v in epoch_views:
            model.train()
            ep_loss_vals: list[float] = []
            for start in range(0, len(ep_v), SECTIONS_PER_UPDATE):
                batch = ep_v[start:start + SECTIONS_PER_UPDATE]
                opt.zero_grad(set_to_none=True)
                had_valid = False
                for ex in batch:
                    in_ids, attn, spec, was_tr = _tokenize_section_prose(
                        tokenizer, ex['text'], max_length=MAX_LENGTH,
                    )
                    if was_tr:
                        fold_train_trunc += 1
                    mask_t = torch.tensor(ex['loss_mask'], dtype=torch.bool, device=device)
                    if not bool(mask_t.any().item()):
                        continue
                    ids_t = torch.tensor([in_ids], dtype=torch.long, device=device)
                    attn_t = torch.tensor([attn], dtype=torch.long, device=device)
                    spec_t = torch.tensor([spec], dtype=torch.long, device=device)
                    y_t = torch.tensor(ex['targets'], dtype=torch.float32, device=device)
                    logits = model(ids_t, attn_t, spec_t, use_bf16=use_bf16)
                    # Unweighted BCE (pos_weight = 1.0) to preserve cross-role base-rate calibration
                    raw_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, y_t, reduction='none',
                    )
                    loss = raw_bce[mask_t].mean() / float(len(batch))
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f'non-finite training loss at fold={fold} step={step_done}: {loss.item()}'
                        )
                    loss.backward()
                    had_valid = True
                    ep_loss_vals.append(float(loss.item()) * float(len(batch)))
                if had_valid:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    scale = _lr_scale(step_done)
                    for pg in opt.param_groups:
                        pg['lr'] = LEARNING_RATE * scale
                    opt.step()
                step_done += 1
            epoch_losses.append(float(np.mean(ep_loss_vals)) if ep_loss_vals else 0.0)

        # Disable gradient checkpointing and free optimizer/grad state BEFORE eval & LY-01 pure-inference benchmark
        model.gradient_checkpointing_disable()
        model.zero_grad(set_to_none=True)
        del opt, epoch_views, ids_t, attn_t, spec_t, y_t, mask_t, logits, raw_bce, loss
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model.eval()
        val_sections = [s for s in eligible_sections if int(s['fold']) == fold]
        with torch.no_grad():
            for sec in val_sections:
                m_set = sec['m_set']
                text_u = render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=None)
                in_ids_u, attn_u, spec_u, was_tr_u = _tokenize_section_prose(
                    tokenizer, text_u, max_length=MAX_LENGTH,
                )
                if was_tr_u:
                    fold_eval_trunc += 1
                ids_u = torch.tensor([in_ids_u], dtype=torch.long, device=device)
                attn_tu = torch.tensor([attn_u], dtype=torch.long, device=device)
                spec_tu = torch.tensor([spec_u], dtype=torch.long, device=device)
                logits_u = model(ids_u, attn_tu, spec_tu, use_bf16=use_bf16).detach().cpu().numpy()
                for r_neg in range(SUBSTANTIVE_ROLES):
                    if r_neg not in m_set:
                        pidx = pair_idx_by_key.get((sec['doc'], sec['section'], r_neg))
                        if pidx is not None:
                            oof_logits[pidx] = float(logits_u[r_neg])

                for r_pos in sorted(m_set):
                    pidx = pair_idx_by_key.get((sec['doc'], sec['section'], r_pos))
                    if pidx is None:
                        continue
                    text_p = render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=r_pos)
                    in_ids_p, attn_p, spec_p, was_tr_p = _tokenize_section_prose(
                        tokenizer, text_p, max_length=MAX_LENGTH,
                    )
                    if was_tr_p:
                        fold_eval_trunc += 1
                    ids_p = torch.tensor([in_ids_p], dtype=torch.long, device=device)
                    attn_tp = torch.tensor([attn_p], dtype=torch.long, device=device)
                    spec_tp = torch.tensor([spec_p], dtype=torch.long, device=device)
                    logits_p = model(ids_p, attn_tp, spec_tp, use_bf16=use_bf16).detach().cpu().numpy()
                    oof_logits[pidx] = float(logits_p[r_pos])

            if fold == 0:
                pretok = [
                    _tokenize_section_prose(
                        tokenizer,
                        render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=None),
                        max_length=MAX_LENGTH,
                    )[:3]
                    for sec in eligible_sections
                ]

                def _cleanup_cuda() -> None:
                    gc.collect()
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()

                def _reset_peak_cuda() -> None:
                    if device.type == 'cuda':
                        torch.cuda.reset_peak_memory_stats(device)

                def _sync_cuda() -> None:
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)

                def _fwd_one(tok_tuple: object) -> None:
                    in_ids_l, attn_l, spec_l = tok_tuple  # type: ignore[misc]
                    ids_l = torch.tensor([in_ids_l], dtype=torch.long, device=device)
                    attn_tl = torch.tensor([attn_l], dtype=torch.long, device=device)
                    spec_tl = torch.tensor([spec_l], dtype=torch.long, device=device)
                    _ = model(ids_l, attn_tl, spec_tl, use_bf16=use_bf16)

                def _peak_vram_mb() -> float:
                    if device.type == 'cuda':
                        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                    return 0.0

                lat_stats = measure_pure_inference_latency(
                    pretok,
                    _fwd_one,
                    warmup_count=LATENCY_WARMUP_SECTIONS,
                    cleanup_fn=_cleanup_cuda,
                    reset_peak_fn=_reset_peak_cuda,
                    sync_fn=_sync_cuda,
                    peak_vram_mb_fn=_peak_vram_mb,
                )
                latency_payload = {
                    'row': ROW,
                    'gate': GATE,
                    'benchmark_id': 'LY-01',
                    'freeze_sha256': ver['freeze_sha256'],
                    'checkpoint_fold': 0,
                    'device': device_str,
                    'card': torch.cuda.get_device_name(device) if use_bf16 else None,
                    'precision': precision,
                    'batch_size': BATCH_SIZE,
                    'max_length': MAX_LENGTH,
                    'pure_inference_vram_reset': True,
                    'gradient_checkpointing_disabled': True,
                    'timing_scope': TIMING_SCOPE,
                    **lat_stats,
                }
                ood._atomic_json(out / 'latency.json', latency_payload)

        total_train_trunc_views += fold_train_trunc
        total_eval_trunc_views += fold_eval_trunc
        fold_summaries[str(fold)] = {
            'seed': seed,
            'mv84_init_checkpoint': ckpt_rel,
            'mv84_ignored_head_keys': len(ignored_heads),
            'n_train_docs': len(train_docs),
            'n_val_docs': len(val_docs),
            'n_val_sections': len(val_sections),
            'pos_weight': POS_WEIGHT,
            'epoch_losses': epoch_losses,
            'n_train_truncated_views': fold_train_trunc,
            'n_eval_truncated_views': fold_eval_trunc,
            'wall_seconds': time.perf_counter() - fold_t0,
        }

        del model, encoder
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if not np.all(np.isfinite(oof_logits)):
        n_bad = int(np.sum(~np.isfinite(oof_logits)))
        raise SystemExit(f'refused: {n_bad} eval pairs missing finite OOF logits after 5-fold fit')

    oof_probs = g05._sigmoid(oof_logits)
    np.savez(
        out / 'oof_predictions.npz',
        item_ids=np.asarray([p['item_id'] for p in eval_pairs]),
        logits=oof_logits,
        probs=oof_probs,
        y=np.asarray([p['y'] for p in eval_pairs], dtype=np.int8),
        folds=np.asarray([p['fold'] for p in eval_pairs], dtype=np.int64),
        roles=np.asarray([p['role'] for p in eval_pairs], dtype=np.int64),
        orig_len=np.asarray([p['orig_len'] for p in eval_pairs], dtype=np.int64),
        doc_ids=np.asarray([p['doc'] for p in eval_pairs]),
        sec_ids=np.asarray([p['section'] for p in eval_pairs]),
    )

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'lease_id': _active_lease_id(),
        'device': device_str,
        'precision': precision,
        'max_length': MAX_LENGTH,
        'pos_weight': POS_WEIGHT,
        'gradient_checkpointing_train': True,
        'zero_doc_leakage_verified': True,
        'mv84_fold_doc_match_verified': True,
        'n_docs': len(all_docs),
        'n_sections': len(eligible_sections),
        'n_pairs': len(eval_pairs),
        'n_pos': int(sum(p['y'] for p in eval_pairs)),
        'n_neg': int(sum(1 - p['y'] for p in eval_pairs)),
        'n_folds': N_FOLDS,
        'epochs': epochs,
        'n_truncated_views': total_train_trunc_views + total_eval_trunc_views,
        'n_train_truncated_views': total_train_trunc_views,
        'n_eval_truncated_views': total_eval_trunc_views,
        'wall_seconds': time.perf_counter() - t_start,
        'folds': fold_summaries,
        'latency_median_ms': latency_payload['median_ms_per_section'] if latency_payload else None,
        'peak_vram_mb': latency_payload['peak_vram_mb'] if latency_payload else None,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2b: Per-Role OOF Platt Calibration, Offline Evaluation, Parity, Bootstrap & 3-Axis Verdicts -----------

def fit_per_role_platt_oof(
    logits: np.ndarray,
    y: np.ndarray,
    roles: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    n_roles: int = SUBSTANTIVE_ROLES,
    lam: float = PLATT_LOGISTIC_LAMBDA,
) -> tuple[np.ndarray, dict[str, dict[str, dict]]]:
    """Strictly OOF per-role 1D Platt calibration (Newton-IRLS L2-logistic, lambda=1.0, gtol=1e-12)."""
    lg = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    r_arr = np.asarray(roles, dtype=np.int64)
    f_arr = np.asarray(folds, dtype=np.int64)
    if not (lg.ndim == 1 and len(lg) == len(yv) == len(r_arr) == len(f_arr)):
        raise ValueError('shape mismatch in fit_per_role_platt_oof')

    oof_cal = np.full(len(lg), np.nan, dtype=np.float64)
    fold_info: dict[str, dict[str, dict]] = {}
    lam_vec = np.array([float(lam)], dtype=np.float64)

    for k in range(n_folds):
        fold_info[str(k)] = {}
        for r in range(n_roles):
            tr = (f_arr != k) & (r_arr == r)
            va = (f_arr == k) & (r_arr == r)
            X_tr = lg[tr, None]
            y_tr = yv[tr]
            model = g05.fit_logistic_l2(
                X_tr, y_tr, lam=lam_vec, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto',
            )
            if not model['converged'] or float(model['grad_norm']) > LOGISTIC_GTOL:
                raise SystemExit(
                    f'refused: per-role Platt fit_logistic_l2 did not converge on fold {k} role {r} '
                    f'(grad_norm={model["grad_norm"]})'
                )
            if np.any(va):
                oof_cal[va] = g05._sigmoid(g05.predict_logistic_l2(model, lg[va, None]))
            fold_info[str(k)][str(r)] = {
                'converged': bool(model['converged']),
                'grad_norm': float(model['grad_norm']),
                'intercept': float(model['b']),
                'slope': float(model['w'][0]),
                'n_train': int(np.sum(tr)),
                'n_val': int(np.sum(va)),
            }

    if not np.all(np.isfinite(oof_cal)):
        raise SystemExit('refused: non-finite predictions after fit_per_role_platt_oof')
    return oof_cal, fold_info


def _load_verified_part_b_npz(path: Path, label: str, part_b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Load and 1-to-1 alignment-verify a Part B oof_predictions.npz against MV-91/MV-93 denominator."""
    with np.load(path, allow_pickle=False) as npz:
        pred_ids = [str(x) for x in npz['item_ids'].tolist()]
        pred_logits = np.asarray(npz['logits'], dtype=np.float64)
        pred_probs = np.asarray(npz['probs'], dtype=np.float64)
        pred_y = np.asarray(npz['y'], dtype=np.int8)
        pred_folds = np.asarray(npz['folds'], dtype=np.int64)
        pred_roles = np.asarray(npz['roles'], dtype=np.int64)
        pred_orig_len = np.asarray(npz['orig_len'], dtype=np.int64)
        pred_docs = [str(x) for x in npz['doc_ids'].tolist()]

    if pred_ids != part_b['item_ids']:
        raise SystemExit(f'refused: {label} item_ids do not match MV-91/MV-93 Part B denominator 1-to-1')
    if (
        not np.array_equal(pred_y, part_b['y'])
        or not np.array_equal(pred_folds, part_b['folds'])
        or not np.array_equal(pred_roles, part_b['roles'])
        or not np.array_equal(pred_orig_len, part_b['orig_len'])
        or pred_docs != part_b['docs']
    ):
        raise SystemExit(f'refused: {label} metadata mismatch against MV-91/MV-93 Part B denominator')
    if not np.all(np.isfinite(pred_logits)) or not np.all(np.isfinite(pred_probs)):
        raise SystemExit(f'refused: non-finite predictions in {label}')
    return pred_logits, pred_probs


def _verify_parity(
    full_arms: dict,
    ge8_arms: dict,
    mv91_results_path: Path,
    mv93_results_path: Path,
    mv98_results_path: Path,
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    """Assert <= 1e-12 parity on all 6 baseline arms across both full_denominator and len_gated_ge8."""
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
    mv93_ref = mtm._load_json(Path(mv93_results_path), 'mv93/results.json')
    mv98_ref = mtm._load_json(Path(mv98_results_path), 'mv98/results.json')

    checks: list[tuple[str, dict, dict]] = []
    for arm in PART_B_BASE_ARMS:
        checks.append((
            f'mv91.full.{arm}',
            full_arms[arm],
            mv91_ref['part_b_missing_move']['raw_prob']['arms'][arm],
        ))
        checks.append((
            f'mv93.full.{arm}',
            full_arms[arm],
            mv93_ref['part_b_missing_move_rescue']['base_raw_prob']['arms'][arm],
        ))
    for arm in MV93_GE8_PARITY_ARMS:
        checks.append((
            f'mv93.len_gated_ge8.{arm}',
            ge8_arms[arm],
            mv93_ref['part_b_missing_move_rescue']['policies'][arm]['len_gated_ge8'],
        ))

    mv98_arm_map = (
        ('length_base_rate', 'length_base_rate'),
        ('mv84_move_cooc', 'mv84_move_cooc'),
        ('bge_topic', 'bge_topic'),
        ('hybrid_oof', 'hybrid_oof'),
        ('mv98_trained_modernbert_base', 'trained_modernbert_base'),
        ('mv98_hybrid_trained_cooc_oof', 'hybrid_trained_cooc_oof'),
    )
    for cur_arm, ref_arm in mv98_arm_map:
        checks.append((
            f'mv98.full.{cur_arm}',
            full_arms[cur_arm],
            mv98_ref['full_denominator']['arms'][ref_arm],
        ))
        checks.append((
            f'mv98.len_gated_ge8.{cur_arm}',
            ge8_arms[cur_arm],
            mv98_ref['len_gated_ge8']['arms'][ref_arm],
        ))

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


def _arm_clears_g05_bar(arm_metrics: dict) -> bool:
    p50 = arm_metrics['precision_at_r50']['figure']
    r50 = arm_metrics['recall_at_r50']['figure']
    ff50 = arm_metrics['unperturbed_ff_per_doc_at_r50']['figure']
    return (
        g05._is_finite_num(p50)
        and g05._is_finite_num(r50)
        and g05._is_finite_num(ff50)
        and float(p50) >= G05_MIN_PRECISION
        and float(r50) >= G05_MIN_RECALL
        and float(ff50) <= G05_MAX_FF_PER_DOC
    )


def evaluate_verdicts(arms: dict, paired_diffs: dict, latency: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-101 (strictly fail-closed on latency)."""
    def _beats_pr_auc(diff_key: str) -> bool:
        ci_lo = paired_diffs[diff_key]['delta_pr_auc']['ci_lo']
        return g05._is_finite_num(ci_lo) and float(ci_lo) > 0.0

    def _beats_pr_or_r1(diff_key: str) -> bool:
        d = paired_diffs[diff_key]
        pr_lo = d['delta_pr_auc']['ci_lo']
        r1_lo = d['delta_recall_at_1ff']['ci_lo']
        return (
            (g05._is_finite_num(pr_lo) and float(pr_lo) > 0.0)
            or (g05._is_finite_num(r1_lo) and float(r1_lo) > 0.0)
        )

    # 1. mv84_init_missing_g05_verdict
    clears_g05 = any(_arm_clears_g05_bar(arms[a]) for a in MV101_ARMS)
    beats_mv98_and_hyb = any(
        _beats_pr_or_r1(f'{a}_minus_mv98_hybrid_trained_cooc_oof')
        and _beats_pr_or_r1(f'{a}_minus_hybrid_oof')
        for a in MV101_ARMS
    )
    beats_hyb_only = any(_beats_pr_or_r1(f'{a}_minus_hybrid_oof') for a in MV101_ARMS)

    if clears_g05:
        v_g05 = 'rescues_missing_move_to_g05_bar'
    elif beats_mv98_and_hyb:
        v_g05 = 'beats_mv98_hybrid_below_g05_bar'
    elif beats_hyb_only:
        v_g05 = 'beats_hybrid_oof_only_below_g05_bar'
    else:
        v_g05 = 'fails_to_beat_hybrid_oof'

    # 2. mv84_init_missing_standalone_verdict
    standalone_arms = ('mv84_init_missing_large', 'mv84_init_missing_large_cal_oof')
    s_beats_both = any(
        _beats_pr_auc(f'{a}_minus_mv98_trained_modernbert_base')
        and _beats_pr_auc(f'{a}_minus_hybrid_oof')
        for a in standalone_arms
    )
    s_beats_base = any(
        _beats_pr_auc(f'{a}_minus_mv98_trained_modernbert_base')
        for a in standalone_arms
    )
    if s_beats_both:
        v_standalone = 'mv84_large_beats_mv98_base_and_cooc'
    elif s_beats_base:
        v_standalone = 'mv84_large_beats_mv98_base_only'
    else:
        v_standalone = 'no_standalone_gain_over_mv98_base'

    # 3. trained_latency_viability_verdict (STRICTLY FAIL-CLOSED on None / NaN / inf / non-positive / bool)
    med_ms = latency.get('median_ms_per_section') if isinstance(latency, dict) else None
    if not _is_finite_positive_number(med_ms):
        raise ValueError(f'refused: invalid or missing median_ms_per_section in latency.json: {med_ms!r}')
    v_lat = 'under_100ms_per_section' if float(med_ms) <= LATENCY_BUDGET_MS else 'above_100ms_per_section'

    return {
        'mv84_init_missing_g05_verdict': v_g05,
        'mv84_init_missing_standalone_verdict': v_standalone,
        'trained_latency_viability_verdict': v_lat,
    }


def _evaluate_denominator_slice(
    arm_scores: dict[str, np.ndarray],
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
    baselines = (
        'length_base_rate',
        'hybrid_oof',
        'mv98_trained_modernbert_base',
        'mv98_hybrid_trained_cooc_oof',
    )
    paired_specs: list[tuple[str, str, str]] = []
    for a_name in MV101_ARMS:
        for b_name in baselines:
            paired_specs.append((f'{a_name}_minus_{b_name}', a_name, b_name))
    paired_specs.extend([
        (
            'mv84_init_missing_large_cal_oof_minus_mv84_init_missing_large',
            'mv84_init_missing_large_cal_oof',
            'mv84_init_missing_large',
        ),
        (
            'hybrid_mv84_large_cooc_oof_minus_mv84_init_missing_large_cal_oof',
            'hybrid_mv84_large_cooc_oof',
            'mv84_init_missing_large_cal_oof',
        ),
        (
            'hybrid_mv84_large_mv98_cooc_oof_minus_hybrid_mv84_large_cooc_oof',
            'hybrid_mv84_large_mv98_cooc_oof',
            'hybrid_mv84_large_cooc_oof',
        ),
    ])
    paired_diffs = {
        key: rescue.paired_operational_diff_bootstrap(
            arm_scores[a_name], arm_scores[b_name], y_arr, docs_list, folds_arr,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        for key, a_name, b_name in paired_specs
    }
    return {
        'n_total': int(len(y_arr)),
        'n_pos': int(np.sum(y_arr == 1)),
        'n_neg': int(np.sum(y_arr == 0)),
        'arms': arms,
        'paired_diffs': paired_diffs,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv98_dir: Path = MV98_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2b: Offline evaluation on exact MV-91/MV-93/MV-98 293-section / 2,344-pair denominator + len_gated_ge8."""
    out = Path(out)
    mv98_dir = Path(mv98_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv98_dir=mv98_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    fit_summary = mtm._load_json(out / 'fit_summary.json', 'mv101/fit_summary.json')
    if fit_summary.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    if fit_summary.get('zero_doc_leakage_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify zero_doc_leakage')
    if fit_summary.get('mv84_fold_doc_match_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify mv84_fold_doc_match')

    latency = mtm._load_json(out / 'latency.json', 'mv101/latency.json')
    if latency.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')

    sections_mv84, substantive_roles, all_docs, fold_of_doc = _load_mv84_sections_for_part_b(
        mv84_dir, units_path, vectors_dir,
    )
    part_b = _compute_part_b_base_scores(
        sections_mv84, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=N_FOLDS,
    )

    _, mv98_probs = _load_verified_part_b_npz(
        mv98_dir / 'oof_predictions.npz', 'mv98/oof_predictions.npz', part_b,
    )
    mv101_logits, mv101_probs = _load_verified_part_b_npz(
        out / 'oof_predictions.npz', 'mv101/oof_predictions.npz', part_b,
    )

    y_arr = part_b['y']
    folds_arr = part_b['folds']
    roles_arr = part_b['roles']
    orig_len_arr = part_b['orig_len']
    docs_list = part_b['docs']
    hyb_base = part_b['raw_scores']['hybrid_oof']

    mv98_hybrid_oof, mv98_hybrid_folds = _fit_oof_logistic(
        [hyb_base, mv98_probs], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='mv98_hybrid_trained_cooc_oof',
    )
    mv101_cal_oof, platt_folds = fit_per_role_platt_oof(
        mv101_logits, y_arr, roles_arr, folds_arr,
        n_folds=N_FOLDS, n_roles=SUBSTANTIVE_ROLES, lam=PLATT_LOGISTIC_LAMBDA,
    )
    hybrid_2feat_oof, hybrid_2feat_folds = _fit_oof_logistic(
        [hyb_base, mv101_cal_oof], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='hybrid_mv84_large_cooc_oof',
    )
    hybrid_3feat_oof, hybrid_3feat_folds = _fit_oof_logistic(
        [hyb_base, mv98_probs, mv101_cal_oof], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='hybrid_mv84_large_mv98_cooc_oof',
    )

    full_arm_scores = {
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
    full_eval = _evaluate_denominator_slice(
        full_arm_scores, y_arr, docs_list, folds_arr,
        all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
    )

    ge8_mask = orig_len_arr >= 8
    ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]
    ge8_arm_scores = {name: sc[ge8_mask] for name, sc in full_arm_scores.items()}
    ge8_eval = _evaluate_denominator_slice(
        ge8_arm_scores, y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
        all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
    )

    parity = (
        _verify_parity(
            full_eval['arms'],
            ge8_eval['arms'],
            mv91_results_path,
            mv93_results_path,
            mv98_dir / 'results.json',
        )
        if check_parity
        else {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}
    )

    # Per-role breakdown across all 8 substantive roles on full_denominator
    per_role_arms = (
        'length_base_rate',
        'hybrid_oof',
        'mv98_trained_modernbert_base',
        'mv98_hybrid_trained_cooc_oof',
        *MV101_ARMS,
    )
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
            if arm != 'length_base_rate':
                m_r['delta_pr_auc_vs_base'] = rescue.paired_pr_auc_diff_bootstrap_safe(
                    full_arm_scores[arm][rmask], full_arm_scores['length_base_rate'][rmask],
                    y_arr[rmask], r_docs,
                    all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
                )
            if arm in MV101_ARMS:
                m_r['delta_pr_auc_vs_hybrid_oof'] = rescue.paired_pr_auc_diff_bootstrap_safe(
                    full_arm_scores[arm][rmask], full_arm_scores['hybrid_oof'][rmask],
                    y_arr[rmask], r_docs,
                    all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
                )
                m_r['delta_pr_auc_vs_mv98_hybrid'] = rescue.paired_pr_auc_diff_bootstrap_safe(
                    full_arm_scores[arm][rmask], full_arm_scores['mv98_hybrid_trained_cooc_oof'][rmask],
                    y_arr[rmask], r_docs,
                    all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
                )
            per_role_breakdown[arm][r_name] = m_r

    ge8_g05_cleared_arms = [a for a in MV101_ARMS if _arm_clears_g05_bar(ge8_eval['arms'][a])]
    ge8_g05_diagnostics = {
        'any_mv101_arm_clears_g05_bar': bool(ge8_g05_cleared_arms),
        'cleared_arms': ge8_g05_cleared_arms,
        'per_arm': {a: _arm_clears_g05_bar(ge8_eval['arms'][a]) for a in MV101_ARMS},
    }

    verdicts = evaluate_verdicts(full_eval['arms'], full_eval['paired_diffs'], latency)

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
        'parity_check': parity,
        'full_denominator': full_eval,
        'len_gated_ge8': ge8_eval,
        'len_gated_ge8_g05_diagnostics': ge8_g05_diagnostics,
        'per_role_breakdown': per_role_breakdown,
        'hybrid_oof_base_folds': part_b['hybrid_oof_folds'],
        'mv98_hybrid_trained_cooc_oof_folds': mv98_hybrid_folds,
        'per_role_platt_oof_folds': platt_folds,
        'hybrid_mv84_large_cooc_oof_folds': hybrid_2feat_folds,
        'hybrid_mv84_large_mv98_cooc_oof_folds': hybrid_3feat_folds,
        'latency': latency,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-101: D-112 Move-Initialized ModernBERT-large (MV-84 395M) Missing-Move Detector',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv93-results', type=Path, default=MV93_RESULTS_PATH)
        p.add_argument('--mv98-dir', type=Path, default=MV98_DIR)
        p.add_argument('--units-path', type=Path, default=UNITS_PATH)
        p.add_argument('--vectors-dir', type=Path, default=VECTORS_DIR)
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
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv91_results_path=args.mv91_results,
        mv93_results_path=args.mv93_results,
        mv98_dir=args.mv98_dir,
        units_path=args.units_path,
        vectors_dir=args.vectors_dir,
        model_dir=args.model_dir,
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
    elif args.cmd == 'fit':
        res = fit(**common, epochs=args.epochs)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_pairs': res['n_pairs'],
            'wall_seconds': res['wall_seconds'],
            'latency_median_ms': res['latency_median_ms'],
            'peak_vram_mb': res['peak_vram_mb'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
