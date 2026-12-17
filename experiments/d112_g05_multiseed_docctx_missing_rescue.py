"""MV-113: D-112 G-05 Multi-Seed (K=3 MV-84) & Document-Context Missing-Move Rescue.

Reuses MV-91/MV-93/MV-98/MV-101's exact frozen 293-section / 2,344-pair denominator (1,121 deleted
positives + 1,223 naturally absent negatives across 24 non-MV-33 discovery docs / 5 verbatim MV-84
folds; ``len_gated_ge8``: 206 sections / 1,648 pairs; zero LLM calls; private ``test_half`` untouched;
100% offline I9; $0.00 USD):

1. **Multi-Seed MV-84-Init ModernBERT-large Missing-Move Ensemble (``fit``, ``gpu.3090:1 cpu:4``):**
   Reuses MV-101's audited ``s84001`` OOF logits/probabilities verbatim from
   ``mv101-r313/oof_predictions.npz`` (verifying ``<= 1e-12`` parity against
   ``mv101-r313/results.json``) and trains the remaining two doc-matched MV-84 seeds ``s84002`` and
   ``s84003`` (``fold-{k}/shared-s8400{2,3}.safetensors`` — strictly ``fold != k`` only, zero document
   leakage) using MV-101's exact recipe (``max_length = 4096``, ``gradient_checkpointing`` enabled
   during training / disabled during inference, ``bfloat16`` autocast, unweighted BCE
   ``pos_weight = 1.0``, 4 epochs, deterministic seeds ``113002`` and ``113003``), plus RTX 3090
   ``bfloat16`` pure-inference ``K = 1`` and ``K = 3`` single-section latency benchmarking.
2. **Zero-Leakage Document-Context Structural Feature Fusion (``evaluate``, ``BOOT_SEED = 113100``):**
   Computes strictly zero-leakage document-context features (``log1p_n_sents_view`` strictly on the
   role-``r`` deletion view for positives and intact view for negatives, ``norm_sec_pos``,
   leave-current-section-out ``other_sec_role_mean_prob`` & ``other_sec_role_max_prob``, and
   strictly fold-isolated ``train_fold_role_prior``) and evaluates 4 primary arms on both
   ``full_denominator`` and ``len_gated_ge8`` against ``<= 1e-12`` parity-checked MV-91/MV-93/MV-98/
   MV-101 baselines with 2,000-draw whole-document cluster bootstrap 95% CIs and exhaustive 4-axis
   pre-registered verdicts.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115,
I9) — NOT a G-05 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator
judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 51 pinned
upstream artifacts as raw bytes. They NEVER parse any upstream JSON/JSONL, NEVER call ``numpy.load``,
NEVER load model weights or safetensors, NEVER read real corpus text, labels, predictions, vectors,
or metrics, and run 0 GPU fits ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv113-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_g05_multiseed_docctx_missing_rescue freeze --out /work/embed-write/output/moves/mv113-r313
    python -m experiments.d112_g05_multiseed_docctx_missing_rescue verify-freeze --out /work/embed-write/output/moves/mv113-r313
    python -m experiments.d112_g05_multiseed_docctx_missing_rescue fit --out /work/embed-write/output/moves/mv113-r313
    python -m experiments.d112_g05_multiseed_docctx_missing_rescue evaluate --out /work/embed-write/output/moves/mv113-r313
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
from experiments import d112_mv84_init_misplacement_detector as m99
from experiments import d112_mv84_init_missing_move_detector as m101
from experiments import d112_mv99_long_context_multiseed_misplacement as m102
from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from experiments import d112_trained_missing_move_detector as m98
from experiments import d112_two_layer_slow_verifier as tv
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-113'
GATE = 'd112_g05_multiseed_docctx_missing_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g05-multiseed-docctx-missing-rescue-v1'

MV84_DIR = rescue.MV84_DIR
MV91_RESULTS_PATH = rescue.MV91_RESULTS_PATH
MV93_RESULTS_PATH = rescue.OUT / 'results.json'
MV98_DIR = m98.OUT
MV101_DIR = m101.OUT
UNITS_PATH = rescue.UNITS_PATH
VECTORS_DIR = rescue.VECTORS_DIR
MODEL_DIR = m99.MODEL_DIR
TRAIN_PYTHON = m101.TRAIN_PYTHON
OUT = Path('/work/embed-write/output/moves/mv113-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = ('oof_predictions.npz', 'fit_summary.json', 'latency.json', 'results.json')

MV84_INIT_SEEDS = (84001, 84002, 84003)
REUSE_MV84_SEED = 84001
TRAIN_MV84_SEEDS = (84002, 84003)
N_SEEDS = len(MV84_INIT_SEEDS)

MV84_FILES = m102.MV84_FILES
MV91_FILES = ('results.json',)
MV93_FILES = ('results.json',)
MV98_FILES = ('results.json', 'oof_predictions.npz')
MV101_FILES = ('results.json', 'oof_predictions.npz')
V3_UNITS_FILES = m101.V3_UNITS_FILES
V3_VECTORS_FILES = m101.V3_VECTORS_FILES
MODERNBERT_LARGE_FILES = m101.MODERNBERT_LARGE_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': dict(m102.DEFAULT_EXPECTED_SHA256['mv84']),
    'mv91': dict(m101.DEFAULT_EXPECTED_SHA256['mv91']),
    'mv93': dict(m101.DEFAULT_EXPECTED_SHA256['mv93']),
    'mv98': dict(m101.DEFAULT_EXPECTED_SHA256['mv98']),
    'mv101': {
        'results.json': '8b5d78e00195fd68f9d3054bdac7c418981d27a0fc428d0ee7dbc5a5574abeb6',
        'oof_predictions.npz': '02cb3b3cca3212b023273b87d623833b910d4a8ad7d0414e1216f6bafff859fd',
    },
    'v3_units': dict(m101.DEFAULT_EXPECTED_SHA256['v3_units']),
    'v3_vectors': dict(m101.DEFAULT_EXPECTED_SHA256['v3_vectors']),
    'modernbert_large': dict(m101.DEFAULT_EXPECTED_SHA256['modernbert_large']),
}

SUBSTANTIVE_ROLES = g05.SUBSTANTIVE_ROLES  # 8
N_FOLDS = rescue.N_FOLDS                    # 5
TRAIN_SEED_BASE_BY_MV84_SEED = {84002: 113002, 84003: 113003}
BOOT_SEED = 113100
BOOTSTRAP_DRAWS = 2000

# Model & training hyperparameters (exact MV-101 recipe for s84002 & s84003)
HIDDEN_SIZE = m101.HIDDEN_SIZE
MAX_LENGTH = m101.MAX_LENGTH
EPOCHS = m101.EPOCHS
BATCH_SIZE = m101.BATCH_SIZE
SECTIONS_PER_UPDATE = m101.SECTIONS_PER_UPDATE
LEARNING_RATE = m101.LEARNING_RATE
WEIGHT_DECAY = m101.WEIGHT_DECAY
WARMUP_FRAC = m101.WARMUP_FRAC
DROPOUT = m101.DROPOUT
MAX_GRAD_NORM = m101.MAX_GRAD_NORM
POS_WEIGHT = m101.POS_WEIGHT  # 1.0 unweighted BCE
LATENCY_WARMUP_SECTIONS = m101.LATENCY_WARMUP_SECTIONS
LATENCY_BUDGET_MS = m101.LATENCY_BUDGET_MS
TIMING_SCOPE = m101.TIMING_SCOPE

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

DOCCTX_FEATURE_NAMES = (
    'log1p_n_sents_view',
    'norm_sec_pos',
    'other_sec_role_mean_prob',
    'other_sec_role_max_prob',
    'train_fold_role_prior',
)

MV113_PRIMARY_ARMS = (
    'mv113_multiseed_missing_large_ens3_cal_oof',
    'hybrid_mv113_ens3_cooc_oof',
    'hybrid_mv113_ens3_cooc_docctx_oof',
    'hybrid_mv101_s1_cooc_docctx_oof',
)

ALL_EVAL_ARMS = (
    'length_base_rate',
    'mv84_move_cooc',
    'bge_topic',
    'hybrid_oof',
    'mv98_trained_modernbert_base',
    'mv98_hybrid_trained_cooc_oof',
    'mv101_mv84_init_missing_large',
    'mv101_mv84_init_missing_large_cal_oof',
    'mv101_hybrid_mv84_large_cooc_oof',
    'mv101_hybrid_mv84_large_mv98_cooc_oof',
    'mv113_multiseed_missing_large_ens3_oof',
    *MV113_PRIMARY_ARMS,
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-05 multi-seed (K=3 MV-84 fold-matched shared-s8400{1,2,3} '
    '395M backbones, reusing audited MV-101 s84001 OOF and training s84002 & s84003 at max_length=4096, '
    'unweighted BCE pos_weight=1.0, 5-fold doc-held-out CV) & zero-leakage document-context structural '
    'feature fusion missing-move rescue (Round 225, D-023, D-034, D-039, D-069, D-074, D-081, D-102, '
    'D-110, D-112, D-115, I9) on MV-91/MV-93/MV-98/MV-101 exact 293-section / 2,344-pair denominator '
    '(1,121 deleted positives + 1,223 naturally absent negatives across 24 docs / 5 verbatim folds; '
    'len_gated_ge8: 206 sections / 1,648 pairs). NOT a G-05 pass and NOT MV-46 final operator-edited '
    'scheme; carries zero expert/operator judgment; keeps private test_half completely untouched; '
    'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-113 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_lease_and_offline_env': (
        'Step 2 fit must run under gq -c "gpu.3090:1 cpu:4" with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        'USE_HUB_KERNELS=NO and matching thread caps (D-069, D-081, I9).'
    ),
}

VERDICT_RULES = {
    'mv113_missing_g05_full_verdict': {
        'target': (
            '4 primary arms {mv113_multiseed_missing_large_ens3_cal_oof, hybrid_mv113_ens3_cooc_oof, '
            'hybrid_mv113_ens3_cooc_docctx_oof, hybrid_mv101_s1_cooc_docctx_oof} vs '
            'mv101_hybrid_mv84_large_cooc_oof on exact 293-section / 2,344-pair full_denominator'
        ),
        'rescues_missing_move_to_g05_bar': (
            'any primary arm achieves precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0 on full_denominator'
        ),
        'beats_mv101_hybrid_below_g05_bar': (
            'else if any primary arm has delta_pr_auc.ci_lo > 0.0 OR delta_recall_at_1ff.ci_lo > 0.0 '
            'vs mv101_hybrid_mv84_large_cooc_oof on full_denominator'
        ),
        'no_gain_over_mv101_hybrid': 'otherwise',
    },
    'mv113_missing_len_gated_verdict': {
        'target': (
            '4 primary arms vs mv101_hybrid_mv84_large_cooc_oof on exact 206-section / 1,648-pair len_gated_ge8'
        ),
        'clears_g05_bar_on_len_gated': (
            'any primary arm achieves precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0 on len_gated_ge8'
        ),
        'beats_mv101_on_len_gated_below_bar': (
            'else if any primary arm has delta_pr_auc.ci_lo > 0.0 OR delta_recall_at_1ff.ci_lo > 0.0 '
            'vs mv101_hybrid_mv84_large_cooc_oof on len_gated_ge8'
        ),
        'no_gain_on_len_gated': 'otherwise',
    },
    'mv113_multiseed_vs_docctx_verdict': {
        'target': (
            'hybrid_mv113_ens3_cooc_oof (multi-seed effect) and hybrid_mv101_s1_cooc_docctx_oof '
            '(doc-context effect) vs mv101_hybrid_mv84_large_cooc_oof on full_denominator'
        ),
        'both_multiseed_and_docctx_help': (
            'BOTH hybrid_mv113_ens3_cooc_oof AND hybrid_mv101_s1_cooc_docctx_oof have '
            'delta_pr_auc.ci_lo > 0.0 vs mv101_hybrid_mv84_large_cooc_oof on full_denominator'
        ),
        'multiseed_or_docctx_helps_alone': (
            'else if at least one of those two has delta_pr_auc.ci_lo > 0.0 '
            'vs mv101_hybrid_mv84_large_cooc_oof on full_denominator'
        ),
        'neither_improves_over_mv101': 'otherwise',
    },
    'trained_latency_viability_verdict': {
        'target': (
            'LY-01 live fold-0 CUDA pure-inference section latency (batch_size=1, torch.cuda.synchronize(), '
            '10 warmup + 293 sections, max_length=4096, bfloat16, gradient_checkpointing disabled, K=1 and K=3)'
        ),
        'fail_closed': (
            'raises ValueError if k1_median_ms or k3_median_ms is None, bool, non-numeric, '
            'non-finite (NaN/inf), or <= 0.0'
        ),
        'under_100ms_k1_and_k3': 'BOTH k1_median_ms <= 100.0 AND k3_median_ms <= 100.0',
        'under_100ms_k1_only': 'k1_median_ms <= 100.0 < k3_median_ms',
        'above_100ms_per_section': 'otherwise',
    },
}

# Re-export verified pure-Python/NumPy helpers from MV-98, MV-99, MV-101, MV-102
assert_zero_doc_leakage = m98.assert_zero_doc_leakage
render_section_prose = m98.render_section_prose
pool_valid_tokens_numpy = m98.pool_valid_tokens_numpy
generate_synthetic_deletion_views = m98.generate_synthetic_deletion_views
_load_mv84_sections_for_part_b = m98._load_mv84_sections_for_part_b
_build_part_b_eval_pairs = m98._build_part_b_eval_pairs
_compute_part_b_base_scores = m98._compute_part_b_base_scores
_tokenize_section_prose = m98._tokenize_section_prose

assert_mv84_fold_match = m102.assert_mv84_fold_match
extract_mv84_encoder_state_dict = m99.extract_mv84_encoder_state_dict
_load_mv84_table_fold_of_doc = m99._load_mv84_table_fold_of_doc
_load_mv84_init_modernbert_large = m99._load_mv84_init_modernbert_large
_fit_oof_logistic = m99._fit_oof_logistic
_make_missing_move_detector = m101._make_missing_move_detector
fit_per_role_platt_oof = m101.fit_per_role_platt_oof
_load_verified_part_b_npz = m101._load_verified_part_b_npz


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(m101.__file__).name: mtm._sha256_file(m101.__file__),
        Path(m102.__file__).name: mtm._sha256_file(m102.__file__),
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


def _train_seed_for(mv84_seed: int, fold: int) -> int:
    if int(mv84_seed) not in TRAIN_SEED_BASE_BY_MV84_SEED:
        raise ValueError(f'unsupported mv84_seed for training: {mv84_seed!r}')
    return int(TRAIN_SEED_BASE_BY_MV84_SEED[int(mv84_seed)] + int(fold) * 10)


def _seeds_dict() -> dict[str, Any]:
    seeds: dict[str, Any] = {
        'mv84_init_seeds': list(MV84_INIT_SEEDS),
        'reused_mv84_seed': REUSE_MV84_SEED,
        'trained_mv84_seeds': list(TRAIN_MV84_SEEDS),
        'train_s84002_base': TRAIN_SEED_BASE_BY_MV84_SEED[84002],
        'train_s84003_base': TRAIN_SEED_BASE_BY_MV84_SEED[84003],
        'boot': BOOT_SEED,
    }
    for mv84_seed in TRAIN_MV84_SEEDS:
        for fold in range(N_FOLDS):
            seeds[f'train_s{mv84_seed}_fold_{fold}'] = _train_seed_for(mv84_seed, fold)
    return seeds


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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-113 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 90m -n "embed-write MV-113 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 '
            f'{TRAIN_PYTHON} -m experiments.{GATE} fit '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-113 Step 2 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


def _active_lease_id() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


def _is_finite_real(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def _is_finite_positive_number(val: object) -> bool:
    return _is_finite_real(val) and float(val) > 0.0  # type: ignore[arg-type]


# --- Step 1: verify_inputs, freeze & verify_freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv98_dir: Path = MV98_DIR,
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Hash all 51 pinned upstream files as raw bytes ONLY. ZERO JSON/JSONL parsing, ZERO np.load, ZERO weights."""
    mv84_dir = Path(mv84_dir)
    mv91_results_path = Path(mv91_results_path)
    mv93_results_path = Path(mv93_results_path)
    mv98_dir = Path(mv98_dir)
    mv101_dir = Path(mv101_dir)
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
        ('mv101', mv101_dir, MV101_FILES),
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
    mv101_dir: Path = MV101_DIR,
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
        mv101_dir=mv101_dir,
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
        'mv101_results_parsed': False,
        'cloud_spend_usd': 0.0,
        'model_spec': {
            'architecture': 'ModernBERT-large',
            'init_source': 'mv84-r313/fold-{k}/shared-s{84001,84002,84003}.safetensors (doc-held-out encoder only)',
            'mv84_init_seeds': list(MV84_INIT_SEEDS),
            'reused_s84001_from': 'mv101-r313/oof_predictions.npz (parity-checked <= 1e-12 vs mv101-r313/results.json)',
            'trained_mv84_seeds': list(TRAIN_MV84_SEEDS),
            'k_seeds_per_fold': N_SEEDS,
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
            'k_seeds_per_fold': N_SEEDS,
            'reused_seeds': [REUSE_MV84_SEED],
            'trained_seeds': list(TRAIN_MV84_SEEDS),
            'total_new_fits': N_FOLDS * len(TRAIN_MV84_SEEDS),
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
            'denominator': 'exact_mv91_mv93_mv98_mv101_part_b_293_sections_2344_pairs',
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
            'primary_arms': list(MV113_PRIMARY_ARMS),
            'all_arms': list(ALL_EVAL_ARMS),
            'docctx_features': list(DOCCTX_FEATURE_NAMES),
            'per_role_platt_oof': {
                'features': ['ens3_mean_logit'],
                'lambda': PLATT_LOGISTIC_LAMBDA,
                'gtol': LOGISTIC_GTOL,
                'scope': 'per_role_strictly_fold_neq_k',
            },
            'hybrid_ens3_cooc_features': [
                'mv113_multiseed_missing_large_ens3_cal_oof',
                'hybrid_oof',
            ],
            'hybrid_ens3_cooc_docctx_features': [
                'mv113_multiseed_missing_large_ens3_cal_oof',
                'hybrid_oof',
                'mv98_trained_modernbert_base',
                *DOCCTX_FEATURE_NAMES,
            ],
            'hybrid_mv101_s1_cooc_docctx_features': [
                'mv101_mv84_init_missing_large_cal_oof',
                'hybrid_oof',
                'mv98_trained_modernbert_base',
                *DOCCTX_FEATURE_NAMES,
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
            'k1_seed': MV84_INIT_SEEDS[0],
            'k3_seeds': list(MV84_INIT_SEEDS),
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
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-113 Step 1 freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv113/freeze.json')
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
        'mv101_results_parsed',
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
    req_groups = {'mv84', 'mv91', 'mv93', 'mv98', 'mv101', 'v3_units', 'v3_vectors', 'modernbert_large'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv98_dir=mv98_dir,
        mv101_dir=mv101_dir,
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


# --- Pure-Python / NumPy Zero-Leakage Document-Context Features & OOF Helpers -----------------------------------

def count_sents_in_view(
    paragraphs: list[list[str]],
    sent_roles: dict[tuple[int, int], int],
    delete_role: int | None = None,
) -> int:
    """Count kept annotated non-empty sentences in exact zero-leakage view (mirrors render_section_prose)."""
    n_kept = 0
    for p_i, sents in enumerate(paragraphs):
        for s_i, text in enumerate(sents):
            role = sent_roles.get((p_i, s_i))
            if role is None:
                continue
            if delete_role is not None and role == delete_role:
                continue
            if str(text).strip():
                n_kept += 1
    return n_kept


def _load_mv84_sec_order(mv84_dir: Path) -> list[tuple[str, str]]:
    """Read verbatim document section reading order from mv84/sections_compat.jsonl (Step 2 ONLY)."""
    _, sec_order = pd._read_structural_sections(
        Path(mv84_dir) / 'sections_compat.jsonl',
        'mv84/sections_compat.jsonl',
    )
    return sec_order


def compute_docctx_features(
    sections_mv84: list[dict],
    part_b: dict,
    *,
    sec_order: list[tuple[str, str]] | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly zero-leakage document-context features for every Part B (section s, role r) pair.

    Returns dict of 1D float64 arrays aligned 1-to-1 with ``part_b``:
    - ``log1p_n_sents_view``: ``log1p(n_sents_in_view)`` using exact role-``r`` deletion view for positives
      and intact view for negatives (NEVER undeleted positive sentence count).
    - ``norm_sec_pos``: ``sec_idx / max(n_secs_in_doc - 1, 1)`` in document reading order (0.0 for 1-section doc).
    - ``other_sec_role_mean_prob`` & ``other_sec_role_max_prob``: leave-current-section-out mean & max MV-84 OOF
      sentence probability for role ``r`` across all OTHER sections of ``doc(s)`` strictly excluding section ``s``
      (0.0 if ``doc(s)`` has only 1 section or no other annotated sentences).
    """
    sec_by_key: dict[tuple[str, str], dict] = {(s['doc'], s['section']): s for s in sections_mv84}

    # Document section reading order for norm_sec_pos
    doc_sec_order: dict[str, list[str]] = {}
    if sec_order is not None:
        for d, sc in sec_order:
            lst = doc_sec_order.setdefault(str(d), [])
            if str(sc) not in lst:
                lst.append(str(sc))
    else:
        for s in sections_mv84:
            lst = doc_sec_order.setdefault(str(s['doc']), [])
            if str(s['section']) not in lst:
                lst.append(str(s['section']))

    # Per-section MV-84 OOF sentence probability arrays (n_sents, 8) grouped by doc
    doc_sec_probs: dict[str, dict[str, np.ndarray]] = {}
    for s in sections_mv84:
        d = str(s['doc'])
        sc = str(s['section'])
        recs = s.get('recs', [])
        if recs:
            arr = np.asarray([rec['role_p8'] for rec in recs], dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != SUBSTANTIVE_ROLES:
                raise ValueError(f'invalid role_p8 shape {arr.shape} for {(d, sc)!r}')
        else:
            arr = np.empty((0, SUBSTANTIVE_ROLES), dtype=np.float64)
        doc_sec_probs.setdefault(d, {})[sc] = arr

    n_pairs = len(part_b['y'])
    log1p_n_sents = np.zeros(n_pairs, dtype=np.float64)
    norm_sec_pos = np.zeros(n_pairs, dtype=np.float64)
    other_mean = np.zeros(n_pairs, dtype=np.float64)
    other_max = np.zeros(n_pairs, dtype=np.float64)

    docs_list = part_b['docs']
    secs_list = part_b['sections']
    roles_arr = part_b['roles']
    y_arr = part_b['y']

    # Cache leave-current-section-out stats per (doc, sec) -> (mean_8, max_8)
    loo_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for d, sec_map in doc_sec_probs.items():
        for sc in sec_map:
            other_arrs = [arr for other_sc, arr in sec_map.items() if other_sc != sc and len(arr) > 0]
            if not other_arrs:
                loo_cache[(d, sc)] = (
                    np.zeros(SUBSTANTIVE_ROLES, dtype=np.float64),
                    np.zeros(SUBSTANTIVE_ROLES, dtype=np.float64),
                )
            else:
                stacked = np.vstack(other_arrs)
                loo_cache[(d, sc)] = (stacked.mean(axis=0), stacked.max(axis=0))

    for i in range(n_pairs):
        d = str(docs_list[i])
        sc = str(secs_list[i])
        r = int(roles_arr[i])
        y_i = int(y_arr[i])
        sec = sec_by_key[(d, sc)]

        # Strict zero-leakage view sentence count: delete_role=r for positives, None for negatives
        del_role = r if y_i == 1 else None
        n_view = count_sents_in_view(sec['paragraphs'], sec['sent_roles'], delete_role=del_role)
        log1p_n_sents[i] = math.log1p(float(n_view))

        ordered = doc_sec_order.get(d, [sc])
        if sc not in ordered:
            raise SystemExit(f'refused: section {(d, sc)!r} missing from document section order')
        sec_idx = ordered.index(sc)
        norm_sec_pos[i] = float(sec_idx) / float(max(len(ordered) - 1, 1))

        m_vec, mx_vec = loo_cache[(d, sc)]
        other_mean[i] = float(m_vec[r])
        other_max[i] = float(mx_vec[r])

    return {
        'log1p_n_sents_view': log1p_n_sents,
        'norm_sec_pos': norm_sec_pos,
        'other_sec_role_mean_prob': other_mean,
        'other_sec_role_max_prob': other_max,
    }


def _fit_oof_logistic_with_fold_role_prior(
    base_feature_arrays: list[np.ndarray],
    y: np.ndarray,
    roles: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    n_roles: int = SUBSTANTIVE_ROLES,
    lam: float = HYBRID_LOGISTIC_LAMBDA,
    arm_name: str = 'hybrid_docctx_oof',
) -> tuple[np.ndarray, dict[str, dict]]:
    """Strictly OOF L2-logistic appending fold-k-isolated ``train_fold_role_prior`` (zero fold-k leakage).

    Inside each fold ``k``, ``role_prior_k[r] = mean(y[(folds != k) & (roles == r)])`` is computed strictly
    from ``folds != k`` and mapped onto both ``tr`` and ``va`` rows before fold-``k`` standardization so
    perturbing ``y[folds == k]`` has exactly 0.0 effect on fold ``k``'s model parameters and predictions.
    """
    X_base = np.column_stack([np.asarray(f, dtype=np.float64) for f in base_feature_arrays])
    yv = np.asarray(y, dtype=np.float64)
    r_arr = np.asarray(roles, dtype=np.int64)
    f_arr = np.asarray(folds, dtype=np.int64)
    if not (len(X_base) == len(yv) == len(r_arr) == len(f_arr)):
        raise ValueError(f'shape mismatch in _fit_oof_logistic_with_fold_role_prior for {arm_name}')

    oof_probs = np.full(len(X_base), np.nan, dtype=np.float64)
    fold_info: dict[str, dict] = {}
    p_dim = X_base.shape[1] + 1
    lam_vec = np.full(p_dim, float(lam), dtype=np.float64)

    for k in range(n_folds):
        tr = f_arr != k
        va = f_arr == k
        role_priors = np.zeros(n_roles, dtype=np.float64)
        for r in range(n_roles):
            rm = tr & (r_arr == r)
            role_priors[r] = float(np.mean(yv[rm])) if np.any(rm) else 0.0

        prior_col = role_priors[r_arr]
        X_full = np.column_stack([X_base, prior_col])
        X_tr = X_full[tr]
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
                f'refused: {arm_name} fit_logistic_l2 did not converge on fold {k} '
                f'(grad_norm={model["grad_norm"]})'
            )
        if np.any(va):
            X_va_s = (X_full[va] - mu[None, :]) / sd[None, :]
            oof_probs[va] = g05._sigmoid(g05.predict_logistic_l2(model, X_va_s))
        fold_info[str(k)] = {
            'converged': bool(model['converged']),
            'grad_norm': float(model['grad_norm']),
            'intercept': float(model['b']),
            'weights': [float(w) for w in model['w']],
            'mu': [float(m) for m in mu],
            'sigma': [float(s) for s in sd],
            'role_priors': [float(p) for p in role_priors],
        }

    if not np.all(np.isfinite(oof_probs)):
        raise SystemExit(f'refused: non-finite predictions after {arm_name}')
    return oof_probs, fold_info


def paired_operational_diff_bootstrap_with_p50(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    folds: np.ndarray,
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = BOOT_SEED,
) -> dict:
    """Paired whole-doc cluster bootstrap for delta_pr_auc, delta_recall_at_1ff, and delta_precision_at_r50 (A - B)."""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    flag_r50_a, flag_1ff_a, _, _ = rescue._compute_oof_flags(
        sa, yv, folds, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=n_folds,
    )
    flag_r50_b, flag_1ff_b, _, _ = rescue._compute_oof_flags(
        sb, yv, folds, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=n_folds,
    )

    p_doc = np.bincount(row_doc_idx, weights=(yv == 1).astype(np.float64), minlength=n_docs)
    tpa_1ff_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_1ff_a == 1)).astype(np.float64), minlength=n_docs)
    tpb_1ff_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_1ff_b == 1)).astype(np.float64), minlength=n_docs)
    p_sum = float(p_doc.sum())
    r1_diff_fig = float((tpa_1ff_doc.sum() - tpb_1ff_doc.sum()) / p_sum) if p_sum > 0.0 else None

    tpa_r50_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_r50_a == 1)).astype(np.float64), minlength=n_docs)
    preda_r50_doc = np.bincount(row_doc_idx, weights=(flag_r50_a == 1).astype(np.float64), minlength=n_docs)
    tpb_r50_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_r50_b == 1)).astype(np.float64), minlength=n_docs)
    predb_r50_doc = np.bincount(row_doc_idx, weights=(flag_r50_b == 1).astype(np.float64), minlength=n_docs)
    pa_sum = float(preda_r50_doc.sum())
    pb_sum = float(predb_r50_doc.sum())
    p50_diff_fig = (
        float(tpa_r50_doc.sum() / pa_sum - tpb_r50_doc.sum() / pb_sum)
        if (pa_sum > 0.0 and pb_sum > 0.0) else None
    )

    ord_a, grp_a, ng_a = rescue._prepare_tie_groups_safe(sa)
    ord_b, grp_b, ng_b = rescue._prepare_tie_groups_safe(sb)
    yf = yv.astype(np.float64)
    ya_s, da_s = yf[ord_a], row_doc_idx[ord_a]
    yb_s, db_s = yf[ord_b], row_doc_idx[ord_b]
    ones = np.ones(len(sa), dtype=np.float64)
    pra, _ = g05._weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, ones)
    prb, _ = g05._weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, ones)
    pr_diff_fig = (pra - prb) if (pra is not None and prb is not None) else None

    rng = np.random.default_rng(bootstrap_seed)
    idx_draws = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
    pr_vals: list[float] = []
    r1_vals: list[float] = []
    p50_vals: list[float] = []
    for d in range(bootstrap_draws):
        cnt = np.bincount(idx_draws[d], minlength=n_docs).astype(np.float64)
        pa_d, _ = g05._weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, cnt[da_s])
        pb_d, _ = g05._weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, cnt[db_s])
        if pa_d is not None and pb_d is not None:
            pr_vals.append(pa_d - pb_d)
        pd_sum = float(cnt @ p_doc)
        if pd_sum > 0.0:
            r1_vals.append(float((cnt @ tpa_1ff_doc - cnt @ tpb_1ff_doc) / pd_sum))
        pa_d_sum = float(cnt @ preda_r50_doc)
        pb_d_sum = float(cnt @ predb_r50_doc)
        if pa_d_sum > 0.0 and pb_d_sum > 0.0:
            p50_vals.append(float((cnt @ tpa_r50_doc) / pa_d_sum - (cnt @ tpb_r50_doc) / pb_d_sum))

    return {
        'delta_pr_auc': g05._summarize_boot_vals(pr_diff_fig, pr_vals, n_docs),
        'delta_recall_at_1ff': g05._summarize_boot_vals(r1_diff_fig, r1_vals, n_docs),
        'delta_precision_at_r50': g05._summarize_boot_vals(p50_diff_fig, p50_vals, n_docs),
    }


# --- Step 2a: PyTorch Multi-Seed MV-84-Init (Reuse s84001 + Train s84002 & s84003) + K=1/K=3 Latency -------------

def _verify_mv101_s84001_parity(
    s84001_probs: np.ndarray,
    part_b: dict,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    mv101_results_path: Path,
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    """Verify reused MV-101 s84001 OOF probabilities match mv101-r313/results.json <= 1e-12 on full and ge8."""
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    mv101_ref = mtm._load_json(Path(mv101_results_path), 'mv101/results.json')
    y_arr = part_b['y']
    folds_arr = part_b['folds']
    docs_list = part_b['docs']
    ge8_mask = part_b['orig_len'] >= 8
    ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]

    full_m = rescue.evaluate_oof_operational_metrics_safe(
        s84001_probs, y_arr, docs_list, folds_arr,
        all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=N_FOLDS,
        bootstrap_draws=10, bootstrap_seed=BOOT_SEED,
    )
    ge8_m = rescue.evaluate_oof_operational_metrics_safe(
        s84001_probs[ge8_mask], y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
        all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=N_FOLDS,
        bootstrap_draws=10, bootstrap_seed=BOOT_SEED,
    )

    checks = [
        ('mv101.full.mv84_init_missing_large', full_m, mv101_ref['full_denominator']['arms']['mv84_init_missing_large']),
        ('mv101.ge8.mv84_init_missing_large', ge8_m, mv101_ref['len_gated_ge8']['arms']['mv84_init_missing_large']),
    ]
    max_diff = 0.0
    checked = 0
    for label, cur_m, ref_m in checks:
        for mk in metric_keys:
            a_val = cur_m[mk]['figure']
            b_val = ref_m[mk]['figure']
            if a_val is None and b_val is None:
                checked += 1
                continue
            if not _is_finite_real(a_val) or not _is_finite_real(b_val):
                raise SystemExit(f'refused: {label} parity non-finite mismatch on {mk}: {a_val!r} vs {b_val!r}')
            d = abs(float(a_val) - float(b_val))
            max_diff = max(max_diff, d)
            checked += 1
            if d > atol:
                raise SystemExit(f'refused: {label} parity failed on {mk}: {a_val} vs {b_val} (diff={d} > {atol})')
    return {'ok': True, 'checked_fields': checked, 'max_abs_diff': max_diff, 'atol': atol}


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    mv98_dir: Path = MV98_DIR,
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
    check_mv101_parity: bool = True,
) -> dict:
    """Step 2a: Reuse MV-101 s84001 OOF (<=1e-12 parity) + train s84002 & s84003 (5 folds) + K=1/K=3 latency."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    mv101_dir = Path(mv101_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv98_dir=mv98_dir,
        mv101_dir=mv101_dir,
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

    part_b = _compute_part_b_base_scores(sections_mv84, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=N_FOLDS)
    s84001_logits, s84001_probs = _load_verified_part_b_npz(
        mv101_dir / 'oof_predictions.npz', 'mv101/oof_predictions.npz', part_b,
    )
    if check_mv101_parity:
        s1_parity = _verify_mv101_s84001_parity(
            s84001_probs, part_b, all_docs, fold_of_doc, mv101_dir / 'results.json',
        )
    else:
        s1_parity = {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}

    eligible_sections = [s for s in sections_mv84 if 2 <= len(s['m_set']) <= 7]
    eval_pairs = _build_part_b_eval_pairs(sections_mv84, n_folds=N_FOLDS)
    pair_idx_by_key: dict[tuple[str, str, int], int] = {
        (p['doc'], p['section'], int(p['role'])): idx
        for idx, p in enumerate(eval_pairs)
    }

    n_pairs = len(eval_pairs)
    seed_oof_logits = np.full((N_SEEDS, n_pairs), np.nan, dtype=np.float64)
    seed_oof_logits[0] = s84001_logits

    fold_summaries: dict[str, dict[str, dict]] = {}
    total_train_trunc_views = 0
    total_eval_trunc_views = 0
    latency_payload: dict | None = None

    for fold in range(N_FOLDS):
        fold_summaries[str(fold)] = {}
        fold0_eval_models: list[Any] = []
        fold0_tokenizer = None

        train_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) != fold})
        val_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) == fold})

        for s_idx, mv84_seed in enumerate(TRAIN_MV84_SEEDS, start=1):
            run_t0 = time.perf_counter()
            train_seed = _train_seed_for(mv84_seed, fold)
            random.seed(train_seed)
            np.random.seed(train_seed)
            torch.manual_seed(train_seed)
            if use_bf16:
                torch.cuda.manual_seed_all(train_seed)

            ckpt_rel = f'fold-{fold}/shared-s{mv84_seed}.safetensors'
            meta_rel = f'fold-{fold}/shared-s{mv84_seed}.json'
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
                expected_seed=mv84_seed,
                expected_plan_sha256=mv84_plan_sha,
                expected_weights_sha256=expected_weights_sha,
            )

            tokenizer, encoder, ignored_heads = _load_mv84_init_modernbert_large(model_dir, ckpt_path)
            model = _make_missing_move_detector(encoder, dropout=DROPOUT).to(device)
            model.gradient_checkpointing_enable()

            epoch_views = [
                generate_synthetic_deletion_views(
                    eligible_sections, held_out_fold=fold, epoch=ep, seed=train_seed,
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
            run_train_trunc = 0
            run_eval_trunc = 0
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
                            run_train_trunc += 1
                        mask_t = torch.tensor(ex['loss_mask'], dtype=torch.bool, device=device)
                        if not bool(mask_t.any().item()):
                            continue
                        ids_t = torch.tensor([in_ids], dtype=torch.long, device=device)
                        attn_t = torch.tensor([attn], dtype=torch.long, device=device)
                        spec_t = torch.tensor([spec], dtype=torch.long, device=device)
                        y_t = torch.tensor(ex['targets'], dtype=torch.float32, device=device)
                        logits = model(ids_t, attn_t, spec_t, use_bf16=use_bf16)
                        raw_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                            logits, y_t, reduction='none',
                        )
                        loss = raw_bce[mask_t].mean() / float(len(batch))
                        if not torch.isfinite(loss):
                            raise RuntimeError(
                                f'non-finite training loss at fold={fold} seed={mv84_seed} '
                                f'step={step_done}: {loss.item()}'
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

            model.gradient_checkpointing_disable()
            model.zero_grad(set_to_none=True)
            del opt, epoch_views, ids_t, attn_t, spec_t, y_t, mask_t, logits, raw_bce, loss
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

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
                        run_eval_trunc += 1
                    ids_u = torch.tensor([in_ids_u], dtype=torch.long, device=device)
                    attn_tu = torch.tensor([attn_u], dtype=torch.long, device=device)
                    spec_tu = torch.tensor([spec_u], dtype=torch.long, device=device)
                    logits_u = model(ids_u, attn_tu, spec_tu, use_bf16=use_bf16).detach().cpu().numpy()
                    for r_neg in range(SUBSTANTIVE_ROLES):
                        if r_neg not in m_set:
                            pidx = pair_idx_by_key.get((sec['doc'], sec['section'], r_neg))
                            if pidx is not None:
                                seed_oof_logits[s_idx, pidx] = float(logits_u[r_neg])

                    for r_pos in sorted(m_set):
                        pidx = pair_idx_by_key.get((sec['doc'], sec['section'], r_pos))
                        if pidx is None:
                            continue
                        text_p = render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=r_pos)
                        in_ids_p, attn_p, spec_p, was_tr_p = _tokenize_section_prose(
                            tokenizer, text_p, max_length=MAX_LENGTH,
                        )
                        if was_tr_p:
                            run_eval_trunc += 1
                        ids_p = torch.tensor([in_ids_p], dtype=torch.long, device=device)
                        attn_tp = torch.tensor([attn_p], dtype=torch.long, device=device)
                        spec_tp = torch.tensor([spec_p], dtype=torch.long, device=device)
                        logits_p = model(ids_p, attn_tp, spec_tp, use_bf16=use_bf16).detach().cpu().numpy()
                        seed_oof_logits[s_idx, pidx] = float(logits_p[r_pos])

            total_train_trunc_views += run_train_trunc
            total_eval_trunc_views += run_eval_trunc
            fold_summaries[str(fold)][f's{mv84_seed}'] = {
                'mv84_seed': mv84_seed,
                'train_seed': train_seed,
                'mv84_init_checkpoint': ckpt_rel,
                'mv84_ignored_head_keys': len(ignored_heads),
                'n_train_docs': len(train_docs),
                'n_val_docs': len(val_docs),
                'n_val_sections': len(val_sections),
                'pos_weight': POS_WEIGHT,
                'epoch_losses': epoch_losses,
                'n_train_truncated_views': run_train_trunc,
                'n_eval_truncated_views': run_eval_trunc,
                'wall_seconds': time.perf_counter() - run_t0,
            }

            if fold == 0:
                model.cpu()
                fold0_eval_models.append(model)
                fold0_tokenizer = tokenizer
            else:
                del model, encoder
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        # Live LY-01 pure-inference K=1 and K=3 latency benchmark on fold 0 across all 293 eligible sections
        if fold == 0:
            # Load fold-0 s84001 backbone for exact 3-model K=3 sequential inference timing
            s1_ckpt_rel = f'fold-0/shared-s{REUSE_MV84_SEED}.safetensors'
            _, s1_enc, _ = _load_mv84_init_modernbert_large(model_dir, mv84_dir / s1_ckpt_rel)
            s1_model = _make_missing_move_detector(s1_enc, dropout=DROPOUT)
            s1_model.gradient_checkpointing_disable()
            s1_model.eval()
            bench_models = [s1_model, *fold0_eval_models]

            gc.collect()
            if use_bf16:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            for m_eval in bench_models:
                m_eval.to(device)
                m_eval.eval()

            pretok = [
                _tokenize_section_prose(
                    fold0_tokenizer,
                    render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=None),
                    max_length=MAX_LENGTH,
                )[:3]
                for sec in eligible_sections
            ]

            def _fwd_one(active_model, tok_tuple: tuple[list[int], list[int], list[int]]) -> None:
                in_ids_l, attn_l, spec_l = tok_tuple
                ids_l = torch.tensor([in_ids_l], dtype=torch.long, device=device)
                attn_tl = torch.tensor([attn_l], dtype=torch.long, device=device)
                spec_tl = torch.tensor([spec_l], dtype=torch.long, device=device)
                _ = active_model(ids_l, attn_tl, spec_tl, use_bf16=use_bf16)

            with torch.no_grad():
                n_warm = min(LATENCY_WARMUP_SECTIONS, len(pretok))
                # K = 1 warmup + timed pass
                for tok_w in pretok[:n_warm]:
                    _fwd_one(bench_models[0], tok_w)
                if use_bf16:
                    torch.cuda.synchronize(device)
                k1_ms: list[float] = []
                for tok_l in pretok:
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    _fwd_one(bench_models[0], tok_l)
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    k1_ms.append((time.perf_counter() - t0) * 1000.0)

                # K = 3 sequential warmup + timed pass
                for tok_w in pretok[:n_warm]:
                    for m_eval in bench_models:
                        _fwd_one(m_eval, tok_w)
                if use_bf16:
                    torch.cuda.synchronize(device)
                k3_ms: list[float] = []
                for tok_l in pretok:
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    for m_eval in bench_models:
                        _fwd_one(m_eval, tok_l)
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    k3_ms.append((time.perf_counter() - t0) * 1000.0)

            k1_arr = np.asarray(k1_ms, dtype=np.float64)
            k3_arr = np.asarray(k3_ms, dtype=np.float64)
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if use_bf16 else 0.0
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
                'n_warmup': n_warm,
                'n_sections': len(pretok),
                'k1_median_ms': float(np.median(k1_arr)),
                'k1_p95_ms': float(np.percentile(k1_arr, 95)),
                'k1_mean_ms': float(np.mean(k1_arr)),
                'k1_pct_under_100ms': float(np.mean(k1_arr <= LATENCY_BUDGET_MS)),
                'k3_median_ms': float(np.median(k3_arr)),
                'k3_p95_ms': float(np.percentile(k3_arr, 95)),
                'k3_mean_ms': float(np.mean(k3_arr)),
                'k3_pct_under_100ms': float(np.mean(k3_arr <= LATENCY_BUDGET_MS)),
                'peak_vram_mb': peak_vram_mb,
            }
            ood._atomic_json(out / 'latency.json', latency_payload)

            del bench_models, fold0_eval_models, s1_model, s1_enc, pretok
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    if not np.all(np.isfinite(seed_oof_logits)):
        n_bad = int(np.sum(~np.isfinite(seed_oof_logits)))
        raise SystemExit(f'refused: {n_bad} per-seed OOF logits missing/non-finite after 5-fold fit')

    seed_oof_probs = g05._sigmoid(seed_oof_logits)
    ens3_logits = seed_oof_logits.mean(axis=0)
    ens3_probs = g05._sigmoid(ens3_logits)

    np.savez(
        out / 'oof_predictions.npz',
        item_ids=np.asarray([p['item_id'] for p in eval_pairs]),
        seed_ids=np.asarray(MV84_INIT_SEEDS, dtype=np.int64),
        s84001_logits=seed_oof_logits[0],
        s84001_probs=seed_oof_probs[0],
        s84002_logits=seed_oof_logits[1],
        s84002_probs=seed_oof_probs[1],
        s84003_logits=seed_oof_logits[2],
        s84003_probs=seed_oof_probs[2],
        seed_logits=seed_oof_logits,
        seed_probs=seed_oof_probs,
        ens3_logits=ens3_logits,
        ens3_probs=ens3_probs,
        logits=ens3_logits,
        probs=ens3_probs,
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
        'mv101_s84001_parity_verified': bool(s1_parity['ok']),
        'mv101_s84001_parity': s1_parity,
        'n_docs': len(all_docs),
        'n_sections': len(eligible_sections),
        'n_pairs': n_pairs,
        'n_pos': int(sum(p['y'] for p in eval_pairs)),
        'n_neg': int(sum(1 - p['y'] for p in eval_pairs)),
        'n_folds': N_FOLDS,
        'n_seeds': N_SEEDS,
        'reused_mv84_seed': REUSE_MV84_SEED,
        'trained_mv84_seeds': list(TRAIN_MV84_SEEDS),
        'epochs': epochs,
        'n_truncated_views': total_train_trunc_views + total_eval_trunc_views,
        'n_train_truncated_views': total_train_trunc_views,
        'n_eval_truncated_views': total_eval_trunc_views,
        'wall_seconds': time.perf_counter() - t_start,
        'folds': fold_summaries,
        'k1_median_ms': latency_payload['k1_median_ms'] if latency_payload else None,
        'k3_median_ms': latency_payload['k3_median_ms'] if latency_payload else None,
        'peak_vram_mb': latency_payload['peak_vram_mb'] if latency_payload else None,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2b: Offline Evaluation, Parity, Doc-Context Fusion, Bootstrap & 4-Axis Verdicts -----------------------

def _load_mv113_oof_npz(
    path: Path,
    part_b: dict,
    mv101_s84001_logits: np.ndarray,
) -> dict[str, np.ndarray]:
    """Load and verify mv113/oof_predictions.npz including 1-to-1 s84001 parity vs mv101 & ens3 mean check."""
    with np.load(path, allow_pickle=False) as npz:
        pred_ids = [str(x) for x in npz['item_ids'].tolist()]
        seed_logits = np.asarray(npz['seed_logits'], dtype=np.float64)
        ens3_logits = np.asarray(npz['ens3_logits'], dtype=np.float64)
        ens3_probs = np.asarray(npz['ens3_probs'], dtype=np.float64)
        pred_y = np.asarray(npz['y'], dtype=np.int8)
        pred_folds = np.asarray(npz['folds'], dtype=np.int64)
        pred_roles = np.asarray(npz['roles'], dtype=np.int64)
        pred_orig_len = np.asarray(npz['orig_len'], dtype=np.int64)
        pred_docs = [str(x) for x in npz['doc_ids'].tolist()]

    n_pairs = len(part_b['item_ids'])
    if pred_ids != part_b['item_ids']:
        raise SystemExit('refused: mv113/oof_predictions.npz item_ids do not match Part B denominator 1-to-1')
    if (
        not np.array_equal(pred_y, part_b['y'])
        or not np.array_equal(pred_folds, part_b['folds'])
        or not np.array_equal(pred_roles, part_b['roles'])
        or not np.array_equal(pred_orig_len, part_b['orig_len'])
        or pred_docs != part_b['docs']
    ):
        raise SystemExit('refused: mv113/oof_predictions.npz metadata mismatch against Part B denominator')
    if seed_logits.shape != (N_SEEDS, n_pairs):
        raise SystemExit(
            f'refused: mv113/oof_predictions.npz seed_logits shape {seed_logits.shape} != {(N_SEEDS, n_pairs)}'
        )
    if not np.all(np.isfinite(seed_logits)) or not np.all(np.isfinite(ens3_logits)) or not np.all(np.isfinite(ens3_probs)):
        raise SystemExit('refused: non-finite predictions in mv113/oof_predictions.npz')
    if float(np.max(np.abs(seed_logits[0] - mv101_s84001_logits))) > PARITY_ATOL:
        raise SystemExit('refused: mv113/oof_predictions.npz s84001_logits does not match mv101/oof_predictions.npz')
    if float(np.max(np.abs(seed_logits.mean(axis=0) - ens3_logits))) > PARITY_ATOL:
        raise SystemExit('refused: mv113/oof_predictions.npz ens3_logits != mean(seed_logits)')
    return {
        'seed_logits': seed_logits,
        'ens3_logits': ens3_logits,
        'ens3_probs': ens3_probs,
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
    """Assert <= 1e-12 parity on all 10 baseline arms vs pinned mv91/mv93/mv98/mv101 results.json."""
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
    mv93_ref = mtm._load_json(Path(mv93_results_path), 'mv93/results.json')
    mv98_ref = mtm._load_json(Path(mv98_results_path), 'mv98/results.json')
    mv101_ref = mtm._load_json(Path(mv101_results_path), 'mv101/results.json')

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
        checks.append((f'mv98.full.{cur_arm}', full_arms[cur_arm], mv98_ref['full_denominator']['arms'][ref_arm]))
        checks.append((f'mv98.len_gated_ge8.{cur_arm}', ge8_arms[cur_arm], mv98_ref['len_gated_ge8']['arms'][ref_arm]))

    mv101_arm_map = (
        ('length_base_rate', 'length_base_rate'),
        ('mv84_move_cooc', 'mv84_move_cooc'),
        ('bge_topic', 'bge_topic'),
        ('hybrid_oof', 'hybrid_oof'),
        ('mv98_trained_modernbert_base', 'mv98_trained_modernbert_base'),
        ('mv98_hybrid_trained_cooc_oof', 'mv98_hybrid_trained_cooc_oof'),
        ('mv101_mv84_init_missing_large', 'mv84_init_missing_large'),
        ('mv101_mv84_init_missing_large_cal_oof', 'mv84_init_missing_large_cal_oof'),
        ('mv101_hybrid_mv84_large_cooc_oof', 'hybrid_mv84_large_cooc_oof'),
        ('mv101_hybrid_mv84_large_mv98_cooc_oof', 'hybrid_mv84_large_mv98_cooc_oof'),
    )
    for cur_arm, ref_arm in mv101_arm_map:
        checks.append((f'mv101.full.{cur_arm}', full_arms[cur_arm], mv101_ref['full_denominator']['arms'][ref_arm]))
        checks.append((f'mv101.len_gated_ge8.{cur_arm}', ge8_arms[cur_arm], mv101_ref['len_gated_ge8']['arms'][ref_arm]))

    max_diff = 0.0
    checked = 0
    for label, cur_m, ref_m in checks:
        for mk in metric_keys:
            a_val = cur_m[mk]['figure']
            b_val = ref_m[mk]['figure']
            if a_val is None and b_val is None:
                checked += 1
                continue
            if not _is_finite_real(a_val) or not _is_finite_real(b_val):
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
        _is_finite_real(p50)
        and _is_finite_real(r50)
        and _is_finite_real(ff50)
        and float(p50) >= G05_MIN_PRECISION
        and float(r50) >= G05_MIN_RECALL
        and float(ff50) <= G05_MAX_FF_PER_DOC
    )


def evaluate_verdicts(
    full_arms: dict,
    full_paired_diffs: dict,
    ge8_arms: dict,
    ge8_paired_diffs: dict,
    latency: dict,
) -> dict:
    """Exhaustive 4-axis pre-registered verdicts for MV-113 (fail-closed on None/NaN/inf/bool)."""
    def _ci_lo_gt_zero(diffs: dict, diff_key: str, metric: str) -> bool:
        ci_lo = diffs[diff_key][metric]['ci_lo']
        return _is_finite_real(ci_lo) and float(ci_lo) > 0.0

    def _beats_pr_or_r1(diffs: dict, diff_key: str) -> bool:
        return (
            _ci_lo_gt_zero(diffs, diff_key, 'delta_pr_auc')
            or _ci_lo_gt_zero(diffs, diff_key, 'delta_recall_at_1ff')
        )

    # 1. mv113_missing_g05_full_verdict
    if any(_arm_clears_g05_bar(full_arms[a]) for a in MV113_PRIMARY_ARMS):
        v_full = 'rescues_missing_move_to_g05_bar'
    elif any(
        _beats_pr_or_r1(full_paired_diffs, f'{a}_minus_mv101_hybrid_mv84_large_cooc_oof')
        for a in MV113_PRIMARY_ARMS
    ):
        v_full = 'beats_mv101_hybrid_below_g05_bar'
    else:
        v_full = 'no_gain_over_mv101_hybrid'

    # 2. mv113_missing_len_gated_verdict
    if any(_arm_clears_g05_bar(ge8_arms[a]) for a in MV113_PRIMARY_ARMS):
        v_ge8 = 'clears_g05_bar_on_len_gated'
    elif any(
        _beats_pr_or_r1(ge8_paired_diffs, f'{a}_minus_mv101_hybrid_mv84_large_cooc_oof')
        for a in MV113_PRIMARY_ARMS
    ):
        v_ge8 = 'beats_mv101_on_len_gated_below_bar'
    else:
        v_ge8 = 'no_gain_on_len_gated'

    # 3. mv113_multiseed_vs_docctx_verdict
    ms_helps = _ci_lo_gt_zero(
        full_paired_diffs,
        'hybrid_mv113_ens3_cooc_oof_minus_mv101_hybrid_mv84_large_cooc_oof',
        'delta_pr_auc',
    )
    dc_helps = _ci_lo_gt_zero(
        full_paired_diffs,
        'hybrid_mv101_s1_cooc_docctx_oof_minus_mv101_hybrid_mv84_large_cooc_oof',
        'delta_pr_auc',
    )
    if ms_helps and dc_helps:
        v_ablate = 'both_multiseed_and_docctx_help'
    elif ms_helps or dc_helps:
        v_ablate = 'multiseed_or_docctx_helps_alone'
    else:
        v_ablate = 'neither_improves_over_mv101'

    # 4. trained_latency_viability_verdict (STRICTLY FAIL-CLOSED on None/NaN/inf/<=0/bool/non-numeric)
    k1_ms = latency.get('k1_median_ms') if isinstance(latency, dict) else None
    k3_ms = latency.get('k3_median_ms') if isinstance(latency, dict) else None
    if not _is_finite_positive_number(k1_ms):
        raise ValueError(f'refused: invalid or missing k1_median_ms in latency.json: {k1_ms!r}')
    if not _is_finite_positive_number(k3_ms):
        raise ValueError(f'refused: invalid or missing k3_median_ms in latency.json: {k3_ms!r}')
    k1_f = float(k1_ms)
    k3_f = float(k3_ms)
    if k1_f <= LATENCY_BUDGET_MS and k3_f <= LATENCY_BUDGET_MS:
        v_lat = 'under_100ms_k1_and_k3'
    elif k1_f <= LATENCY_BUDGET_MS:
        v_lat = 'under_100ms_k1_only'
    else:
        v_lat = 'above_100ms_per_section'

    return {
        'mv113_missing_g05_full_verdict': v_full,
        'mv113_missing_len_gated_verdict': v_ge8,
        'mv113_multiseed_vs_docctx_verdict': v_ablate,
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
        'hybrid_oof',
        'mv101_mv84_init_missing_large_cal_oof',
        'mv101_hybrid_mv84_large_cooc_oof',
    )
    paired_specs: list[tuple[str, str, str]] = []
    for a_name in MV113_PRIMARY_ARMS:
        for b_name in baselines:
            paired_specs.append((f'{a_name}_minus_{b_name}', a_name, b_name))
    paired_specs.extend([
        (
            'hybrid_mv113_ens3_cooc_docctx_oof_minus_hybrid_mv113_ens3_cooc_oof',
            'hybrid_mv113_ens3_cooc_docctx_oof',
            'hybrid_mv113_ens3_cooc_oof',
        ),
        (
            'hybrid_mv113_ens3_cooc_docctx_oof_minus_hybrid_mv101_s1_cooc_docctx_oof',
            'hybrid_mv113_ens3_cooc_docctx_oof',
            'hybrid_mv101_s1_cooc_docctx_oof',
        ),
    ])
    paired_diffs = {
        key: paired_operational_diff_bootstrap_with_p50(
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
    mv101_dir: Path = MV101_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2b: Offline evaluation on exact MV-91/MV-93/MV-98/MV-101 293-section / 2,344-pair denominator + len_gated_ge8."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    mv98_dir = Path(mv98_dir)
    mv101_dir = Path(mv101_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        mv98_dir=mv98_dir,
        mv101_dir=mv101_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    fit_summary = mtm._load_json(out / 'fit_summary.json', 'mv113/fit_summary.json')
    if fit_summary.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    if fit_summary.get('zero_doc_leakage_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify zero_doc_leakage')
    if fit_summary.get('mv84_fold_doc_match_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify mv84_fold_doc_match')
    if fit_summary.get('mv101_s84001_parity_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify mv101_s84001_parity')

    latency = mtm._load_json(out / 'latency.json', 'mv113/latency.json')
    if latency.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')

    sections_mv84, substantive_roles, all_docs, fold_of_doc = _load_mv84_sections_for_part_b(
        mv84_dir, units_path, vectors_dir,
    )
    sec_order = _load_mv84_sec_order(mv84_dir)
    part_b = _compute_part_b_base_scores(
        sections_mv84, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=N_FOLDS,
    )

    _, mv98_probs = _load_verified_part_b_npz(
        mv98_dir / 'oof_predictions.npz', 'mv98/oof_predictions.npz', part_b,
    )
    mv101_logits, mv101_probs = _load_verified_part_b_npz(
        mv101_dir / 'oof_predictions.npz', 'mv101/oof_predictions.npz', part_b,
    )
    mv113_npz = _load_mv113_oof_npz(out / 'oof_predictions.npz', part_b, mv101_logits)
    ens3_logits = mv113_npz['ens3_logits']
    ens3_probs = mv113_npz['ens3_probs']

    y_arr = part_b['y']
    folds_arr = part_b['folds']
    roles_arr = part_b['roles']
    orig_len_arr = part_b['orig_len']
    docs_list = part_b['docs']
    hyb_base = part_b['raw_scores']['hybrid_oof']

    # Reconstruct audited MV-98 & MV-101 baselines for exact <= 1e-12 parity
    mv98_hybrid_oof, mv98_hybrid_folds = _fit_oof_logistic(
        [hyb_base, mv98_probs], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='mv98_hybrid_trained_cooc_oof',
    )
    mv101_cal_oof, mv101_platt_folds = fit_per_role_platt_oof(
        mv101_logits, y_arr, roles_arr, folds_arr,
        n_folds=N_FOLDS, n_roles=SUBSTANTIVE_ROLES, lam=PLATT_LOGISTIC_LAMBDA,
    )
    mv101_hyb2_oof, mv101_hyb2_folds = _fit_oof_logistic(
        [hyb_base, mv101_cal_oof], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='mv101_hybrid_mv84_large_cooc_oof',
    )
    mv101_hyb3_oof, mv101_hyb3_folds = _fit_oof_logistic(
        [hyb_base, mv98_probs, mv101_cal_oof], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='mv101_hybrid_mv84_large_mv98_cooc_oof',
    )

    # Zero-leakage document-context structural features
    docctx = compute_docctx_features(sections_mv84, part_b, sec_order=sec_order)

    # 4 Primary MV-113 Arms
    ens3_cal_oof, ens3_platt_folds = fit_per_role_platt_oof(
        ens3_logits, y_arr, roles_arr, folds_arr,
        n_folds=N_FOLDS, n_roles=SUBSTANTIVE_ROLES, lam=PLATT_LOGISTIC_LAMBDA,
    )
    hyb_ens3_cooc_oof, hyb_ens3_cooc_folds = _fit_oof_logistic(
        [ens3_cal_oof, hyb_base], y_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='hybrid_mv113_ens3_cooc_oof',
    )
    hyb_ens3_docctx_oof, hyb_ens3_docctx_folds = _fit_oof_logistic_with_fold_role_prior(
        [
            ens3_cal_oof,
            hyb_base,
            mv98_probs,
            docctx['log1p_n_sents_view'],
            docctx['norm_sec_pos'],
            docctx['other_sec_role_mean_prob'],
            docctx['other_sec_role_max_prob'],
        ],
        y_arr, roles_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='hybrid_mv113_ens3_cooc_docctx_oof',
    )
    hyb_s1_docctx_oof, hyb_s1_docctx_folds = _fit_oof_logistic_with_fold_role_prior(
        [
            mv101_cal_oof,
            hyb_base,
            mv98_probs,
            docctx['log1p_n_sents_view'],
            docctx['norm_sec_pos'],
            docctx['other_sec_role_mean_prob'],
            docctx['other_sec_role_max_prob'],
        ],
        y_arr, roles_arr, folds_arr,
        n_folds=N_FOLDS, lam=HYBRID_LOGISTIC_LAMBDA, arm_name='hybrid_mv101_s1_cooc_docctx_oof',
    )

    full_arm_scores = {
        'length_base_rate': part_b['raw_scores']['length_base_rate'],
        'mv84_move_cooc': part_b['raw_scores']['mv84_move_cooc'],
        'bge_topic': part_b['raw_scores']['bge_topic'],
        'hybrid_oof': hyb_base,
        'mv98_trained_modernbert_base': mv98_probs,
        'mv98_hybrid_trained_cooc_oof': mv98_hybrid_oof,
        'mv101_mv84_init_missing_large': mv101_probs,
        'mv101_mv84_init_missing_large_cal_oof': mv101_cal_oof,
        'mv101_hybrid_mv84_large_cooc_oof': mv101_hyb2_oof,
        'mv101_hybrid_mv84_large_mv98_cooc_oof': mv101_hyb3_oof,
        'mv113_multiseed_missing_large_ens3_oof': ens3_probs,
        'mv113_multiseed_missing_large_ens3_cal_oof': ens3_cal_oof,
        'hybrid_mv113_ens3_cooc_oof': hyb_ens3_cooc_oof,
        'hybrid_mv113_ens3_cooc_docctx_oof': hyb_ens3_docctx_oof,
        'hybrid_mv101_s1_cooc_docctx_oof': hyb_s1_docctx_oof,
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
            mv101_dir / 'results.json',
        )
        if check_parity
        else {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}
    )

    # Per-role breakdown across all 8 substantive roles on full_denominator
    per_role_arms = (
        'hybrid_oof',
        'mv101_mv84_init_missing_large_cal_oof',
        'mv101_hybrid_mv84_large_cooc_oof',
        *MV113_PRIMARY_ARMS,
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
            if arm in MV113_PRIMARY_ARMS:
                m_r['delta_pr_auc_vs_mv101_hybrid'] = rescue.paired_pr_auc_diff_bootstrap_safe(
                    full_arm_scores[arm][rmask], full_arm_scores['mv101_hybrid_mv84_large_cooc_oof'][rmask],
                    y_arr[rmask], r_docs,
                    all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
                )
            per_role_breakdown[arm][r_name] = m_r

    verdicts = evaluate_verdicts(
        full_eval['arms'],
        full_eval['paired_diffs'],
        ge8_eval['arms'],
        ge8_eval['paired_diffs'],
        latency,
    )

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
        'per_role_breakdown': per_role_breakdown,
        'mv98_hybrid_trained_cooc_oof_folds': mv98_hybrid_folds,
        'mv101_per_role_platt_oof_folds': mv101_platt_folds,
        'mv101_hybrid_mv84_large_cooc_oof_folds': mv101_hyb2_folds,
        'mv101_hybrid_mv84_large_mv98_cooc_oof_folds': mv101_hyb3_folds,
        'ens3_per_role_platt_oof_folds': ens3_platt_folds,
        'hybrid_mv113_ens3_cooc_oof_folds': hyb_ens3_cooc_folds,
        'hybrid_mv113_ens3_cooc_docctx_oof_folds': hyb_ens3_docctx_folds,
        'hybrid_mv101_s1_cooc_docctx_oof_folds': hyb_s1_docctx_folds,
        'latency': latency,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-113: D-112 G-05 Multi-Seed (K=3 MV-84) & Document-Context Missing-Move Rescue',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv93-results', type=Path, default=MV93_RESULTS_PATH)
        p.add_argument('--mv98-dir', type=Path, default=MV98_DIR)
        p.add_argument('--mv101-dir', type=Path, default=MV101_DIR)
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
        mv101_dir=args.mv101_dir,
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
            'k1_median_ms': res['k1_median_ms'],
            'k3_median_ms': res['k3_median_ms'],
            'peak_vram_mb': res['peak_vram_mb'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
