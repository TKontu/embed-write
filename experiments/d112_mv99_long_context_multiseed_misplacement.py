"""MV-102: D-112 Long-Context Zero-Truncation (max_length=4096 + Overlapping Paragraph-Aligned Windowing)
& Multi-Seed (K=3 MV-84 Seeds s84001..s84003) Move-Initialized ModernBERT-large Cross-Paragraph Misplacement Detector.

Directly closes audited MV-99's 25.2% (1,314/5,208) max_length=2048 eval truncation loss and single-seed variance
while freezing a second RTX 3090 run ahead per D-102. Evaluates on MV-91/MV-94/MV-97/MV-99's exact 5,208-item
denominator (246 planted cross-paragraph positives + 4,962 unperturbed negatives across 246 multi-paragraph
sections / 24 docs / 5 verbatim folds; baselines parity-checked <= 1e-12 vs mv91/mv94/mv97/mv99; private
test_half untouched) with guaranteed zero eval sentence truncation (``n_eval_truncated_sentences == 0``),
K=3 MV-84 seed ensembling (``s84001..s84003``), strictly OOF 2- and 3-feature L2-logistic hybrids, stratified
>2048 vs <=2048 diagnostics, and LY-01 live K=1 and sequential K=3 pure-inference latency benchmarking.

Strictly LLM-built/provisional (D-023, D-034, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9) — NOT a
G-05 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides nothing
for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 53 pinned upstream
artifacts as raw bytes. They NEVER parse any upstream JSON/JSONL, NEVER call ``numpy.load``, NEVER load model
weights or safetensors, NEVER read real corpus text, labels, predictions, vectors, or metrics, and run 0 GPU
fits ($0.00 USD). Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv102-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_mv99_long_context_multiseed_misplacement freeze --out /work/embed-write/output/moves/mv102-r313
    python -m experiments.d112_mv99_long_context_multiseed_misplacement verify-freeze --out /work/embed-write/output/moves/mv102-r313
    python -m experiments.d112_mv99_long_context_multiseed_misplacement fit --out /work/embed-write/output/moves/mv102-r313
    python -m experiments.d112_mv99_long_context_multiseed_misplacement evaluate --out /work/embed-write/output/moves/mv102-r313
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
from experiments import d112_placement_discovery as pd
from experiments import d112_trained_misplacement_detector as m97
from experiments import d112_two_layer_slow_verifier as tv
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-102'
GATE = 'd112_mv99_long_context_multiseed_misplacement'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-mv99-long-context-multiseed-misplacement-v1'

MV84_DIR = rescue.MV84_DIR
MV91_RESULTS_PATH = rescue.MV91_RESULTS_PATH
MV94_DIR = tv.OUT
MV97_DIR = m97.OUT
MV99_DIR = m99.OUT
UNITS_PATH = rescue.UNITS_PATH
VECTORS_DIR = rescue.VECTORS_DIR
MODEL_DIR = m99.MODEL_DIR
TRAIN_PYTHON = m99.TRAIN_PYTHON
OUT = Path('/work/embed-write/output/moves/mv102-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = ('oof_predictions.npz', 'fit_summary.json', 'latency.json', 'results.json')

MV84_INIT_SEEDS = (84001, 84002, 84003)
N_SEEDS = len(MV84_INIT_SEEDS)

MV84_FILES = (
    'freeze.json',
    'plan.json',
    'predictions.npz',
    'predictions.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
    'slice_map.json',
    *(
        rel
        for k in range(5)
        for s in MV84_INIT_SEEDS
        for rel in (f'fold-{k}/shared-s{s}.safetensors', f'fold-{k}/shared-s{s}.json')
    ),
)
MV91_FILES = ('results.json',)
MV94_FILES = (
    'funnel_manifest.json',
    'part_a_journal.jsonl',
    'results.json',
)
MV97_FILES = (
    'results.json',
    'oof_predictions.npz',
)
MV99_FILES = (
    'results.json',
    'oof_predictions.npz',
)
V3_UNITS_FILES = ('units-sentence.jsonl',)
V3_VECTORS_FILES = ('vectors-sentence.npy', 'vectors-sentence.json')
MODERNBERT_LARGE_FILES = m99.MODERNBERT_LARGE_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {
        **m99.DEFAULT_EXPECTED_SHA256['mv84'],
        'fold-0/shared-s84002.safetensors': '7ed21ded6faee0669ed41da197b74825b13ae26b9a755be3930d8585dbef8f2b',
        'fold-0/shared-s84002.json': '6f50353127db89e7925924622421c6bea4c743918c19eeb0f23939644af907d2',
        'fold-0/shared-s84003.safetensors': '2372add3c2e2e6355089af1800df2fe404d9bb5dd4ea976f03d4400f7c220bcf',
        'fold-0/shared-s84003.json': '4eb15a1cceffb656f99dfe44def2f4b872b5890dcbb333bbc9d7f58b44136f5b',
        'fold-1/shared-s84002.safetensors': '24b78a6cf5ffe4f06e7fc3dc6e807248dd9cc62559a5cce6b0224d46bf2285fb',
        'fold-1/shared-s84002.json': '231bba96c38c78e73ef445c3b43a0fd1005039d412f2ae200bd13ab992a76fb8',
        'fold-1/shared-s84003.safetensors': '789daeef3b7cc81efcde533f1efa7d00d82ad3f7a4002089ee31fa21800c37cd',
        'fold-1/shared-s84003.json': '37f6a160bd40404c024fd066dade2072fda0001c269bcbd7ee876d0ca41e7416',
        'fold-2/shared-s84002.safetensors': '7a770cf2487f0e9b1cb230cc5ecb7989edbb10c31ea2da50c10d69f1a5ed3acf',
        'fold-2/shared-s84002.json': '6b71ca9a970124c15e8974dfde7d703b1e9b1c720a30320ff05ba752facd9385',
        'fold-2/shared-s84003.safetensors': '589be7e7326227aaec8fbe700d16630a33d8631e8dd6541f0e80ad918e5b5f81',
        'fold-2/shared-s84003.json': '38366ce491132426861687bd6a80f09b9acef454afe32bfdb9248fc2159b3b07',
        'fold-3/shared-s84002.safetensors': 'a949da9e8dbd447d2d5452fe788d54d5d920ed88bd70e0b6a4a32bca3bae5e15',
        'fold-3/shared-s84002.json': '98d0ee996da406fc188b64cbab7ba88f9a44a2c6ec6c45d333168f6c55f8f92f',
        'fold-3/shared-s84003.safetensors': 'bf38895f86b71a3bbeb1c955ddaa13ed60882ca1c36ef759ce7310652426adad',
        'fold-3/shared-s84003.json': 'a0ebac51cc094f7cd517108f6d5e321689cfad154758e068c15685f01fa9799a',
        'fold-4/shared-s84002.safetensors': 'd573e59a88aae067a15621b2019e693e1329b71ec8e2a319677f963b33bcdcee',
        'fold-4/shared-s84002.json': 'ee0e4f6d73726c2dc9ff3f608a7a5b90b1d44589206111025b959aa87e613e28',
        'fold-4/shared-s84003.safetensors': '70fff0270ad1b04c7b76b758e6fac3e402369621687021c19fd9ed8bed180b83',
        'fold-4/shared-s84003.json': 'bd32ea1ecf6b498982f2a7fce6585beacae7bdbf6a2312de47f283b3ec845a8b',
    },
    'mv91': dict(m99.DEFAULT_EXPECTED_SHA256['mv91']),
    'mv94': dict(m99.DEFAULT_EXPECTED_SHA256['mv94']),
    'mv97': dict(m99.DEFAULT_EXPECTED_SHA256['mv97']),
    'mv99': {
        'results.json': '900bac15528aa33cf00e12cf5d704275f211478fa92f8db61647736e22369904',
        'oof_predictions.npz': 'b86a33b938ce32097cb9d230b1f3d2993a52a5cfe3cc980cee712a38974f97ea',
    },
    'v3_units': dict(m99.DEFAULT_EXPECTED_SHA256['v3_units']),
    'v3_vectors': dict(m99.DEFAULT_EXPECTED_SHA256['v3_vectors']),
    'modernbert_large': dict(m99.DEFAULT_EXPECTED_SHA256['modernbert_large']),
}

N_FOLDS = rescue.N_FOLDS
PART_A_PERTURB_SEED = rescue.PART_A_PERTURB_SEED  # 91001 verbatim MV-91/MV-94/MV-97/MV-99
PART_A_INSERT_SEED = rescue.PART_A_INSERT_SEED    # 93001 verbatim MV-93/MV-94/MV-97/MV-99
TRAIN_SEED_BASE = 102000
BOOT_SEED = 102100
BOOTSTRAP_DRAWS = 2000

# Model & training hyperparameters (K=3 seeds per fold: 102000 + s_idx * 10 + fold)
HIDDEN_SIZE = 1024
MAX_LENGTH = 4096
PREV_MV99_MAX_LENGTH = 2048
EPOCHS = 4
MOVES_PER_SECTION_PER_EPOCH = 2
INCLUDE_UNPERTURBED_VIEW = True
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_FRAC = 0.10
DROPOUT = 0.10
SECTIONS_PER_UPDATE = 8
MAX_GRAD_NORM = 1.0
POS_WEIGHT_MAX = 20.0
LATENCY_WARMUP_SECTIONS = 10
LATENCY_BUDGET_MS = 100.0
TIMING_SCOPE = 'gpu_windowed_forward_pass_with_h2d_copy_after_pretokenization'

HYBRID_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
PARITY_ATOL = rescue.PARITY_ATOL
STD_ATOL = rescue.STD_ATOL
SLOW_TIEBREAK_EPS = tv.SLOW_TIEBREAK_EPS

G05_MIN_PRECISION = rescue.G05_MIN_PRECISION
G05_MIN_RECALL = rescue.G05_MIN_RECALL
G05_MAX_FF_PER_DOC = rescue.G05_MAX_FF_PER_DOC

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 long-context zero-truncation (max_length=4096 + '
    'overlapping paragraph-aligned windowing, n_eval_truncated_sentences=0) and multi-seed '
    '(K=3 MV-84 fold-matched shared-s84001..s84003 395M backbones, 5-fold doc-held-out CV, '
    'Round 201, D-023, D-034, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9) '
    'self-supervised cross-paragraph misplacement detector on MV-91/MV-94/MV-97/MV-99 exact '
    '5,208-item denominator (246 planted positives + 4,962 unperturbed negatives across 246 '
    'multi-paragraph sections / 24 docs / 5 verbatim folds). NOT a G-05 pass and NOT MV-46 '
    'final operator-edited scheme; carries zero expert/operator judgment; keeps private '
    'test_half completely untouched; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-102 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_lease_and_offline_env': (
        'Step 2 fit must run under gq -c "gpu.3090:18GB cpu:4" with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        'USE_HUB_KERNELS=NO and matching thread caps (D-069, D-081, I9).'
    ),
}

MV102_ARMS = (
    'mv102_longctx_large_s1',
    'mv102_longctx_large_ens3',
    'hybrid_mv102_bge_oof',
    'hybrid_mv102_mv97_bge_oof',
)

VERDICT_RULES = {
    'mv102_placement_g05_verdict': {
        'target': (
            '4 MV-102 arms {mv102_longctx_large_s1, mv102_longctx_large_ens3, hybrid_mv102_bge_oof, '
            'hybrid_mv102_mv97_bge_oof} vs mv99_hybrid_mv84_large_mv97_bge_oof on exact 5,208-item denominator'
        ),
        'rescues_placement_to_g05_bar': (
            'any of the 4 MV-102 arms clears precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'beats_mv99_hybrid_below_g05_bar': (
            'none clears G-05 bar, AND any of the 4 MV-102 arms achieves delta_pr_auc.ci_lo > 0.0 '
            'OR delta_recall_at_1ff.ci_lo > 0.0 vs mv99_hybrid_mv84_large_mv97_bge_oof'
        ),
        'no_gain_over_mv99_hybrid': 'otherwise',
    },
    'mv102_longctx_multiseed_verdict': {
        'target': (
            'standalone long-context (mv102_longctx_large_s1 vs mv99_mv84_init_modernbert_large) '
            'and multi-seed (mv102_longctx_large_ens3 vs mv102_longctx_large_s1)'
        ),
        'longctx_and_multiseed_both_help': (
            '(mv102_longctx_large_s1 - mv99_mv84_init_modernbert_large) has delta_pr_auc.ci_lo > 0.0 '
            'AND (mv102_longctx_large_ens3 - mv102_longctx_large_s1) has delta_pr_auc.ci_lo > 0.0'
        ),
        'longctx_or_multiseed_helps_alone': (
            'not above, AND (mv102_longctx_large_ens3 - mv99_mv84_init_modernbert_large) has '
            'delta_pr_auc.ci_lo > 0.0 OR (mv102_longctx_large_s1 - mv99_mv84_init_modernbert_large) '
            'has delta_pr_auc.ci_lo > 0.0'
        ),
        'no_gain_over_mv99_standalone': 'otherwise',
    },
    'trained_latency_viability_verdict': {
        'target': (
            'LY-01 live fold-0 CUDA pure-inference windowed section latency (batch_size=1, '
            'torch.cuda.synchronize(), 10 warmup + 246 sections, K=1 s84001 and sequential K=3 s84001..s84003)'
        ),
        'fail_closed': (
            'raises ValueError if k1_median_ms_per_section or k3_median_ms_per_section is '
            'None, bool, non-numeric, non-finite (NaN/inf), or <= 0.0'
        ),
        'under_100ms_k1_and_k3': 'both k1_median_ms_per_section <= 100.0 AND k3_median_ms_per_section <= 100.0',
        'under_100ms_k1_only': 'k1_median_ms_per_section <= 100.0 < k3_median_ms_per_section',
        'above_100ms_per_section': 'otherwise',
    },
}

# Re-export verified pure-Python/NumPy helpers from MV-97 / MV-99
assert_zero_doc_leakage = m97.assert_zero_doc_leakage
format_section_with_spans = m97.format_section_with_spans
map_char_spans_to_token_spans = m97.map_char_spans_to_token_spans
pool_sentence_spans_numpy = m97.pool_sentence_spans_numpy
extract_mv84_encoder_state_dict = m99.extract_mv84_encoder_state_dict
_fit_oof_logistic = m99._fit_oof_logistic
_is_finite_positive_number = m99._is_finite_positive_number
_cosine_warmup_lr_scale = m99._cosine_warmup_lr_scale


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(m99.__file__).name: mtm._sha256_file(m99.__file__),
        Path(m97.__file__).name: mtm._sha256_file(m97.__file__),
        Path(tv.__file__).name: mtm._sha256_file(tv.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _train_seed_for(s_idx: int, fold: int) -> int:
    return int(TRAIN_SEED_BASE + int(s_idx) * 10 + int(fold))


def _seeds_dict() -> dict[str, Any]:
    seeds: dict[str, Any] = {
        'mv84_init_seeds': list(MV84_INIT_SEEDS),
        'part_a_perturb': PART_A_PERTURB_SEED,
        'part_a_insert': PART_A_INSERT_SEED,
        'train_base': TRAIN_SEED_BASE,
        'boot': BOOT_SEED,
    }
    for s_idx, mv84_seed in enumerate(MV84_INIT_SEEDS):
        for fold in range(N_FOLDS):
            seeds[f'train_s{mv84_seed}_fold_{fold}'] = _train_seed_for(s_idx, fold)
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-102 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:18GB cpu:4" -e 120m -n "embed-write MV-102 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 '
            f'{TRAIN_PYTHON} -m experiments.{GATE} fit '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-102 Step 2 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


def _active_lease_id() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


# --- Step 1: verify_inputs, freeze & verify_freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Hash all 53 pinned upstream files as raw bytes ONLY. ZERO JSON/JSONL parsing, ZERO np.load, ZERO weights."""
    mv84_dir = Path(mv84_dir)
    mv91_results_path = Path(mv91_results_path)
    mv94_dir = Path(mv94_dir)
    mv97_dir = Path(mv97_dir)
    mv99_dir = Path(mv99_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)
    model_dir = Path(model_dir)

    if not model_dir.is_dir():
        raise SystemExit(f'refused: local ModernBERT-large directory missing: {model_dir}')

    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', mv84_dir, MV84_FILES),
        ('mv91', mv91_results_path.parent, (mv91_results_path.name,)),
        ('mv94', mv94_dir, MV94_FILES),
        ('mv97', mv97_dir, MV97_FILES),
        ('mv99', mv99_dir, MV99_FILES),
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
    mv94_dir: Path = MV94_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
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
        mv94_dir=mv94_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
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
        'mv94_results_parsed': False,
        'mv97_results_parsed': False,
        'mv99_results_parsed': False,
        'cloud_spend_usd': 0.0,
        'model_spec': {
            'architecture': 'ModernBERT-large',
            'init_source': 'mv84-r313/fold-{k}/shared-s{84001,84002,84003}.safetensors (doc-held-out encoder only)',
            'mv84_init_seeds': list(MV84_INIT_SEEDS),
            'k_seeds_per_fold': N_SEEDS,
            'params_m': 395,
            'hidden_size': HIDDEN_SIZE,
            'head': 'linear_binary_misplacement_head_1024_to_1',
            'pooling': 'mean_pool_per_sentence_span_averaged_across_overlapping_windows',
            'section_format': 'explicit_paragraph_markers_[P1]_[P2]_...',
            'max_length': MAX_LENGTH,
            'windowing': 'deterministic_overlapping_paragraph_aligned_1para_overlap_sentence_fallback_zero_truncation',
            'gradient_checkpointing_training': True,
            'gradient_checkpointing_inference': False,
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
            'total_fits': N_FOLDS * N_SEEDS,
            'zero_doc_leakage_enforced': True,
            'mv84_fold_doc_match_enforced': True,
            'zero_eval_truncation_enforced': True,
            'self_supervised_only': True,
            'zero_human_labels': True,
            'epochs': EPOCHS,
            'moves_per_section_per_epoch': MOVES_PER_SECTION_PER_EPOCH,
            'total_moves_per_section_per_epoch_across_seeds': N_SEEDS * MOVES_PER_SECTION_PER_EPOCH,
            'include_unperturbed_view': INCLUDE_UNPERTURBED_VIEW,
            'learning_rate': LEARNING_RATE,
            'lr_schedule': 'linear_warmup_cosine_decay',
            'weight_decay': WEIGHT_DECAY,
            'warmup_frac': WARMUP_FRAC,
            'dropout': DROPOUT,
            'sections_per_update': SECTIONS_PER_UPDATE,
            'max_grad_norm': MAX_GRAD_NORM,
            'loss': 'BCEWithLogitsLoss_pos_weight_clamped_valid_mask_only',
            'pos_weight_max': POS_WEIGHT_MAX,
        },
        'evaluation_spec': {
            'denominator': 'exact_mv91_mv94_mv97_mv99_5208_items',
            'expected_n_total': 5208,
            'expected_n_pos': 246,
            'expected_n_neg': 4962,
            'expected_n_sections': 246,
            'expected_n_docs': 24,
            'arms': [
                'fast_bge_centred_loo',
                'slow_gemma_score',
                'mv97_trained_modernbert_base',
                'mv97_hybrid_trained_bge_oof',
                'mv99_mv84_init_modernbert_large',
                'mv99_hybrid_mv84_large_bge_oof',
                'mv99_hybrid_mv84_large_mv97_bge_oof',
                'mv102_longctx_large_s1',
                'mv102_longctx_large_ens3',
                'hybrid_mv102_bge_oof',
                'hybrid_mv102_mv97_bge_oof',
            ],
            'hybrid_2feat_features': ['bge_centred_loo', 'mv102_longctx_large_ens3'],
            'hybrid_3feat_features': [
                'bge_centred_loo',
                'mv97_trained_modernbert_base',
                'mv102_longctx_large_ens3',
            ],
            'stratified_diagnostic_threshold_tokens': PREV_MV99_MAX_LENGTH,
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
            'batch_size': 1,
            'cuda_synchronize': True,
            'warmup_sections': LATENCY_WARMUP_SECTIONS,
            'budget_median_ms': LATENCY_BUDGET_MS,
            'pure_inference_mode': True,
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
    mv94_dir: Path = MV94_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-102 Step 1 freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv102/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in (
        'step2_run',
        'model_weights_loaded',
        'np_load_called',
        'upstream_contents_read',
        'mv91_results_parsed',
        'mv94_results_parsed',
        'mv97_results_parsed',
        'mv99_results_parsed',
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
    req_groups = {'mv84', 'mv91', 'mv94', 'mv97', 'mv99', 'v3_units', 'v3_vectors', 'modernbert_large'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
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


# --- Pure-Python / NumPy Windowing, Logit Aggregation & Multi-Seed Fold Alignment -------------------------------

def format_paragraph_slice_with_spans(
    paragraphs: list[list[str]],
    para_indices: list[int],
    sent_slices: dict[int, tuple[int, int]] | None = None,
) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Format a subset of paragraphs with original [P{p_i+1}] markers and exact (p_i, s_i, start, end) spans."""
    parts: list[str] = []
    spans: list[tuple[int, int, int, int]] = []
    cursor = 0
    for out_idx, p_i in enumerate(para_indices):
        if out_idx > 0:
            parts.append(' ')
            cursor += 1
        marker = f'[P{p_i + 1}]'
        parts.append(marker)
        cursor += len(marker)
        sents = paragraphs[p_i]
        s_start, s_end = sent_slices[p_i] if (sent_slices and p_i in sent_slices) else (0, len(sents))
        for s_i in range(s_start, s_end):
            sent = sents[s_i]
            parts.append(' ')
            cursor += 1
            start = cursor
            parts.append(sent)
            cursor += len(sent)
            spans.append((p_i, s_i, start, cursor))
    return ''.join(parts), spans


def _encode_slice(
    tokenizer,
    paragraphs: list[list[str]],
    para_indices: list[int],
    sent_slices: dict[int, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    text, char_spans = format_paragraph_slice_with_spans(paragraphs, para_indices, sent_slices)
    enc = tokenizer(
        text,
        truncation=False,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    tok_spans, valid_mask, n_trunc = map_char_spans_to_token_spans(char_spans, enc['offset_mapping'])
    span_keys = [(p_i, s_i) for (p_i, s_i, _, _) in char_spans]
    return {
        'para_indices': list(para_indices),
        'input_ids': list(enc['input_ids']),
        'attention_mask': list(enc['attention_mask']),
        'tok_spans': tok_spans,
        'valid_mask': valid_mask,
        'span_keys': span_keys,
        'n_tokens': len(enc['input_ids']),
        'n_truncated': n_trunc,
    }


def build_section_windows(
    tokenizer,
    paragraphs: list[list[str]],
    *,
    max_length: int = MAX_LENGTH,
) -> dict[str, Any]:
    """Deterministically partition a section into <= max_length windows with 1-paragraph overlap & zero truncation.

    - If full section fits in <= max_length tokens: single window (zero overhead).
    - If full section exceeds max_length tokens: contiguous paragraph windows <= max_length with 1-paragraph overlap.
    - If a single paragraph alone exceeds max_length: contiguous sentence windows <= max_length with 1-sentence overlap.
    - Raises SystemExit fail-closed if any single sentence alone exceeds max_length or cannot be mapped.
    """
    n_paras = len(paragraphs)
    all_para_indices = list(range(n_paras))
    full_enc = _encode_slice(tokenizer, paragraphs, all_para_indices)
    full_n_tokens = full_enc['n_tokens']
    exceeded_2048 = bool(full_n_tokens > PREV_MV99_MAX_LENGTH)
    expected_keys = list(full_enc['span_keys'])

    if full_n_tokens <= max_length:
        if full_enc['n_truncated'] > 0:
            raise SystemExit(
                f'refused: full section <= max_length ({full_n_tokens} <= {max_length}) had '
                f'{full_enc["n_truncated"]} unmapped/truncated sentences'
            )
        return {
            'windows': [full_enc],
            'n_windows': 1,
            'full_n_tokens': full_n_tokens,
            'exceeded_2048': exceeded_2048,
            'expected_keys': expected_keys,
            'n_truncated_sentences': 0,
        }

    windows: list[dict[str, Any]] = []
    p_start = 0
    while p_start < n_paras:
        single_enc = _encode_slice(tokenizer, paragraphs, [p_start])
        if single_enc['n_tokens'] > max_length:
            # Oversized single paragraph: split into contiguous sentence windows with 1-sentence overlap
            n_sents = len(paragraphs[p_start])
            s_start = 0
            while s_start < n_sents:
                best_enc: dict[str, Any] | None = None
                best_end = s_start
                for s_end in range(s_start + 1, n_sents + 1):
                    cand = _encode_slice(tokenizer, paragraphs, [p_start], {p_start: (s_start, s_end)})
                    if cand['n_tokens'] <= max_length:
                        best_enc = cand
                        best_end = s_end
                    else:
                        break
                if best_enc is None:
                    raise SystemExit(
                        f'refused: single sentence ({p_start}, {s_start}) exceeds max_length={max_length}'
                    )
                if best_enc['n_truncated'] > 0:
                    raise SystemExit(
                        f'refused: sentence window ({p_start}, {s_start}:{best_end}) had '
                        f'{best_enc["n_truncated"]} truncated sentences'
                    )
                windows.append(best_enc)
                if best_end >= n_sents:
                    break
                # 1-sentence overlap when >= 2 sentences fit; advance by 1 if only 1 sentence fit
                if best_end - s_start > 1:
                    s_start = best_end - 1
                else:
                    s_start = best_end
            p_start += 1
            continue

        # Greedily extend contiguous paragraph window [p_start .. p_end] within max_length
        best_win = single_enc
        p_end = p_start
        for cand_end in range(p_start + 1, n_paras):
            cand = _encode_slice(tokenizer, paragraphs, list(range(p_start, cand_end + 1)))
            if cand['n_tokens'] <= max_length:
                best_win = cand
                p_end = cand_end
            else:
                break
        if best_win['n_truncated'] > 0:
            raise SystemExit(
                f'refused: paragraph window [{p_start}..{p_end}] had {best_win["n_truncated"]} truncated sentences'
            )
        windows.append(best_win)
        if p_end >= n_paras - 1:
            break
        # 1-paragraph overlap if [p_end, p_end + 1] fits together; else advance past p_end to avoid duplicate window
        if p_end > p_start:
            overlap_pair = _encode_slice(tokenizer, paragraphs, [p_end, p_end + 1])
            if overlap_pair['n_tokens'] <= max_length:
                p_start = p_end
            else:
                p_start = p_end + 1
        else:
            p_start = p_end + 1

    covered = {k for w in windows for k, v in zip(w['span_keys'], w['valid_mask']) if v}
    n_missing = sum(1 for k in expected_keys if k not in covered)
    if n_missing > 0:
        raise SystemExit(f'refused: windowed section missed {n_missing} sentences out of {len(expected_keys)}')

    return {
        'windows': windows,
        'n_windows': len(windows),
        'full_n_tokens': full_n_tokens,
        'exceeded_2048': exceeded_2048,
        'expected_keys': expected_keys,
        'n_truncated_sentences': n_missing,
    }


def aggregate_window_logits(
    expected_keys: list[tuple[int, int]],
    window_results: list[tuple[list[tuple[int, int]], list[float] | np.ndarray]],
) -> tuple[dict[tuple[int, int], float], int]:
    """Average each sentence's raw logit across all windows in which it is fully present."""
    sums: dict[tuple[int, int], float] = {}
    counts: dict[tuple[int, int], int] = {}
    for span_keys, logits in window_results:
        if len(span_keys) != len(logits):
            raise SystemExit(
                f'refused: window span_keys ({len(span_keys)}) != logits ({len(logits)})'
            )
        for key, val in zip(span_keys, logits):
            fval = float(val)
            if not math.isfinite(fval):
                raise SystemExit(f'refused: non-finite window logit {fval!r} for sentence {key}')
            sums[key] = sums.get(key, 0.0) + fval
            counts[key] = counts.get(key, 0) + 1

    avg: dict[tuple[int, int], float] = {}
    n_missing = 0
    for key in expected_keys:
        c = counts.get(key, 0)
        if c <= 0:
            n_missing += 1
        else:
            avg[key] = sums[key] / float(c)
    return avg, n_missing


def assert_mv84_fold_match(
    fold: int,
    train_docs: list[str] | set[str],
    val_docs: list[str] | set[str],
    mv84_fold_of_doc: dict[str, int],
    ckpt_meta: dict[str, Any] | None = None,
    *,
    fold_of_doc: dict[str, int] | None = None,
    expected_seed: int = MV84_INIT_SEEDS[0],
    expected_plan_sha256: str | None = None,
    expected_weights_sha256: str | None = None,
) -> None:
    """Fail-closed check that fold k's active train/val docs, 24-doc map, and MV-84 seed checkpoint align."""
    assert_zero_doc_leakage(train_docs, val_docs)
    k = int(fold)
    mv84_map = {str(d): int(f) for d, f in mv84_fold_of_doc.items()}
    if fold_of_doc is not None:
        cur_map = {str(d): int(f) for d, f in fold_of_doc.items()}
        if cur_map != mv84_map:
            raise SystemExit(
                f'refused: full corpus fold_of_doc ({len(cur_map)} docs) does not match '
                f'mv84_fold_of_doc ({len(mv84_map)} docs)'
            )
    mv84_val_docs = {d for d, f in mv84_map.items() if f == k}
    mv84_train_docs = {d for d, f in mv84_map.items() if f != k}
    if not mv84_val_docs or not mv84_train_docs:
        raise SystemExit(f'refused: mv84 fold-{k} doc split is empty')
    tr_set = {str(d) for d in train_docs}
    va_set = {str(d) for d in val_docs}
    if not tr_set.isdisjoint(mv84_val_docs):
        raise SystemExit(
            f'refused: fold-{k} train_docs leaks {len(tr_set & mv84_val_docs)} mv84 fold-{k} held-out doc(s)'
        )
    if not va_set.isdisjoint(mv84_train_docs):
        raise SystemExit(
            f'refused: fold-{k} val_docs leaks {len(va_set & mv84_train_docs)} mv84 fold-{k} train doc(s)'
        )
    if not (va_set <= mv84_val_docs):
        raise SystemExit(
            f'refused: fold-{k} val_docs contains {len(va_set - mv84_val_docs)} doc(s) outside mv84 fold-{k} held-out docs'
        )
    if not (tr_set <= mv84_train_docs):
        raise SystemExit(
            f'refused: fold-{k} train_docs contains {len(tr_set - mv84_train_docs)} doc(s) outside mv84 fold-{k} train docs'
        )
    if ckpt_meta is not None:
        if int(ckpt_meta.get('fold', -1)) != k:
            raise SystemExit(f'refused: mv84 checkpoint meta fold mismatch: expected {k}, got {ckpt_meta.get("fold")}')
        if ckpt_meta.get('arm') != 'shared':
            raise SystemExit(f'refused: mv84 checkpoint meta arm must be "shared", got {ckpt_meta.get("arm")!r}')
        if int(ckpt_meta.get('seed', -1)) != int(expected_seed):
            raise SystemExit(
                f'refused: mv84 checkpoint meta seed must be {expected_seed}, got {ckpt_meta.get("seed")!r}'
            )
        if expected_plan_sha256 is not None and ckpt_meta.get('plan_sha256') != expected_plan_sha256:
            raise SystemExit(f'refused: mv84 fold-{k} s{expected_seed} checkpoint plan_sha256 mismatch')
        if expected_weights_sha256 is not None and ckpt_meta.get('weights_sha256') != expected_weights_sha256:
            raise SystemExit(f'refused: mv84 fold-{k} s{expected_seed} checkpoint weights_sha256 mismatch')


# --- Step 2a: PyTorch Long-Context Multi-Seed MV-84-Init 5-Fold OOF Training + LY-01 Latency Benchmark ----------

def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
    moves_per_section: int = MOVES_PER_SECTION_PER_EPOCH,
) -> dict:
    """Step 2a: 5-fold × 3-seed doc-held-out long-context zero-truncation training + OOF inference + LY-01 latency."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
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

    eligible_sections, eval_items, all_docs, fold_of_doc = m97._build_eligible_sections_and_eval_items(
        mv84_dir, units_path, vectors_dir,
    )
    mv84_table_folds = m99._load_mv84_table_fold_of_doc(mv84_dir)
    if {str(d): int(f) for d, f in fold_of_doc.items()} != mv84_table_folds:
        raise SystemExit(
            f'refused: full corpus fold_of_doc ({len(fold_of_doc)} docs) does not match '
            f'mv84/table_compat.jsonl ({len(mv84_table_folds)} docs)'
        )
    mv84_plan_sha = ver['freeze']['upstream_sha256']['mv84']['plan.json']

    neg_by_sec: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    pos_by_sec: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    for idx, item in enumerate(eval_items):
        key = (item['doc'], item['section'])
        if int(item['y']) == 0:
            neg_by_sec.setdefault(key, []).append((idx, item))
        else:
            pos_by_sec.setdefault(key, []).append((idx, item))

    n_items = len(eval_items)
    seed_oof_logits = np.full((N_SEEDS, n_items), np.nan, dtype=np.float64)
    eval_section_n_windows = np.zeros(n_items, dtype=np.int32)
    eval_section_exceeded_2048 = np.zeros(n_items, dtype=bool)
    eval_windowed_section_keys: set[tuple[str, str]] = set()

    run_summaries: dict[str, dict[str, dict]] = {}
    total_eval_trunc_sentences = 0
    latency_payload: dict | None = None

    for fold in range(N_FOLDS):
        train_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) != fold})
        val_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) == fold})
        val_sections = [s for s in eligible_sections if int(s['fold']) == fold]
        run_summaries[str(fold)] = {}
        fold0_eval_models: list[Any] = []
        fold0_tokenizer = None

        for s_idx, mv84_seed in enumerate(MV84_INIT_SEEDS):
            run_t0 = time.perf_counter()
            train_seed = _train_seed_for(s_idx, fold)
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

            tokenizer, encoder, ignored_heads = m99._load_mv84_init_modernbert_large(model_dir, ckpt_path)
            if hasattr(encoder, 'gradient_checkpointing_enable'):
                encoder.gradient_checkpointing_enable()
            model = m97._make_misplacement_detector(encoder, dropout=DROPOUT).to(device)

            epoch_examples = [
                m97.generate_synthetic_training_examples(
                    eligible_sections,
                    held_out_fold=fold,
                    epoch=ep,
                    seed=train_seed,
                    moves_per_section=moves_per_section,
                    include_unperturbed=INCLUDE_UNPERTURBED_VIEW,
                )
                for ep in range(epochs)
            ]
            n_pos_tr = sum(sum(ex['labels']) for ep_ex in epoch_examples for ex in ep_ex)
            n_tot_tr = sum(len(ex['labels']) for ep_ex in epoch_examples for ex in ep_ex)
            n_neg_tr = max(1, n_tot_tr - n_pos_tr)
            raw_pw = n_neg_tr / max(1, n_pos_tr)
            pos_weight_val = float(min(max(raw_pw, 1.0), POS_WEIGHT_MAX))
            loss_fn = torch.nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device),
            )

            opt = torch.optim.AdamW(
                [{'params': list(model.parameters()), 'lr': LEARNING_RATE, 'base_lr': LEARNING_RATE}],
                weight_decay=WEIGHT_DECAY,
            )
            total_updates = max(1, sum(math.ceil(len(ep_ex) / SECTIONS_PER_UPDATE) for ep_ex in epoch_examples))
            warmup_updates = math.ceil(total_updates * WARMUP_FRAC)

            step_done = 0
            epoch_losses: list[float] = []
            run_train_windowed_examples = 0

            for ep_ex in epoch_examples:
                model.train()
                ep_loss_vals: list[float] = []
                for start in range(0, len(ep_ex), SECTIONS_PER_UPDATE):
                    batch = ep_ex[start:start + SECTIONS_PER_UPDATE]
                    opt.zero_grad(set_to_none=True)
                    had_valid = False
                    for ex in batch:
                        _, full_spans = format_section_with_spans(ex['paragraphs'])
                        label_by_key = {
                            (p_i, s_i): lbl
                            for (p_i, s_i, _, _), lbl in zip(full_spans, ex['labels'])
                        }
                        w_info = build_section_windows(tokenizer, ex['paragraphs'], max_length=MAX_LENGTH)
                        windows = w_info['windows']
                        if len(windows) > 1:
                            run_train_windowed_examples += 1
                        ex_loss_acc = 0.0
                        for w in windows:
                            if not any(w['valid_mask']):
                                continue
                            w_labels = [label_by_key[k] for k in w['span_keys']]
                            ids_t = torch.tensor([w['input_ids']], dtype=torch.long, device=device)
                            mask_t = torch.tensor([w['attention_mask']], dtype=torch.long, device=device)
                            y_t = torch.tensor(w_labels, dtype=torch.float32, device=device)
                            valid_t = torch.tensor(w['valid_mask'], dtype=torch.bool, device=device)
                            logits = model(ids_t, mask_t, w['tok_spans'], use_bf16=use_bf16)
                            loss = loss_fn(logits[valid_t], y_t[valid_t]) / float(len(batch) * len(windows))
                            if not torch.isfinite(loss):
                                raise RuntimeError(
                                    f'non-finite training loss at fold={fold} seed={mv84_seed} '
                                    f'step={step_done}: {loss.item()}'
                                )
                            loss.backward()
                            had_valid = True
                            ex_loss_acc += float(loss.item()) * float(len(batch))
                            del ids_t, mask_t, y_t, valid_t, logits, loss
                        if ex_loss_acc > 0.0:
                            ep_loss_vals.append(ex_loss_acc)
                    if had_valid:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                        scale = _cosine_warmup_lr_scale(step_done, total_updates, warmup_updates)
                        for pg in opt.param_groups:
                            pg['lr'] = float(pg['base_lr']) * scale
                        opt.step()
                    step_done += 1
                epoch_losses.append(float(np.mean(ep_loss_vals)) if ep_loss_vals else 0.0)

            # Free optimizer states & disable gradient checkpointing BEFORE eval / LY-01
            model.zero_grad(set_to_none=True)
            if hasattr(model.encoder, 'gradient_checkpointing_disable'):
                model.encoder.gradient_checkpointing_disable()
            del opt, loss_fn, epoch_examples
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

            model.eval()

            def _score_windowed(active_model, paragraphs_x: list[list[str]]) -> tuple[dict[tuple[int, int], float], dict]:
                w_info = build_section_windows(tokenizer, paragraphs_x, max_length=MAX_LENGTH)
                win_outputs: list[tuple[list[tuple[int, int]], np.ndarray]] = []
                for w in w_info['windows']:
                    ids_x = torch.tensor([w['input_ids']], dtype=torch.long, device=device)
                    mask_x = torch.tensor([w['attention_mask']], dtype=torch.long, device=device)
                    logits_w = active_model(ids_x, mask_x, w['tok_spans'], use_bf16=use_bf16).detach().cpu().numpy()
                    win_outputs.append((w['span_keys'], logits_w))
                    del ids_x, mask_x
                avg_map, n_miss = aggregate_window_logits(w_info['expected_keys'], win_outputs)
                if n_miss != 0:
                    raise SystemExit(f'refused: eval windowed inference missed {n_miss} sentences')
                return avg_map, w_info

            run_eval_trunc_sents = 0
            with torch.no_grad():
                for sec in val_sections:
                    sec_key = (sec['doc'], sec['section'])
                    u_map, w_u = _score_windowed(model, sec['paragraphs'])
                    run_eval_trunc_sents += int(w_u['n_truncated_sentences'])
                    if w_u['n_windows'] > 1:
                        eval_windowed_section_keys.add(sec_key)
                    for item_idx, item in neg_by_sec.get(sec_key, []):
                        seed_oof_logits[s_idx, item_idx] = u_map[
                            (int(item['target_para_idx']), int(item['target_sent_idx']))
                        ]
                        if s_idx == 0:
                            eval_section_n_windows[item_idx] = int(w_u['n_windows'])
                            eval_section_exceeded_2048[item_idx] = bool(w_u['exceeded_2048'])

                    for item_idx, item in pos_by_sec.get(sec_key, []):
                        p_map, w_p = _score_windowed(model, item['paragraphs'])
                        run_eval_trunc_sents += int(w_p['n_truncated_sentences'])
                        if w_p['n_windows'] > 1:
                            eval_windowed_section_keys.add(sec_key)
                        seed_oof_logits[s_idx, item_idx] = p_map[
                            (int(item['target_para_idx']), int(item['target_sent_idx']))
                        ]
                        if s_idx == 0:
                            eval_section_n_windows[item_idx] = int(w_p['n_windows'])
                            eval_section_exceeded_2048[item_idx] = bool(w_p['exceeded_2048'])

            if run_eval_trunc_sents != 0:
                raise SystemExit(
                    f'refused: fold={fold} seed={mv84_seed} produced {run_eval_trunc_sents} truncated eval sentences'
                )
            total_eval_trunc_sentences += run_eval_trunc_sents

            run_summaries[str(fold)][f's{mv84_seed}'] = {
                'mv84_seed': mv84_seed,
                'train_seed': train_seed,
                'mv84_init_checkpoint': ckpt_rel,
                'mv84_ignored_head_keys': len(ignored_heads),
                'n_train_docs': len(train_docs),
                'n_val_docs': len(val_docs),
                'n_val_sections': len(val_sections),
                'pos_weight': pos_weight_val,
                'epoch_losses': epoch_losses,
                'n_train_windowed_examples': run_train_windowed_examples,
                'n_eval_truncated_sentences': run_eval_trunc_sents,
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

        # Live LY-01 pure-inference latency benchmark on fold-0 checkpoints across all 246 eligible sections
        if fold == 0:
            gc.collect()
            if use_bf16:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            for m_eval in fold0_eval_models:
                m_eval.to(device)
                m_eval.eval()

            pretok_windows = [
                build_section_windows(fold0_tokenizer, sec['paragraphs'], max_length=MAX_LENGTH)['windows']
                for sec in eligible_sections
            ]

            def _fwd_windows(active_model, wins: list[dict]) -> None:
                for w in wins:
                    ids_l = torch.tensor([w['input_ids']], dtype=torch.long, device=device)
                    mask_l = torch.tensor([w['attention_mask']], dtype=torch.long, device=device)
                    _ = active_model(ids_l, mask_l, w['tok_spans'], use_bf16=use_bf16)

            with torch.no_grad():
                # K = 1 (s84001) warmup + timed pass
                for wins_w in pretok_windows[:LATENCY_WARMUP_SECTIONS]:
                    _fwd_windows(fold0_eval_models[0], wins_w)
                if use_bf16:
                    torch.cuda.synchronize(device)

                k1_ms: list[float] = []
                for wins_l in pretok_windows:
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    _fwd_windows(fold0_eval_models[0], wins_l)
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    k1_ms.append((time.perf_counter() - t0) * 1000.0)

                # K = 3 (s84001..s84003 sequential) warmup + timed pass
                for wins_w in pretok_windows[:LATENCY_WARMUP_SECTIONS]:
                    for m_eval in fold0_eval_models:
                        _fwd_windows(m_eval, wins_w)
                if use_bf16:
                    torch.cuda.synchronize(device)

                k3_ms: list[float] = []
                for wins_l in pretok_windows:
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    for m_eval in fold0_eval_models:
                        _fwd_windows(m_eval, wins_l)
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
                'batch_size': 1,
                'pure_inference_mode': True,
                'timing_scope': TIMING_SCOPE,
                'n_warmup': min(LATENCY_WARMUP_SECTIONS, len(pretok_windows)),
                'n_sections': len(pretok_windows),
                'n_windowed_sections': int(sum(1 for ws in pretok_windows if len(ws) > 1)),
                'k1_median_ms_per_section': float(np.median(k1_arr)),
                'k1_p95_ms_per_section': float(np.percentile(k1_arr, 95)),
                'k1_mean_ms_per_section': float(np.mean(k1_arr)),
                'k1_share_sections_under_100ms': float(np.mean(k1_arr <= LATENCY_BUDGET_MS)),
                'k3_median_ms_per_section': float(np.median(k3_arr)),
                'k3_p95_ms_per_section': float(np.percentile(k3_arr, 95)),
                'k3_mean_ms_per_section': float(np.mean(k3_arr)),
                'k3_share_sections_under_100ms': float(np.mean(k3_arr <= LATENCY_BUDGET_MS)),
                'peak_vram_mb': peak_vram_mb,
            }
            ood._atomic_json(out / 'latency.json', latency_payload)

            del fold0_eval_models, pretok_windows
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    if not np.all(np.isfinite(seed_oof_logits)):
        n_bad = int(np.sum(~np.isfinite(seed_oof_logits)))
        raise SystemExit(f'refused: {n_bad} per-seed OOF logits missing/non-finite after 5-fold × 3-seed fit')
    if total_eval_trunc_sentences != 0:
        raise SystemExit(f'refused: n_eval_truncated_sentences must be 0, got {total_eval_trunc_sentences}')

    ens_oof_logits = seed_oof_logits.mean(axis=0)
    seed_oof_probs = g05._sigmoid(seed_oof_logits)
    ens_oof_probs = g05._sigmoid(ens_oof_logits)

    np.savez(
        out / 'oof_predictions.npz',
        item_ids=np.asarray([it['item_id'] for it in eval_items]),
        seed_ids=np.asarray(MV84_INIT_SEEDS, dtype=np.int64),
        seed_logits=seed_oof_logits,
        seed_probs=seed_oof_probs,
        logits=ens_oof_logits,
        probs=ens_oof_probs,
        y=np.asarray([it['y'] for it in eval_items], dtype=np.int8),
        folds=np.asarray([it['fold'] for it in eval_items], dtype=np.int64),
        bge_centred_loo=np.asarray([it['bge_centred_loo'] for it in eval_items], dtype=np.float64),
        doc_ids=np.asarray([it['doc'] for it in eval_items]),
        eval_section_n_windows=eval_section_n_windows,
        eval_section_exceeded_2048=eval_section_exceeded_2048,
    )

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'lease_id': _active_lease_id(),
        'device': device_str,
        'precision': precision,
        'zero_doc_leakage_verified': True,
        'mv84_fold_doc_match_verified': True,
        'n_docs': len(all_docs),
        'n_sections': len(eligible_sections),
        'n_items': n_items,
        'n_pos': int(sum(it['y'] for it in eval_items)),
        'n_neg': int(sum(1 - it['y'] for it in eval_items)),
        'n_folds': N_FOLDS,
        'n_seeds': N_SEEDS,
        'mv84_init_seeds': list(MV84_INIT_SEEDS),
        'epochs': epochs,
        'moves_per_section_per_epoch': moves_per_section,
        'n_eval_truncated_sentences': total_eval_trunc_sentences,
        'n_eval_windowed_sections': len(eval_windowed_section_keys),
        'n_eval_items_exceeded_2048': int(np.sum(eval_section_exceeded_2048)),
        'wall_seconds': time.perf_counter() - t_start,
        'folds': run_summaries,
        'k1_latency_median_ms': latency_payload['k1_median_ms_per_section'] if latency_payload else None,
        'k3_latency_median_ms': latency_payload['k3_median_ms_per_section'] if latency_payload else None,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2b: Offline Evaluation, Parity, Stratified >2048 Diagnostic, Bootstrap & 3-Axis Verdicts --------------

def _verify_parity(
    arms: dict[str, dict],
    mv91_results_path: Path,
    mv94_results_path: Path,
    mv97_results_path: Path,
    mv99_results_path: Path,
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    """Assert <= 1e-12 parity on all 7 baseline arms vs pinned mv91/mv94/mv97/mv99 results.json."""
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
    mv94_ref = mtm._load_json(Path(mv94_results_path), 'mv94/results.json')
    mv97_ref = mtm._load_json(Path(mv97_results_path), 'mv97/results.json')
    mv99_ref = mtm._load_json(Path(mv99_results_path), 'mv99/results.json')
    checks = [
        ('mv91.bge_centred_loo', arms['fast_bge_centred_loo'], mv91_ref['part_a_placement']['task_a1_1to1']['arms']['bge_centred_loo']),
        ('mv94.fast_bge_centred_loo', arms['fast_bge_centred_loo'], mv94_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
        ('mv97.fast_bge_centred_loo', arms['fast_bge_centred_loo'], mv97_ref['arms']['fast_bge_centred_loo']),
        ('mv99.fast_bge_centred_loo', arms['fast_bge_centred_loo'], mv99_ref['arms']['fast_bge_centred_loo']),
        ('mv94.slow_gemma_score', arms['slow_gemma_score'], mv94_ref['part_a_placement']['arms']['slow_gemma_score']),
        ('mv97.slow_gemma_score', arms['slow_gemma_score'], mv97_ref['arms']['slow_gemma_score']),
        ('mv99.slow_gemma_score', arms['slow_gemma_score'], mv99_ref['arms']['slow_gemma_score']),
        ('mv97.trained_modernbert_base', arms['mv97_trained_modernbert_base'], mv97_ref['arms']['trained_modernbert_base']),
        ('mv99.mv97_trained_modernbert_base', arms['mv97_trained_modernbert_base'], mv99_ref['arms']['mv97_trained_modernbert_base']),
        ('mv97.hybrid_trained_bge_oof', arms['mv97_hybrid_trained_bge_oof'], mv97_ref['arms']['hybrid_trained_bge_oof']),
        ('mv99.mv97_hybrid_trained_bge_oof', arms['mv97_hybrid_trained_bge_oof'], mv99_ref['arms']['mv97_hybrid_trained_bge_oof']),
        ('mv99.mv84_init_modernbert_large', arms['mv99_mv84_init_modernbert_large'], mv99_ref['arms']['mv84_init_modernbert_large']),
        ('mv99.hybrid_mv84_large_bge_oof', arms['mv99_hybrid_mv84_large_bge_oof'], mv99_ref['arms']['hybrid_mv84_large_bge_oof']),
        ('mv99.hybrid_mv84_large_mv97_bge_oof', arms['mv99_hybrid_mv84_large_mv97_bge_oof'], mv99_ref['arms']['hybrid_mv84_large_mv97_bge_oof']),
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
            if not g05._is_finite_num(a_val) or not g05._is_finite_num(b_val):
                raise SystemExit(f'refused: {label} parity non-finite mismatch on {mk}: {a_val!r} vs {b_val!r}')
            d = abs(float(a_val) - float(b_val))
            max_diff = max(max_diff, d)
            checked += 1
            if d > atol:
                raise SystemExit(f'refused: {label} parity failed on {mk}: {a_val} vs {b_val} (diff={d} > {atol})')
    return {'ok': True, 'checked_fields': checked, 'max_abs_diff': max_diff, 'atol': atol}


def _compute_stratified_2048_diagnostic(
    exceeded_2048: np.ndarray,
    y_a: np.ndarray,
    docs_a: list[str],
    arm_scores: dict[str, np.ndarray],
) -> dict[str, dict]:
    """Stratified diagnostic comparing MV-99 vs MV-102 on sections > 2048 tokens vs <= 2048 tokens."""
    diag_arms = (
        'mv99_mv84_init_modernbert_large',
        'mv99_hybrid_mv84_large_mv97_bge_oof',
        'mv102_longctx_large_s1',
        'mv102_longctx_large_ens3',
        'hybrid_mv102_bge_oof',
        'hybrid_mv102_mv97_bge_oof',
    )
    out_diag: dict[str, dict] = {}
    for label, mask in (
        ('exceeded_2048', np.asarray(exceeded_2048, dtype=bool)),
        ('within_2048', ~np.asarray(exceeded_2048, dtype=bool)),
    ):
        idx = np.flatnonzero(mask)
        y_sub = y_a[idx]
        n_items = int(len(idx))
        n_pos = int(np.sum(y_sub == 1))
        n_neg = int(np.sum(y_sub == 0))
        n_docs = len({docs_a[i] for i in idx.tolist()})
        if n_items == 0 or n_pos == 0 or n_neg == 0:
            out_diag[label] = {
                'n_items': n_items,
                'n_pos': n_pos,
                'n_neg': n_neg,
                'n_docs_with_items': n_docs,
                'empty_or_single_class': True,
                'arms': {},
                'deltas': {},
            }
            continue
        arms_metrics: dict[str, dict[str, float]] = {}
        for name in diag_arms:
            sc_sub = arm_scores[name][idx]
            arms_metrics[name] = {
                'pr_auc': float(g05.compute_pr_auc(sc_sub, y_sub)),
                'roc_auc': float(g05.compute_roc_auc(sc_sub, y_sub)),
            }
        deltas = {
            'mv102_s1_minus_mv99_pr_auc': (
                arms_metrics['mv102_longctx_large_s1']['pr_auc']
                - arms_metrics['mv99_mv84_init_modernbert_large']['pr_auc']
            ),
            'mv102_ens3_minus_mv99_pr_auc': (
                arms_metrics['mv102_longctx_large_ens3']['pr_auc']
                - arms_metrics['mv99_mv84_init_modernbert_large']['pr_auc']
            ),
            'mv102_s1_minus_mv99_roc_auc': (
                arms_metrics['mv102_longctx_large_s1']['roc_auc']
                - arms_metrics['mv99_mv84_init_modernbert_large']['roc_auc']
            ),
            'mv102_ens3_minus_mv99_roc_auc': (
                arms_metrics['mv102_longctx_large_ens3']['roc_auc']
                - arms_metrics['mv99_mv84_init_modernbert_large']['roc_auc']
            ),
            'hybrid_mv102_mv97_bge_minus_mv99_hybrid3_pr_auc': (
                arms_metrics['hybrid_mv102_mv97_bge_oof']['pr_auc']
                - arms_metrics['mv99_hybrid_mv84_large_mv97_bge_oof']['pr_auc']
            ),
        }
        out_diag[label] = {
            'n_items': n_items,
            'n_pos': n_pos,
            'n_neg': n_neg,
            'n_docs_with_items': n_docs,
            'empty_or_single_class': False,
            'arms': arms_metrics,
            'deltas': deltas,
        }
    return out_diag


def evaluate_verdicts(arms: dict, paired_diffs: dict, latency: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-102 (fail-closed on invalid k1 or k3 latency)."""
    def _ci_lo_gt_zero(diff_key: str, metric: str) -> bool:
        ci_lo = paired_diffs[diff_key][metric]['ci_lo']
        return g05._is_finite_num(ci_lo) and float(ci_lo) > 0.0

    # 1. mv102_placement_g05_verdict
    clears_g05 = False
    for arm_name in MV102_ARMS:
        m = arms[arm_name]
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

    beats_mv99_hyb = any(
        _ci_lo_gt_zero(f'{arm_name}_minus_mv99_hybrid_mv84_large_mv97_bge_oof', 'delta_pr_auc')
        or _ci_lo_gt_zero(f'{arm_name}_minus_mv99_hybrid_mv84_large_mv97_bge_oof', 'delta_recall_at_1ff')
        for arm_name in MV102_ARMS
    )

    if clears_g05:
        v_place = 'rescues_placement_to_g05_bar'
    elif beats_mv99_hyb:
        v_place = 'beats_mv99_hybrid_below_g05_bar'
    else:
        v_place = 'no_gain_over_mv99_hybrid'

    # 2. mv102_longctx_multiseed_verdict
    s1_beats_mv99 = _ci_lo_gt_zero('mv102_longctx_large_s1_minus_mv99_mv84_init_modernbert_large', 'delta_pr_auc')
    ens3_beats_s1 = _ci_lo_gt_zero('mv102_longctx_large_ens3_minus_mv102_longctx_large_s1', 'delta_pr_auc')
    ens3_beats_mv99 = _ci_lo_gt_zero('mv102_longctx_large_ens3_minus_mv99_mv84_init_modernbert_large', 'delta_pr_auc')

    if s1_beats_mv99 and ens3_beats_s1:
        v_lcms = 'longctx_and_multiseed_both_help'
    elif ens3_beats_mv99 or s1_beats_mv99:
        v_lcms = 'longctx_or_multiseed_helps_alone'
    else:
        v_lcms = 'no_gain_over_mv99_standalone'

    # 3. trained_latency_viability_verdict (STRICTLY FAIL-CLOSED on BOTH k1 and k3)
    k1_ms = latency.get('k1_median_ms_per_section') if isinstance(latency, dict) else None
    k3_ms = latency.get('k3_median_ms_per_section') if isinstance(latency, dict) else None
    if not _is_finite_positive_number(k1_ms):
        raise ValueError(f'refused: invalid or missing k1_median_ms_per_section in latency.json: {k1_ms!r}')
    if not _is_finite_positive_number(k3_ms):
        raise ValueError(f'refused: invalid or missing k3_median_ms_per_section in latency.json: {k3_ms!r}')
    k1_f = float(k1_ms)
    k3_f = float(k3_ms)
    if k1_f <= LATENCY_BUDGET_MS and k3_f <= LATENCY_BUDGET_MS:
        v_lat = 'under_100ms_k1_and_k3'
    elif k1_f <= LATENCY_BUDGET_MS < k3_f:
        v_lat = 'under_100ms_k1_only'
    else:
        v_lat = 'above_100ms_per_section'

    return {
        'mv102_placement_g05_verdict': v_place,
        'mv102_longctx_multiseed_verdict': v_lcms,
        'trained_latency_viability_verdict': v_lat,
    }


def _load_mv102_oof_npz(
    path: Path,
    meta_ids: list[str],
    y_a: np.ndarray,
    folds_a: np.ndarray,
    bge: np.ndarray,
) -> dict[str, np.ndarray]:
    """Load and 1-to-1 alignment-verify mv102/oof_predictions.npz including per-seed logits and >2048 masks."""
    with np.load(path, allow_pickle=False) as npz:
        pred_ids = [str(x) for x in npz['item_ids'].tolist()]
        seed_logits = np.asarray(npz['seed_logits'], dtype=np.float64)
        ens_logits = np.asarray(npz['logits'], dtype=np.float64)
        pred_y = np.asarray(npz['y'], dtype=np.int8)
        pred_folds = np.asarray(npz['folds'], dtype=np.int64)
        pred_bge = np.asarray(npz['bge_centred_loo'], dtype=np.float64)
        n_windows = np.asarray(npz['eval_section_n_windows'], dtype=np.int32)
        exceeded_2048 = np.asarray(npz['eval_section_exceeded_2048'], dtype=bool)

    if pred_ids != meta_ids:
        raise SystemExit('refused: mv102/oof_predictions.npz item_ids do not match mv94 funnel_manifest 1-to-1')
    if not np.array_equal(pred_y, y_a) or not np.array_equal(pred_folds, folds_a):
        raise SystemExit('refused: mv102/oof_predictions.npz y/folds mismatch against mv94 funnel_manifest')
    if float(np.max(np.abs(pred_bge - bge))) > PARITY_ATOL:
        raise SystemExit('refused: mv102/oof_predictions.npz bge_centred_loo mismatch against mv94 funnel_manifest')
    if seed_logits.shape != (N_SEEDS, len(meta_ids)):
        raise SystemExit(
            f'refused: mv102/oof_predictions.npz seed_logits shape {seed_logits.shape} != {(N_SEEDS, len(meta_ids))}'
        )
    if not np.all(np.isfinite(seed_logits)) or not np.all(np.isfinite(ens_logits)):
        raise SystemExit('refused: non-finite logits in mv102/oof_predictions.npz')
    if float(np.max(np.abs(seed_logits.mean(axis=0) - ens_logits))) > PARITY_ATOL:
        raise SystemExit('refused: mv102/oof_predictions.npz ensemble logits != mean(seed_logits)')
    if n_windows.shape != (len(meta_ids),) or exceeded_2048.shape != (len(meta_ids),):
        raise SystemExit('refused: mv102/oof_predictions.npz window mask shape mismatch')
    return {
        'seed_logits': seed_logits,
        'ens_logits': ens_logits,
        'eval_section_n_windows': n_windows,
        'eval_section_exceeded_2048': exceeded_2048,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    mv97_dir: Path = MV97_DIR,
    mv99_dir: Path = MV99_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2b: Offline evaluation on exact MV-91/MV-94/MV-97/MV-99 5,208-item denominator across all 11 arms."""
    out = Path(out)
    mv94_dir = Path(mv94_dir)
    mv97_dir = Path(mv97_dir)
    mv99_dir = Path(mv99_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        mv97_dir=mv97_dir,
        mv99_dir=mv99_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    fit_summary = mtm._load_json(out / 'fit_summary.json', 'mv102/fit_summary.json')
    if fit_summary.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    if fit_summary.get('zero_doc_leakage_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify zero_doc_leakage')
    if fit_summary.get('mv84_fold_doc_match_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify mv84_fold_doc_match')
    if fit_summary.get('n_eval_truncated_sentences') != 0:
        raise SystemExit(
            f'refused: fit_summary.json must record n_eval_truncated_sentences == 0, '
            f'got {fit_summary.get("n_eval_truncated_sentences")!r}'
        )

    latency = mtm._load_json(out / 'latency.json', 'mv102/latency.json')
    if latency.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')

    manifest = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    pa_rows = ood._read_jsonl(mv94_dir / 'part_a_journal.jsonl', 'mv94/part_a_journal.jsonl')
    pa_by_id = {
        r['item_id']: r['parsed']
        for r in pa_rows
        if r.get('status') == 'ok' and isinstance(r.get('parsed'), dict)
    }

    all_docs: list[str] = list(manifest['all_docs'])
    fold_of_doc: dict[str, int] = {k: int(v) for k, v in manifest['fold_of_doc'].items()}
    pa_meta: list[dict] = manifest['part_a']['all_items_meta']
    meta_ids = [str(m['item_id']) for m in pa_meta]

    bge = np.asarray([m['bge_centred_loo'] for m in pa_meta], dtype=np.float64)
    y_a = np.asarray([m['y'] for m in pa_meta], dtype=np.int8)
    folds_a = np.asarray([m['fold'] for m in pa_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_meta]

    mv97_logits = m99._load_verified_oof_npz(
        mv97_dir / 'oof_predictions.npz', 'mv97/oof_predictions.npz', meta_ids, y_a, folds_a, bge,
    )
    mv99_logits = m99._load_verified_oof_npz(
        mv99_dir / 'oof_predictions.npz', 'mv99/oof_predictions.npz', meta_ids, y_a, folds_a, bge,
    )
    mv102_npz = _load_mv102_oof_npz(out / 'oof_predictions.npz', meta_ids, y_a, folds_a, bge)
    mv102_s1_logits = mv102_npz['seed_logits'][0]
    mv102_ens3_logits = mv102_npz['ens_logits']

    slow_raw = np.zeros(len(pa_meta), dtype=np.float64)
    for i, m in enumerate(pa_meta):
        if m['in_funnel']:
            if m['item_id'] not in pa_by_id:
                raise SystemExit(f'refused: missing mv94 part_a_journal entry for {m["item_id"]}')
            slow_raw[i] = float(pa_by_id[m['item_id']]['score']) / 5.0
    slow_tiebroken = slow_raw + SLOW_TIEBREAK_EPS * g05._sigmoid(bge)

    mv97_hybrid_oof, mv97_hybrid_folds = _fit_oof_logistic(
        [bge, mv97_logits], y_a, folds_a, n_folds=N_FOLDS, arm_name='mv97_hybrid_trained_bge_oof',
    )
    mv99_hybrid_2feat_oof, mv99_hybrid_2feat_folds = _fit_oof_logistic(
        [bge, mv99_logits], y_a, folds_a, n_folds=N_FOLDS, arm_name='mv99_hybrid_mv84_large_bge_oof',
    )
    mv99_hybrid_3feat_oof, mv99_hybrid_3feat_folds = _fit_oof_logistic(
        [bge, mv97_logits, mv99_logits], y_a, folds_a, n_folds=N_FOLDS, arm_name='mv99_hybrid_mv84_large_mv97_bge_oof',
    )
    hybrid_mv102_bge_oof, hybrid_mv102_bge_folds = _fit_oof_logistic(
        [bge, mv102_ens3_logits], y_a, folds_a, n_folds=N_FOLDS, arm_name='hybrid_mv102_bge_oof',
    )
    hybrid_mv102_mv97_bge_oof, hybrid_mv102_mv97_bge_folds = _fit_oof_logistic(
        [bge, mv97_logits, mv102_ens3_logits], y_a, folds_a, n_folds=N_FOLDS, arm_name='hybrid_mv102_mv97_bge_oof',
    )

    arm_scores = {
        'fast_bge_centred_loo': bge,
        'slow_gemma_score': slow_tiebroken,
        'mv97_trained_modernbert_base': mv97_logits,
        'mv97_hybrid_trained_bge_oof': mv97_hybrid_oof,
        'mv99_mv84_init_modernbert_large': mv99_logits,
        'mv99_hybrid_mv84_large_bge_oof': mv99_hybrid_2feat_oof,
        'mv99_hybrid_mv84_large_mv97_bge_oof': mv99_hybrid_3feat_oof,
        'mv102_longctx_large_s1': mv102_s1_logits,
        'mv102_longctx_large_ens3': mv102_ens3_logits,
        'hybrid_mv102_bge_oof': hybrid_mv102_bge_oof,
        'hybrid_mv102_mv97_bge_oof': hybrid_mv102_mv97_bge_oof,
    }
    arms = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name, sc in arm_scores.items()
    }

    parity = (
        _verify_parity(
            arms,
            mv91_results_path,
            mv94_dir / 'results.json',
            mv97_dir / 'results.json',
            mv99_dir / 'results.json',
        )
        if check_parity
        else {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}
    )

    baseline_names = (
        'fast_bge_centred_loo',
        'slow_gemma_score',
        'mv97_trained_modernbert_base',
        'mv97_hybrid_trained_bge_oof',
        'mv99_mv84_init_modernbert_large',
        'mv99_hybrid_mv84_large_bge_oof',
        'mv99_hybrid_mv84_large_mv97_bge_oof',
    )
    paired_specs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for mv102_name in MV102_ARMS:
        for base_name in baseline_names:
            paired_specs.append((f'{mv102_name}_minus_{base_name}', arm_scores[mv102_name], arm_scores[base_name]))
    paired_specs.extend([
        ('mv102_longctx_large_ens3_minus_mv102_longctx_large_s1', mv102_ens3_logits, mv102_s1_logits),
        ('hybrid_mv102_bge_oof_minus_mv102_longctx_large_ens3', hybrid_mv102_bge_oof, mv102_ens3_logits),
        ('hybrid_mv102_mv97_bge_oof_minus_hybrid_mv102_bge_oof', hybrid_mv102_mv97_bge_oof, hybrid_mv102_bge_oof),
    ])
    paired_diffs = {
        key: rescue.paired_operational_diff_bootstrap(
            sc_a, sc_b, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for key, sc_a, sc_b in paired_specs
    }

    stratified_2048 = _compute_stratified_2048_diagnostic(
        mv102_npz['eval_section_exceeded_2048'], y_a, docs_a, arm_scores,
    )
    verdicts = evaluate_verdicts(arms, paired_diffs, latency)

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
        'n_total': len(pa_meta),
        'n_pos': int(np.sum(y_a == 1)),
        'n_neg': int(np.sum(y_a == 0)),
        'n_docs': len(all_docs),
        'n_eval_truncated_sentences': int(fit_summary['n_eval_truncated_sentences']),
        'n_eval_windowed_sections': int(fit_summary.get('n_eval_windowed_sections', 0)),
        'parity_check': parity,
        'arms': arms,
        'paired_diffs': paired_diffs,
        'stratified_2048_diagnostic': stratified_2048,
        'mv97_hybrid_oof_folds': mv97_hybrid_folds,
        'mv99_hybrid_2feat_oof_folds': mv99_hybrid_2feat_folds,
        'mv99_hybrid_3feat_oof_folds': mv99_hybrid_3feat_folds,
        'hybrid_mv102_bge_oof_folds': hybrid_mv102_bge_folds,
        'hybrid_mv102_mv97_bge_oof_folds': hybrid_mv102_mv97_bge_folds,
        'latency': latency,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-102: D-112 Long-Context Zero-Truncation & Multi-Seed MV-84-Init Misplacement Detector',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv97-dir', type=Path, default=MV97_DIR)
        p.add_argument('--mv99-dir', type=Path, default=MV99_DIR)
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
            sp.add_argument('--moves-per-section', type=int, default=MOVES_PER_SECTION_PER_EPOCH)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv91_results_path=args.mv91_results,
        mv94_dir=args.mv94_dir,
        mv97_dir=args.mv97_dir,
        mv99_dir=args.mv99_dir,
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
        res = fit(**common, epochs=args.epochs, moves_per_section=args.moves_per_section)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_items': res['n_items'],
            'n_eval_truncated_sentences': res['n_eval_truncated_sentences'],
            'wall_seconds': res['wall_seconds'],
            'k1_latency_median_ms': res['k1_latency_median_ms'],
            'k3_latency_median_ms': res['k3_latency_median_ms'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
