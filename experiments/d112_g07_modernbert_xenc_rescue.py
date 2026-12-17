"""MV-112: D-112 G-07.2 Fine-Tuned MV-84-Init ModernBERT-Large Cross-Encoder Support Retrieval Rescue.

Directly targets MV-110's 0.8197 top-20 ceiling and 0.6863 Recall@5 gap by expanding Stage-1
``hybrid_bge_bm25_evprior_oof`` from top-20 to top-40 (``TOP_K_XENC = 40``) and training a 5-fold
doc-held-out ``MV-84``-init ``ModernBERT-large`` (395M) binary cross-encoder over
``(query_claim_text, candidate_sentence_text)`` pairs (zero fold leakage, ``bfloat16`` on RTX 3090,
single-query top-40 latency benchmark targeting ``<= 250 ms``), plus fast-only and fast+slow 5-fold
doc-held-out OOF L2-logistic fusions reusing MV-110's frozen top-20 local-LLM rerank scores
(zero new LLM calls, 100% offline I9, ``$0.00`` USD).

Reuses MV-104/MV-110's exact frozen 250 ``all_eligible`` grounded claim+evidence paragraphs
(74 ``mv94_b2_74_slice``, 6,037 aligned eval sentences across 24 non-MV-33 discovery docs /
5 verbatim MV-84 folds; private ``test_half`` completely untouched), verifying ``<= 1e-12`` parity
against ``mv104-r313/results.json`` and ``mv110-r313/results.json`` and 100% top-20 candidate ID
parity against ``mv110-r313/candidates_manifest.json``.

Strictly position-blind: ZERO distance, proximity, paragraph-index, or section-id features in any
retriever, cross-encoder, or two-layer fusion (``same_section_hit_share`` is recorded strictly as
a read-only diagnostic).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115,
I9) — NOT a G-07 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment,
and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 37 pinned
upstream files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ file, NEVER call
``numpy.load``, NEVER load model weights, run 0 GPU fits, and send 0 LLM requests ($0.00 USD).
Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv112-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-07 passes::

    python -m experiments.d112_g07_modernbert_xenc_rescue freeze --out /work/embed-write/output/moves/mv112-r313
    python -m experiments.d112_g07_modernbert_xenc_rescue verify-freeze --out /work/embed-write/output/moves/mv112-r313
    python -m experiments.d112_g07_modernbert_xenc_rescue build-candidates --out /work/embed-write/output/moves/mv112-r313
    python -m experiments.d112_g07_modernbert_xenc_rescue fit --out /work/embed-write/output/moves/mv112-r313
    python -m experiments.d112_g07_modernbert_xenc_rescue evaluate --out /work/embed-write/output/moves/mv112-r313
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
from experiments import d112_g06_register_fit_rescue as mv109
from experiments import d112_g07_evprior_rerank_rescue as mv110
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_placement_discovery as pd
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-112'
GATE = 'd112_g07_modernbert_xenc_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g07-modernbert-xenc-rescue-v1'

MV84_DIR = mv104.MV84_DIR
MV90_RESULTS_PATH = mv104.MV90_RESULTS_PATH
MV92_DIR = mv104.MV92_DIR
MV94_DIR = mv104.MV94_DIR
MV104_DIR = mv104.OUT
MV110_DIR = mv110.OUT
MODEL_DIR = mv99.MODEL_DIR
TRAIN_PYTHON = mv99.TRAIN_PYTHON
OUT = Path('/work/embed-write/output/moves/mv112-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MV84_INIT_SEED = mv99.MV84_INIT_SEED  # 84001
EXPECTED_MV84_ENCODER_KEYS_COUNT = 170
HIDDEN_SIZE = mv99.HIDDEN_SIZE  # 1024

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'candidates_manifest.json',
    'oof_xenc_scores.json',
    'fit_summary.json',
    'latency_benchmark.json',
    'results.json',
)

MV84_FOLD_CKPT_FILES = (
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
MV84_PINNED_FILES = mv104.MV84_PINNED_FILES + MV84_FOLD_CKPT_FILES
MV92_PINNED_FILES = mv104.MV92_PINNED_FILES
MV94_PINNED_FILES = mv104.MV94_PINNED_FILES
MV104_PINNED_FILES = mv110.MV104_PINNED_FILES
MV110_PINNED_FILES = (
    'freeze.json',
    'candidates_manifest.json',
    'rerank_qwen4_35b.jsonl',
    'rerank_qwen38_27b.jsonl',
    'results.json',
)
MODERNBERT_LARGE_PINNED_FILES = mv99.MODERNBERT_LARGE_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {
        **mv104.DEFAULT_EXPECTED_SHA256['mv84'],
        **{k: mv99.DEFAULT_EXPECTED_SHA256['mv84'][k] for k in MV84_FOLD_CKPT_FILES},
    },
    'mv90': dict(mv104.DEFAULT_EXPECTED_SHA256['mv90']),
    'mv92': dict(mv104.DEFAULT_EXPECTED_SHA256['mv92']),
    'mv94': dict(mv104.DEFAULT_EXPECTED_SHA256['mv94']),
    'mv104': dict(mv110.DEFAULT_EXPECTED_SHA256['mv104']),
    'mv110': {
        'freeze.json': 'f10a0bdd1cd6d858790f918b0bce67b33e71dc4ab6bd1385b388efba659c0502',
        'candidates_manifest.json': '974b6484fb787aa3eb3f861c6404cb669e8a46261af34765001096acd8cf396f',
        'rerank_qwen4_35b.jsonl': 'e8ae0cac314849ceeed2a1b8201d151b1c98e4728279c5d87225ab6afca576ea',
        'rerank_qwen38_27b.jsonl': 'cf13726a1721d5472a9f01cdf51df504d20c2336435518ae41e8973ec2449631',
        'results.json': '03b2e8ca51313f360f1e4776f388aed39fa99ffc626f0b066cc862b15f1ab203',
    },
    'modernbert_large': dict(mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']),
}

N_FOLDS = mv104.N_FOLDS  # 5
TOP_K_XENC = 40
TOP_K_MV110 = mv110.TOP_K_RERANK  # 20

# Cross-encoder fine-tuning hyperparameters
MAX_LENGTH = 256
EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.10
DROPOUT = 0.10
MAX_GRAD_NORM = 1.0
POS_WEIGHT_MAX = 20.0
FIT_SEED_BASE = 112000  # fold f uses seed 112000 + f

# Latency benchmark constants (RTX 3090 bfloat16, single-query top-40 batch)
LATENCY_WARMUP_QUERIES = 5
LATENCY_BENCH_QUERIES = 50
LATENCY_BUDGET_MS = 250.0
TIMING_SCOPE = 'gpu_top40_batch_forward_pass_with_h2d_copy_after_pretokenization'

# Evaluation & bootstrap constants
BOOT_SEED = 112100
BOOTSTRAP_DRAWS = 2000
LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
STD_ATOL = rescue.STD_ATOL
PARITY_ATOL = 1e-12

G07_2_RECALL_AT_5_BAR = 0.80
G07_2_RECALL_AT_5_CI_LO_BAR = 0.75
FAST_VS_SLOW_MARGIN = -0.02

BASELINE_ARMS = (
    'mv104_evprior_oof',
    'mv110_evprior_rerank_2m_qwen',
    'mv110_two_layer_evprior_qwen38_oof',
    'mv110_two_layer_evprior_2m_oof',
)
PRIMARY_ARMS = (
    'mv112_modernbert_xenc_oof',
    'two_layer_evprior_xenc_oof',
    'two_layer_evprior_xenc_qwen38_oof',
    'two_layer_evprior_xenc_qwen2m_oof',
)
ALL_ARMS = BASELINE_ARMS + PRIMARY_ARMS
DELTA_REF_ARMS = (
    'mv104_evprior_oof',
    'mv110_two_layer_evprior_qwen38_oof',
    'mv110_two_layer_evprior_2m_oof',
)

METRIC_KEYS = (
    'recall_at_5',
    'hit_at_5',
    'recall_at_1',
    'recall_at_20',
    'recall_at_40',
    'mrr',
    'ndcg_at_5',
    'same_section_hit_share',
)
DELTA_METRIC_KEYS = ('recall_at_5', 'hit_at_5', 'mrr', 'ndcg_at_5')

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-07.2 fine-tuned MV-84-init ModernBERT-large cross-encoder '
    'support retrieval rescue (hybrid_bge_bm25_evprior_oof top-40 -> 5-fold doc-held-out ModernBERT-large '
    'cross-encoder + fast/slow OOF L2-logistic fusion; Recall@5 >= 0.80 proposed bar, Round 224, D-023, '
    'D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9) on D-023-audited MV-84 (6,037 '
    'eval sentences / 24 docs / 327 sections / 5 verbatim folds + fold checkpoints), MV-90 cutoffs, '
    'MV-92 vectors, MV-94 funnel manifest, MV-104 frozen 250 all_eligible queries (74 mv94_b2_74_slice), '
    'and MV-110 frozen top-20 local-LLM rerank journals (zero new LLM calls; private test_half completely '
    'untouched; 100% offline I9; $0.00 USD cloud spend). NOT a G-07 pass and NOT MV-46 final operator-edited '
    'scheme; carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-112 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_lease_for_fit': (
        'Step 2 fit must run under gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python '
        '(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO); zero LLM calls are made ($0.00 USD).'
    ),
}

VERDICT_RULES = {
    'g07_2_xenc_rescue_bar_verdict': {
        'target': 'all_eligible recall_at_5 across the 4 primary MV-112 arms',
        'rescues_g07_2_bar': (
            'any of the 4 primary arms achieves recall_at_5 >= 0.80 AND recall_at_5.ci_lo >= 0.75 on all_eligible'
        ),
        'beats_mv110_below_g07_2_bar': (
            'otherwise, if any of the 4 primary arms has strictly positive delta_recall_at_5.ci_lo > 0.0 '
            'vs mv110_two_layer_evprior_qwen38_oof on all_eligible'
        ),
        'no_gain_over_mv110': 'otherwise',
    },
    'g07_2_fast_xenc_vs_slow_llm_verdict': {
        'target': 'two_layer_evprior_xenc_oof (fast-only) vs mv110_two_layer_evprior_qwen38_oof (slow LLM) on all_eligible',
        'fast_xenc_clears_or_matches_slow_llm': (
            'two_layer_evprior_xenc_oof achieves recall_at_5 >= mv110_two_layer_evprior_qwen38_oof.recall_at_5 '
            'OR paired delta_recall_at_5(two_layer_evprior_xenc_oof - mv110_two_layer_evprior_qwen38_oof).ci_lo >= -0.02 '
            'on all_eligible'
        ),
        'slow_llm_beats_fast_xenc_significantly': 'otherwise',
    },
    'g07_2_b2_slice_xenc_verdict': {
        'target': 'mv94_b2_74_slice recall_at_5 across the 4 primary MV-112 arms',
        'b2_slice_clears_g07_2_bar': (
            'any of the 4 primary arms achieves recall_at_5 >= 0.80 on mv94_b2_74_slice'
        ),
        'b2_slice_below_g07_2_bar': 'otherwise',
    },
    'xenc_latency_viability_verdict': {
        'target': 'Fold-0 ModernBERT-large single-query top-40 batched inference latency (median_ms)',
        'under_250ms_per_query': '0.0 < latency_benchmark.median_ms <= 250.0',
        'over_250ms_per_query': 'otherwise',
    },
}

_finite_float = mv104._finite_float
assert_mv84_fold_match = mv109.assert_mv84_fold_match
extract_mv84_encoder_state_dict = mv109.extract_mv84_encoder_state_dict
_cosine_warmup_lr_scale = mv109._cosine_warmup_lr_scale


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mv110.__file__).name: mtm._sha256_file(mv110.__file__),
        Path(mv109.__file__).name: mtm._sha256_file(mv109.__file__),
        Path(mv99.__file__).name: mtm._sha256_file(mv99.__file__),
        **mv104._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'fit_seed_base': FIT_SEED_BASE,
        'fit_fold_seeds': [FIT_SEED_BASE + f for f in range(N_FOLDS)],
        'boot_seed': BOOT_SEED,
        'b2_slice_boot_seed': BOOT_SEED + 1000,
        'mv84_init_seed': MV84_INIT_SEED,
    }


def _compute_pos_weight(n_pos: int, n_neg: int) -> float:
    """Compute BCE positive class weight capped at POS_WEIGHT_MAX (20.0)."""
    return float(min(float(n_neg) / float(max(int(n_pos), 1)), float(POS_WEIGHT_MAX)))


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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-112 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_candidates': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-112 build-candidates" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} build-candidates '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 45m -n "embed-write MV-112 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.{GATE} fit '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-112 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 37 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load, 0 weight loads)."""
    mv90_results_path = Path(mv90_results_path)
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv90', mv90_results_path.parent, (mv90_results_path.name,)),
        ('mv92', Path(mv92_dir), MV92_PINNED_FILES),
        ('mv94', Path(mv94_dir), MV94_PINNED_FILES),
        ('mv104', Path(mv104_dir), MV104_PINNED_FILES),
        ('mv110', Path(mv110_dir), MV110_PINNED_FILES),
        ('modernbert_large', Path(model_dir), MODERNBERT_LARGE_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 37 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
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
        'xenc_spec': {
            'backbone': 'ModernBERT-large (395M)',
            'mv84_fold_matched_init': True,
            'mv84_init_seed': MV84_INIT_SEED,
            'expected_mv84_encoder_keys': EXPECTED_MV84_ENCODER_KEYS_COUNT,
            'ignored_key_prefix': 'heads.',
            'input_format': '(query_text, candidate_text) pair sequence classification',
            'pooling': 'mean_non_pad_tokens',
            'hidden_size': HIDDEN_SIZE,
            'max_length': MAX_LENGTH,
            'truncation': True,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_share': WARMUP_SHARE,
            'scheduler': 'linear_warmup_10pct_plus_cosine_decay',
            'dropout': DROPOUT,
            'max_grad_norm': MAX_GRAD_NORM,
            'loss': 'BCEWithLogitsLoss(pos_weight=min(n_neg / max(n_pos, 1), 20.0))',
            'pos_weight_max': POS_WEIGHT_MAX,
            'precision_cuda': 'bfloat16_autocast',
            'n_folds': N_FOLDS,
            'fold_seed_formula': '112000 + fold_id',
            'zero_doc_leakage': True,
            'latency_spec': {
                'checkpoint_fold': 0,
                'batch_size': TOP_K_XENC,
                'warmup_queries': LATENCY_WARMUP_QUERIES,
                'n_bench_queries': LATENCY_BENCH_QUERIES,
                'cuda_synchronize': True,
                'budget_ms': LATENCY_BUDGET_MS,
                'timing_scope': TIMING_SCOPE,
            },
        },
        'evaluation_spec': {
            'position_blind_invariant': (
                'NO retriever, cross-encoder, or two-layer fusion uses paragraph distance, sentence-index distance, '
                'paragraph-index, or section-id features; same_section_hit_share is recorded strictly as a '
                'read-only diagnostic.'
            ),
            'query_population': (
                'Exact MV-104/MV-110 frozen 250 all_eligible grounded claim+evidence paragraphs '
                '(74 mv94_b2_74_slice) across 24 non-MV-33 discovery docs / 5 verbatim MV-84 folds, '
                'parity-locked <= 1e-12 against mv104-r313/results.json and mv110-r313/results.json '
                '(and 100% top-20 candidate ID match against mv110-r313/candidates_manifest.json).'
            ),
            'slices': ['all_eligible', 'mv94_b2_74_slice'],
            'stage1_retriever': 'hybrid_bge_bm25_evprior_oof',
            'top_k_xenc': TOP_K_XENC,
            'top_k_mv110': TOP_K_MV110,
            'baseline_arms': list(BASELINE_ARMS),
            'primary_arms': list(PRIMARY_ARMS),
            'all_arms': list(ALL_ARMS),
            'metrics': list(METRIC_KEYS),
            'delta_metrics': list(DELTA_METRIC_KEYS),
            'xenc_tie_break': '(-xenc_logit, -stage1_oof_score, eval_idx)',
            'two_layer_oof_spec': {
                'folds': N_FOLDS,
                'doc_held_out': True,
                'training_fold_standardization': True,
                'logistic_lambda': LOGISTIC_LAMBDA,
                'logistic_gtol': LOGISTIC_GTOL,
                'features_by_arm': {
                    'two_layer_evprior_xenc_oof': ['stage1_evprior_oof', 'xenc_logit_oof'],
                    'two_layer_evprior_xenc_qwen38_oof': [
                        'stage1_evprior_oof',
                        'xenc_logit_oof',
                        'in_top20',
                        'qwen38_rr_score_or_0',
                    ],
                    'two_layer_evprior_xenc_qwen2m_oof': [
                        'stage1_evprior_oof',
                        'xenc_logit_oof',
                        'in_top20',
                        'qwen4_rr_score_or_0',
                        'qwen38_rr_score_or_0',
                    ],
                },
            },
            'parity_atol': PARITY_ATOL,
            'g07_2_recall_at_5_bar': G07_2_RECALL_AT_5_BAR,
            'g07_2_recall_at_5_ci_lo_bar': G07_2_RECALL_AT_5_CI_LO_BAR,
            'fast_vs_slow_margin': FAST_VS_SLOW_MARGIN,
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
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-112 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ reads, 0 np.load, 0 weight loads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv112/freeze.json')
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
    req_groups = {'mv84', 'mv90', 'mv92', 'mv94', 'mv104', 'mv110', 'modernbert_large'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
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


# --- Step 2a: Build Stage-1 Top-40 Candidate Manifest with MV-104 & MV-110 Parity Locks --------------------------

def _per_query_metrics_k40(
    ranked_eval_idxs: list[int],
    pos_set: set[int],
    query_doc_sec: tuple[str, str],
    eval_rows: list[dict],
) -> dict[str, float]:
    n_pos = len(pos_set)
    top1 = ranked_eval_idxs[:1]
    top5 = ranked_eval_idxs[:5]
    top20 = ranked_eval_idxs[:TOP_K_MV110]
    top40 = ranked_eval_idxs[:TOP_K_XENC]

    r1 = sum(1 for ei in top1 if ei in pos_set) / float(n_pos)
    r5 = sum(1 for ei in top5 if ei in pos_set) / float(n_pos)
    r20 = sum(1 for ei in top20 if ei in pos_set) / float(n_pos)
    r40 = sum(1 for ei in top40 if ei in pos_set) / float(n_pos)
    h5 = 1.0 if any(ei in pos_set for ei in top5) else 0.0

    mrr = 0.0
    for rank, ei in enumerate(ranked_eval_idxs, start=1):
        if ei in pos_set:
            mrr = 1.0 / float(rank)
            break

    dcg5 = sum(
        (1.0 / math.log2(rank + 1.0)) for rank, ei in enumerate(top5, start=1) if ei in pos_set
    )
    idcg5 = sum(1.0 / math.log2(rank + 1.0) for rank in range(1, min(5, n_pos) + 1))
    ndcg5 = dcg5 / idcg5 if idcg5 > 0.0 else 0.0

    same_sec_share = (
        sum(1 for ei in top5 if (eval_rows[ei]['doc'], eval_rows[ei]['section']) == query_doc_sec) / float(len(top5))
        if top5
        else 0.0
    )
    return {
        'recall_at_5': r5,
        'hit_at_5': h5,
        'recall_at_1': r1,
        'recall_at_20': r20,
        'recall_at_40': r40,
        'mrr': mrr,
        'ndcg_at_5': ndcg5,
        'same_section_hit_share': same_sec_share,
    }


def _verify_mv110_stage1_parity(
    queries_raw: list[dict],
    per_query_fast: list[dict],
    eval_rows: list[dict],
    mv110_dir: Path,
) -> tuple[dict, dict]:
    """Verify 100% top-20 candidate ID match vs mv110/candidates_manifest.json and <= 1e-12 parity vs mv110/results.json."""
    man110 = mtm._load_json(Path(mv110_dir) / 'candidates_manifest.json', 'mv110/candidates_manifest.json')
    q110_list = man110.get('queries') or []
    if len(q110_list) != len(queries_raw):
        raise SystemExit(
            f'refused: query count mismatch vs mv110/candidates_manifest.json ({len(queries_raw)} vs {len(q110_list)})'
        )

    r5_all: list[float] = []
    r20_all: list[float] = []
    r5_b2: list[float] = []
    r20_b2: list[float] = []

    for q, q110, fscores in zip(queries_raw, q110_list, per_query_fast):
        if q['query_id'] != q110.get('query_id') or q['doc'] != q110.get('doc') or q['fold'] != q110.get('fold'):
            raise SystemExit(f'refused: mv110 manifest query identity mismatch on {q["query_id"]}')
        ev_scores = fscores['hybrid_bge_bm25_evprior_oof']
        ev_ranked = mv104._order_candidates(ev_scores, q['candidate_eval_idxs'])
        top20 = ev_ranked[:min(TOP_K_MV110, len(ev_ranked))]
        ref_top20 = [int(x) for x in (q110.get('stage1_top_k_eval_idxs') or [])]
        if top20 != ref_top20:
            raise SystemExit(
                f'refused: top-20 candidate IDs mismatch vs mv110/candidates_manifest.json on {q["query_id"]}'
            )
        ms = _per_query_metrics_k40(ev_ranked, set(q['pos_eval_idxs']), (q['doc'], q['section']), eval_rows)
        r5_all.append(ms['recall_at_5'])
        r20_all.append(ms['recall_at_20'])
        if q['in_mv94_b2_slice']:
            r5_b2.append(ms['recall_at_5'])
            r20_b2.append(ms['recall_at_20'])

    res110 = mtm._load_json(Path(mv110_dir) / 'results.json', 'mv110/results.json')
    checks: dict[str, dict[str, float]] = {}
    max_abs_diff = 0.0
    for slice_name, r5_vals, r20_vals in (
        ('all_eligible', r5_all, r20_all),
        ('mv94_b2_74_slice', r5_b2, r20_b2),
    ):
        ref_arm = (
            ((res110.get('slices') or {}).get(slice_name) or {})
            .get('arms', {})
            .get('mv104_evprior_oof', {})
        )
        for m_name, vals in (('recall_at_5', r5_vals), ('recall_at_20', r20_vals)):
            obs = float(np.mean(vals)) if vals else float('nan')
            ref = _finite_float((ref_arm.get(m_name) or {}).get('figure'))
            if ref is None or not math.isfinite(obs):
                raise SystemExit(f'refused: missing/non-finite MV-110 parity reference for {slice_name}.{m_name}')
            diff = abs(obs - ref)
            max_abs_diff = max(max_abs_diff, diff)
            checks[f'{slice_name}.mv104_evprior_oof.{m_name}'] = {
                'observed': obs,
                'mv110_ref': ref,
                'abs_diff': diff,
            }
            if diff > PARITY_ATOL:
                raise SystemExit(
                    f'refused: MV-110 Stage-1 parity mismatch on {slice_name}.{m_name}: '
                    f'obs={obs:.15f} vs ref={ref:.15f} (diff={diff:.3e} > {PARITY_ATOL:.1e})'
                )

    return man110, {
        'ok': True,
        'atol': PARITY_ATOL,
        'max_abs_diff': max_abs_diff,
        'checks': checks,
    }


def build_candidates(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 2a: Parity-lock MV-104 & MV-110 Stage-1 evprior OOF scores and build top-40 candidate manifest."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    (
        eval_rows,
        all_docs,
        fold_of_doc,
        queries_raw,
        per_query_fast,
        evprior_fold_info,
        mv104_parity,
    ) = mv110._reconstruct_mv104_queries_and_evprior(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
    )

    man110, mv110_parity = _verify_mv110_stage1_parity(queries_raw, per_query_fast, eval_rows, mv110_dir)
    q110_list = man110['queries']

    queries_out: list[dict] = []
    for q, q110, fscores in zip(queries_raw, q110_list, per_query_fast):
        cand_idxs = q['candidate_eval_idxs']
        pos_set = set(q['pos_eval_idxs'])
        ev_scores = fscores['hybrid_bge_bm25_evprior_oof']
        ev_ranked = mv104._order_candidates(ev_scores, cand_idxs)
        ev_score_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, ev_scores)}
        top_k_ei = ev_ranked[:min(TOP_K_XENC, len(ev_ranked))]
        mv110_top20_set = {int(ei) for ei in q110['stage1_top_k_eval_idxs']}

        xenc_cands = [
            {
                'eval_idx': int(ei),
                'doc': eval_rows[ei]['doc'],
                'section': eval_rows[ei]['section'],
                'para_idx': int(eval_rows[ei]['para_idx']),
                'stage1_rank': rank_idx,
                'stage1_oof_score': float(ev_score_by_ei[ei]),
                'in_mv110_top20': int(ei) in mv110_top20_set,
                'label': 1 if int(ei) in pos_set else 0,
                'text': eval_rows[ei]['text'],
            }
            for rank_idx, ei in enumerate(top_k_ei, start=1)
        ]
        queries_out.append({
            **q,
            'stage1_top_k_eval_idxs': top_k_ei,
            'xenc_candidates': xenc_cands,
        })

    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'n_eval_sentences': len(eval_rows),
        'n_all_eligible': len(queries_out),
        'n_mv94_b2_slice': sum(1 for q in queries_out if q['in_mv94_b2_slice']),
        'top_k_xenc': TOP_K_XENC,
        'top_k_mv110': TOP_K_MV110,
        'mv104_parity': mv104_parity,
        'mv110_parity': mv110_parity,
        'mv110_top20_exact_match': True,
        'evprior_oof_fold_info': evprior_fold_info,
        'queries': queries_out,
    }
    ood._atomic_json(out / 'candidates_manifest.json', manifest)
    return manifest


# --- Step 2b: 5-Fold Doc-Held-Out MV-84-Init ModernBERT-Large Cross-Encoder + Latency Benchmark ------------------

def _make_pair_cross_encoder(encoder: Any, dropout: float = DROPOUT):
    """Build binary cross-encoder sequence classifier on top of ModernBERT-large encoder."""
    import torch
    import torch.nn as nn

    class ModernBertPairCrossEncoder(nn.Module):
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

    return ModernBertPairCrossEncoder(encoder, dropout)


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Step 2b: 5-fold doc-held-out MV-84-init ModernBERT-large cross-encoder + top-40 latency benchmark."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'candidates_manifest.json', 'mv112/candidates_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: candidates_manifest.json freeze_sha256 mismatch')

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    use_bf16 = device_str.startswith('cuda')
    precision = 'bfloat16_autocast' if use_bf16 else 'float32'
    t_start = time.perf_counter()

    queries = manifest['queries']
    mv84_table_folds = mv99._load_mv84_table_fold_of_doc(mv84_dir)
    fold_of_doc: dict[str, int] = {}
    for q in queries:
        d = str(q['doc'])
        f = int(q['fold'])
        if d in fold_of_doc and fold_of_doc[d] != f:
            raise SystemExit(f'refused: inconsistent fold for doc {d}')
        fold_of_doc[d] = f
    for d, f in fold_of_doc.items():
        if mv84_table_folds.get(d) != f:
            raise SystemExit(f'refused: manifest fold mismatch vs mv84/table_compat.jsonl for doc {d}')
    mv84_plan_sha = ver['freeze']['upstream_sha256']['mv84']['plan.json']

    oof_queries: dict[str, dict] = {}
    fold_summaries: dict[str, dict] = {}
    latency_payload: dict | None = None

    def _predict_pairs(model: Any, tokenizer: Any, pairs: list[tuple[str, str]]) -> np.ndarray:
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start:start + batch_size]
                q_texts = [p[0] for p in batch]
                c_texts = [p[1] for p in batch]
                enc = tokenizer(
                    q_texts,
                    c_texts,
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

        tr_queries = [q for q in queries if int(q['fold']) != fold]
        va_queries = [q for q in queries if int(q['fold']) == fold]
        train_docs = sorted({str(q['doc']) for q in tr_queries})
        val_docs = sorted({str(q['doc']) for q in va_queries})
        if set(train_docs) & set(val_docs):
            raise SystemExit(f'refused: doc leakage detected in fold {fold}')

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
            expected_plan_sha256=mv84_plan_sha,
            expected_weights_sha256=expected_weights_sha,
        )

        tokenizer, encoder, n_enc_keys, ignored_heads = mv109._load_mv84_init_modernbert_large(model_dir, ckpt_path)
        model = _make_pair_cross_encoder(encoder, dropout=DROPOUT).to(device)

        train_examples: list[tuple[str, str, float]] = []
        for q in tr_queries:
            q_text = str(q['query_text'])
            for c in q['xenc_candidates']:
                train_examples.append((q_text, str(c['text']), float(c['label'])))
        n_train_pos = sum(1 for _, _, y in train_examples if y > 0.5)
        n_train_neg = len(train_examples) - n_train_pos
        pos_weight_val = _compute_pos_weight(n_train_pos, n_train_neg)

        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device),
        )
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
        grad_norms: list[float] = []
        ep_rng = random.Random(seed)
        for _ep in range(epochs):
            model.train()
            order = list(range(len(train_examples)))
            ep_rng.shuffle(order)
            ep_loss_vals: list[float] = []
            for start in range(0, len(order), batch_size):
                b_idx = order[start:start + batch_size]
                b_q = [train_examples[j][0] for j in b_idx]
                b_c = [train_examples[j][1] for j in b_idx]
                b_y = torch.tensor([train_examples[j][2] for j in b_idx], dtype=torch.float32, device=device)
                enc = tokenizer(
                    b_q,
                    b_c,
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
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM).item())
                grad_norms.append(gn)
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

        model.eval()
        n_val_pairs = 0
        for q in va_queries:
            q_text = str(q['query_text'])
            cands = q['xenc_candidates']
            pairs = [(q_text, str(c['text'])) for c in cands]
            n_val_pairs += len(pairs)
            logits_arr = _predict_pairs(model, tokenizer, pairs)
            if not np.all(np.isfinite(logits_arr)):
                raise SystemExit(f'refused: non-finite OOF xenc logits on {q["query_id"]}')
            probs_arr = g05._sigmoid(logits_arr)
            oof_queries[q['query_id']] = {
                'fold': fold,
                'candidates': [
                    {
                        'eval_idx': int(c['eval_idx']),
                        'xenc_logit': float(logits_arr[i]),
                        'xenc_prob': float(probs_arr[i]),
                    }
                    for i, c in enumerate(cands)
                ],
            }

        # Single-query top-40 batched inference latency benchmark on fold 0
        if fold == 0:
            gc.collect()
            if use_bf16:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            bench_pool = va_queries if va_queries else queries
            bench_queries = [bench_pool[i % len(bench_pool)] for i in range(LATENCY_BENCH_QUERIES)]
            pretok_batches = [
                tokenizer(
                    [str(bq['query_text'])] * len(bq['xenc_candidates']),
                    [str(c['text']) for c in bq['xenc_candidates']],
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors='pt',
                )
                for bq in bench_queries
            ]
            with torch.no_grad():
                for enc_w in pretok_batches[:LATENCY_WARMUP_QUERIES]:
                    _ = model(enc_w['input_ids'].to(device), enc_w['attention_mask'].to(device), use_bf16=use_bf16)
                if use_bf16:
                    torch.cuda.synchronize(device)
                lat_ms: list[float] = []
                for enc_b in pretok_batches:
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    _ = model(enc_b['input_ids'].to(device), enc_b['attention_mask'].to(device), use_bf16=use_bf16)
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    lat_ms.append((time.perf_counter() - t0) * 1000.0)
            lat_arr = np.asarray(lat_ms, dtype=np.float64)
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                if use_bf16 else 0.0
            )
            latency_payload = {
                'row': ROW,
                'gate': GATE,
                'freeze_sha256': ver['freeze_sha256'],
                'checkpoint_fold': 0,
                'device': device_str,
                'card': torch.cuda.get_device_name(device) if use_bf16 else None,
                'precision': precision,
                'batch_size_candidates': TOP_K_XENC,
                'timing_scope': TIMING_SCOPE,
                'n_warmup': min(LATENCY_WARMUP_QUERIES, len(pretok_batches)),
                'n_bench': len(pretok_batches),
                'median_ms': float(np.median(lat_arr)),
                'p95_ms': float(np.percentile(lat_arr, 95)),
                'mean_ms': float(np.mean(lat_arr)),
                'pct_under_250ms': float(np.mean(lat_arr <= LATENCY_BUDGET_MS) * 100.0),
                'peak_vram_mb': peak_vram_mb,
            }
            ood._atomic_json(out / 'latency_benchmark.json', latency_payload)

        fold_summaries[str(fold)] = {
            'seed': seed,
            'mv84_init_checkpoint': ckpt_rel,
            'mv84_encoder_keys_loaded': n_enc_keys,
            'mv84_ignored_head_keys': len(ignored_heads),
            'n_train_docs': len(train_docs),
            'n_val_docs': len(val_docs),
            'zero_doc_leakage': True,
            'n_train_pairs': len(train_examples),
            'n_train_pos': n_train_pos,
            'n_train_neg': n_train_neg,
            'pos_weight': pos_weight_val,
            'n_val_pairs': n_val_pairs,
            'epoch_losses': epoch_losses,
            'mean_grad_norm': float(np.mean(grad_norms)) if grad_norms else 0.0,
            'max_grad_norm': float(np.max(grad_norms)) if grad_norms else 0.0,
            'wall_seconds': time.perf_counter() - fold_t0,
        }

        del model, encoder
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if len(oof_queries) != len(queries):
        raise SystemExit(f'refused: OOF xenc predictions cover {len(oof_queries)}/{len(queries)} queries')

    oof_payload = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'zero_doc_leakage': True,
        'n_queries': len(oof_queries),
        'queries': oof_queries,
    }
    oof_path = out / 'oof_xenc_scores.json'
    ood._atomic_json(oof_path, oof_payload)

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'oof_xenc_scores_sha256': mtm._sha256_file(oof_path),
        'lease_id': slow._active_lease_id(),
        'device': device_str,
        'precision': precision,
        'zero_doc_leakage_verified': True,
        'mv84_fold_doc_match_verified': True,
        'n_docs': len(fold_of_doc),
        'n_queries': len(queries),
        'n_folds': N_FOLDS,
        'epochs': epochs,
        'batch_size': batch_size,
        'wall_seconds': time.perf_counter() - t_start,
        'fold_summaries': fold_summaries,
        'latency_benchmark': latency_payload,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2c: 5-Fold OOF Two-Layer Fusion, Evaluation & Exhaustive 4-Axis Verdicts ------------------------------

def _eval_slice(
    indices: list[int],
    query_docs: list[str],
    all_docs: list[str],
    arm_metrics: dict[str, dict[str, np.ndarray]],
    *,
    draws: int,
    seed: int,
) -> dict:
    s_docs = [query_docs[i] for i in indices]
    arms_out: dict[str, dict] = {}
    for a_idx, arm in enumerate(ALL_ARMS):
        arms_out[arm] = {}
        for m_idx, mk in enumerate(METRIC_KEYS):
            vals = arm_metrics[arm][mk][indices]
            arms_out[arm][mk] = slow._cluster_boot_stat(
                s_docs, all_docs, mv104._wmean_fn(vals), draws=draws, seed=seed + a_idx * 10 + m_idx,
            )

    delta_pairs = tuple(
        (p_arm, ref_arm)
        for p_arm in PRIMARY_ARMS
        for ref_arm in DELTA_REF_ARMS
    )
    deltas_out: dict[str, dict] = {}
    for d_idx, (arm_a, arm_b) in enumerate(delta_pairs):
        key = f'{arm_a}_minus_{arm_b}'
        deltas_out[key] = {}
        for m_idx, mk in enumerate(DELTA_METRIC_KEYS):
            diff = arm_metrics[arm_a][mk][indices] - arm_metrics[arm_b][mk][indices]
            deltas_out[key][mk] = slow._cluster_boot_stat(
                s_docs, all_docs, mv104._wmean_fn(diff), draws=draws, seed=seed + 500 + d_idx * 10 + m_idx,
            )

    return {'n_queries': len(indices), 'arms': arms_out, 'deltas': deltas_out}


def evaluate_verdicts(slices: dict, latency_benchmark: dict | None = None) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdicts (fail-closed on None/NaN/inf/bool)."""
    all_sl = (slices or {}).get('all_eligible') or {}
    b2_sl = (slices or {}).get('mv94_b2_74_slice') or {}
    all_arms = all_sl.get('arms') or {}
    all_deltas = all_sl.get('deltas') or {}
    b2_arms = b2_sl.get('arms') or {}

    def _r5_stat(arms_map: dict, arm: str) -> tuple[float | None, float | None]:
        st = (arms_map.get(arm) or {}).get('recall_at_5') or {}
        return _finite_float(st.get('figure')), _finite_float(st.get('ci_lo'))

    def _delta_r5_lo(key: str) -> float | None:
        return _finite_float(((all_deltas.get(key) or {}).get('recall_at_5') or {}).get('ci_lo'))

    # Axis 1: g07_2_xenc_rescue_bar_verdict
    rescues = False
    beats = False
    for arm in PRIMARY_ARMS:
        fig, lo = _r5_stat(all_arms, arm)
        if fig is not None and fig >= G07_2_RECALL_AT_5_BAR and lo is not None and lo >= G07_2_RECALL_AT_5_CI_LO_BAR:
            rescues = True
        d_lo = _delta_r5_lo(f'{arm}_minus_mv110_two_layer_evprior_qwen38_oof')
        if d_lo is not None and d_lo > 0.0:
            beats = True

    if rescues:
        v_rescue = 'rescues_g07_2_bar'
    elif beats:
        v_rescue = 'beats_mv110_below_g07_2_bar'
    else:
        v_rescue = 'no_gain_over_mv110'

    # Axis 2: g07_2_fast_xenc_vs_slow_llm_verdict
    fast_r5, _ = _r5_stat(all_arms, 'two_layer_evprior_xenc_oof')
    slow_r5, _ = _r5_stat(all_arms, 'mv110_two_layer_evprior_qwen38_oof')
    fast_minus_slow_lo = _delta_r5_lo('two_layer_evprior_xenc_oof_minus_mv110_two_layer_evprior_qwen38_oof')
    if (
        (fast_r5 is not None and slow_r5 is not None and fast_r5 >= slow_r5)
        or (fast_minus_slow_lo is not None and fast_minus_slow_lo >= FAST_VS_SLOW_MARGIN)
    ):
        v_fast_vs_slow = 'fast_xenc_clears_or_matches_slow_llm'
    else:
        v_fast_vs_slow = 'slow_llm_beats_fast_xenc_significantly'

    # Axis 3: g07_2_b2_slice_xenc_verdict
    b2_clears = any(
        (fig := _r5_stat(b2_arms, arm)[0]) is not None and fig >= G07_2_RECALL_AT_5_BAR
        for arm in PRIMARY_ARMS
    )
    v_b2 = 'b2_slice_clears_g07_2_bar' if b2_clears else 'b2_slice_below_g07_2_bar'

    # Axis 4: xenc_latency_viability_verdict
    med_ms = _finite_float((latency_benchmark or {}).get('median_ms'))
    if med_ms is not None and 0.0 < med_ms <= LATENCY_BUDGET_MS:
        v_lat = 'under_250ms_per_query'
    else:
        v_lat = 'over_250ms_per_query'

    return {
        'g07_2_xenc_rescue_bar_verdict': v_rescue,
        'g07_2_fast_xenc_vs_slow_llm_verdict': v_fast_vs_slow,
        'g07_2_b2_slice_xenc_verdict': v_b2,
        'xenc_latency_viability_verdict': v_lat,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2c: Evaluate all 8 arms (4 parity-locked baselines + 4 primary MV-112 arms) and emit 4-axis verdicts."""
    out = Path(out)
    mv110_dir = Path(mv110_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'candidates_manifest.json', 'mv112/candidates_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: candidates_manifest.json freeze_sha256 mismatch')

    oof_xenc = mtm._load_json(out / 'oof_xenc_scores.json', 'mv112/oof_xenc_scores.json')
    if oof_xenc.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: oof_xenc_scores.json freeze_sha256 mismatch')

    latency_bench = mtm._load_json(out / 'latency_benchmark.json', 'mv112/latency_benchmark.json')
    if latency_bench.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: latency_benchmark.json freeze_sha256 mismatch')

    (
        eval_rows,
        all_docs,
        _,
        queries_raw,
        per_query_fast,
        _,
        mv104_parity,
    ) = mv110._reconstruct_mv104_queries_and_evprior(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
    )
    if list(manifest.get('all_docs') or []) != all_docs:
        raise SystemExit('refused: all_docs mismatch between candidates_manifest.json and mv84')

    man110, mv110_stage1_parity = _verify_mv110_stage1_parity(queries_raw, per_query_fast, eval_rows, mv110_dir)
    res110 = mtm._load_json(mv110_dir / 'results.json', 'mv110/results.json')

    queries = manifest['queries']
    q110_list = man110['queries']
    if len(queries) != len(queries_raw) or len(q110_list) != len(queries):
        raise SystemExit('refused: query count mismatch across manifests')

    # Load MV-110 ok rerank journals (reused, zero new LLM calls)
    journals_110: dict[str, dict[str, dict]] = {}
    for arm in mv110.MODEL_ARMS:
        journals_110[arm] = mv96._load_ok_journal(mv110_dir / f'rerank_{arm}.jsonl', f'mv110/rerank_{arm}.jsonl')
        for q in queries:
            if q['query_id'] not in journals_110[arm]:
                raise SystemExit(f'refused: missing MV-110 ok rerank journal entry for {arm} on {q["query_id"]}')

    n_q = len(queries)
    arm_metrics: dict[str, dict[str, np.ndarray]] = {
        arm: {mk: np.zeros(n_q, dtype=np.float64) for mk in METRIC_KEYS}
        for arm in ALL_ARMS
    }

    # MV-110 two-layer baseline reconstruction arrays (top-20)
    X110_q38_list: list[np.ndarray] = []
    X110_2m_list: list[np.ndarray] = []
    y110_list: list[np.ndarray] = []
    top20_eis_per_q: list[list[int]] = []
    tail20_per_q: list[list[int]] = []

    # MV-112 two-layer fusion arrays (top-40)
    X112_fast_list: list[np.ndarray] = []
    X112_q38_list: list[np.ndarray] = []
    X112_2m_list: list[np.ndarray] = []
    y112_list: list[np.ndarray] = []
    top40_eis_per_q: list[list[int]] = []
    tail40_per_q: list[list[int]] = []
    s1_map_per_q: list[dict[int, float]] = []
    q_folds: list[int] = []

    oof_q_map = oof_xenc.get('queries') or {}

    for q_idx, (q, q110, fscores) in enumerate(zip(queries, q110_list, per_query_fast)):
        qid = q['query_id']
        cand_idxs = q['candidate_eval_idxs']
        pos_set = set(q['pos_eval_idxs'])
        q_doc_sec = (q['doc'], q['section'])
        q_folds.append(int(q['fold']))

        ev_scores = fscores['hybrid_bge_bm25_evprior_oof']
        ev_ranked = mv104._order_candidates(ev_scores, cand_idxs)
        ev_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, ev_scores)}
        s1_map_per_q.append(ev_by_ei)

        # 1. Baseline: mv104_evprior_oof
        ms_base = _per_query_metrics_k40(ev_ranked, pos_set, q_doc_sec, eval_rows)
        for mk, val in ms_base.items():
            arm_metrics['mv104_evprior_oof'][mk][q_idx] = val

        # 2. Reconstruct MV-110 top-20 rerank features & mv110_evprior_rerank_2m_qwen
        top20_cands = q110['rerank_candidates']
        top20_eis = [int(c['eval_idx']) for c in top20_cands]
        top20_set = set(top20_eis)
        tail20 = [ei for ei in ev_ranked if ei not in top20_set]
        top20_eis_per_q.append(top20_eis)
        tail20_per_q.append(tail20)

        p4 = journals_110['qwen4_35b'][qid]
        p38 = journals_110['qwen38_27b'][qid]
        r_q4 = mv110._rank_single_model_candidates(top20_cands, p4)
        r_q38 = mv110._rank_single_model_candidates(top20_cands, p38)
        r_2m = mv110._rank_borda_2m(r_q4, r_q38, ev_by_ei)

        ms_2m = _per_query_metrics_k40(r_2m + tail20, pos_set, q_doc_sec, eval_rows)
        for mk, val in ms_2m.items():
            arm_metrics['mv110_evprior_rerank_2m_qwen'][mk][q_idx] = val

        rank_q4_map = {ei: r for r, ei in enumerate(r_q4, start=1)}
        rank_q38_map = {ei: r for r, ei in enumerate(r_q38, start=1)}
        sc_q4_map = {
            int(c['eval_idx']): float(p4['support_scores'][str(i)]) / 10.0
            for i, c in enumerate(top20_cands, start=1)
        }
        sc_q38_map = {
            int(c['eval_idx']): float(p38['support_scores'][str(i)]) / 10.0
            for i, c in enumerate(top20_cands, start=1)
        }

        s1_20 = np.asarray([ev_by_ei[ei] for ei in top20_eis], dtype=np.float64)
        rr_q4_20 = np.asarray([1.0 / float(rank_q4_map[ei]) for ei in top20_eis], dtype=np.float64)
        ns_q4_20 = np.asarray([sc_q4_map[ei] for ei in top20_eis], dtype=np.float64)
        rr_q38_20 = np.asarray([1.0 / float(rank_q38_map[ei]) for ei in top20_eis], dtype=np.float64)
        ns_q38_20 = np.asarray([sc_q38_map[ei] for ei in top20_eis], dtype=np.float64)
        X110_q38_list.append(np.column_stack([s1_20, rr_q38_20, ns_q38_20]))
        X110_2m_list.append(np.column_stack([s1_20, rr_q4_20, ns_q4_20, rr_q38_20, ns_q38_20]))
        y110_list.append(np.asarray([1.0 if ei in pos_set else 0.0 for ei in top20_eis], dtype=np.float64))

        # 3. Load OOF cross-encoder scores for MV-112 top-40 candidates
        oof_entry = oof_q_map.get(qid)
        if not isinstance(oof_entry, dict):
            raise SystemExit(f'refused: missing oof_xenc_scores entry for {qid}')
        xenc_by_ei: dict[int, float] = {}
        for rec in oof_entry.get('candidates') or []:
            ei_val = int(rec['eval_idx'])
            lg = _finite_float(rec.get('xenc_logit'))
            if lg is None:
                raise SystemExit(f'refused: non-finite xenc_logit for {qid} eval_idx={ei_val}')
            xenc_by_ei[ei_val] = lg

        top40_cands = q['xenc_candidates']
        top40_eis = [int(c['eval_idx']) for c in top40_cands]
        top40_set = set(top40_eis)
        if set(xenc_by_ei.keys()) != top40_set:
            raise SystemExit(f'refused: oof_xenc_scores candidate set mismatch for {qid}')
        tail40 = [ei for ei in ev_ranked if ei not in top40_set]
        top40_eis_per_q.append(top40_eis)
        tail40_per_q.append(tail40)

        # Primary arm 1: mv112_modernbert_xenc_oof
        xenc_ranked = sorted(
            top40_eis,
            key=lambda ei: (-float(xenc_by_ei[ei]), -float(ev_by_ei[ei]), int(ei)),
        )
        ms_xenc = _per_query_metrics_k40(xenc_ranked + tail40, pos_set, q_doc_sec, eval_rows)
        for mk, val in ms_xenc.items():
            arm_metrics['mv112_modernbert_xenc_oof'][mk][q_idx] = val

        # Build feature matrices for MV-112 top-40 two-layer OOF arms
        s1_40 = np.asarray([ev_by_ei[ei] for ei in top40_eis], dtype=np.float64)
        xenc_40 = np.asarray([xenc_by_ei[ei] for ei in top40_eis], dtype=np.float64)
        in_top20_40 = np.asarray([1.0 if ei in top20_set else 0.0 for ei in top40_eis], dtype=np.float64)
        q4_rr_40 = np.asarray(
            [(1.0 / float(rank_q4_map[ei])) if ei in rank_q4_map else 0.0 for ei in top40_eis],
            dtype=np.float64,
        )
        q38_rr_40 = np.asarray(
            [(1.0 / float(rank_q38_map[ei])) if ei in rank_q38_map else 0.0 for ei in top40_eis],
            dtype=np.float64,
        )
        X112_fast_list.append(np.column_stack([s1_40, xenc_40]))
        X112_q38_list.append(np.column_stack([s1_40, xenc_40, in_top20_40, q38_rr_40]))
        X112_2m_list.append(np.column_stack([s1_40, xenc_40, in_top20_40, q4_rr_40, q38_rr_40]))
        y112_list.append(np.asarray([1.0 if ei in pos_set else 0.0 for ei in top40_eis], dtype=np.float64))

    # Reconstruct MV-110 two-layer baselines & parity-check <= 1e-12 vs mv110/results.json
    for b_arm, X_list in (
        ('mv110_two_layer_evprior_qwen38_oof', X110_q38_list),
        ('mv110_two_layer_evprior_2m_oof', X110_2m_list),
    ):
        probs_per_q, _ = mv110._fit_two_layer_oof(X_list, y110_list, q_folds, arm_name=b_arm, n_folds=N_FOLDS)
        for q_idx, (q, probs) in enumerate(zip(queries, probs_per_q)):
            top20_eis = top20_eis_per_q[q_idx]
            ev_by_ei = s1_map_per_q[q_idx]
            order = sorted(
                range(len(top20_eis)),
                key=lambda i: (-float(probs[i]), -float(ev_by_ei[top20_eis[i]]), int(top20_eis[i])),
            )
            top_ranked = [top20_eis[i] for i in order]
            ms = _per_query_metrics_k40(
                top_ranked + tail20_per_q[q_idx],
                set(q['pos_eval_idxs']),
                (q['doc'], q['section']),
                eval_rows,
            )
            for mk, val in ms.items():
                arm_metrics[b_arm][mk][q_idx] = val

    # Parity-check MV-110 baselines against mv110/results.json (<= 1e-12)
    all_idx = list(range(n_q))
    b2_idx = [i for i, q in enumerate(queries) if q['in_mv94_b2_slice']]
    mv110_parity_checks = dict(mv110_stage1_parity['checks'])
    mv110_max_diff = float(mv110_stage1_parity['max_abs_diff'])
    mv110_arm_map = (
        ('mv110_evprior_rerank_2m_qwen', 'evprior_rerank_2m_qwen'),
        ('mv110_two_layer_evprior_qwen38_oof', 'two_layer_evprior_qwen38_oof'),
        ('mv110_two_layer_evprior_2m_oof', 'two_layer_evprior_2m_oof'),
    )
    for slice_name, sl_idx in (('all_eligible', all_idx), ('mv94_b2_74_slice', b2_idx)):
        ref_arms_map = ((res110.get('slices') or {}).get(slice_name) or {}).get('arms') or {}
        for local_arm, ref_arm_name in mv110_arm_map:
            ref_arm = ref_arms_map.get(ref_arm_name) or {}
            for m_name in ('recall_at_5', 'mrr', 'ndcg_at_5'):
                obs = float(np.mean(arm_metrics[local_arm][m_name][sl_idx])) if sl_idx else float('nan')
                ref = _finite_float((ref_arm.get(m_name) or {}).get('figure'))
                if ref is None or not math.isfinite(obs):
                    raise SystemExit(
                        f'refused: missing/non-finite MV-110 parity reference for {slice_name}.{ref_arm_name}.{m_name}'
                    )
                diff = abs(obs - ref)
                mv110_max_diff = max(mv110_max_diff, diff)
                mv110_parity_checks[f'{slice_name}.{ref_arm_name}.{m_name}'] = {
                    'observed': obs,
                    'mv110_ref': ref,
                    'abs_diff': diff,
                }
                if diff > PARITY_ATOL:
                    raise SystemExit(
                        f'refused: MV-110 parity mismatch on {slice_name}.{ref_arm_name}.{m_name}: '
                        f'obs={obs:.15f} vs ref={ref:.15f} (diff={diff:.3e} > {PARITY_ATOL:.1e})'
                    )
    mv110_parity = {
        'ok': True,
        'atol': PARITY_ATOL,
        'max_abs_diff': mv110_max_diff,
        'checks': mv110_parity_checks,
    }

    # Fit 3 strictly doc-held-out 5-fold L2-logistic MV-112 two-layer fusion arms (top-40)
    two_layer_fold_info: dict[str, dict] = {}
    for tl_arm, X_list in (
        ('two_layer_evprior_xenc_oof', X112_fast_list),
        ('two_layer_evprior_xenc_qwen38_oof', X112_q38_list),
        ('two_layer_evprior_xenc_qwen2m_oof', X112_2m_list),
    ):
        probs_per_q, f_info = mv110._fit_two_layer_oof(X_list, y112_list, q_folds, arm_name=tl_arm, n_folds=N_FOLDS)
        two_layer_fold_info[tl_arm] = f_info
        for q_idx, (q, probs) in enumerate(zip(queries, probs_per_q)):
            top40_eis = top40_eis_per_q[q_idx]
            ev_by_ei = s1_map_per_q[q_idx]
            order = sorted(
                range(len(top40_eis)),
                key=lambda i: (-float(probs[i]), -float(ev_by_ei[top40_eis[i]]), int(top40_eis[i])),
            )
            top_ranked = [top40_eis[i] for i in order]
            ms = _per_query_metrics_k40(
                top_ranked + tail40_per_q[q_idx],
                set(q['pos_eval_idxs']),
                (q['doc'], q['section']),
                eval_rows,
            )
            for mk, val in ms.items():
                arm_metrics[tl_arm][mk][q_idx] = val

    q_docs = [q['doc'] for q in queries]
    slices_res = {
        'all_eligible': _eval_slice(
            all_idx, q_docs, all_docs, arm_metrics, draws=bootstrap_draws, seed=BOOT_SEED,
        ),
        'mv94_b2_74_slice': _eval_slice(
            b2_idx, q_docs, all_docs, arm_metrics, draws=bootstrap_draws, seed=BOOT_SEED + 1000,
        ),
    }
    verdicts = evaluate_verdicts(slices_res, latency_bench)

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g07_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': ver['freeze_sha256'],
        'bootstrap_draws': bootstrap_draws,
        'mv104_parity': mv104_parity,
        'mv110_parity': mv110_parity,
        'two_layer_oof_fold_info': two_layer_fold_info,
        'latency_benchmark': latency_bench,
        'slices': slices_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f'{ROW}: D-112 G-07.2 Fine-Tuned MV-84-Init ModernBERT-Large Cross-Encoder Support Retrieval Rescue',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv90-results', type=Path, default=MV90_RESULTS_PATH)
        p.add_argument('--mv92-dir', type=Path, default=MV92_DIR)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv104-dir', type=Path, default=MV104_DIR)
        p.add_argument('--mv110-dir', type=Path, default=MV110_DIR)
        p.add_argument('--model-dir', type=Path, default=MODEL_DIR)
        p.add_argument('--record', type=Path, default=RECORD)

    p_frz = sub.add_parser('freeze')
    _add_common(p_frz)

    p_vf = sub.add_parser('verify-freeze')
    _add_common(p_vf)
    p_vf.add_argument('--allow-step2-outputs', action='store_true')

    p_bc = sub.add_parser('build-candidates')
    _add_common(p_bc)

    p_fit = sub.add_parser('fit')
    _add_common(p_fit)
    p_fit.add_argument('--epochs', type=int, default=EPOCHS)
    p_fit.add_argument('--batch-size', type=int, default=BATCH_SIZE)

    p_ev = sub.add_parser('evaluate')
    _add_common(p_ev)
    p_ev.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    if args.cmd == 'freeze':
        obj = freeze(
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            model_dir=args.model_dir,
            out=args.out,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
        )
        print(json.dumps({'ok': True, 'row': obj['row'], 'gate': obj['gate']}, indent=2))
    elif args.cmd == 'verify-freeze':
        obj = verify_freeze(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            model_dir=args.model_dir,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
            allow_step2_outputs=bool(args.allow_step2_outputs),
        )
        out_summary = {k: v for k, v in obj.items() if k != 'freeze'}
        print(json.dumps(out_summary, indent=2))
    elif args.cmd == 'build-candidates':
        man = build_candidates(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            model_dir=args.model_dir,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
        )
        print(json.dumps({
            'ok': True,
            'n_all_eligible': man['n_all_eligible'],
            'n_mv94_b2_slice': man['n_mv94_b2_slice'],
            'top_k_xenc': man['top_k_xenc'],
            'mv104_parity_max_abs_diff': man['mv104_parity']['max_abs_diff'],
            'mv110_parity_max_abs_diff': man['mv110_parity']['max_abs_diff'],
            'mv110_top20_exact_match': man['mv110_top20_exact_match'],
        }, indent=2))
    elif args.cmd == 'fit':
        s = fit(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            model_dir=args.model_dir,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print(json.dumps({
            'ok': True,
            'n_queries': s['n_queries'],
            'zero_doc_leakage_verified': s['zero_doc_leakage_verified'],
            'latency_median_ms': (s.get('latency_benchmark') or {}).get('median_ms'),
        }, indent=2))
    elif args.cmd == 'evaluate':
        res = evaluate(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            model_dir=args.model_dir,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
            bootstrap_draws=args.bootstrap_draws,
        )
        print(json.dumps({'ok': True, 'verdicts': res['verdicts']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
