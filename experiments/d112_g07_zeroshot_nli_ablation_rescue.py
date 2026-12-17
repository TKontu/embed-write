"""MV-116: D-112 G-07.3 Zero-Shot Pretrained FactCG-DeBERTa-v3-Large +
DeBERTa-v3-large-mnli-fever-anli-ling-wanli Unsupported-Claim & Evidence-Ablation Rescue.

Reuses MV-104/MV-103/MV-114's exact frozen 250 all_eligible grounded claim+evidence paragraphs
(500 paired intact vs ablated items, including MV-94/MV-103's exact 74-pair B2 parity slice
[148 items], plus MV-94/MV-103's 374 unperturbed B1 C5_high_conf paragraphs across 24 non-MV-33
discovery docs / 5 verbatim MV-84 folds; zero oracle peeking; zero fine-tuning; zero new LLM
calls; private test_half untouched; 100% offline I9; $0.00 USD) to test whether:
  (1) zero-shot pretrained factual-grounding and NLI cross-encoders
      (``yaxili96/FactCG-DeBERTa-v3-Large`` and
      ``MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli``) scoring
      ``(premise=e, hypothesis=c*)`` over section-wide and intra-paragraph contexts (with primary
      claim ``c*`` chosen strictly from MV-84 OOF role probabilities, zero oracle peeking) rescue
      the proposed G-07.3 evidence-ablation bar and/or match slow MV-103 at ``<= 250 ms/paragraph``,
  (2) zero-new-LLM-cost strictly 5-fold doc-held-out OOF L2-logistic fusions combining section-only
      FactCG/NLI features with reused audited MV-103 decoupled-grounding scores
      (``two_layer_nli_decoupled_qwen38_oof``, ``two_layer_nli_decoupled_qwen2m_oof``) improve
      upon slow MV-103.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112,
D-115, I9) — NOT a G-07 pass, NOT MV-46's final operator-edited scheme, carries zero
expert/operator judgment, keeps private test_half completely untouched, and decides nothing for
MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 22 pinned
upstream files as raw bytes (resolving HF snapshot symlinks via ``os.path.realpath``). They NEVER
parse any upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER load model weights, run
0 GPU jobs, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv116-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-07 passes::

    python -m experiments.d112_g07_zeroshot_nli_ablation_rescue freeze --out /work/embed-write/output/moves/mv116-r313
    python -m experiments.d112_g07_zeroshot_nli_ablation_rescue verify-freeze --out /work/embed-write/output/moves/mv116-r313
    python -m experiments.d112_g07_zeroshot_nli_ablation_rescue score --out /work/embed-write/output/moves/mv116-r313
    python -m experiments.d112_g07_zeroshot_nli_ablation_rescue evaluate --out /work/embed-write/output/moves/mv116-r313
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g07_fast_unsupported_ablation as mv114
from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from experiments import d112_mv99_funnel_and_decoupled_grounding as mv103
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-116'
GATE = 'd112_g07_zeroshot_nli_ablation_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g07-zeroshot-nli-ablation-rescue-v1'

MV84_DIR = mv114.MV84_DIR
MV94_DIR = mv114.MV94_DIR
MV103_DIR = mv114.MV103_DIR
MV104_DIR = mv114.MV104_DIR
TRAIN_PYTHON = mv114.TRAIN_PYTHON

FACTCG_MODEL_ID = mv115.FACTCG_MODEL_ID
FACTCG_MODEL_DIR = mv115.FACTCG_MODEL_DIR
NLI_MODEL_ID = mv115.NLI_MODEL_ID
NLI_MODEL_DIR = mv115.NLI_MODEL_DIR

OUT = Path('/work/embed-write/output/moves/mv116-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'zeroshot_ablation_scores.npz',
    'score_summary.json',
    'latency_benchmark.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'plan.json',
    'predictions.npz',
    'sections_compat.jsonl',
    'table_compat.jsonl',
)
MV94_PINNED_FILES = mv114.MV94_PINNED_FILES
MV103_PINNED_FILES = mv114.MV103_PINNED_FILES
MV104_PINNED_FILES = mv114.MV104_PINNED_FILES
HF_SNAPSHOT_PINNED_FILES = mv115.HF_SNAPSHOT_PINNED_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {k: mv114.DEFAULT_EXPECTED_SHA256['mv84'][k] for k in MV84_PINNED_FILES},
    'mv94': dict(mv114.DEFAULT_EXPECTED_SHA256['mv94']),
    'mv103': dict(mv114.DEFAULT_EXPECTED_SHA256['mv103']),
    'mv104': dict(mv114.DEFAULT_EXPECTED_SHA256['mv104']),
    'factcg': dict(mv115.DEFAULT_EXPECTED_SHA256['factcg']),
    'deberta_nli': dict(mv115.DEFAULT_EXPECTED_SHA256['deberta_nli']),
}

N_FOLDS = mv114.N_FOLDS  # 5
BOOT_SEED = 116100
BOOTSTRAP_DRAWS = 2000

# Zero-shot scoring & polarity constants
MAX_LENGTH = 512
SCORE_BATCH_SIZE = 32
FACTCG_GROUNDED_LABEL_IDX = mv115.FACTCG_GROUNDED_LABEL_IDX  # 1
FACTCG_UNGROUNDED_LABEL_IDX = mv115.FACTCG_UNGROUNDED_LABEL_IDX  # 0
NLI_ENTAIL_LABEL_IDX = mv115.NLI_ENTAIL_LABEL_IDX  # 0
NLI_NEUTRAL_LABEL_IDX = mv115.NLI_NEUTRAL_LABEL_IDX  # 1
NLI_CONTRA_LABEL_IDX = mv115.NLI_CONTRA_LABEL_IDX  # 2
POLARITY_ENTAILED_PAIR = mv115.POLARITY_ENTAILED_PAIR
POLARITY_CONTRADICTED_PAIR = mv115.POLARITY_CONTRADICTED_PAIR
UNSUPPORTED_ROLES = g05.UNSUPPORTED_ROLES

# Latency benchmark constants (RTX 3090 bfloat16/float16, single-paragraph section-context batch)
LATENCY_WARMUP_PARAGRAPHS = 5
LATENCY_BENCH_PARAGRAPHS = 50
LATENCY_BUDGET_MS = 250.0
TIMING_SCOPE = 'gpu_single_paragraph_section_context_batch_forward_pass_with_h2d_copy_after_pretokenization'

# Evaluation & verdict constants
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

FAST_ZEROSHOT_ARMS = (
    'factcg_sec_zeroshot',
    'deberta_nli_sec_zeroshot',
    'fast_zeroshot_nli_sec_oof',
    'fast_zeroshot_nli_para_sec_oof',
)
TWO_LAYER_ARMS = (
    'two_layer_nli_decoupled_qwen38_oof',
    'two_layer_nli_decoupled_qwen2m_oof',
)
PRIMARY_ARMS = FAST_ZEROSHOT_ARMS + TWO_LAYER_ARMS
MV103_BASELINE_ARMS = (
    'mv103_decoupled_qwen38_27b',
    'mv103_decoupled_qwen4_35b',
    'mv103_decoupled_2m_qwen',
)

FEATURE_KEYS = (
    'sec_max_factcg_grounded_logit',
    'sec_mean_top2_factcg_grounded_logit',
    'sec_max_nli_entail_minus_contra',
    'sec_max_nli_entail_logit',
    'sec_min_nli_contra_logit',
    'sec_max_nli_contra_logit',
    'para_max_factcg_grounded_logit',
    'para_max_nli_entail_minus_contra',
    'para_context_empty',
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-07.3 zero-shot pretrained FactCG-DeBERTa-v3-Large + '
    'DeBERTa-v3-large-mnli-fever-anli-ling-wanli unsupported-claim & evidence-ablation rescue '
    '(100% offline I9, $0.00 USD, zero fine-tuning, zero new LLM calls, D-023, D-034, D-039, '
    'D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9) on MV-104/MV-103/MV-114 exact frozen '
    '250 all_eligible grounded claim+evidence paragraphs (500 paired intact vs ablated items, '
    'including MV-94/MV-103 exact 74-pair B2 parity slice and length-controlled len_ge2_both '
    'diagnostic slice) and MV-94/MV-103 374 unperturbed B1 C5_high_conf paragraphs across 24 '
    'non-MV-33 discovery docs / 5 verbatim MV-84 folds (private test_half completely untouched). '
    'NOT a G-07 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator '
    'judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-116 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_and_cpu_leases_zero_llm_calls': (
        'Step 2 score must run under gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python '
        '(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO, thread-capped at 4 per D-081); '
        'Step 2 evaluate runs on CPU under gq -c cpu:4 (thread-capped at 4). ZERO fine-tuning, ZERO LLM calls.'
    ),
}

VERDICT_RULES = {
    'g07_3_zeroshot_nli_ablation_verdict': {
        'target': '4 fast/zero-shot arms ablation_roc_auc on all_eligible_250 and mv94_b2_74_slice',
        'zeroshot_nli_clears_ablation_bar': (
            'any of the 4 fast/zero-shot arms achieves ablation_roc_auc >= 0.65 AND ci_lo > 0.55 '
            'on BOTH all_eligible_250 and mv94_b2_74_slice'
        ),
        'zeroshot_nli_clears_all_eligible_only': (
            'else if any of the 4 fast/zero-shot arms achieves ablation_roc_auc >= 0.65 AND ci_lo > 0.55 '
            'on all_eligible_250'
        ),
        'zeroshot_nli_ablation_weak_or_null': 'otherwise',
    },
    'g07_3_zeroshot_nli_vs_slow_verdict': {
        'target': '4 fast/zero-shot arms and 2 two-layer arms vs mv103_decoupled_qwen38_27b on mv94_b2_74_slice',
        'fast_nli_matches_or_beats_slow_mv103': (
            'on mv94_b2_74_slice, any of the 4 fast/zero-shot arms achieves '
            'ablation_roc_auc >= mv103_decoupled_qwen38_27b.ablation_roc_auc '
            'OR paired delta_ablation_roc_auc.ci_lo >= -0.05'
        ),
        'two_layer_nli_beats_slow_mv103': (
            'else if either two_layer_nli_decoupled_qwen38_oof or two_layer_nli_decoupled_qwen2m_oof '
            'achieves strictly positive paired delta_ablation_roc_auc.ci_lo > 0.0 vs '
            'mv103_decoupled_qwen38_27b on mv94_b2_74_slice'
        ),
        'slow_mv103_remains_superior': 'otherwise',
    },
    'g07_3_zeroshot_nli_b1_volume_verdict': {
        'target': 'ablation-verified fast/zero-shot arms B1 374 C5_high_conf paragraphs flags_per_doc',
        'fast_nli_reduces_b1_to_actionable_bar': (
            'any fast/zero-shot arm with ablation_roc_auc >= 0.65 and ci_lo > 0.55 on all_eligible_250 '
            'achieves 0.0 <= b1_flags_per_doc <= 10.0 at p >= 0.50'
        ),
        'fast_nli_high_conf_reduces_b1_to_actionable_bar': (
            'else if any such ablation-verified fast/zero-shot arm achieves '
            '0.0 <= b1_flags_per_doc_at_07 <= 10.0 at p >= 0.70'
        ),
        'fast_nli_b1_unrescued_or_insensitive': 'otherwise',
    },
    'nli_ablation_latency_viability_verdict': {
        'target': 'RTX 3090 single-paragraph section-context batched pure-inference median_ms for both FactCG and DeBERTa-NLI',
        'under_250ms_per_paragraph': (
            'both factcg.median_ms and deberta_nli.median_ms are strictly finite > 0.0 (non-bool) '
            'AND min(factcg.median_ms, deberta_nli.median_ms) <= 250.0'
        ),
        'over_250ms_per_paragraph': 'otherwise',
    },
}

check_factcg_polarity_logits = mv115.check_factcg_polarity_logits
check_nli_polarity_logits = mv115.check_nli_polarity_logits
_is_finite_num = mv114._is_finite_num


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mv114.__file__).name: mtm._sha256_file(mv114.__file__),
        Path(mv115.__file__).name: mtm._sha256_file(mv115.__file__),
        Path(mv103.__file__).name: mtm._sha256_file(mv103.__file__),
        Path(mv96.__file__).name: mtm._sha256_file(mv96.__file__),
        Path(slow.__file__).name: mtm._sha256_file(slow.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(preregistration.__file__).name: mtm._sha256_file(preregistration.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {'boot': BOOT_SEED}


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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-116 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'score': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 20m -n "embed-write MV-116 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.{GATE} score '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-116 evaluate" -- '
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
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 22 pinned upstream files strictly by raw-byte SHA-256 via realpath (0 JSON/NPZ/weight loads)."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv94', Path(mv94_dir), MV94_PINNED_FILES),
        ('mv103', Path(mv103_dir), MV103_PINNED_FILES),
        ('mv104', Path(mv104_dir), MV104_PINNED_FILES),
        ('factcg', Path(factcg_dir), HF_SNAPSHOT_PINNED_FILES),
        ('deberta_nli', Path(nli_dir), HF_SNAPSHOT_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = mv115._verify_file_hashes_realpath(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 22 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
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
        'gpu_runs': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'scoring_spec': {
            'zero_shot_only': True,
            'fine_tuning': False,
            'local_files_only': True,
            'factcg_model_id': FACTCG_MODEL_ID,
            'factcg_grounded_label_idx': FACTCG_GROUNDED_LABEL_IDX,
            'factcg_ungrounded_label_idx': FACTCG_UNGROUNDED_LABEL_IDX,
            'nli_model_id': NLI_MODEL_ID,
            'nli_entail_label_idx': NLI_ENTAIL_LABEL_IDX,
            'nli_neutral_label_idx': NLI_NEUTRAL_LABEL_IDX,
            'nli_contra_label_idx': NLI_CONTRA_LABEL_IDX,
            'polarity_controls': {
                'entailed_pair': list(POLARITY_ENTAILED_PAIR),
                'contradicted_pair': list(POLARITY_CONTRADICTED_PAIR),
            },
            'primary_claim_selection': {
                'rule': 'argmax_{s in p} sum_{r in UNSUPPORTED_ROLES} p_mv84_oof(s, r), tie-broken by earliest in_para_idx',
                'unsupported_roles': sorted(UNSUPPORTED_ROLES),
                'zero_oracle_peeking': True,
            },
            'pair_order': '(premise=e in section(p) \\ {c*}, hypothesis=c*)',
            'max_length': MAX_LENGTH,
            'truncation': True,
            'batch_size': SCORE_BATCH_SIZE,
            'precision_cuda': 'bfloat16_or_float16_autocast',
            'intra_para_empty_fallback': '0.0 with explicit para_context_empty indicator',
            'aggregated_features': list(FEATURE_KEYS),
            'latency_spec': {
                'models': ['factcg', 'deberta_nli'],
                'scope': 'single_paragraph_section_context_batch',
                'warmup_paragraphs': LATENCY_WARMUP_PARAGRAPHS,
                'n_bench_paragraphs': LATENCY_BENCH_PARAGRAPHS,
                'cuda_synchronize': True,
                'budget_ms': LATENCY_BUDGET_MS,
                'timing_scope': TIMING_SCOPE,
            },
        },
        'evaluation_spec': {
            'n_folds': N_FOLDS,
            'fast_zeroshot_arms': list(FAST_ZEROSHOT_ARMS),
            'two_layer_arms': list(TWO_LAYER_ARMS),
            'primary_arms': list(PRIMARY_ARMS),
            'mv103_baseline_arms': list(MV103_BASELINE_ARMS),
            'parity_atol': PARITY_ATOL,
            'logistic_lambda': LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'standalone_calibration': (
                'factcg_sec_zeroshot (-sec_max_factcg_grounded_logit) and deberta_nli_sec_zeroshot '
                '(-sec_max_nli_entail_minus_contra) use raw zero-shot scores for rank-invariant '
                'ROC-AUC/PR-AUC/within_pair_acc and strictly 5-fold doc-held-out OOF Platt calibration '
                'for p>=0.50 / p>=0.70 flag rates and B1 volume.'
            ),
            'features_by_arm': {
                'factcg_sec_zeroshot': ['-sec_max_factcg_grounded_logit'],
                'deberta_nli_sec_zeroshot': ['-sec_max_nli_entail_minus_contra'],
                'fast_zeroshot_nli_sec_oof': [
                    'sec_max_factcg_grounded_logit',
                    'sec_mean_top2_factcg_grounded_logit',
                    'sec_max_nli_entail_logit',
                    'sec_max_nli_contra_logit',
                ],
                'fast_zeroshot_nli_para_sec_oof': [
                    'sec_max_factcg_grounded_logit',
                    'sec_mean_top2_factcg_grounded_logit',
                    'sec_max_nli_entail_logit',
                    'sec_max_nli_contra_logit',
                    'para_max_factcg_grounded_logit',
                    'para_max_nli_entail_minus_contra',
                    'para_context_empty',
                ],
                'two_layer_nli_decoupled_qwen38_oof': [
                    'sec_max_factcg_grounded_logit',
                    'sec_mean_top2_factcg_grounded_logit',
                    'sec_max_nli_entail_logit',
                    'sec_max_nli_contra_logit',
                    'mv103_decoupled_qwen38_score',
                ],
                'two_layer_nli_decoupled_qwen2m_oof': [
                    'sec_max_factcg_grounded_logit',
                    'sec_mean_top2_factcg_grounded_logit',
                    'sec_max_nli_entail_logit',
                    'sec_max_nli_contra_logit',
                    'mv103_decoupled_qwen4_score',
                    'mv103_decoupled_qwen38_score',
                ],
            },
            'mv103_score_definition': 'evidence_absence = (10 - evidence_support_score) / 10.0',
            'b1_thresholds': [SCORE_GATE_050, SCORE_GATE_070],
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
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-116 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ/weight reads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv116/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called', 'model_weights_loaded'):
        if frz.get(flag) is not False:
            raise SystemExit(f'refused: Step 1 freeze.json must record {flag}=false')
    if frz.get('gpu_runs') != 0 or frz.get('requests_sent') != 0 or frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json must record gpu_runs=0, requests_sent=0, cloud_spend_usd=0.0')
    if frz.get('bootstrap_draws') != BOOTSTRAP_DRAWS:
        raise SystemExit('refused: Step 1 freeze.json bootstrap_draws mismatch')
    if (frz.get('scoring_spec') or {}).get('factcg_grounded_label_idx') != FACTCG_GROUNDED_LABEL_IDX:
        raise SystemExit('refused: Step 1 freeze.json factcg_grounded_label_idx mismatch')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv84', 'mv94', 'mv103', 'mv104', 'factcg', 'deberta_nli'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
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
        'gpu_runs': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'freeze': frz,
    }


# --- Step 2: Zero-Leakage Primary-Claim Selection & Dataset Reconstruction ----------------------------------------

def select_primary_claim_and_contexts(
    target_para_sentences: list[str],
    section_paragraphs: list[list[str]],
    target_para_idx: int,
    orig_para_sentences: list[str],
    orig_para_claim_probs: list[float],
) -> dict[str, Any]:
    """Select primary claim c* strictly from MV-84 OOF role probabilities (zero oracle peeking) and build contexts."""
    if not target_para_sentences:
        raise SystemExit('refused: target paragraph is empty')
    if len(orig_para_sentences) != len(orig_para_claim_probs):
        raise SystemExit('refused: orig_para_sentences and orig_para_claim_probs length mismatch')
    if not (0 <= target_para_idx < len(section_paragraphs)):
        raise SystemExit(f'refused: target_para_idx={target_para_idx} out of bounds for {len(section_paragraphs)} paragraphs')
    if list(section_paragraphs[target_para_idx]) != list(target_para_sentences):
        raise SystemExit('refused: section_paragraphs[target_para_idx] does not match target_para_sentences')

    # Deterministic subsequence match of target paragraph sentences back to intact MV-84 OOF rows
    # without ever inspecting pos_eval_idxs or condition label.
    matched_probs: list[float] = []
    cursor = 0
    for sent in target_para_sentences:
        found = -1
        for j in range(cursor, len(orig_para_sentences)):
            if orig_para_sentences[j] == sent:
                found = j
                break
        if found < 0:
            raise SystemExit('refused: target paragraph sentence could not be matched to intact MV-84 paragraph rows')
        p_val = float(orig_para_claim_probs[found])
        if not math.isfinite(p_val):
            raise SystemExit('refused: non-finite MV-84 OOF claim probability')
        matched_probs.append(p_val)
        cursor = found + 1

    # argmax with strict > so ties break to earliest in_para_idx
    best_idx = 0
    best_prob = matched_probs[0]
    for i in range(1, len(matched_probs)):
        if matched_probs[i] > best_prob:
            best_prob = matched_probs[i]
            best_idx = i

    primary_claim = target_para_sentences[best_idx]
    para_context: list[str] = []
    sec_context: list[str] = []
    sec_in_para_mask: list[bool] = []
    for p_i, para in enumerate(section_paragraphs):
        for s_i, s in enumerate(para):
            if p_i == target_para_idx and s_i == best_idx:
                continue
            in_p = (p_i == target_para_idx)
            sec_context.append(str(s))
            sec_in_para_mask.append(in_p)
            if in_p:
                para_context.append(str(s))

    return {
        'primary_claim': primary_claim,
        'primary_local_idx': best_idx,
        'primary_claim_prob': best_prob,
        'n_para_sents': len(target_para_sentences),
        'para_context': para_context,
        'para_context_empty': len(para_context) == 0,
        'sec_context': sec_context,
        'sec_in_para_mask': sec_in_para_mask,
    }


def _extract_mv84_role_classes(plan: dict[str, Any]) -> list[str]:
    """Extract role classes from mv84/plan.json, supporting both top-level roles and legacy heads.role.classes."""
    if not isinstance(plan, dict):
        raise SystemExit('refused: mv84/plan.json must be a JSON object')

    def _validate(val: Any, label: str) -> list[str]:
        if not isinstance(val, list) or not val or not all(isinstance(x, str) and bool(x.strip()) for x in val):
            raise SystemExit(f'refused: mv84/plan.json {label} must be a non-empty list of strings')
        return list(val)

    top_roles: list[str] | None = None
    if 'roles' in plan and plan['roles'] is not None:
        top_roles = _validate(plan['roles'], 'roles')

    legacy_roles: list[str] | None = None
    heads = plan.get('heads')
    role_head = heads.get('role') if isinstance(heads, dict) else None
    if isinstance(role_head, dict) and 'classes' in role_head and role_head['classes'] is not None:
        legacy_roles = _validate(role_head['classes'], 'heads.role.classes')

    if top_roles is None and legacy_roles is None:
        raise SystemExit('refused: mv84/plan.json missing roles and heads.role.classes')
    if top_roles is not None and legacy_roles is not None and top_roles != legacy_roles:
        raise SystemExit('refused: mv84/plan.json roles disagrees with heads.role.classes')
    return top_roles if top_roles is not None else legacy_roles  # type: ignore[return-value]


def _load_mv116_dataset(
    mv84_dir: Path,
    mv94_dir: Path,
    mv103_dir: Path,
    mv104_dir: Path,
) -> dict[str, Any]:
    """Reconstruct MV-104/MV-103/MV-94 pairs & B1 items with MV-84 OOF claim probabilities and section contexts."""
    mv84_dir = Path(mv84_dir)
    mv94_dir = Path(mv94_dir)
    mv103_dir = Path(mv103_dir)
    mv104_dir = Path(mv104_dir)

    plan = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    role_classes = _extract_mv84_role_classes(plan)
    unsupported_role_idxs = [i for i, r in enumerate(role_classes) if r in UNSUPPORTED_ROLES]
    if not unsupported_role_idxs:
        raise SystemExit('refused: mv84/plan.json contains none of UNSUPPORTED_ROLES')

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
    section_paragraphs_by_sec: dict[tuple[str, str], list[list[str]]] = {}
    section_global_idxs_by_sec: dict[tuple[str, str], list[list[int]]] = {}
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
            section_paragraphs_by_sec[(doc, sec)] = sec_paras
            section_global_idxs_by_sec[(doc, sec)] = sec_gidxs
    total_sec_sents = global_idx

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
        mean_role = p_role_all.mean(axis=0)
        claim_prob_all = mean_role[:, unsupported_role_idxs].sum(axis=1)

    section_claim_probs_by_sec: dict[tuple[str, str], list[list[float]]] = {
        sec_key: [
            [float(claim_prob_all[g]) for g in p_gidxs]
            for p_gidxs in sec_gidxs
        ]
        for sec_key, sec_gidxs in section_global_idxs_by_sec.items()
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
                raise SystemExit(f'refused: mv104 query {q["query_id"]} eval_idx {ei} paragraph mismatch')
        rem_text = ' '.join(eval_rows[ei]['text'] for ei in rem_sorted)
        if rem_text != str(q['query_text']):
            raise SystemExit(f'refused: reconstructed rem_text mismatch vs mv104 query_text for {q["query_id"]}')

        sec_key = (doc, sec)
        if sec_key not in section_paragraphs_by_sec or not (0 <= p_idx < len(section_paragraphs_by_sec[sec_key])):
            raise SystemExit(f'refused: mv104 query {q["query_id"]} paragraph {(doc, sec, p_idx)} missing')

        sec_paras = section_paragraphs_by_sec[sec_key]
        orig_frame = list(sec_paras[p_idx])
        orig_probs = list(section_claim_probs_by_sec[sec_key][p_idx])
        pos_in_para_set = {int(eval_rows[ei]['in_para_idx']) for ei in pos_idxs}
        ablated_frame = [s for i, s in enumerate(orig_frame) if i not in pos_in_para_set]

        intact_text = ' '.join(orig_frame)
        ablated_text = ' '.join(ablated_frame)
        p_key = (doc, sec, p_idx)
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

        intact_sec = [list(p) for p in sec_paras]
        ablated_sec = [list(p) for p in sec_paras]
        ablated_sec[p_idx] = list(ablated_frame)

        intact_ctx = select_primary_claim_and_contexts(
            target_para_sentences=orig_frame,
            section_paragraphs=intact_sec,
            target_para_idx=p_idx,
            orig_para_sentences=orig_frame,
            orig_para_claim_probs=orig_probs,
        )
        ablated_ctx = select_primary_claim_and_contexts(
            target_para_sentences=ablated_frame,
            section_paragraphs=ablated_sec,
            target_para_idx=p_idx,
            orig_para_sentences=orig_frame,
            orig_para_claim_probs=orig_probs,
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
            'intact_n_sents': len(orig_frame),
            'ablated_n_sents': len(ablated_frame),
            'intact_ctx': intact_ctx,
            'ablated_ctx': ablated_ctx,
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
        if sec_key not in section_paragraphs_by_sec or not (0 <= t_p103 < len(section_paragraphs_by_sec[sec_key])):
            raise SystemExit(f'refused: B1 item {it103["item_id"]} paragraph {(doc, sec, t_p103)} missing from mv84')
        orig_frame = list(section_paragraphs_by_sec[sec_key][t_p103])
        orig_probs = list(section_claim_probs_by_sec[sec_key][t_p103])
        item_paras = [[str(s) for s in p] for p in it103['paragraphs']]
        target_frame = list(item_paras[t_p103])
        b1_ctx = select_primary_claim_and_contexts(
            target_para_sentences=target_frame,
            section_paragraphs=item_paras,
            target_para_idx=t_p103,
            orig_para_sentences=orig_frame,
            orig_para_claim_probs=orig_probs,
        )
        b1_items.append({
            'item_id': str(it103['item_id']),
            'doc': doc,
            'section': sec,
            'para_idx': t_p103,
            'fold': int(mv84_fold_of_doc[doc]),
            'n_sents': len(target_frame),
            'ctx': b1_ctx,
        })

    return {
        'all_docs': all_docs,
        'fold_of_doc': mv84_fold_of_doc,
        'pairs': pairs,
        'b1_items': b1_items,
    }


# --- Step 2a: Zero-Shot Pretrained Scoring & RTX 3090 Latency Benchmark ------------------------------------------

def _score_and_benchmark_model(
    model_dir: Path,
    model_key: str,
    items_ctx: list[dict[str, Any]],
    *,
    batch_size: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    polarity_kind: str,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Load local offline HF cross-encoder, verify polarity, score all section-context pairs, and benchmark latency."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True).to(device)
    model.eval()

    def _run_batch(premises: list[str], hypotheses: list[str]) -> np.ndarray:
        enc = tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt',
        )
        ctx = torch.autocast('cuda', dtype=amp_dtype) if use_amp else torch.autocast('cpu', enabled=False)
        with torch.no_grad(), ctx:
            out = model(
                input_ids=enc['input_ids'].to(device),
                attention_mask=enc['attention_mask'].to(device),
            )
            logits = out.logits.float().detach().cpu().numpy().astype(np.float64)
        return logits

    # 1. Fail-closed synthetic polarity verification before touching real data
    pol_pairs = [POLARITY_ENTAILED_PAIR, POLARITY_CONTRADICTED_PAIR]
    pol_logits = _run_batch([p[0] for p in pol_pairs], [p[1] for p in pol_pairs])
    if polarity_kind == 'factcg':
        polarity_info = check_factcg_polarity_logits(pol_logits, expected_grounded_idx=FACTCG_GROUNDED_LABEL_IDX)
        n_classes = 2
    elif polarity_kind == 'deberta_nli':
        polarity_info = check_nli_polarity_logits(pol_logits, id2label=dict(model.config.id2label))
        n_classes = 3
    else:
        raise SystemExit(f'refused: unknown polarity_kind={polarity_kind}')

    # 2. Score all (premise=e, hypothesis=c*) pairs across all items
    all_premises: list[str] = []
    all_hypotheses: list[str] = []
    for ctx_item in items_ctx:
        c_star = str(ctx_item['primary_claim'])
        for prem in ctx_item['sec_context']:
            all_premises.append(str(prem))
            all_hypotheses.append(c_star)

    chunks: list[np.ndarray] = []
    for start in range(0, len(all_premises), batch_size):
        end = start + batch_size
        chunks.append(_run_batch(all_premises[start:end], all_hypotheses[start:end]))
    all_logits = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, n_classes), dtype=np.float64)
    if not np.all(np.isfinite(all_logits)):
        raise SystemExit(f'refused: non-finite logits produced by {model_key}')

    # 3. Single-paragraph section-context batched pure-inference latency benchmark
    non_empty = [c for c in items_ctx if len(c['sec_context']) > 0]
    if not non_empty:
        raise SystemExit(f'refused: no non-empty section contexts for {model_key} latency benchmark')

    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    bench_items = [non_empty[i % len(non_empty)] for i in range(LATENCY_BENCH_PARAGRAPHS)]
    pretok_batches = [
        tokenizer(
            [str(e) for e in b['sec_context']],
            [str(b['primary_claim'])] * len(b['sec_context']),
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt',
        )
        for b in bench_items
    ]
    ctx = torch.autocast('cuda', dtype=amp_dtype) if use_amp else torch.autocast('cpu', enabled=False)
    with torch.no_grad():
        for enc_w in pretok_batches[:LATENCY_WARMUP_PARAGRAPHS]:
            with ctx:
                _ = model(
                    input_ids=enc_w['input_ids'].to(device),
                    attention_mask=enc_w['attention_mask'].to(device),
                )
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        lat_ms: list[float] = []
        for enc_b in pretok_batches:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with ctx:
                _ = model(
                    input_ids=enc_b['input_ids'].to(device),
                    attention_mask=enc_b['attention_mask'].to(device),
                )
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(lat_ms, dtype=np.float64)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == 'cuda' else 0.0
    )
    lat_info = {
        'model_key': model_key,
        'n_warmup': min(LATENCY_WARMUP_PARAGRAPHS, len(pretok_batches)),
        'n_bench': len(pretok_batches),
        'median_ms': float(np.median(lat_arr)),
        'p95_ms': float(np.percentile(lat_arr, 95)),
        'mean_ms': float(np.mean(lat_arr)),
        'pct_under_250ms': float(np.mean(lat_arr <= LATENCY_BUDGET_MS) * 100.0),
        'peak_vram_mb': peak_vram_mb,
    }

    del model, tokenizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return all_logits, polarity_info, lat_info


def _aggregate_item_features(
    items_ctx: list[dict[str, Any]],
    factcg_grounded_logits: np.ndarray,
    nli_entail_logits: np.ndarray,
    nli_contra_logits: np.ndarray,
    nli_entail_minus_contra: np.ndarray,
) -> dict[str, np.ndarray]:
    """Aggregate per-pair FactCG/NLI logits into per-item section-wide and intra-paragraph features."""
    n = len(items_ctx)
    out: dict[str, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k in FEATURE_KEYS}
    cursor = 0
    for idx, ctx_item in enumerate(items_ctx):
        m = len(ctx_item['sec_context'])
        if m == 0:
            out['para_context_empty'][idx] = 1.0
            continue
        sl = slice(cursor, cursor + m)
        cursor += m

        fcg = factcg_grounded_logits[sl]
        nli_ent = nli_entail_logits[sl]
        nli_con = nli_contra_logits[sl]
        nli_diff = nli_entail_minus_contra[sl]

        out['sec_max_factcg_grounded_logit'][idx] = float(np.max(fcg))
        if m >= 2:
            top2 = np.partition(fcg, -2)[-2:]
            out['sec_mean_top2_factcg_grounded_logit'][idx] = float(np.mean(top2))
        else:
            out['sec_mean_top2_factcg_grounded_logit'][idx] = float(fcg[0])
        out['sec_max_nli_entail_minus_contra'][idx] = float(np.max(nli_diff))
        out['sec_max_nli_entail_logit'][idx] = float(np.max(nli_ent))
        out['sec_min_nli_contra_logit'][idx] = float(np.min(nli_con))
        out['sec_max_nli_contra_logit'][idx] = float(np.max(nli_con))

        in_para = np.asarray(ctx_item['sec_in_para_mask'], dtype=bool)
        if np.any(in_para):
            out['para_max_factcg_grounded_logit'][idx] = float(np.max(fcg[in_para]))
            out['para_max_nli_entail_minus_contra'][idx] = float(np.max(nli_diff[in_para]))
            out['para_context_empty'][idx] = 0.0
        else:
            out['para_max_factcg_grounded_logit'][idx] = 0.0
            out['para_max_nli_entail_minus_contra'][idx] = 0.0
            out['para_context_empty'][idx] = 1.0

    if cursor != len(factcg_grounded_logits):
        raise SystemExit(f'refused: aggregated pair count mismatch cursor={cursor} != {len(factcg_grounded_logits)}')
    return out


def score(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    batch_size: int = SCORE_BATCH_SIZE,
) -> dict:
    """Step 2a: Score all 500 intact/ablated + 374 B1 items zero-shot with FactCG & DeBERTa-NLI + latency benchmark."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    ds = _load_mv116_dataset(mv84_dir=mv84_dir, mv94_dir=mv94_dir, mv103_dir=mv103_dir, mv104_dir=mv104_dir)
    pairs = ds['pairs']
    b1_items = ds['b1_items']
    n_pairs = len(pairs)
    n_b1 = len(b1_items)

    # Order: [intact_0..N-1, ablated_0..N-1, b1_0..M-1]
    all_ctx: list[dict[str, Any]] = (
        [p['intact_ctx'] for p in pairs]
        + [p['ablated_ctx'] for p in pairs]
        + [it['ctx'] for it in b1_items]
    )

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    use_amp = device_str.startswith('cuda')
    if use_amp and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        precision = 'bfloat16_autocast'
    elif use_amp:
        amp_dtype = torch.float16
        precision = 'float16_autocast'
    else:
        amp_dtype = torch.float32
        precision = 'float32'

    t0 = time.perf_counter()

    factcg_logits, factcg_pol, factcg_lat = _score_and_benchmark_model(
        Path(factcg_dir),
        'factcg',
        all_ctx,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        polarity_kind='factcg',
    )
    factcg_grounded_logit = factcg_logits[:, FACTCG_GROUNDED_LABEL_IDX] - factcg_logits[:, FACTCG_UNGROUNDED_LABEL_IDX]

    nli_logits, nli_pol, nli_lat = _score_and_benchmark_model(
        Path(nli_dir),
        'deberta_nli',
        all_ctx,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        polarity_kind='deberta_nli',
    )
    nli_entail_logit = nli_logits[:, NLI_ENTAIL_LABEL_IDX]
    nli_contra_logit = nli_logits[:, NLI_CONTRA_LABEL_IDX]
    nli_entail_minus_contra = nli_entail_logit - nli_contra_logit

    agg = _aggregate_item_features(
        all_ctx,
        factcg_grounded_logit,
        nli_entail_logit,
        nli_contra_logit,
        nli_entail_minus_contra,
    )

    save_dict: dict[str, Any] = {
        'freeze_sha256': np.asarray(ver['freeze_sha256']),
        'pair_ids': np.asarray([p['query_id'] for p in pairs], dtype=str),
        'b1_item_ids': np.asarray([it['item_id'] for it in b1_items], dtype=str),
        'intact_n_sents': np.asarray([int(p['intact_n_sents']) for p in pairs], dtype=np.int64),
        'ablated_n_sents': np.asarray([int(p['ablated_n_sents']) for p in pairs], dtype=np.int64),
        'b1_n_sents': np.asarray([int(it['n_sents']) for it in b1_items], dtype=np.int64),
    }
    for fk in FEATURE_KEYS:
        arr = agg[fk]
        save_dict[f'intact_{fk}'] = arr[:n_pairs]
        save_dict[f'ablated_{fk}'] = arr[n_pairs:2 * n_pairs]
        save_dict[f'b1_{fk}'] = arr[2 * n_pairs:]

    npz_path = out / 'zeroshot_ablation_scores.npz'
    tmp_npz = out / 'zeroshot_ablation_scores.tmp.npz'
    np.savez(tmp_npz, **save_dict)
    os.replace(tmp_npz, npz_path)
    npz_sha = mtm._sha256_file(npz_path)

    latency_payload = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'device': device_str,
        'card': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'precision': precision,
        'timing_scope': TIMING_SCOPE,
        'n_warmup': LATENCY_WARMUP_PARAGRAPHS,
        'n_bench': LATENCY_BENCH_PARAGRAPHS,
        'factcg': factcg_lat,
        'deberta_nli': nli_lat,
        'min_median_ms': float(min(factcg_lat['median_ms'], nli_lat['median_ms'])),
    }
    ood._atomic_json(out / 'latency_benchmark.json', latency_payload)

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'zeroshot_ablation_scores_sha256': npz_sha,
        'lease_id': slow._active_lease_id(),
        'device': device_str,
        'precision': precision,
        'n_pairs': n_pairs,
        'n_b1_items': n_b1,
        'n_total_items': len(all_ctx),
        'n_total_scored_sentence_pairs': int(len(factcg_grounded_logit)),
        'factcg_grounded_label_idx': FACTCG_GROUNDED_LABEL_IDX,
        'factcg_polarity_check': factcg_pol,
        'deberta_nli_polarity_check': nli_pol,
        'wall_seconds': time.perf_counter() - t0,
        'latency_benchmark': latency_payload,
    }
    ood._atomic_json(out / 'score_summary.json', summary)
    return summary


# --- Step 2b: Evaluation, Parity Lock & Exhaustive 4-Axis Verdicts -----------------------------------------------

_verify_upstream_parity = mv114._verify_upstream_parity


def evaluate_verdicts(
    all_eligible_250: dict,
    mv94_b2_74_slice: dict,
    b1_unperturbed_374: dict,
    latency_benchmark: dict | None,
) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdicts for MV-116 (strictly fail-closed on None/NaN/inf/bool)."""
    ae_arms = all_eligible_250.get('arms', {}) if isinstance(all_eligible_250, dict) else {}
    b2_arms = mv94_b2_74_slice.get('arms', {}) if isinstance(mv94_b2_74_slice, dict) else {}
    b2_diffs = mv94_b2_74_slice.get('paired_diffs', {}) if isinstance(mv94_b2_74_slice, dict) else {}
    b1_arms = b1_unperturbed_374.get('arms', {}) if isinstance(b1_unperturbed_374, dict) else {}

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

    def _b1_means(arm: str) -> tuple[object, object]:
        blk = b1_arms.get(arm) if isinstance(b1_arms, dict) else None
        if not isinstance(blk, dict):
            return None, None
        v05 = None
        v07 = None
        p05 = blk.get('p_ge_050')
        p07 = blk.get('p_ge_070')
        if isinstance(p05, dict) and isinstance(p05.get('flags_per_doc'), dict):
            v05 = p05['flags_per_doc'].get('mean')
        elif 'b1_flags_per_doc' in blk:
            v05 = blk.get('b1_flags_per_doc')
        if isinstance(p07, dict) and isinstance(p07.get('flags_per_doc'), dict):
            v07 = p07['flags_per_doc'].get('mean')
        elif 'b1_flags_per_doc_at_07' in blk:
            v07 = blk.get('b1_flags_per_doc_at_07')
        return v05, v07

    # Axis 1: g07_3_zeroshot_nli_ablation_verdict
    clears_both = any(
        _clears_ablation_bar(ae_arms, arm) and _clears_ablation_bar(b2_arms, arm)
        for arm in FAST_ZEROSHOT_ARMS
    )
    clears_ae_only = any(_clears_ablation_bar(ae_arms, arm) for arm in FAST_ZEROSHOT_ARMS)
    if clears_both:
        v_ablation = 'zeroshot_nli_clears_ablation_bar'
    elif clears_ae_only:
        v_ablation = 'zeroshot_nli_clears_all_eligible_only'
    else:
        v_ablation = 'zeroshot_nli_ablation_weak_or_null'

    # Axis 2: g07_3_zeroshot_nli_vs_slow_verdict
    slow_b2_auc = _metric_field(b2_arms, 'mv103_decoupled_qwen38_27b', 'ablation_roc_auc', 'figure')
    fast_matches = False
    for arm in FAST_ZEROSHOT_ARMS:
        arm_auc = _metric_field(b2_arms, arm, 'ablation_roc_auc', 'figure')
        if _is_finite_num(arm_auc) and _is_finite_num(slow_b2_auc) and float(arm_auc) >= float(slow_b2_auc):
            fast_matches = True
        d_lo = _diff_ci_lo(f'{arm}_minus_mv103_decoupled_qwen38_27b')
        if _is_finite_num(d_lo) and float(d_lo) >= FAST_VS_SLOW_DELTA_CI_LO_BAR:
            fast_matches = True

    two_layer_beats = any(
        _is_finite_num(d_lo := _diff_ci_lo(f'{arm}_minus_mv103_decoupled_qwen38_27b')) and float(d_lo) > 0.0
        for arm in TWO_LAYER_ARMS
    )
    if fast_matches:
        v_vs_slow = 'fast_nli_matches_or_beats_slow_mv103'
    elif two_layer_beats:
        v_vs_slow = 'two_layer_nli_beats_slow_mv103'
    else:
        v_vs_slow = 'slow_mv103_remains_superior'

    # Axis 3: g07_3_zeroshot_nli_b1_volume_verdict
    b1_05_ok = False
    b1_07_ok = False
    for arm in FAST_ZEROSHOT_ARMS:
        if not _clears_ablation_bar(ae_arms, arm):
            continue
        v05, v07 = _b1_means(arm)
        if _is_finite_num(v05) and 0.0 <= float(v05) <= B1_MAX_FLAGS_PER_DOC:
            b1_05_ok = True
        if _is_finite_num(v07) and 0.0 <= float(v07) <= B1_MAX_FLAGS_PER_DOC:
            b1_07_ok = True

    if b1_05_ok:
        v_b1 = 'fast_nli_reduces_b1_to_actionable_bar'
    elif b1_07_ok:
        v_b1 = 'fast_nli_high_conf_reduces_b1_to_actionable_bar'
    else:
        v_b1 = 'fast_nli_b1_unrescued_or_insensitive'

    # Axis 4: nli_ablation_latency_viability_verdict
    lb = latency_benchmark if isinstance(latency_benchmark, dict) else {}
    fcg_ms = (lb.get('factcg') or {}).get('median_ms') if isinstance(lb.get('factcg'), dict) else None
    nli_ms = (lb.get('deberta_nli') or {}).get('median_ms') if isinstance(lb.get('deberta_nli'), dict) else None
    if (
        _is_finite_num(fcg_ms)
        and _is_finite_num(nli_ms)
        and float(fcg_ms) > 0.0
        and float(nli_ms) > 0.0
        and min(float(fcg_ms), float(nli_ms)) <= LATENCY_BUDGET_MS
    ):
        v_lat = 'under_250ms_per_paragraph'
    else:
        v_lat = 'over_250ms_per_paragraph'

    return {
        'g07_3_zeroshot_nli_ablation_verdict': v_ablation,
        'g07_3_zeroshot_nli_vs_slow_verdict': v_vs_slow,
        'g07_3_zeroshot_nli_b1_volume_verdict': v_b1,
        'nli_ablation_latency_viability_verdict': v_lat,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv94_dir: Path = MV94_DIR,
    mv103_dir: Path = MV103_DIR,
    mv104_dir: Path = MV104_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2b: Evaluate all 6 primary arms + 3 MV-103 baselines across 4 slices and emit 4-axis verdicts."""
    out = Path(out)
    mv103_dir = Path(mv103_dir)
    mv104_dir = Path(mv104_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv94_dir=mv94_dir,
        mv103_dir=mv103_dir,
        mv104_dir=mv104_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    frz_sha = ver['freeze_sha256']

    ds = _load_mv116_dataset(mv84_dir=mv84_dir, mv94_dir=mv94_dir, mv103_dir=mv103_dir, mv104_dir=mv104_dir)
    all_docs: list[str] = ds['all_docs']
    pairs = ds['pairs']
    b1_items = ds['b1_items']

    score_sum = mtm._load_json(out / 'score_summary.json', 'mv116/score_summary.json')
    if score_sum.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: score_summary.json freeze_sha256 mismatch')
    latency_bench = mtm._load_json(out / 'latency_benchmark.json', 'mv116/latency_benchmark.json')
    if latency_bench.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: latency_benchmark.json freeze_sha256 mismatch')

    npz_path = out / 'zeroshot_ablation_scores.npz'
    if mtm._sha256_file(npz_path) != score_sum.get('zeroshot_ablation_scores_sha256'):
        raise SystemExit('refused: zeroshot_ablation_scores.npz sha256 mismatch vs score_summary.json')

    intact_f: dict[str, np.ndarray] = {}
    ablated_f: dict[str, np.ndarray] = {}
    b1_f: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as npz:
        if str(npz['freeze_sha256'].item()) != frz_sha:
            raise SystemExit('refused: zeroshot_ablation_scores.npz freeze_sha256 mismatch')
        if [str(x) for x in npz['pair_ids'].tolist()] != [p['query_id'] for p in pairs]:
            raise SystemExit('refused: zeroshot_ablation_scores.npz pair_ids mismatch vs dataset')
        if [str(x) for x in npz['b1_item_ids'].tolist()] != [it['item_id'] for it in b1_items]:
            raise SystemExit('refused: zeroshot_ablation_scores.npz b1_item_ids mismatch vs dataset')
        intact_n_sents = np.asarray(npz['intact_n_sents'], dtype=np.int64)
        ablated_n_sents = np.asarray(npz['ablated_n_sents'], dtype=np.int64)
        for fk in FEATURE_KEYS:
            intact_f[fk] = np.asarray(npz[f'intact_{fk}'], dtype=np.float64)
            ablated_f[fk] = np.asarray(npz[f'ablated_{fk}'], dtype=np.float64)
            b1_f[fk] = np.asarray(npz[f'b1_{fk}'], dtype=np.float64)
            for tag_n, arr in (('intact', intact_f[fk]), ('ablated', ablated_f[fk]), ('b1', b1_f[fk])):
                if not np.all(np.isfinite(arr)):
                    raise SystemExit(f'refused: non-finite values in {tag_n}_{fk}')

    pair_docs = [p['doc'] for p in pairs]
    pair_folds = np.asarray([int(p['fold']) for p in pairs], dtype=np.int64)
    b1_docs = [it['doc'] for it in b1_items]
    b1_folds = np.asarray([int(it['fold']) for it in b1_items], dtype=np.int64)

    # 1. Standalone zero-shot continuous scores + strictly OOF Platt calibration for B1 & binary thresholds
    fcg_raw_int = -intact_f['sec_max_factcg_grounded_logit']
    fcg_raw_abl = -ablated_f['sec_max_factcg_grounded_logit']
    fcg_raw_b1 = -b1_f['sec_max_factcg_grounded_logit']
    fcg_cal_int, fcg_cal_abl, fcg_cal_b1, fcg_platt_info = mv114._fit_oof_l2_logistic(
        fcg_raw_int, fcg_raw_abl, pair_folds, fcg_raw_b1, b1_folds,
    )

    nli_raw_int = -intact_f['sec_max_nli_entail_minus_contra']
    nli_raw_abl = -ablated_f['sec_max_nli_entail_minus_contra']
    nli_raw_b1 = -b1_f['sec_max_nli_entail_minus_contra']
    nli_cal_int, nli_cal_abl, nli_cal_b1, nli_platt_info = mv114._fit_oof_l2_logistic(
        nli_raw_int, nli_raw_abl, pair_folds, nli_raw_b1, b1_folds,
    )

    # 2. Fast-only OOF L2-logistic arms (section-only & section+intra-paragraph)
    sec_keys = (
        'sec_max_factcg_grounded_logit',
        'sec_mean_top2_factcg_grounded_logit',
        'sec_max_nli_entail_logit',
        'sec_max_nli_contra_logit',
    )
    para_sec_keys = sec_keys + (
        'para_max_factcg_grounded_logit',
        'para_max_nli_entail_minus_contra',
        'para_context_empty',
    )

    X_sec_int = np.column_stack([intact_f[k] for k in sec_keys])
    X_sec_abl = np.column_stack([ablated_f[k] for k in sec_keys])
    X_sec_b1 = np.column_stack([b1_f[k] for k in sec_keys])
    fast_sec_int, fast_sec_abl, fast_sec_b1, fast_sec_info = mv114._fit_oof_l2_logistic(
        X_sec_int, X_sec_abl, pair_folds, X_sec_b1, b1_folds,
    )

    X_psec_int = np.column_stack([intact_f[k] for k in para_sec_keys])
    X_psec_abl = np.column_stack([ablated_f[k] for k in para_sec_keys])
    X_psec_b1 = np.column_stack([b1_f[k] for k in para_sec_keys])
    fast_psec_int, fast_psec_abl, fast_psec_b1, fast_psec_info = mv114._fit_oof_l2_logistic(
        X_psec_int, X_psec_abl, pair_folds, X_psec_b1, b1_folds,
    )

    # 3. Extract MV-94/MV-103 B2 74-pair slice in canonical sorted pair_id order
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

    # Load MV-103 Part B decoupled journals & verify <= 1e-12 parity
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

    # 4. Zero-new-LLM-cost two-layer OOF L2-logistic fusions on mv94_b2_74_slice -> predicts mv94_b2_74_slice & B1
    tl38_int_p, tl38_abl_p, tl38_b1_p, tl38_info = mv114._fit_oof_l2_logistic(
        np.column_stack([X_sec_int[b2_sel], dec_raw['qwen38']['b2_iea']]),
        np.column_stack([X_sec_abl[b2_sel], dec_raw['qwen38']['b2_aea']]),
        b2_pair_folds,
        np.column_stack([X_sec_b1, dec_raw['qwen38']['b1_ea']]),
        b1_folds,
    )
    tl2m_int_p, tl2m_abl_p, tl2m_b1_p, tl2m_info = mv114._fit_oof_l2_logistic(
        np.column_stack([X_sec_int[b2_sel], dec_raw['qwen4']['b2_iea'], dec_raw['qwen38']['b2_iea']]),
        np.column_stack([X_sec_abl[b2_sel], dec_raw['qwen4']['b2_aea'], dec_raw['qwen38']['b2_aea']]),
        b2_pair_folds,
        np.column_stack([X_sec_b1, dec_raw['qwen4']['b1_ea'], dec_raw['qwen38']['b1_ea']]),
        b1_folds,
    )

    # Helper to evaluate the 4 fast/zero-shot arms on any pair index subset
    fast_arm_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        'factcg_sec_zeroshot': (
            fcg_raw_int, fcg_raw_abl,
            (fcg_cal_int >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (fcg_cal_abl >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'deberta_nli_sec_zeroshot': (
            nli_raw_int, nli_raw_abl,
            (nli_cal_int >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (nli_cal_abl >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'fast_zeroshot_nli_sec_oof': (
            fast_sec_int, fast_sec_abl,
            (fast_sec_int >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (fast_sec_abl >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
        'fast_zeroshot_nli_para_sec_oof': (
            fast_psec_int, fast_psec_abl,
            (fast_psec_int >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
            (fast_psec_abl >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        ),
    }

    # Slice 1: all_eligible_250
    all_eligible_arms = {
        arm: mv114._eval_b2_arm_metrics(isc, asc, ifl, afl, pair_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED)
        for arm, (isc, asc, ifl, afl) in fast_arm_arrays.items()
    }
    all_eligible_res = {
        'n_pairs': len(pairs),
        'n_items': 2 * len(pairs),
        'arms': all_eligible_arms,
    }

    # Slice 2: len_ge2_both (strictly length-controlled diagnostic slice: intact_n_sents >= 2 & ablated_n_sents >= 2)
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
    len_ge2_res = {
        'n_pairs': int(len(len_ge2_sel)),
        'n_items': int(2 * len(len_ge2_sel)),
        'arms': len_ge2_arms,
    }

    # Slice 3: mv94_b2_74_slice (6 primary arms + 3 MV-103 baselines + paired diffs)
    b2_2m_isc = 0.5 * (dec_raw['qwen4']['b2_iea'] + dec_raw['qwen38']['b2_iea'])
    b2_2m_asc = 0.5 * (dec_raw['qwen4']['b2_aea'] + dec_raw['qwen38']['b2_aea'])
    b2_2m_iflag = (b2_ib | (b2_2m_isc >= 0.7 - SCORE_EPS)).astype(np.float64)
    b2_2m_aflag = (b2_ab | (b2_2m_asc >= 0.7 - SCORE_EPS)).astype(np.float64)

    b2_arm_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        arm: (isc[b2_sel], asc[b2_sel], ifl[b2_sel], afl[b2_sel])
        for arm, (isc, asc, ifl, afl) in fast_arm_arrays.items()
    }
    b2_arm_arrays['two_layer_nli_decoupled_qwen38_oof'] = (
        tl38_int_p, tl38_abl_p,
        (tl38_int_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
        (tl38_abl_p >= SCORE_GATE_050 - SCORE_EPS).astype(np.float64),
    )
    b2_arm_arrays['two_layer_nli_decoupled_qwen2m_oof'] = (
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
        for base in MV103_BASELINE_ARMS:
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

    # Slice 4: b1_unperturbed_374
    b1_2m_sc = 0.5 * (dec_raw['qwen4']['b1_ea'] + dec_raw['qwen38']['b1_ea'])
    b1_2m_bin = (b1_both | (b1_2m_sc >= 0.7 - SCORE_EPS)).astype(np.int8)

    b1_prob_arms = {
        'factcg_sec_zeroshot': fcg_cal_b1,
        'deberta_nli_sec_zeroshot': nli_cal_b1,
        'fast_zeroshot_nli_sec_oof': fast_sec_b1,
        'fast_zeroshot_nli_para_sec_oof': fast_psec_b1,
        'two_layer_nli_decoupled_qwen38_oof': tl38_b1_p,
        'two_layer_nli_decoupled_qwen2m_oof': tl2m_b1_p,
    }
    b1_arms_out: dict[str, dict] = {
        arm: mv114._eval_b1_arm_metrics(
            (probs >= SCORE_GATE_050 - SCORE_EPS).astype(np.int8),
            (probs >= SCORE_GATE_070 - SCORE_EPS).astype(np.int8),
            b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
        )
        for arm, probs in b1_prob_arms.items()
    }
    b1_arms_out['mv103_decoupled_qwen38_27b'] = mv114._eval_b1_arm_metrics(
        dec_raw['qwen38']['b1_u'],
        (dec_raw['qwen38']['b1_ea'] >= 0.7 - SCORE_EPS).astype(np.int8),
        b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
    )
    b1_arms_out['mv103_decoupled_qwen4_35b'] = mv114._eval_b1_arm_metrics(
        dec_raw['qwen4']['b1_u'],
        (dec_raw['qwen4']['b1_ea'] >= 0.7 - SCORE_EPS).astype(np.int8),
        b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
    )
    b1_arms_out['mv103_decoupled_2m_qwen'] = mv114._eval_b1_arm_metrics(
        b1_2m_bin,
        (b1_2m_sc >= 0.7 - SCORE_EPS).astype(np.int8),
        b1_docs, all_docs, draws=bootstrap_draws, seed=BOOT_SEED + 300,
    )

    b1_res = {
        'n_candidates': len(b1_items),
        'arms': b1_arms_out,
    }

    verdicts = evaluate_verdicts(all_eligible_res, b2_slice_res, b1_res, latency_bench)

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
        'freeze_sha256': frz_sha,
        'bootstrap_draws': bootstrap_draws,
        'parity_checks': parity_checks,
        'mv103_recomputed_summary': mv103_recomputed,
        'oof_models': {
            'factcg_sec_zeroshot_platt': fcg_platt_info,
            'deberta_nli_sec_zeroshot_platt': nli_platt_info,
            'fast_zeroshot_nli_sec_oof': fast_sec_info,
            'fast_zeroshot_nli_para_sec_oof': fast_psec_info,
            'two_layer_nli_decoupled_qwen38_oof': tl38_info,
            'two_layer_nli_decoupled_qwen2m_oof': tl2m_info,
        },
        'latency_benchmark': latency_bench,
        'all_eligible_250': all_eligible_res,
        'len_ge2_both': len_ge2_res,
        'mv94_b2_74_slice': b2_slice_res,
        'b1_unperturbed_374': b1_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f'{ROW}: D-112 G-07.3 Zero-Shot Pretrained FactCG + DeBERTa-NLI Evidence-Ablation Rescue',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--mv103-dir', type=Path, default=MV103_DIR)
        p.add_argument('--mv104-dir', type=Path, default=MV104_DIR)
        p.add_argument('--factcg-dir', type=Path, default=FACTCG_MODEL_DIR)
        p.add_argument('--nli-dir', type=Path, default=NLI_MODEL_DIR)
        p.add_argument('--record', type=Path, default=RECORD)

    p_frz = sub.add_parser('freeze')
    _add_common(p_frz)

    p_vf = sub.add_parser('verify-freeze')
    _add_common(p_vf)
    p_vf.add_argument('--allow-step2-outputs', action='store_true')

    p_sc = sub.add_parser('score')
    _add_common(p_sc)
    p_sc.add_argument('--batch-size', type=int, default=SCORE_BATCH_SIZE)

    p_ev = sub.add_parser('evaluate')
    _add_common(p_ev)
    p_ev.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    if args.cmd == 'freeze':
        obj = freeze(
            mv84_dir=args.mv84_dir,
            mv94_dir=args.mv94_dir,
            mv103_dir=args.mv103_dir,
            mv104_dir=args.mv104_dir,
            factcg_dir=args.factcg_dir,
            nli_dir=args.nli_dir,
            out=args.out,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
        )
        print(json.dumps({'ok': True, 'row': obj['row'], 'gate': obj['gate']}, indent=2))
    elif args.cmd == 'verify-freeze':
        obj = verify_freeze(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv94_dir=args.mv94_dir,
            mv103_dir=args.mv103_dir,
            mv104_dir=args.mv104_dir,
            factcg_dir=args.factcg_dir,
            nli_dir=args.nli_dir,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
            allow_step2_outputs=bool(args.allow_step2_outputs),
        )
        out_summary = {k: v for k, v in obj.items() if k != 'freeze'}
        print(json.dumps(out_summary, indent=2))
    elif args.cmd == 'score':
        s = score(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv94_dir=args.mv94_dir,
            mv103_dir=args.mv103_dir,
            mv104_dir=args.mv104_dir,
            factcg_dir=args.factcg_dir,
            nli_dir=args.nli_dir,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
            batch_size=args.batch_size,
        )
        print(json.dumps({
            'ok': True,
            'n_pairs': s['n_pairs'],
            'n_b1_items': s['n_b1_items'],
            'min_median_ms': (s.get('latency_benchmark') or {}).get('min_median_ms'),
        }, indent=2))
    elif args.cmd == 'evaluate':
        res = evaluate(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv94_dir=args.mv94_dir,
            mv103_dir=args.mv103_dir,
            mv104_dir=args.mv104_dir,
            factcg_dir=args.factcg_dir,
            nli_dir=args.nli_dir,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
            bootstrap_draws=args.bootstrap_draws,
        )
        print(json.dumps({'ok': True, 'verdicts': res['verdicts']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
