"""MV-121: D-112 G-05 Placement Cross-Paragraph Discourse-NLI Relocation-Margin & Two-Layer Rescue
(DeBERTa-v3-large NLI + FactCG Current-vs-Alternative-Paragraph Cohesion Margin on MV-108's Exact
989-Candidate Zero-Truncation r85 Funnel & 5,208-Item Denominator, gpu.3090:1, $0.00 USD).

Directly attacks the remaining 3-false-flag gap (FF/doc@R50 = 1.1250 -> <= 1.0000, R@1FF = 0.4959 -> >= 0.5000)
left open by audited MV-108 (PR #1602) and MV-111 (PR #1624) on MV-91..MV-111's exact frozen 5,208-item
placement denominator (246 planted cross-paragraph positives + 4,962 unperturbed negatives across 246
multi-paragraph sections / 24 non-MV-33 discovery docs / 5 verbatim MV-84 folds; private test_half
completely untouched; 100% offline I9; 0 new LLM calls; $0.00 USD) using zero-shot pretrained cross-encoders:
  - ``MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`` (entail=0, neutral=1, contra=2)
  - ``yaxili96/FactCG-DeBERTa-v3-Large`` (ungrounded=0, grounded=1)

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-108, D-110, D-112,
D-115, I9) — NOT a G-05 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator
judgment, keeps private test_half completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 23 pinned
upstream files as raw bytes (resolving HF snapshot symlinks via ``os.path.realpath``). They NEVER
parse any upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER load model weights, run
0 GPU jobs, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv121-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_g05_nli_relocation_placement_rescue freeze --out /work/embed-write/output/moves/mv121-r313
    python -m experiments.d112_g05_nli_relocation_placement_rescue verify-freeze --out /work/embed-write/output/moves/mv121-r313
    python -m experiments.d112_g05_nli_relocation_placement_rescue score --out /work/embed-write/output/moves/mv121-r313
    python -m experiments.d112_g05_nli_relocation_placement_rescue evaluate --out /work/embed-write/output/moves/mv121-r313
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g05_contrastive_placement_verifier as mv111
from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from experiments import d112_mv97_funnel_and_local_grounding as mv100
from experiments import d112_mv102_zero_trunc_funnel_placement as mv108
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-121'
GATE = 'd112_g05_nli_relocation_placement_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g05-nli-relocation-placement-rescue-v1'

MV84_DIR = slow.MV84_DIR
MV102_DIR = mv108.MV102_DIR
MV103_DIR = mv108.MV103_DIR
MV108_DIR = mv108.OUT
MV111_DIR = mv111.OUT
TRAIN_PYTHON = mv115.TRAIN_PYTHON

FACTCG_MODEL_ID = mv115.FACTCG_MODEL_ID
FACTCG_MODEL_DIR = mv115.FACTCG_MODEL_DIR
NLI_MODEL_ID = mv115.NLI_MODEL_ID
NLI_MODEL_DIR = mv115.NLI_MODEL_DIR

OUT = Path('/work/embed-write/output/moves/mv121-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'nli_relocation_scores.npz',
    'score_summary.json',
    'latency_benchmark.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'plan.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
)
MV102_PINNED_FILES = (
    'oof_predictions.npz',
    'results.json',
)
MV103_PINNED_FILES = (
    'results.json',
)
MV108_PINNED_FILES = (
    'funnel_manifest.json',
    'part_a_qwen4_35b.jsonl',
    'part_a_qwen38_27b.jsonl',
    'results.json',
)
MV111_PINNED_FILES = (
    'contrastive_qwen4_35b.jsonl',
    'contrastive_qwen38_27b.jsonl',
    'results.json',
)
HF_SNAPSHOT_PINNED_FILES = mv115.HF_SNAPSHOT_PINNED_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {k: mv108.DEFAULT_EXPECTED_SHA256['mv84'][k] for k in MV84_PINNED_FILES},
    'mv102': {k: mv108.DEFAULT_EXPECTED_SHA256['mv102'][k] for k in MV102_PINNED_FILES},
    'mv103': {k: mv108.DEFAULT_EXPECTED_SHA256['mv103'][k] for k in MV103_PINNED_FILES},
    'mv108': {k: mv111.DEFAULT_EXPECTED_SHA256['mv108'][k] for k in MV108_PINNED_FILES},
    'mv111': {
        'contrastive_qwen4_35b.jsonl': '2741371fb674b99396ceacfdcd248f394b64e415de340c4963cffc6e68ae01ed',
        'contrastive_qwen38_27b.jsonl': '077e5d8f1999a9301ac2a4224856d13d18de4111ce5815b953969b251237edb0',
        'results.json': '829d0632667813e5abc7879c70ef64fa885fc3b75a83a73820d1065c205a1230',
    },
    'factcg': dict(mv115.DEFAULT_EXPECTED_SHA256['factcg']),
    'deberta_nli': dict(mv115.DEFAULT_EXPECTED_SHA256['deberta_nli']),
}

N_FOLDS = slow.N_FOLDS  # 5
BOOT_SEED = 121100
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

# RTX 3090 single-candidate batched pure-inference latency benchmark constants
LATENCY_WARMUP_CANDIDATES = 5
LATENCY_BENCH_CANDIDATES = 50
LATENCY_BUDGET_MS = 250.0
TIMING_SCOPE = 'gpu_single_candidate_bidirectional_section_batch_forward_pass_with_h2d_copy_after_pretokenization'

# Evaluation & verdict constants
PARITY_ATOL = slow.PARITY_ATOL  # 1e-12
TWO_LAYER_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = slow.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = slow.LOGISTIC_MAX_ITER
SLOW_TIEBREAK_EPS = slow.SLOW_TIEBREAK_EPS  # 1e-6

G05_MIN_PRECISION = slow.G05_MIN_PRECISION  # 0.70
G05_MIN_RECALL = slow.G05_MIN_RECALL  # 0.50
G05_MAX_FF_PER_DOC = slow.G05_MAX_FF_PER_DOC  # 1.0
TARGET_PARA_HIT_BAR = 0.80

BASELINE_ARMS = (
    'hybrid_mv102_mv97_bge_oof',
    'two_layer_mv102_qwen2m_oof',
    'two_layer_combined_generic_plus_contrastive_oof',
)

PRIMARY_ARMS = (
    'nli_relocation_funnel_oof',
    'two_layer_mv102_nli_fast_oof',
    'two_layer_mv108_qwen2m_nli_oof',
    'two_layer_mv111_combined_nli_oof',
)

FEATURE_KEYS = (
    'has_prev',
    'has_next',
    'prev_nli_diff',
    'next_nli_diff',
    'curr_adj_nli_mean',
    'curr_adj_contra_max',
    'curr_para_has_other',
    'log1p_curr_para_len',
    'curr_nli_max',
    'curr_nli_mean',
    'curr_nli_prob_max',
    'curr_factcg_max',
    'curr_factcg_mean',
    'alt_nli_max',
    'alt_nli_mean',
    'alt_nli_prob_max',
    'alt_factcg_max',
    'alt_factcg_mean',
    'alt_minus_curr_nli_max',
    'alt_minus_curr_nli_mean',
    'alt_minus_curr_nli_prob_max',
    'alt_minus_curr_factcg_max',
    'alt_minus_curr_factcg_mean',
)

NLI_RELOCATION_MODEL_FEATURES = (
    'alt_minus_curr_nli_max',
    'alt_minus_curr_nli_mean',
    'alt_minus_curr_nli_prob_max',
    'alt_minus_curr_factcg_max',
    'alt_minus_curr_factcg_mean',
    'curr_adj_nli_mean',
    'curr_adj_contra_max',
    'curr_nli_max',
    'curr_nli_mean',
    'alt_nli_max',
    'alt_nli_mean',
    'curr_factcg_max',
    'alt_factcg_max',
    'has_prev',
    'has_next',
    'curr_para_has_other',
    'log1p_curr_para_len',
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-05 placement cross-paragraph discourse-NLI relocation-margin '
    '& two-layer rescue (MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli + '
    'yaxili96/FactCG-DeBERTa-v3-Large on MV-108 exact 989-candidate zero-truncation r85 funnel & '
    'MV-91..MV-111 exact 5,208-item placement denominator: 246 planted positives + 4,962 unperturbed '
    'negatives across 246 multi-paragraph sections / 24 non-MV-33 discovery docs / 5 verbatim MV-84 folds; '
    'private test_half completely untouched; 100% offline I9; 0 new LLM calls; $0.00 USD; D-023, D-034, '
    'D-039, D-069, D-074, D-081, D-102, D-108, D-110, D-112, D-115, I9). NOT a G-05 pass and NOT MV-46 '
    'final operator-edited scheme; carries zero expert/operator judgment; decides nothing for MV-33, '
    'MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-121 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_and_cpu_leases_zero_llm_calls': (
        'Step 2 score must run under gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python '
        '(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO, thread-capped at 4 per D-081); '
        'Step 2 evaluate runs on CPU under gq -c cpu:4 (thread-capped at 4). ZERO fine-tuning, ZERO LLM calls.'
    ),
}

VERDICT_RULES = {
    'mv121_placement_g05_rescue_verdict': {
        'target': (
            '4 primary MV-121 arms vs two_layer_mv102_qwen2m_oof (MV-108) and '
            'two_layer_combined_generic_plus_contrastive_oof (MV-111) on exact 5,208-item denominator'
        ),
        'clears_g05_placement_bar': (
            'any primary arm clears precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0 on exact 5,208-item denominator'
        ),
        'beats_mv108_and_mv111_below_bar': (
            'else if any primary arm achieves strictly positive delta_pr_auc.ci_lo > 0.0 '
            'OR delta_recall_at_1ff.ci_lo > 0.0 vs BOTH two_layer_mv102_qwen2m_oof (MV-108) '
            'and two_layer_combined_generic_plus_contrastive_oof (MV-111)'
        ),
        'no_gain_over_mv108_and_mv111': 'otherwise',
    },
    'mv121_fast_nli_vs_stage1_verdict': {
        'target': 'zero-LLM two_layer_mv102_nli_fast_oof vs hybrid_mv102_mv97_bge_oof (MV-102 Stage 1)',
        'fast_nli_beats_mv102_stage1': (
            'two_layer_mv102_nli_fast_oof achieves delta_pr_auc.ci_lo > 0.0 '
            'OR delta_recall_at_1ff.ci_lo > 0.0 vs hybrid_mv102_mv97_bge_oof'
        ),
        'fast_nli_neutral_or_worse': 'otherwise',
    },
    'mv121_target_para_hit_verdict': {
        'target': 'nli_best_alt_para_argmax_hit on all 207 funnel positives and on detected positives at @R50',
        'nli_target_para_hit_clears_80pct': (
            'nli_best_alt_para_argmax_hit >= 0.80 on all 207 funnel positives '
            'OR on detected positives at @R50 for any primary arm'
        ),
        'nli_target_para_hit_below_80pct': 'otherwise',
    },
    'nli_relocation_latency_viability_verdict': {
        'target': 'RTX 3090 single-candidate batched pure-inference median_ms for DeBERTa-NLI and FactCG',
        'under_250ms_per_candidate': (
            'both deberta_nli.median_ms and factcg.median_ms are strictly finite > 0.0 (non-bool) '
            'AND min(deberta_nli.median_ms, factcg.median_ms) <= 250.0'
        ),
        'over_250ms_per_candidate': 'otherwise',
    },
}

check_factcg_polarity_logits = mv115.check_factcg_polarity_logits
check_nli_polarity_logits = mv115.check_nli_polarity_logits


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mv111.__file__).name: mtm._sha256_file(mv111.__file__),
        Path(mv115.__file__).name: mtm._sha256_file(mv115.__file__),
        Path(mv108.__file__).name: mtm._sha256_file(mv108.__file__),
        Path(mv100.__file__).name: mtm._sha256_file(mv100.__file__),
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-121 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'score': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 25m -n "embed-write MV-121 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.{GATE} score '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-121 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    mv108_dir: Path = MV108_DIR,
    mv111_dir: Path = MV111_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 23 pinned upstream files strictly by raw-byte SHA-256 via realpath (0 JSON/NPZ/weight loads)."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv102', Path(mv102_dir), MV102_PINNED_FILES),
        ('mv103', Path(mv103_dir), MV103_PINNED_FILES),
        ('mv108', Path(mv108_dir), MV108_PINNED_FILES),
        ('mv111', Path(mv111_dir), MV111_PINNED_FILES),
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
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    mv108_dir: Path = MV108_DIR,
    mv111_dir: Path = MV111_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 23 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        mv108_dir=mv108_dir,
        mv111_dir=mv111_dir,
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
        'not_g05_pass': True,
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
            'zero_oracle_peeking': True,
            'deberta_nli_model_id': NLI_MODEL_ID,
            'nli_entail_label_idx': NLI_ENTAIL_LABEL_IDX,
            'nli_neutral_label_idx': NLI_NEUTRAL_LABEL_IDX,
            'nli_contra_label_idx': NLI_CONTRA_LABEL_IDX,
            'factcg_model_id': FACTCG_MODEL_ID,
            'factcg_grounded_label_idx': FACTCG_GROUNDED_LABEL_IDX,
            'factcg_ungrounded_label_idx': FACTCG_UNGROUNDED_LABEL_IDX,
            'factcg_score_definition': 'logits[:, 1] - logits[:, 0]',
            'polarity_controls': {
                'entailed_pair': list(POLARITY_ENTAILED_PAIR),
                'contradicted_pair': list(POLARITY_CONTRADICTED_PAIR),
                'verified_before_real_data_reads': True,
            },
            'pair_order': 'bidirectional [(target_sent, s), (s, target_sent)] for every other sentence s in section',
            'max_length': MAX_LENGTH,
            'truncation': True,
            'batch_size': SCORE_BATCH_SIZE,
            'precision_cuda': 'bfloat16_autocast',
            'single_sent_curr_para_fallback': (
                '0.0 with explicit binary indicators has_prev, has_next, curr_para_has_other (zero NaNs)'
            ),
            'nli_best_alt_para_idx_rule': (
                'deterministic argmax over non-empty p != curr_para of mean bidirectional NLI '
                'entail_minus_contra, tie-broken by earliest paragraph index p (-1 if none)'
            ),
            'curr_adj_contra_max_definition': (
                'max bidirectional NLI softmax contradiction probability over existing immediate neighbors {prev, next} (0.0 if none)'
            ),
            'saved_feature_keys': list(FEATURE_KEYS),
            'model_feature_keys': list(NLI_RELOCATION_MODEL_FEATURES),
            'latency_spec': {
                'models': ['deberta_nli', 'factcg'],
                'scope': 'single_candidate_bidirectional_section_batch',
                'warmup_candidates': LATENCY_WARMUP_CANDIDATES,
                'n_bench_candidates': LATENCY_BENCH_CANDIDATES,
                'cuda_synchronize': True,
                'budget_ms': LATENCY_BUDGET_MS,
                'timing_scope': TIMING_SCOPE,
            },
        },
        'evaluation_spec': {
            'denominator': 'exact MV-91..MV-111 5,208-item placement denominator (246 pos + 4,962 neg, 24 docs, 5 folds)',
            'funnel_source': 'mv108-r313/funnel_manifest.json (989 candidates, 207 pos, 782 neg, r85)',
            'n_folds': N_FOLDS,
            'baseline_arms': list(BASELINE_ARMS),
            'primary_arms': list(PRIMARY_ARMS),
            'parity_atol': PARITY_ATOL,
            'logistic_lambda': TWO_LAYER_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'standardization': 'strictly inside each training fold (fold != k)',
            'non_funnel_scoring': (
                'for nli_relocation_funnel_oof, non-funnel items scored deterministically below funnel min: '
                'min(funnel_oof) - 1.0 + 1e-6 * (mv102_hyb - max(mv102_hyb)); '
                'for two-layer arms, NLI features are 0.0 outside funnel with explicit funnel_ind'
            ),
            'target_para_hit_diagnostic': (
                'nli_best_alt_para_argmax_hit evaluated on all 207 funnel positives and on detected positives at @R50'
            ),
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
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    mv108_dir: Path = MV108_DIR,
    mv111_dir: Path = MV111_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-121 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ/weight reads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv121/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in ('step2_run', 'upstream_json_parsed', 'np_load_called', 'model_weights_loaded'):
        if frz.get(flag) is not False:
            raise SystemExit(f'refused: Step 1 freeze.json must record {flag}=false')
    gpu_runs = frz.get('gpu_runs')
    requests_sent = frz.get('requests_sent')
    cloud_spend = frz.get('cloud_spend_usd')
    if (
        not slow._is_strict_int(gpu_runs) or gpu_runs != 0
        or not slow._is_strict_int(requests_sent) or requests_sent != 0
        or not g05._is_finite_num(cloud_spend) or float(cloud_spend) != 0.0
    ):
        raise SystemExit('refused: Step 1 freeze.json must record gpu_runs=0, requests_sent=0, cloud_spend_usd=0.0')
    if frz.get('bootstrap_draws') != BOOTSTRAP_DRAWS:
        raise SystemExit('refused: Step 1 freeze.json bootstrap_draws mismatch')
    sc_spec = frz.get('scoring_spec') or {}
    if sc_spec.get('factcg_grounded_label_idx') != FACTCG_GROUNDED_LABEL_IDX:
        raise SystemExit('refused: Step 1 freeze.json factcg_grounded_label_idx mismatch')
    if sc_spec.get('nli_entail_label_idx') != NLI_ENTAIL_LABEL_IDX or sc_spec.get('nli_contra_label_idx') != NLI_CONTRA_LABEL_IDX:
        raise SystemExit('refused: Step 1 freeze.json NLI label index mismatch')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv84', 'mv102', 'mv103', 'mv108', 'mv111', 'factcg', 'deberta_nli'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        mv108_dir=mv108_dir,
        mv111_dir=mv111_dir,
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


# --- Step 2a: Zero-Oracle Candidate Extraction, Bidirectional Scoring & Feature Aggregation -----------------------

def extract_candidate_zero_oracle_spec(item: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly zero-oracle scoring spec for one funnel candidate.

    CRITICAL INVARIANT: NEVER reads origin_para_idx, true_home_paragraph, is_planted, label, or y.
    """
    paras = [[str(s) for s in p] for p in item['paragraphs']]
    curr_p = int(item['target_para_idx'])
    curr_s = int(item['target_sent_idx'])
    if not (0 <= curr_p < len(paras)):
        raise SystemExit(f'refused: target_para_idx={curr_p} out of bounds for {item.get("item_id")}')
    if not (0 <= curr_s < len(paras[curr_p])):
        raise SystemExit(f'refused: target_sent_idx={curr_s} out of bounds for {item.get("item_id")}')

    target_sent = paras[curr_p][curr_s]
    curr_para_len = len(paras[curr_p])
    other_sents: list[tuple[int, int, str]] = []
    for p_i, para in enumerate(paras):
        for s_i, sent in enumerate(para):
            if p_i == curr_p and s_i == curr_s:
                continue
            other_sents.append((p_i, s_i, sent))

    return {
        'item_id': str(item['item_id']),
        'doc': str(item['doc']),
        'section': str(item['section']),
        'fold': int(item['fold']),
        'n_paragraphs': len(paras),
        'curr_para_idx': curr_p,
        'curr_sent_idx': curr_s,
        'curr_para_len': curr_para_len,
        'target_sent': target_sent,
        'other_sents': other_sents,
    }


def _load_funnel_candidates_zero_oracle(mv108_dir: Path) -> list[dict[str, Any]]:
    manifest108 = mtm._load_json(Path(mv108_dir) / 'funnel_manifest.json', 'mv108/funnel_manifest.json')
    funnel_items = manifest108['part_a']['funnel_items']
    if not funnel_items:
        raise SystemExit('refused: mv108/funnel_manifest.json has no part_a.funnel_items')
    return [extract_candidate_zero_oracle_spec(it) for it in funnel_items]


def aggregate_relocation_features(
    candidates: list[dict[str, Any]],
    nli_logits: np.ndarray,
    factcg_logits: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Aggregate bidirectional DeBERTa-NLI and FactCG logits into strictly zero-oracle relocation features.

    For each candidate's ``m = len(other_sents)`` other sentences, ``nli_logits`` and ``factcg_logits``
    contain ``2 * m`` consecutive rows ordered as ``[(target, s_0), (s_0, target), (target, s_1), ...]``.
    Returns ``(features_dict, nli_best_alt_para_idx)``.
    """
    n_cands = len(candidates)
    nli_arr = np.asarray(nli_logits, dtype=np.float64)
    fcg_arr = np.asarray(factcg_logits, dtype=np.float64)
    expected_rows = sum(2 * len(c['other_sents']) for c in candidates)
    if nli_arr.shape != (expected_rows, 3):
        raise SystemExit(f'refused: nli_logits shape {nli_arr.shape} != ({expected_rows}, 3)')
    if fcg_arr.shape != (expected_rows, 2):
        raise SystemExit(f'refused: factcg_logits shape {fcg_arr.shape} != ({expected_rows}, 2)')
    if not np.all(np.isfinite(nli_arr)) or not np.all(np.isfinite(fcg_arr)):
        raise SystemExit('refused: non-finite logits passed to aggregate_relocation_features')

    nli_probs = _softmax_rows(nli_arr)
    nli_diff_all = nli_arr[:, NLI_ENTAIL_LABEL_IDX] - nli_arr[:, NLI_CONTRA_LABEL_IDX]
    nli_eprob_all = nli_probs[:, NLI_ENTAIL_LABEL_IDX]
    nli_cprob_all = nli_probs[:, NLI_CONTRA_LABEL_IDX]
    fcg_grd_all = fcg_arr[:, FACTCG_GROUNDED_LABEL_IDX] - fcg_arr[:, FACTCG_UNGROUNDED_LABEL_IDX]

    feats: dict[str, np.ndarray] = {k: np.zeros(n_cands, dtype=np.float64) for k in FEATURE_KEYS}
    best_alt_para = np.full(n_cands, -1, dtype=np.int64)

    cursor = 0
    for idx, c in enumerate(candidates):
        curr_p = int(c['curr_para_idx'])
        curr_s = int(c['curr_sent_idx'])
        curr_len = int(c['curr_para_len'])
        other = c['other_sents']
        m = len(other)

        has_prev = curr_s > 0
        has_next = curr_s + 1 < curr_len
        feats['has_prev'][idx] = 1.0 if has_prev else 0.0
        feats['has_next'][idx] = 1.0 if has_next else 0.0
        feats['curr_para_has_other'][idx] = 1.0 if curr_len > 1 else 0.0
        feats['log1p_curr_para_len'][idx] = float(math.log1p(curr_len))

        curr_nli_diffs: list[float] = []
        curr_nli_eprobs: list[float] = []
        curr_fcg_vals: list[float] = []
        adj_nli_diffs: list[float] = []
        adj_contra_maxes: list[float] = []

        alt_nli_diffs_by_p: dict[int, list[float]] = {}
        alt_nli_eprobs_by_p: dict[int, list[float]] = {}
        alt_fcg_by_p: dict[int, list[float]] = {}

        for p_i, s_i, _sent in other:
            fwd = cursor
            rev = cursor + 1
            cursor += 2

            b_nli_diff = 0.5 * (float(nli_diff_all[fwd]) + float(nli_diff_all[rev]))
            b_nli_eprob = 0.5 * (float(nli_eprob_all[fwd]) + float(nli_eprob_all[rev]))
            b_nli_cmax = max(float(nli_cprob_all[fwd]), float(nli_cprob_all[rev]))
            b_fcg = 0.5 * (float(fcg_grd_all[fwd]) + float(fcg_grd_all[rev]))

            if p_i == curr_p:
                curr_nli_diffs.append(b_nli_diff)
                curr_nli_eprobs.append(b_nli_eprob)
                curr_fcg_vals.append(b_fcg)
                if s_i == curr_s - 1:
                    feats['prev_nli_diff'][idx] = b_nli_diff
                    adj_nli_diffs.append(b_nli_diff)
                    adj_contra_maxes.append(b_nli_cmax)
                elif s_i == curr_s + 1:
                    feats['next_nli_diff'][idx] = b_nli_diff
                    adj_nli_diffs.append(b_nli_diff)
                    adj_contra_maxes.append(b_nli_cmax)
            else:
                alt_nli_diffs_by_p.setdefault(p_i, []).append(b_nli_diff)
                alt_nli_eprobs_by_p.setdefault(p_i, []).append(b_nli_eprob)
                alt_fcg_by_p.setdefault(p_i, []).append(b_fcg)

        if adj_nli_diffs:
            feats['curr_adj_nli_mean'][idx] = float(np.mean(adj_nli_diffs))
            feats['curr_adj_contra_max'][idx] = float(np.max(adj_contra_maxes))

        if curr_nli_diffs:
            feats['curr_nli_max'][idx] = float(np.max(curr_nli_diffs))
            feats['curr_nli_mean'][idx] = float(np.mean(curr_nli_diffs))
            feats['curr_nli_prob_max'][idx] = float(np.max(curr_nli_eprobs))
            feats['curr_factcg_max'][idx] = float(np.max(curr_fcg_vals))
            feats['curr_factcg_mean'][idx] = float(np.mean(curr_fcg_vals))

        if alt_nli_diffs_by_p:
            alt_para_ids = sorted(alt_nli_diffs_by_p)
            p_nli_maxes = [float(np.max(alt_nli_diffs_by_p[p])) for p in alt_para_ids]
            p_nli_means = [float(np.mean(alt_nli_diffs_by_p[p])) for p in alt_para_ids]
            p_nli_pmaxes = [float(np.max(alt_nli_eprobs_by_p[p])) for p in alt_para_ids]
            p_fcg_maxes = [float(np.max(alt_fcg_by_p[p])) for p in alt_para_ids]
            p_fcg_means = [float(np.mean(alt_fcg_by_p[p])) for p in alt_para_ids]

            feats['alt_nli_max'][idx] = float(np.max(p_nli_maxes))
            feats['alt_nli_mean'][idx] = float(np.max(p_nli_means))
            feats['alt_nli_prob_max'][idx] = float(np.max(p_nli_pmaxes))
            feats['alt_factcg_max'][idx] = float(np.max(p_fcg_maxes))
            feats['alt_factcg_mean'][idx] = float(np.max(p_fcg_means))

            # Deterministic argmax over sorted alternative paragraph IDs (strict > breaks ties to earliest p)
            best_p = alt_para_ids[0]
            best_val = p_nli_means[0]
            for p_id, val in zip(alt_para_ids[1:], p_nli_means[1:]):
                if val > best_val:
                    best_val = val
                    best_p = p_id
            best_alt_para[idx] = best_p

        feats['alt_minus_curr_nli_max'][idx] = feats['alt_nli_max'][idx] - feats['curr_nli_max'][idx]
        feats['alt_minus_curr_nli_mean'][idx] = feats['alt_nli_mean'][idx] - feats['curr_nli_mean'][idx]
        feats['alt_minus_curr_nli_prob_max'][idx] = feats['alt_nli_prob_max'][idx] - feats['curr_nli_prob_max'][idx]
        feats['alt_minus_curr_factcg_max'][idx] = feats['alt_factcg_max'][idx] - feats['curr_factcg_max'][idx]
        feats['alt_minus_curr_factcg_mean'][idx] = feats['alt_factcg_mean'][idx] - feats['curr_factcg_mean'][idx]

    if cursor != expected_rows:
        raise SystemExit(f'refused: aggregated pair cursor {cursor} != expected {expected_rows}')

    for k, arr in feats.items():
        if not np.all(np.isfinite(arr)):
            raise SystemExit(f'refused: non-finite value produced in feature {k}')

    return feats, best_alt_para


def _score_and_benchmark_model(
    model_dir: Path,
    model_key: str,
    get_candidates: Callable[[], list[dict[str, Any]]],
    *,
    batch_size: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    polarity_kind: str,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Load local offline HF cross-encoder, verify polarity BEFORE real-data reads, score all pairs & benchmark."""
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

    # 1. Fail-closed synthetic polarity verification BEFORE calling get_candidates() (before real-data reads!)
    pol_pairs = [POLARITY_ENTAILED_PAIR, POLARITY_CONTRADICTED_PAIR]
    pol_logits = _run_batch([p[0] for p in pol_pairs], [p[1] for p in pol_pairs])
    if polarity_kind == 'deberta_nli':
        polarity_info = check_nli_polarity_logits(pol_logits, id2label=dict(model.config.id2label))
        n_classes = 3
    elif polarity_kind == 'factcg':
        polarity_info = check_factcg_polarity_logits(pol_logits, expected_grounded_idx=FACTCG_GROUNDED_LABEL_IDX)
        n_classes = 2
    else:
        raise SystemExit(f'refused: unknown polarity_kind={polarity_kind}')

    # 2. Load candidates (strictly zero-oracle) only AFTER polarity verification passes
    candidates = get_candidates()

    all_premises: list[str] = []
    all_hypotheses: list[str] = []
    for c in candidates:
        t_sent = str(c['target_sent'])
        for _p_i, _s_i, s_text in c['other_sents']:
            all_premises.append(t_sent)
            all_hypotheses.append(s_text)
            all_premises.append(s_text)
            all_hypotheses.append(t_sent)

    chunks: list[np.ndarray] = []
    for start in range(0, len(all_premises), batch_size):
        end = start + batch_size
        chunks.append(_run_batch(all_premises[start:end], all_hypotheses[start:end]))
    all_logits = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, n_classes), dtype=np.float64)
    if not np.all(np.isfinite(all_logits)):
        raise SystemExit(f'refused: non-finite logits produced by {model_key}')

    # 3. Single-candidate batched pure-inference latency benchmark (5 warmup, 50 timed, cuda.synchronize)
    non_empty = [c for c in candidates if len(c['other_sents']) > 0]
    if not non_empty:
        raise SystemExit(f'refused: no non-empty candidates for {model_key} latency benchmark')

    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    bench_cands = [non_empty[i % len(non_empty)] for i in range(LATENCY_BENCH_CANDIDATES)]
    pretok_per_cand: list[list[dict[str, Any]]] = []
    for c in bench_cands:
        t_sent = str(c['target_sent'])
        c_prems: list[str] = []
        c_hyps: list[str] = []
        for _p_i, _s_i, s_text in c['other_sents']:
            c_prems.append(t_sent)
            c_hyps.append(s_text)
            c_prems.append(s_text)
            c_hyps.append(t_sent)
        c_batches = [
            tokenizer(
                c_prems[s:s + batch_size],
                c_hyps[s:s + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors='pt',
            )
            for s in range(0, len(c_prems), batch_size)
        ]
        pretok_per_cand.append(c_batches)

    ctx = torch.autocast('cuda', dtype=amp_dtype) if use_amp else torch.autocast('cpu', enabled=False)
    with torch.no_grad():
        for cand_batches in pretok_per_cand[:LATENCY_WARMUP_CANDIDATES]:
            with ctx:
                for enc_w in cand_batches:
                    _ = model(
                        input_ids=enc_w['input_ids'].to(device),
                        attention_mask=enc_w['attention_mask'].to(device),
                    )
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        lat_ms: list[float] = []
        for cand_batches in pretok_per_cand:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with ctx:
                for enc_b in cand_batches:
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
        'n_warmup': min(LATENCY_WARMUP_CANDIDATES, len(pretok_per_cand)),
        'n_bench': len(pretok_per_cand),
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


def score(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    mv108_dir: Path = MV108_DIR,
    mv111_dir: Path = MV111_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    batch_size: int = SCORE_BATCH_SIZE,
) -> dict:
    """Step 2a: Zero-oracle bidirectional DeBERTa-NLI + FactCG relocation scoring & RTX 3090 latency benchmark."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        mv108_dir=mv108_dir,
        mv111_dir=mv111_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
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
        amp_dtype = None
        precision = 'float32_cpu'

    # Lazy loader invoked strictly AFTER synthetic polarity check passes
    cand_cache: list[dict[str, Any]] | None = None

    def _get_candidates() -> list[dict[str, Any]]:
        nonlocal cand_cache
        if cand_cache is None:
            cand_cache = _load_funnel_candidates_zero_oracle(mv108_dir)
        return cand_cache

    t0 = time.perf_counter()
    nli_logits, nli_pol, nli_lat = _score_and_benchmark_model(
        Path(nli_dir),
        'deberta_nli',
        _get_candidates,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        polarity_kind='deberta_nli',
    )
    fcg_logits, fcg_pol, fcg_lat = _score_and_benchmark_model(
        Path(factcg_dir),
        'factcg',
        _get_candidates,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        polarity_kind='factcg',
    )
    elapsed_s = time.perf_counter() - t0

    candidates = _get_candidates()
    feats, best_alt_para = aggregate_relocation_features(candidates, nli_logits, fcg_logits)
    item_ids = np.asarray([c['item_id'] for c in candidates], dtype=str)
    fold_ids = np.asarray([int(c['fold']) for c in candidates], dtype=np.int64)

    npz_payload: dict[str, np.ndarray] = {
        'item_ids': item_ids,
        'fold_ids': fold_ids,
        'nli_best_alt_para_idx': best_alt_para,
        **feats,
    }
    npz_path = out / 'nli_relocation_scores.npz'
    tmp_npz = out / f'.{npz_path.name}.tmp.npz'
    np.savez(tmp_npz, **npz_payload)
    os.replace(tmp_npz, npz_path)

    total_bidir_pairs = int(nli_logits.shape[0])
    n_single_sent_curr = int(sum(1 for c in candidates if int(c['curr_para_len']) == 1))

    lat_obj = {
        'row': ROW,
        'gate': GATE,
        'device': device_str,
        'precision': precision,
        'max_length': MAX_LENGTH,
        'batch_size': batch_size,
        'budget_ms': LATENCY_BUDGET_MS,
        'timing_scope': TIMING_SCOPE,
        'models': {
            'deberta_nli': nli_lat,
            'factcg': fcg_lat,
        },
    }
    ood._atomic_json(out / 'latency_benchmark.json', lat_obj)

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'lease_id': slow._active_lease_id(),
        'device': device_str,
        'precision': precision,
        'zero_oracle_peeking': True,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'n_funnel_candidates': len(candidates),
        'n_single_sent_curr_para': n_single_sent_curr,
        'total_bidirectional_pairs': total_bidir_pairs,
        'elapsed_s': float(elapsed_s),
        'polarity_checks': {
            'deberta_nli': nli_pol,
            'factcg': fcg_pol,
        },
        'scores_npz_sha256': mtm._sha256_file(npz_path),
    }
    ood._atomic_json(out / 'score_summary.json', summary)
    return summary


# --- Step 2b: Offline Evaluation, Parity Lock, 4 Primary OOF Arms & 4-Axis Verdicts ------------------------------

def _load_and_crosscheck_scores_npz(
    npz_path: Path,
    funnel_items: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load nli_relocation_scores.npz (allow_pickle=False) and fail-closed cross-check metadata & finiteness."""
    if not npz_path.is_file():
        raise SystemExit(f'refused: missing Step 2a output {npz_path}')
    expected_ids = [str(it['item_id']) for it in funnel_items]
    expected_folds = np.asarray([int(it['fold']) for it in funnel_items], dtype=np.int64)
    n_expected = len(expected_ids)

    with np.load(npz_path, allow_pickle=False) as d:
        for req in ('item_ids', 'fold_ids', 'nli_best_alt_para_idx', *FEATURE_KEYS):
            if req not in d:
                raise SystemExit(f'refused: {npz_path.name} missing required array {req!r}')
        got_ids = [str(x) for x in d['item_ids'].tolist()]
        if got_ids != expected_ids:
            raise SystemExit(f'refused: {npz_path.name} item_ids mismatch vs mv108 funnel_manifest')
        got_folds = np.asarray(d['fold_ids'], dtype=np.int64)
        if not np.array_equal(got_folds, expected_folds):
            raise SystemExit(f'refused: {npz_path.name} fold_ids mismatch vs mv108 funnel_manifest')

        best_alt = np.asarray(d['nli_best_alt_para_idx'], dtype=np.int64)
        if best_alt.shape != (n_expected,):
            raise SystemExit(f'refused: {npz_path.name} nli_best_alt_para_idx shape mismatch')
        for idx, (alt_p, it) in enumerate(zip(best_alt.tolist(), funnel_items)):
            n_paras = int(it['n_paragraphs'])
            t_p = int(it['target_para_idx'])
            if alt_p != -1 and (alt_p < 0 or alt_p >= n_paras or alt_p == t_p):
                raise SystemExit(
                    f'refused: {npz_path.name} invalid nli_best_alt_para_idx={alt_p} at {it["item_id"]} '
                    f'(n_paragraphs={n_paras}, target_para_idx={t_p})'
                )

        feats: dict[str, np.ndarray] = {}
        for k in FEATURE_KEYS:
            arr = np.asarray(d[k], dtype=np.float64)
            if arr.shape != (n_expected,):
                raise SystemExit(f'refused: {npz_path.name} feature {k!r} shape {arr.shape} != ({n_expected},)')
            if not np.all(np.isfinite(arr)):
                raise SystemExit(f'refused: {npz_path.name} feature {k!r} contains non-finite values')
            feats[k] = arr

    return feats, best_alt


def evaluate_verdicts(part_a: dict[str, Any], latency: dict[str, Any]) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdicts for MV-121 (fail-closed on None/NaN/inf/bool)."""
    arms_a = part_a['arms']

    def _ci_pos(diff_block: dict[str, Any], key: str) -> bool:
        val = (diff_block.get(key) or {}).get('ci_lo')
        return g05._is_finite_num(val) and float(val) > 0.0

    # 1. mv121_placement_g05_rescue_verdict
    clears_g05 = False
    for arm_name in PRIMARY_ARMS:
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

    diffs_108 = part_a['paired_diffs_vs_mv108_two_layer']
    diffs_111 = part_a['paired_diffs_vs_mv111_combined']
    beats_both = False
    for arm_name in PRIMARY_ARMS:
        d108 = diffs_108[f'{arm_name}_minus_two_layer_mv102_qwen2m_oof']
        d111 = diffs_111[f'{arm_name}_minus_two_layer_combined_generic_plus_contrastive_oof']
        beats_pr = _ci_pos(d108, 'delta_pr_auc') and _ci_pos(d111, 'delta_pr_auc')
        beats_r1 = _ci_pos(d108, 'delta_recall_at_1ff') and _ci_pos(d111, 'delta_recall_at_1ff')
        if beats_pr or beats_r1:
            beats_both = True
            break

    if clears_g05:
        v_rescue = 'clears_g05_placement_bar'
    elif beats_both:
        v_rescue = 'beats_mv108_and_mv111_below_bar'
    else:
        v_rescue = 'no_gain_over_mv108_and_mv111'

    # 2. mv121_fast_nli_vs_stage1_verdict
    d_fast = part_a['paired_diffs_vs_mv102_stage1']['two_layer_mv102_nli_fast_oof_minus_hybrid_mv102_mv97_bge_oof']
    if _ci_pos(d_fast, 'delta_pr_auc') or _ci_pos(d_fast, 'delta_recall_at_1ff'):
        v_fast = 'fast_nli_beats_mv102_stage1'
    else:
        v_fast = 'fast_nli_neutral_or_worse'

    # 3. mv121_target_para_hit_verdict
    hit_block = part_a['target_paragraph_hit_rate']['nli_best_alt_para_argmax_hit']
    hit_clears = False
    all_rate = (hit_block.get('all_funnel_positives') or {}).get('rate')
    if g05._is_finite_num(all_rate) and float(all_rate) >= TARGET_PARA_HIT_BAR:
        hit_clears = True
    else:
        det_map = hit_block.get('detected_positives_at_r50') or {}
        for arm_name in PRIMARY_ARMS:
            r_val = (det_map.get(arm_name) or {}).get('rate')
            if g05._is_finite_num(r_val) and float(r_val) >= TARGET_PARA_HIT_BAR:
                hit_clears = True
                break
    v_hit = 'nli_target_para_hit_clears_80pct' if hit_clears else 'nli_target_para_hit_below_80pct'

    # 4. nli_relocation_latency_viability_verdict
    models_lat = (latency or {}).get('models') or {}
    nli_med = (models_lat.get('deberta_nli') or {}).get('median_ms')
    fcg_med = (models_lat.get('factcg') or {}).get('median_ms')
    if (
        g05._is_finite_num(nli_med)
        and g05._is_finite_num(fcg_med)
        and float(nli_med) > 0.0
        and float(fcg_med) > 0.0
        and min(float(nli_med), float(fcg_med)) <= LATENCY_BUDGET_MS
    ):
        v_lat = 'under_250ms_per_candidate'
    else:
        v_lat = 'over_250ms_per_candidate'

    return {
        'mv121_placement_g05_rescue_verdict': v_rescue,
        'mv121_fast_nli_vs_stage1_verdict': v_fast,
        'mv121_target_para_hit_verdict': v_hit,
        'nli_relocation_latency_viability_verdict': v_lat,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv102_dir: Path = MV102_DIR,
    mv103_dir: Path = MV103_DIR,
    mv108_dir: Path = MV108_DIR,
    mv111_dir: Path = MV111_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2b: Offline 5-fold doc-held-out evaluation with MV-102/MV-108/MV-111 parity, 4 primary arms & 4 verdicts."""
    out = Path(out)
    mv102_dir = Path(mv102_dir)
    mv108_dir = Path(mv108_dir)
    mv111_dir = Path(mv111_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv102_dir=mv102_dir,
        mv103_dir=mv103_dir,
        mv108_dir=mv108_dir,
        mv111_dir=mv111_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest108 = mtm._load_json(mv108_dir / 'funnel_manifest.json', 'mv108/funnel_manifest.json')
    all_docs: list[str] = list(manifest108['all_docs'])
    fold_of_doc: dict[str, int] = {str(k): int(v) for k, v in manifest108['fold_of_doc'].items()}
    pa_all_meta: list[dict] = manifest108['part_a']['all_items_meta']
    funnel_items: list[dict] = manifest108['part_a']['funnel_items']
    funnel_item_by_id = {str(it['item_id']): it for it in funnel_items}

    # Load & fail-closed cross-check Step 2a NPZ + latency benchmark
    nli_feats_funnel, best_alt_funnel = _load_and_crosscheck_scores_npz(
        out / 'nli_relocation_scores.npz', funnel_items,
    )
    latency_obj = mtm._load_json(out / 'latency_benchmark.json', 'mv121/latency_benchmark.json')

    n_total = len(pa_all_meta)
    bge = np.asarray([float(m['bge_centred_loo']) for m in pa_all_meta], dtype=np.float64)
    mv97_mb = np.asarray([float(m['mv97_trained_modernbert_base']) for m in pa_all_meta], dtype=np.float64)
    mv102_ens3 = np.asarray([float(m['mv102_longctx_large_ens3']) for m in pa_all_meta], dtype=np.float64)
    mv102_hyb = np.asarray([float(m['hybrid_mv102_mv97_bge_oof']) for m in pa_all_meta], dtype=np.float64)
    in_funnel_mask = np.asarray([bool(m['in_funnel']) for m in pa_all_meta], dtype=bool)
    funnel_ind = in_funnel_mask.astype(np.float64)
    y_a = np.asarray([int(m['y']) for m in pa_all_meta], dtype=np.int8)
    folds_a = np.asarray([int(m['fold']) for m in pa_all_meta], dtype=np.int64)
    docs_a = [str(m['doc']) for m in pa_all_meta]

    # Map funnel-indexed NLI features and best_alt_para onto full 5,208-item arrays (0.0 / -1 outside funnel)
    funnel_pos_by_id = {str(it['item_id']): idx for idx, it in enumerate(funnel_items)}
    nli_feats_full: dict[str, np.ndarray] = {k: np.zeros(n_total, dtype=np.float64) for k in FEATURE_KEYS}
    best_alt_full = np.full(n_total, -1, dtype=np.int64)
    for i, m in enumerate(pa_all_meta):
        if not m['in_funnel']:
            continue
        iid = str(m['item_id'])
        if iid not in funnel_pos_by_id:
            raise SystemExit(f'refused: in_funnel item {iid} missing from funnel_items')
        f_idx = funnel_pos_by_id[iid]
        for k in FEATURE_KEYS:
            nli_feats_full[k][i] = nli_feats_funnel[k][f_idx]
        best_alt_full[i] = best_alt_funnel[f_idx]

    # Reconstruct MV-108 generic & MV-111 contrastive journals
    j_mv108_q4 = mv96._load_ok_journal(mv108_dir / 'part_a_qwen4_35b.jsonl', 'mv108/part_a_qwen4_35b.jsonl')
    j_mv108_q38 = mv96._load_ok_journal(mv108_dir / 'part_a_qwen38_27b.jsonl', 'mv108/part_a_qwen38_27b.jsonl')
    raw_mv108_q4, _, _ = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv108_q4, funnel_key='in_funnel', label='mv108_generic_qwen4_35b',
    )
    raw_mv108_q38, _, _ = mv100._extract_part_a_scores_and_hits(
        pa_all_meta, j_mv108_q38, funnel_key='in_funnel', label='mv108_generic_qwen38_27b',
    )
    raw_mv108_2m = 0.5 * (raw_mv108_q4 + raw_mv108_q38)

    j_con_q4 = mv96._load_ok_journal(mv111_dir / 'contrastive_qwen4_35b.jsonl', 'mv111/contrastive_qwen4_35b.jsonl')
    j_con_q38 = mv96._load_ok_journal(mv111_dir / 'contrastive_qwen38_27b.jsonl', 'mv111/contrastive_qwen38_27b.jsonl')
    con_q4 = mv111._extract_contrastive_features_and_hits(
        pa_all_meta, funnel_item_by_id, j_con_q4, label='contrastive_qwen4_35b',
    )
    con_q38 = mv111._extract_contrastive_features_and_hits(
        pa_all_meta, funnel_item_by_id, j_con_q38, label='contrastive_qwen38_27b',
    )

    # Exact baseline two-layer OOF logistic reconstructions (MV-108 and MV-111 parity)
    oof_mv108_2m, _ = mv100._fit_multi_feature_oof_logistic(
        [bge, mv97_mb, mv102_ens3, raw_mv108_2m], y_a, folds_a,
    )
    oof_mv111_combined, _ = mv100._fit_multi_feature_oof_logistic(
        [
            mv102_hyb, funnel_ind,
            raw_mv108_q4, raw_mv108_q38,
            con_q4['fit_margin'], con_q4['removal'], con_q4['current_fit'], con_q4['best_alt_fit'],
            con_q38['fit_margin'], con_q38['removal'], con_q38['current_fit'], con_q38['best_alt_fit'],
        ],
        y_a, folds_a, n_folds=N_FOLDS, lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )

    # 4 Primary MV-121 OOF arms (strictly 5-fold doc-held-out L2-logistic, lam=1.0, gtol=1e-12)
    nli_model_cols_funnel = [nli_feats_full[k][in_funnel_mask] for k in NLI_RELOCATION_MODEL_FEATURES]
    oof_nli_only_in_funnel, folds_nli_funnel = mv100._fit_multi_feature_oof_logistic(
        nli_model_cols_funnel,
        y_a[in_funnel_mask],
        folds_a[in_funnel_mask],
        n_folds=N_FOLDS,
        lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )
    min_funnel_score = float(np.min(oof_nli_only_in_funnel)) if len(oof_nli_only_in_funnel) > 0 else 0.0
    max_hyb = float(np.max(mv102_hyb)) if len(mv102_hyb) > 0 else 0.0
    oof_nli_relocation_funnel = np.empty(n_total, dtype=np.float64)
    oof_nli_relocation_funnel[in_funnel_mask] = oof_nli_only_in_funnel
    oof_nli_relocation_funnel[~in_funnel_mask] = (
        min_funnel_score - 1.0 + SLOW_TIEBREAK_EPS * (mv102_hyb[~in_funnel_mask] - max_hyb)
    )

    nli_model_cols_full = [nli_feats_full[k] for k in NLI_RELOCATION_MODEL_FEATURES]

    oof_mv102_nli_fast, folds_mv102_nli_fast = mv100._fit_multi_feature_oof_logistic(
        [mv102_hyb, funnel_ind, *nli_model_cols_full],
        y_a, folds_a, n_folds=N_FOLDS, lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )
    oof_mv108_qwen2m_nli, folds_mv108_qwen2m_nli = mv100._fit_multi_feature_oof_logistic(
        [mv102_hyb, funnel_ind, raw_mv108_q4, raw_mv108_q38, *nli_model_cols_full],
        y_a, folds_a, n_folds=N_FOLDS, lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )
    oof_mv111_combined_nli, folds_mv111_combined_nli = mv100._fit_multi_feature_oof_logistic(
        [
            mv102_hyb, funnel_ind,
            raw_mv108_q4, raw_mv108_q38,
            con_q4['fit_margin'], con_q4['removal'], con_q4['current_fit'], con_q4['best_alt_fit'],
            con_q38['fit_margin'], con_q38['removal'], con_q38['current_fit'], con_q38['best_alt_fit'],
            *nli_model_cols_full,
        ],
        y_a, folds_a, n_folds=N_FOLDS, lam=TWO_LAYER_LOGISTIC_LAMBDA,
    )

    arm_scores_a = {
        'hybrid_mv102_mv97_bge_oof': mv102_hyb,
        'two_layer_mv102_qwen2m_oof': oof_mv108_2m,
        'two_layer_combined_generic_plus_contrastive_oof': oof_mv111_combined,
        'nli_relocation_funnel_oof': oof_nli_relocation_funnel,
        'two_layer_mv102_nli_fast_oof': oof_mv102_nli_fast,
        'two_layer_mv108_qwen2m_nli_oof': oof_mv108_qwen2m_nli,
        'two_layer_mv111_combined_nli_oof': oof_mv111_combined_nli,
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
        for name in PRIMARY_ARMS
    }
    paired_diffs_vs_mv111_combined = {
        f'{name}_minus_two_layer_combined_generic_plus_contrastive_oof': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['two_layer_combined_generic_plus_contrastive_oof'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_ARMS
    }
    paired_diffs_vs_mv102_stage1 = {
        f'{name}_minus_hybrid_mv102_mv97_bge_oof': rescue.paired_operational_diff_bootstrap(
            arm_scores_a[name], arm_scores_a['hybrid_mv102_mv97_bge_oof'], y_a, docs_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name in PRIMARY_ARMS
    }

    # Target-paragraph localization hit rate (nli_best_alt_para_argmax_hit)
    funnel_pos_total = 0
    funnel_pos_hits = 0
    is_hit_arr = np.zeros(n_total, dtype=bool)
    for i, m in enumerate(pa_all_meta):
        if m['in_funnel'] and int(m['y']) == 1:
            funnel_pos_total += 1
            home_0 = int(m['true_home_paragraph']) - 1
            if int(best_alt_full[i]) == home_0:
                funnel_pos_hits += 1
                is_hit_arr[i] = True

    det_r50_hits_by_arm: dict[str, dict[str, Any]] = {}
    for arm_name in PRIMARY_ARMS:
        flag_r50, _, _, _ = rescue._compute_oof_flags(
            arm_scores_a[arm_name], y_a, folds_a,
            all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=N_FOLDS,
        )
        det_pos_mask = in_funnel_mask & (y_a == 1) & (flag_r50 == 1)
        det_tot = int(np.sum(det_pos_mask))
        det_hits = int(np.sum(det_pos_mask & is_hit_arr))
        det_r50_hits_by_arm[arm_name] = {
            'hits': det_hits,
            'total': det_tot,
            'rate': (det_hits / det_tot) if det_tot > 0 else None,
        }

    nli_hit_summary = {
        'all_funnel_positives': {
            'hits': funnel_pos_hits,
            'total': funnel_pos_total,
            'rate': (funnel_pos_hits / funnel_pos_total) if funnel_pos_total > 0 else None,
        },
        'detected_positives_at_r50': det_r50_hits_by_arm,
    }

    if check_parity:
        metric_keys = (
            'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
            'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
        )
        mv102_ref = mtm._load_json(mv102_dir / 'results.json', 'mv102/results.json')
        mv108_ref = mtm._load_json(mv108_dir / 'results.json', 'mv108/results.json')
        mv111_ref = mtm._load_json(mv111_dir / 'results.json', 'mv111/results.json')
        parity = mv100._check_metric_parity_pairs(
            [
                ('mv102.hybrid_mv102_mv97_bge_oof', arms_a['hybrid_mv102_mv97_bge_oof'], mv102_ref['arms']['hybrid_mv102_mv97_bge_oof']),
                ('mv108.hybrid_mv102_mv97_bge_oof', arms_a['hybrid_mv102_mv97_bge_oof'], mv108_ref['part_a_placement']['arms']['hybrid_mv102_mv97_bge_oof']),
                ('mv108.two_layer_mv102_qwen2m_oof', arms_a['two_layer_mv102_qwen2m_oof'], mv108_ref['part_a_placement']['arms']['two_layer_mv102_qwen2m_oof']),
                ('mv111.hybrid_mv102_mv97_bge_oof', arms_a['hybrid_mv102_mv97_bge_oof'], mv111_ref['part_a_placement']['arms']['hybrid_mv102_mv97_bge_oof']),
                ('mv111.two_layer_mv102_qwen2m_oof', arms_a['two_layer_mv102_qwen2m_oof'], mv111_ref['part_a_placement']['arms']['two_layer_mv102_qwen2m_oof']),
                ('mv111.two_layer_combined_generic_plus_contrastive_oof', arms_a['two_layer_combined_generic_plus_contrastive_oof'], mv111_ref['part_a_placement']['arms']['two_layer_combined_generic_plus_contrastive_oof']),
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
        'paired_diffs_vs_mv111_combined': paired_diffs_vs_mv111_combined,
        'paired_diffs_vs_mv102_stage1': paired_diffs_vs_mv102_stage1,
        'oof_folds': {
            'nli_relocation_funnel_oof': folds_nli_funnel,
            'two_layer_mv102_nli_fast_oof': folds_mv102_nli_fast,
            'two_layer_mv108_qwen2m_nli_oof': folds_mv108_qwen2m_nli,
            'two_layer_mv111_combined_nli_oof': folds_mv111_combined_nli,
        },
        'target_paragraph_hit_rate': {
            'nli_best_alt_para_argmax_hit': nli_hit_summary,
            'mv111_contrastive_qwen4_35b': con_q4['hit_rate'],
            'mv111_contrastive_qwen38_27b': con_q38['hit_rate'],
        },
    }
    verdicts = evaluate_verdicts(part_a_res, latency_obj)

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
        'latency_benchmark': latency_obj,
        'part_a_placement': part_a_res,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-121: D-112 G-05 Placement Cross-Paragraph Discourse-NLI Relocation-Margin & Two-Layer Rescue',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv102-dir', type=Path, default=MV102_DIR)
        p.add_argument('--mv103-dir', type=Path, default=MV103_DIR)
        p.add_argument('--mv108-dir', type=Path, default=MV108_DIR)
        p.add_argument('--mv111-dir', type=Path, default=MV111_DIR)
        p.add_argument('--factcg-dir', type=Path, default=FACTCG_MODEL_DIR)
        p.add_argument('--nli-dir', type=Path, default=NLI_MODEL_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'score', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'score':
            sp.add_argument('--batch-size', type=int, default=SCORE_BATCH_SIZE)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv102_dir=args.mv102_dir,
        mv103_dir=args.mv103_dir,
        mv108_dir=args.mv108_dir,
        mv111_dir=args.mv111_dir,
        factcg_dir=args.factcg_dir,
        nli_dir=args.nli_dir,
        record_path=rec,
    )

    if args.cmd == 'freeze':
        res = freeze(**common)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'step2_run': res['step2_run'],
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
    elif args.cmd == 'score':
        res = score(**common, batch_size=args.batch_size)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_funnel_candidates': res['n_funnel_candidates'],
            'total_bidirectional_pairs': res['total_bidirectional_pairs'],
            'scores_npz_sha256': res['scores_npz_sha256'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
