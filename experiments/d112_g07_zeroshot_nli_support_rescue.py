"""MV-115: D-112 G-07.2 Zero-Shot Pretrained Factual-Grounding & NLI Cross-Encoder Support Retrieval Rescue.

Tests whether zero-shot pretrained factual-grounding and NLI cross-encoders
(``yaxili96/FactCG-DeBERTa-v3-Large`` and ``MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli``)
over MV-112's frozen Stage-1 ``hybrid_bge_bm25_evprior_oof`` top-40 candidate pool (``~9,926``
``(premise=candidate_sentence, hypothesis=query_claim)`` pairs, ``max_length = 512``, zero fine-tuning,
zero new LLM calls, 100% offline I9, ``$0.00`` USD) rescue the proposed ``G-07.2`` ``Recall@5 >= 0.80``
bar and/or match or beat slow local-LLM reranking (``MV-110`` ``0.6863``) and fine-tuned
``ModernBERT-large`` (``MV-112`` ``0.6930``) at ``<= 250 ms/query`` on RTX 3090.

Reuses MV-104/MV-110/MV-112's exact frozen 250 ``all_eligible`` grounded claim+evidence paragraphs
(74 ``mv94_b2_74_slice``, 6,037 aligned eval sentences across 24 non-MV-33 discovery docs /
5 verbatim MV-84 folds; private ``test_half`` completely untouched), verifying ``<= 1e-12`` parity
against ``mv104-r313/results.json``, ``mv110-r313/results.json``, and ``mv112-r313/results.json``.

Strictly position-blind: ZERO distance, proximity, paragraph-index, or section-id features in any
retriever, zero-shot scorer, or two-layer fusion (``same_section_hit_share`` is recorded strictly as
a read-only diagnostic).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115,
I9) — NOT a G-07 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment,
and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 36 pinned
upstream files as raw bytes (resolving HF snapshot symlinks via ``os.path.realpath``). They NEVER
parse any upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER load model weights, run
0 GPU jobs, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv115-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-07 passes::

    python -m experiments.d112_g07_zeroshot_nli_support_rescue freeze --out /work/embed-write/output/moves/mv115-r313
    python -m experiments.d112_g07_zeroshot_nli_support_rescue verify-freeze --out /work/embed-write/output/moves/mv115-r313
    python -m experiments.d112_g07_zeroshot_nli_support_rescue score --out /work/embed-write/output/moves/mv115-r313
    python -m experiments.d112_g07_zeroshot_nli_support_rescue evaluate --out /work/embed-write/output/moves/mv115-r313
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

from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g07_evprior_rerank_rescue as mv110
from experiments import d112_g07_modernbert_xenc_rescue as mv112
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_slow_verifier_scaling as mv96
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-115'
GATE = 'd112_g07_zeroshot_nli_support_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g07-zeroshot-nli-support-rescue-v1'

MV84_DIR = mv104.MV84_DIR
MV90_RESULTS_PATH = mv104.MV90_RESULTS_PATH
MV92_DIR = mv104.MV92_DIR
MV94_DIR = mv104.MV94_DIR
MV104_DIR = mv104.OUT
MV110_DIR = mv110.OUT
MV112_DIR = mv112.OUT
TRAIN_PYTHON = mv112.TRAIN_PYTHON

FACTCG_MODEL_ID = 'yaxili96/FactCG-DeBERTa-v3-Large'
FACTCG_MODEL_DIR = Path(
    '/home/dev/.cache/huggingface/hub/models--yaxili96--FactCG-DeBERTa-v3-Large/'
    'snapshots/0430e3509dbd28d2dff7a117c0eae25359ff3e80'
)
NLI_MODEL_ID = 'MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'
NLI_MODEL_DIR = Path(
    '/home/dev/.cache/huggingface/hub/models--MoritzLaurer--DeBERTa-v3-large-mnli-fever-anli-ling-wanli/'
    'snapshots/b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7'
)

OUT = Path('/work/embed-write/output/moves/mv115-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'zeroshot_scores.npz',
    'score_summary.json',
    'latency_benchmark.json',
    'results.json',
)

MV84_PINNED_FILES = mv104.MV84_PINNED_FILES
MV92_PINNED_FILES = mv104.MV92_PINNED_FILES
MV94_PINNED_FILES = mv104.MV94_PINNED_FILES
MV104_PINNED_FILES = mv110.MV104_PINNED_FILES
MV110_PINNED_FILES = mv112.MV110_PINNED_FILES
MV112_PINNED_FILES = (
    'freeze.json',
    'candidates_manifest.json',
    'oof_xenc_scores.json',
    'results.json',
)
HF_SNAPSHOT_PINNED_FILES = (
    'config.json',
    'tokenizer_config.json',
    'tokenizer.json',
    'spm.model',
    'model.safetensors',
)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': dict(mv104.DEFAULT_EXPECTED_SHA256['mv84']),
    'mv90': dict(mv104.DEFAULT_EXPECTED_SHA256['mv90']),
    'mv92': dict(mv104.DEFAULT_EXPECTED_SHA256['mv92']),
    'mv94': dict(mv104.DEFAULT_EXPECTED_SHA256['mv94']),
    'mv104': dict(mv110.DEFAULT_EXPECTED_SHA256['mv104']),
    'mv110': dict(mv112.DEFAULT_EXPECTED_SHA256['mv110']),
    'mv112': {
        'freeze.json': 'd747ade8b8c152ff82610cadd6064980e6a2b48e6737b131a4bba0093035acc0',
        'candidates_manifest.json': '0017ee039d00a8b7dca2e262964650b2ba642a840e7c99166ceee94ae2a2e76a',
        'oof_xenc_scores.json': 'e2099392509d27284da4eee7a0fb2c94cea5494f3fda2b53789557e048277509',
        'results.json': '5f74581ebe95b44122ab61d15e2a97f0b1a5b96d01b8597a12ae67b693c8bb8f',
    },
    'factcg': {
        'config.json': '6cd7a7f11c44516a4a8e4378514ee0c18e4bf5fa252857fd56254db2e4279184',
        'tokenizer_config.json': '557b3d33d3f41b81ad769244e506549e98a1857d41dd58160aacd4d98d710b5a',
        'tokenizer.json': '05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202',
        'spm.model': 'c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd',
        'model.safetensors': '379a343d1ca25c9dfe24ae149f76cc958ea4f09c00dae88bd49bbbf58c749d5e',
    },
    'deberta_nli': {
        'config.json': '7f9d420b616691c5b575bab8839719aefbddc656d8e1316519414b097ce43e3d',
        'tokenizer_config.json': '556a192d83e3edb45a09a6207095dd9295c3b2279062e5cc430feac4cb7a0817',
        'tokenizer.json': '7aa118770f066a74530d161c7d0b994d0629cc0ff3a0df213f184192773f960a',
        'spm.model': 'c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd',
        'model.safetensors': 'c03cd208bf920b4fbbb182a0535859a566e8acc3477d2b536bf87b769978524b',
    },
}

N_FOLDS = mv104.N_FOLDS  # 5
TOP_K_XENC = mv112.TOP_K_XENC  # 40
TOP_K_MV110 = mv110.TOP_K_RERANK  # 20

# Zero-shot scoring & polarity constants (empirically verified on synthetic entailed vs contradicted controls)
MAX_LENGTH = 512
SCORE_BATCH_SIZE = 32
FACTCG_GROUNDED_LABEL_IDX = 1
FACTCG_UNGROUNDED_LABEL_IDX = 0
NLI_ENTAIL_LABEL_IDX = 0
NLI_NEUTRAL_LABEL_IDX = 1
NLI_CONTRA_LABEL_IDX = 2

POLARITY_ENTAILED_PAIR = ('The bridge is 42 meters long.', 'The bridge is 42 meters long.')
POLARITY_CONTRADICTED_PAIR = ('The bridge is 42 meters long.', 'The bridge is 100 meters long.')

# Latency benchmark constants (RTX 3090 bfloat16/float16, single-query top-40 batch)
LATENCY_WARMUP_QUERIES = 5
LATENCY_BENCH_QUERIES = 50
LATENCY_BUDGET_MS = 250.0
TIMING_SCOPE = 'gpu_top40_batch_forward_pass_with_h2d_copy_after_pretokenization'

# Evaluation & bootstrap constants
BOOT_SEED = 115100
B2_SLICE_BOOT_SEED = BOOT_SEED + 1000  # 116100
BOOTSTRAP_DRAWS = 2000
LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
PARITY_ATOL = 1e-12

G07_2_RECALL_AT_5_BAR = 0.80
G07_2_RECALL_AT_5_CI_LO_BAR = 0.75
FAST_VS_SLOW_MARGIN = -0.02

BASELINE_ARMS = (
    'mv104_evprior_oof',
    'mv110_evprior_rerank_2m_qwen',
    'mv110_two_layer_evprior_qwen38_oof',
    'mv110_two_layer_evprior_2m_oof',
    'mv112_two_layer_evprior_xenc_qwen2m_oof',
)
PRIMARY_ARMS = (
    'factcg_zeroshot_top40',
    'deberta_nli_zeroshot_top40',
    'two_layer_evprior_nli_fast_oof',
    'two_layer_evprior_nli_qwen38_oof',
    'two_layer_evprior_nli_qwen2m_oof',
)
ALL_ARMS = BASELINE_ARMS + PRIMARY_ARMS
DELTA_REF_ARMS = (
    'mv104_evprior_oof',
    'mv110_two_layer_evprior_qwen38_oof',
    'mv110_two_layer_evprior_2m_oof',
    'mv112_two_layer_evprior_xenc_qwen2m_oof',
)

METRIC_KEYS = mv112.METRIC_KEYS
DELTA_METRIC_KEYS = mv112.DELTA_METRIC_KEYS

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-07.2 zero-shot pretrained factual-grounding & NLI '
    'cross-encoder support retrieval rescue (FactCG-DeBERTa-v3-Large + DeBERTa-v3-large-mnli-fever-anli-ling-wanli '
    'over MV-112 frozen Stage-1 hybrid_bge_bm25_evprior_oof top-40 + fast/slow 5-fold doc-held-out OOF '
    'L2-logistic fusion; Recall@5 >= 0.80 proposed bar, Round 224, D-023, D-034, D-039, D-069, D-074, '
    'D-081, D-102, D-110, D-112, D-115, I9) on D-023-audited MV-84 (6,037 eval sentences / 24 docs / '
    '327 sections / 5 verbatim folds), MV-90 cutoffs, MV-92 vectors, MV-94 funnel manifest, MV-104 frozen '
    '250 all_eligible queries (74 mv94_b2_74_slice), MV-110 frozen top-20 local-LLM rerank journals, and '
    'MV-112 frozen top-40 manifest/scores (zero fine-tuning; zero new LLM calls; private test_half '
    'completely untouched; 100% offline I9; $0.00 USD cloud spend). NOT a G-07 pass and NOT MV-46 final '
    'operator-edited scheme; carries zero expert/operator judgment; decides nothing for MV-33, MV-43, '
    'MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-115 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_lease_for_score': (
        'Step 2 score must run under gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python '
        '(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO); zero fine-tuning and zero LLM calls ($0.00 USD).'
    ),
}

VERDICT_RULES = {
    'g07_2_nli_rescue_bar_verdict': {
        'target': 'all_eligible recall_at_5 across the 5 primary MV-115 arms',
        'rescues_g07_2_bar': (
            'any of the 5 primary arms achieves recall_at_5 >= 0.80 AND recall_at_5.ci_lo >= 0.75 on all_eligible'
        ),
        'beats_mv110_below_g07_2_bar': (
            'otherwise, if any of the 5 primary arms has strictly positive delta_recall_at_5.ci_lo > 0.0 '
            'vs mv110_two_layer_evprior_qwen38_oof on all_eligible'
        ),
        'no_gain_over_mv110': 'otherwise',
    },
    'g07_2_fast_nli_vs_slow_llm_verdict': {
        'target': 'two_layer_evprior_nli_fast_oof (fast-only) vs mv110_two_layer_evprior_qwen38_oof (slow LLM) on all_eligible',
        'fast_nli_clears_or_matches_slow_llm': (
            'two_layer_evprior_nli_fast_oof achieves recall_at_5 >= mv110_two_layer_evprior_qwen38_oof.recall_at_5 '
            'OR paired delta_recall_at_5(two_layer_evprior_nli_fast_oof - mv110_two_layer_evprior_qwen38_oof).ci_lo >= -0.02 '
            'on all_eligible'
        ),
        'slow_llm_beats_fast_nli_significantly': 'otherwise',
    },
    'g07_2_b2_slice_nli_verdict': {
        'target': 'mv94_b2_74_slice recall_at_5 across the 5 primary MV-115 arms',
        'b2_slice_clears_g07_2_bar': (
            'any of the 5 primary arms achieves recall_at_5 >= 0.80 on mv94_b2_74_slice'
        ),
        'b2_slice_below_g07_2_bar': 'otherwise',
    },
    'nli_latency_viability_verdict': {
        'target': 'RTX 3090 single-query top-40 batched pure-inference latency for both FactCG and DeBERTa-NLI',
        'under_250ms_per_query': (
            'both factcg.median_ms and deberta_nli.median_ms are strictly finite > 0.0 (non-bool) '
            'AND min(factcg.median_ms, deberta_nli.median_ms) <= 250.0'
        ),
        'over_250ms_per_query': 'otherwise',
    },
}

_finite_float = mv104._finite_float


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mv112.__file__).name: mtm._sha256_file(mv112.__file__),
        Path(mv110.__file__).name: mtm._sha256_file(mv110.__file__),
        **mv104._code_hashes(),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'boot_seed': BOOT_SEED,
        'b2_slice_boot_seed': B2_SLICE_BOOT_SEED,
    }


def _verify_file_hashes_realpath(
    base_dir: Path,
    rel_files: tuple[str, ...],
    expected: dict[str, str] | None,
    label: str,
) -> dict[str, str]:
    """Hash raw file bytes after resolving symlinks via os.path.realpath (zero JSON/NPZ/weight reads)."""
    actual: dict[str, str] = {}
    for rel in rel_files:
        fpath = Path(base_dir) / rel
        real_path = Path(os.path.realpath(fpath))
        if not real_path.is_file():
            raise SystemExit(f'refused: {label}/{rel} is missing (realpath={real_path})')
        digest = mtm._sha256_file(real_path)
        if expected is not None and rel in expected and digest != expected[rel]:
            raise SystemExit(
                f'refused: {label}/{rel} sha256 mismatch (got {digest}, expected {expected[rel]})'
            )
        actual[rel] = digest
    return actual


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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-115 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'score': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 20m -n "embed-write MV-115 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.{GATE} score '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-115 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


# --- Polarity verification helpers (deterministic synthetic controls, zero private data) --------------------------

def check_factcg_polarity_logits(
    logits: np.ndarray,
    *,
    expected_grounded_idx: int = FACTCG_GROUNDED_LABEL_IDX,
) -> dict[str, Any]:
    """Fail-closed check that FactCG grounded label index scores entailed > 0 and contradicted < 0."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.shape != (2, 2) or not np.all(np.isfinite(arr)):
        raise SystemExit(f'refused: FactCG polarity check expected finite (2, 2) logits, got shape={arr.shape}')
    if expected_grounded_idx not in (0, 1):
        raise SystemExit(f'refused: invalid expected_grounded_idx={expected_grounded_idx}')
    ungrounded_idx = 1 - expected_grounded_idx
    ent_diff = float(arr[0, expected_grounded_idx] - arr[0, ungrounded_idx])
    con_diff = float(arr[1, expected_grounded_idx] - arr[1, ungrounded_idx])
    ent_arg = int(np.argmax(arr[0]))
    con_arg = int(np.argmax(arr[1]))
    if ent_arg != expected_grounded_idx or con_arg != ungrounded_idx or not (ent_diff > 0.0 and con_diff < 0.0):
        raise SystemExit(
            f'refused: FactCG polarity mismatch (expected grounded_idx={expected_grounded_idx}, '
            f'entailed_argmax={ent_arg}, contradicted_argmax={con_arg}, '
            f'entailed_diff={ent_diff:.4f}, contradicted_diff={con_diff:.4f})'
        )
    return {
        'ok': True,
        'grounded_label_idx': expected_grounded_idx,
        'ungrounded_label_idx': ungrounded_idx,
        'entailed_grounded_logit': ent_diff,
        'contradicted_grounded_logit': con_diff,
    }


def check_nli_polarity_logits(
    logits: np.ndarray,
    *,
    id2label: dict[Any, str],
) -> dict[str, Any]:
    """Fail-closed check of DeBERTa-NLI id2label mapping and synthetic entailed/contradicted polarity."""
    norm = {int(k): str(v).strip().lower() for k, v in (id2label or {}).items()}
    if (
        norm.get(NLI_ENTAIL_LABEL_IDX) != 'entailment'
        or norm.get(NLI_NEUTRAL_LABEL_IDX) != 'neutral'
        or norm.get(NLI_CONTRA_LABEL_IDX) != 'contradiction'
    ):
        raise SystemExit(f'refused: DeBERTa-NLI id2label mismatch: {id2label}')
    arr = np.asarray(logits, dtype=np.float64)
    if arr.shape != (2, 3) or not np.all(np.isfinite(arr)):
        raise SystemExit(f'refused: DeBERTa-NLI polarity check expected finite (2, 3) logits, got shape={arr.shape}')
    ent_arg = int(np.argmax(arr[0]))
    con_arg = int(np.argmax(arr[1]))
    ent_diff = float(arr[0, NLI_ENTAIL_LABEL_IDX] - arr[0, NLI_CONTRA_LABEL_IDX])
    con_diff = float(arr[1, NLI_ENTAIL_LABEL_IDX] - arr[1, NLI_CONTRA_LABEL_IDX])
    if ent_arg != NLI_ENTAIL_LABEL_IDX or con_arg != NLI_CONTRA_LABEL_IDX or not (ent_diff > 0.0 and con_diff < 0.0):
        raise SystemExit(
            f'refused: DeBERTa-NLI polarity mismatch (entailed_argmax={ent_arg}, '
            f'contradicted_argmax={con_arg}, entailed_diff={ent_diff:.4f}, contradicted_diff={con_diff:.4f})'
        )
    return {
        'ok': True,
        'entail_label_idx': NLI_ENTAIL_LABEL_IDX,
        'neutral_label_idx': NLI_NEUTRAL_LABEL_IDX,
        'contra_label_idx': NLI_CONTRA_LABEL_IDX,
        'entailed_minus_contra': ent_diff,
        'contradicted_minus_contra': con_diff,
    }


def verify_factcg_snapshot_polarity_cpu(
    factcg_dir: Path = FACTCG_MODEL_DIR,
    *,
    expected_grounded_idx: int = FACTCG_GROUNDED_LABEL_IDX,
) -> dict[str, Any]:
    """Run deterministic 2-pair synthetic polarity check on local offline FactCG snapshot on CPU (0 private data)."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(factcg_dir), local_files_only=True)
    mod = AutoModelForSequenceClassification.from_pretrained(str(factcg_dir), local_files_only=True)
    mod.eval()
    pairs = [POLARITY_ENTAILED_PAIR, POLARITY_CONTRADICTED_PAIR]
    enc = tok(
        [p[0] for p in pairs],
        [p[1] for p in pairs],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt',
    )
    with torch.no_grad():
        logits = mod(**enc).logits.detach().cpu().numpy().astype(np.float64)
    return check_factcg_polarity_logits(logits, expected_grounded_idx=expected_grounded_idx)


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 36 pinned upstream files strictly by raw-byte SHA-256 via realpath (0 JSON/NPZ/weight loads)."""
    mv90_results_path = Path(mv90_results_path)
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv90', mv90_results_path.parent, (mv90_results_path.name,)),
        ('mv92', Path(mv92_dir), MV92_PINNED_FILES),
        ('mv94', Path(mv94_dir), MV94_PINNED_FILES),
        ('mv104', Path(mv104_dir), MV104_PINNED_FILES),
        ('mv110', Path(mv110_dir), MV110_PINNED_FILES),
        ('mv112', Path(mv112_dir), MV112_PINNED_FILES),
        ('factcg', Path(factcg_dir), HF_SNAPSHOT_PINNED_FILES),
        ('deberta_nli', Path(nli_dir), HF_SNAPSHOT_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = _verify_file_hashes_realpath(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 36 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        mv112_dir=mv112_dir,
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
            'pair_order': '(premise=candidate_sentence_text, hypothesis=query_claim_text)',
            'max_length': MAX_LENGTH,
            'truncation': True,
            'batch_size': SCORE_BATCH_SIZE,
            'precision_cuda': 'bfloat16_or_float16_autocast',
            'outputs': [
                'factcg_grounded_logit',
                'factcg_grounded_prob',
                'nli_entail_logit',
                'nli_contra_logit',
                'nli_entail_prob',
                'nli_entail_minus_contra',
            ],
            'latency_spec': {
                'models': ['factcg', 'deberta_nli'],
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
                'NO retriever, zero-shot cross-encoder, or two-layer fusion uses paragraph distance, '
                'sentence-index distance, paragraph-index, or section-id features; same_section_hit_share '
                'is recorded strictly as a read-only diagnostic.'
            ),
            'query_population': (
                'Exact MV-104/MV-110/MV-112 frozen 250 all_eligible grounded claim+evidence paragraphs '
                '(74 mv94_b2_74_slice) across 24 non-MV-33 discovery docs / 5 verbatim MV-84 folds, '
                'parity-locked <= 1e-12 against mv104-r313/results.json, mv110-r313/results.json, '
                'and mv112-r313/results.json.'
            ),
            'slices': ['all_eligible', 'mv94_b2_74_slice'],
            'stage1_retriever': 'hybrid_bge_bm25_evprior_oof',
            'top_k_xenc': TOP_K_XENC,
            'top_k_mv110': TOP_K_MV110,
            'baseline_arms': list(BASELINE_ARMS),
            'primary_arms': list(PRIMARY_ARMS),
            'all_arms': list(ALL_ARMS),
            'delta_ref_arms': list(DELTA_REF_ARMS),
            'metrics': list(METRIC_KEYS),
            'delta_metrics': list(DELTA_METRIC_KEYS),
            'standalone_tie_break': '(-score, -stage1_oof_score, eval_idx)',
            'two_layer_oof_spec': {
                'folds': N_FOLDS,
                'doc_held_out': True,
                'training_fold_standardization': True,
                'logistic_lambda': LOGISTIC_LAMBDA,
                'logistic_gtol': LOGISTIC_GTOL,
                'features_by_arm': {
                    'two_layer_evprior_nli_fast_oof': [
                        'stage1_evprior_logit',
                        'factcg_grounded_logit',
                        'nli_entail_logit',
                        'nli_contra_logit',
                    ],
                    'two_layer_evprior_nli_qwen38_oof': [
                        'stage1_evprior_logit',
                        'factcg_grounded_logit',
                        'nli_entail_logit',
                        'nli_contra_logit',
                        'qwen38_rank_feat',
                        'in_top20',
                    ],
                    'two_layer_evprior_nli_qwen2m_oof': [
                        'stage1_evprior_logit',
                        'factcg_grounded_logit',
                        'nli_entail_logit',
                        'nli_contra_logit',
                        'qwen4_rank_feat',
                        'qwen38_rank_feat',
                        'in_top20',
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
    mv112_dir: Path = MV112_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-115 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ/weight reads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv115/freeze.json')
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
    req_groups = {'mv84', 'mv90', 'mv92', 'mv94', 'mv104', 'mv110', 'mv112', 'factcg', 'deberta_nli'}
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
        mv112_dir=mv112_dir,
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


# --- Step 2a: Zero-Shot Pretrained Scoring & RTX 3090 Top-40 Latency Benchmark ------------------------------------

def _score_and_benchmark_model(
    model_dir: Path,
    model_key: str,
    queries: list[dict],
    *,
    batch_size: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    polarity_kind: str,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Load one local offline HF cross-encoder, verify synthetic polarity, score all pairs, and benchmark top-40 latency."""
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

    # 1. Mandatory deterministic synthetic polarity check before touching real candidates
    pol_pairs = [POLARITY_ENTAILED_PAIR, POLARITY_CONTRADICTED_PAIR]
    pol_logits = _run_batch([p[0] for p in pol_pairs], [p[1] for p in pol_pairs])
    if polarity_kind == 'factcg':
        polarity_info = check_factcg_polarity_logits(pol_logits, expected_grounded_idx=FACTCG_GROUNDED_LABEL_IDX)
    elif polarity_kind == 'deberta_nli':
        polarity_info = check_nli_polarity_logits(pol_logits, id2label=dict(model.config.id2label))
    else:
        raise SystemExit(f'refused: unknown polarity_kind={polarity_kind}')

    # 2. Score all (premise=candidate_sentence_text, hypothesis=query_claim_text) pairs
    all_premises: list[str] = []
    all_hypotheses: list[str] = []
    for q in queries:
        q_text = str(q['query_text'])
        for c in q['xenc_candidates']:
            all_premises.append(str(c['text']))
            all_hypotheses.append(q_text)

    chunks: list[np.ndarray] = []
    for start in range(0, len(all_premises), batch_size):
        end = start + batch_size
        chunks.append(_run_batch(all_premises[start:end], all_hypotheses[start:end]))
    all_logits = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2), dtype=np.float64)
    if not np.all(np.isfinite(all_logits)):
        raise SystemExit(f'refused: non-finite logits produced by {model_key}')

    # 3. Single-query top-40 batched pure-inference latency benchmark
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    bench_queries = [queries[i % len(queries)] for i in range(LATENCY_BENCH_QUERIES)]
    pretok_batches = [
        tokenizer(
            [str(c['text']) for c in bq['xenc_candidates']],
            [str(bq['query_text'])] * len(bq['xenc_candidates']),
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt',
        )
        for bq in bench_queries
    ]
    ctx = torch.autocast('cuda', dtype=amp_dtype) if use_amp else torch.autocast('cpu', enabled=False)
    with torch.no_grad():
        for enc_w in pretok_batches[:LATENCY_WARMUP_QUERIES]:
            with ctx:
                _ = model(
                    input_ids=enc_w['input_ids'].to(device),
                    attention_mask=enc_w['attention_mask'].to(device),
                )
        if use_amp:
            torch.cuda.synchronize(device)
        lat_ms: list[float] = []
        for enc_b in pretok_batches:
            if use_amp:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with ctx:
                _ = model(
                    input_ids=enc_b['input_ids'].to(device),
                    attention_mask=enc_b['attention_mask'].to(device),
                )
            if use_amp:
                torch.cuda.synchronize(device)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(lat_ms, dtype=np.float64)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if use_amp else 0.0
    lat_info = {
        'model_key': model_key,
        'n_warmup': min(LATENCY_WARMUP_QUERIES, len(pretok_batches)),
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


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def score(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    batch_size: int = SCORE_BATCH_SIZE,
) -> dict:
    """Step 2a: Score all MV-112 top-40 pairs zero-shot with FactCG and DeBERTa-NLI + RTX 3090 latency benchmark."""
    out = Path(out)
    mv112_dir = Path(mv112_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        mv112_dir=mv112_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(mv112_dir / 'candidates_manifest.json', 'mv112/candidates_manifest.json')
    queries = manifest.get('queries') or []
    if not queries:
        raise SystemExit('refused: mv112/candidates_manifest.json contains 0 queries')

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

    # Model 1: FactCG-DeBERTa-v3-Large
    factcg_logits, factcg_pol, factcg_lat = _score_and_benchmark_model(
        Path(factcg_dir),
        'factcg',
        queries,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        polarity_kind='factcg',
    )
    factcg_probs = _softmax_rows(factcg_logits)
    factcg_grounded_logit = factcg_logits[:, FACTCG_GROUNDED_LABEL_IDX] - factcg_logits[:, FACTCG_UNGROUNDED_LABEL_IDX]
    factcg_grounded_prob = factcg_probs[:, FACTCG_GROUNDED_LABEL_IDX]

    # Model 2: MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
    nli_logits, nli_pol, nli_lat = _score_and_benchmark_model(
        Path(nli_dir),
        'deberta_nli',
        queries,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        polarity_kind='deberta_nli',
    )
    nli_probs = _softmax_rows(nli_logits)
    nli_entail_logit = nli_logits[:, NLI_ENTAIL_LABEL_IDX]
    nli_contra_logit = nli_logits[:, NLI_CONTRA_LABEL_IDX]
    nli_entail_prob = nli_probs[:, NLI_ENTAIL_LABEL_IDX]
    nli_entail_minus_contra = nli_entail_logit - nli_contra_logit

    query_ids: list[str] = []
    query_offsets: list[int] = [0]
    candidate_eval_idxs: list[int] = []
    for q in queries:
        query_ids.append(str(q['query_id']))
        for c in q['xenc_candidates']:
            candidate_eval_idxs.append(int(c['eval_idx']))
        query_offsets.append(len(candidate_eval_idxs))

    n_pairs = len(candidate_eval_idxs)
    if len(factcg_grounded_logit) != n_pairs or len(nli_entail_logit) != n_pairs:
        raise SystemExit('refused: scored pair count mismatch vs candidates_manifest.json')

    npz_path = out / 'zeroshot_scores.npz'
    tmp_npz = out / 'zeroshot_scores.tmp.npz'
    np.savez(
        tmp_npz,
        freeze_sha256=np.asarray(ver['freeze_sha256']),
        query_ids=np.asarray(query_ids, dtype=str),
        query_offsets=np.asarray(query_offsets, dtype=np.int64),
        candidate_eval_idxs=np.asarray(candidate_eval_idxs, dtype=np.int64),
        factcg_grounded_logit=factcg_grounded_logit.astype(np.float64),
        factcg_grounded_prob=factcg_grounded_prob.astype(np.float64),
        nli_entail_logit=nli_entail_logit.astype(np.float64),
        nli_contra_logit=nli_contra_logit.astype(np.float64),
        nli_entail_prob=nli_entail_prob.astype(np.float64),
        nli_entail_minus_contra=nli_entail_minus_contra.astype(np.float64),
    )
    os.replace(tmp_npz, npz_path)
    npz_sha = mtm._sha256_file(npz_path)

    latency_payload = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'device': device_str,
        'card': torch.cuda.get_device_name(device) if use_amp else None,
        'precision': precision,
        'batch_size_candidates': TOP_K_XENC,
        'timing_scope': TIMING_SCOPE,
        'n_warmup': LATENCY_WARMUP_QUERIES,
        'n_bench': LATENCY_BENCH_QUERIES,
        'factcg': factcg_lat,
        'deberta_nli': nli_lat,
        'min_median_ms': float(min(factcg_lat['median_ms'], nli_lat['median_ms'])),
    }
    ood._atomic_json(out / 'latency_benchmark.json', latency_payload)

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'zeroshot_scores_sha256': npz_sha,
        'lease_id': slow._active_lease_id(),
        'device': device_str,
        'precision': precision,
        'n_queries': len(query_ids),
        'n_pairs': n_pairs,
        'factcg_grounded_label_idx': FACTCG_GROUNDED_LABEL_IDX,
        'factcg_polarity_check': factcg_pol,
        'deberta_nli_polarity_check': nli_pol,
        'wall_seconds': time.perf_counter() - t0,
        'latency_benchmark': latency_payload,
    }
    ood._atomic_json(out / 'score_summary.json', summary)
    return summary


# --- Step 2b: 5-Fold OOF Two-Layer Fusion, Evaluation & Exhaustive 4-Axis Verdicts ------------------------------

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

    # Axis 1: g07_2_nli_rescue_bar_verdict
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

    # Axis 2: g07_2_fast_nli_vs_slow_llm_verdict
    fast_r5, _ = _r5_stat(all_arms, 'two_layer_evprior_nli_fast_oof')
    slow_r5, _ = _r5_stat(all_arms, 'mv110_two_layer_evprior_qwen38_oof')
    fast_minus_slow_lo = _delta_r5_lo('two_layer_evprior_nli_fast_oof_minus_mv110_two_layer_evprior_qwen38_oof')
    if (
        (fast_r5 is not None and slow_r5 is not None and fast_r5 >= slow_r5)
        or (fast_minus_slow_lo is not None and fast_minus_slow_lo >= FAST_VS_SLOW_MARGIN)
    ):
        v_fast_vs_slow = 'fast_nli_clears_or_matches_slow_llm'
    else:
        v_fast_vs_slow = 'slow_llm_beats_fast_nli_significantly'

    # Axis 3: g07_2_b2_slice_nli_verdict
    b2_clears = any(
        (fig := _r5_stat(b2_arms, arm)[0]) is not None and fig >= G07_2_RECALL_AT_5_BAR
        for arm in PRIMARY_ARMS
    )
    v_b2 = 'b2_slice_clears_g07_2_bar' if b2_clears else 'b2_slice_below_g07_2_bar'

    # Axis 4: nli_latency_viability_verdict (both strictly finite > 0.0, non-bool)
    lb = latency_benchmark or {}
    fcg_ms = _finite_float((lb.get('factcg') or {}).get('median_ms'))
    nli_ms = _finite_float((lb.get('deberta_nli') or {}).get('median_ms'))
    if (
        fcg_ms is not None
        and nli_ms is not None
        and fcg_ms > 0.0
        and nli_ms > 0.0
        and min(fcg_ms, nli_ms) <= LATENCY_BUDGET_MS
    ):
        v_lat = 'under_250ms_per_query'
    else:
        v_lat = 'over_250ms_per_query'

    return {
        'g07_2_nli_rescue_bar_verdict': v_rescue,
        'g07_2_fast_nli_vs_slow_llm_verdict': v_fast_vs_slow,
        'g07_2_b2_slice_nli_verdict': v_b2,
        'nli_latency_viability_verdict': v_lat,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv92_dir: Path = MV92_DIR,
    mv94_dir: Path = MV94_DIR,
    mv104_dir: Path = MV104_DIR,
    mv110_dir: Path = MV110_DIR,
    mv112_dir: Path = MV112_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2b: Evaluate all 10 arms (5 parity-locked baselines + 5 primary MV-115 arms) and emit 4-axis verdicts."""
    out = Path(out)
    mv110_dir = Path(mv110_dir)
    mv112_dir = Path(mv112_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv92_dir=mv92_dir,
        mv94_dir=mv94_dir,
        mv104_dir=mv104_dir,
        mv110_dir=mv110_dir,
        mv112_dir=mv112_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    score_summary = mtm._load_json(out / 'score_summary.json', 'mv115/score_summary.json')
    if score_summary.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: score_summary.json freeze_sha256 mismatch')

    latency_bench = mtm._load_json(out / 'latency_benchmark.json', 'mv115/latency_benchmark.json')
    if latency_bench.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: latency_benchmark.json freeze_sha256 mismatch')

    npz_path = out / 'zeroshot_scores.npz'
    if not npz_path.is_file():
        raise SystemExit(f'refused: missing {npz_path}')
    if score_summary.get('zeroshot_scores_sha256') != mtm._sha256_file(npz_path):
        raise SystemExit('refused: zeroshot_scores.npz sha256 mismatch vs score_summary.json')

    with np.load(npz_path, allow_pickle=False) as zdata:
        npz_frz_sha = str(zdata['freeze_sha256'].item())
        if npz_frz_sha != ver['freeze_sha256']:
            raise SystemExit('refused: zeroshot_scores.npz freeze_sha256 mismatch')
        zs_qids = [str(x) for x in zdata['query_ids'].tolist()]
        zs_offsets = zdata['query_offsets'].astype(np.int64)
        zs_cand_eis = zdata['candidate_eval_idxs'].astype(np.int64)
        zs_factcg_logit = zdata['factcg_grounded_logit'].astype(np.float64)
        zs_nli_entail = zdata['nli_entail_logit'].astype(np.float64)
        zs_nli_contra = zdata['nli_contra_logit'].astype(np.float64)
        zs_nli_diff = zdata['nli_entail_minus_contra'].astype(np.float64)

    for arr_name, arr in (
        ('factcg_grounded_logit', zs_factcg_logit),
        ('nli_entail_logit', zs_nli_entail),
        ('nli_contra_logit', zs_nli_contra),
        ('nli_entail_minus_contra', zs_nli_diff),
    ):
        if not np.all(np.isfinite(arr)):
            raise SystemExit(f'refused: non-finite values in zeroshot_scores.npz[{arr_name}]')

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

    man110, mv110_stage1_parity = mv112._verify_mv110_stage1_parity(queries_raw, per_query_fast, eval_rows, mv110_dir)
    res110 = mtm._load_json(mv110_dir / 'results.json', 'mv110/results.json')

    man112 = mtm._load_json(mv112_dir / 'candidates_manifest.json', 'mv112/candidates_manifest.json')
    oof112 = mtm._load_json(mv112_dir / 'oof_xenc_scores.json', 'mv112/oof_xenc_scores.json')
    res112 = mtm._load_json(mv112_dir / 'results.json', 'mv112/results.json')

    if list(man112.get('all_docs') or []) != all_docs:
        raise SystemExit('refused: all_docs mismatch between mv112/candidates_manifest.json and mv84')

    queries = man112['queries']
    q110_list = man110['queries']
    if len(queries) != len(queries_raw) or len(q110_list) != len(queries) or len(zs_qids) != len(queries):
        raise SystemExit('refused: query count mismatch across manifests and zeroshot_scores.npz')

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

    # MV-112 baseline reconstruction array (top-40)
    X112_2m_list: list[np.ndarray] = []
    oof112_q_map = oof112.get('queries') or {}

    # MV-115 two-layer fusion arrays (top-40)
    X115_fast_list: list[np.ndarray] = []
    X115_q38_list: list[np.ndarray] = []
    X115_2m_list: list[np.ndarray] = []
    y40_list: list[np.ndarray] = []
    top40_eis_per_q: list[list[int]] = []
    tail40_per_q: list[list[int]] = []
    s1_map_per_q: list[dict[int, float]] = []
    q_folds: list[int] = []

    for q_idx, (q, q110, fscores) in enumerate(zip(queries, q110_list, per_query_fast)):
        qid = q['query_id']
        if zs_qids[q_idx] != qid:
            raise SystemExit(f'refused: zeroshot_scores.npz query_id mismatch at idx {q_idx}: {zs_qids[q_idx]} vs {qid}')
        cand_idxs = q['candidate_eval_idxs']
        pos_set = set(q['pos_eval_idxs'])
        q_doc_sec = (q['doc'], q['section'])
        q_folds.append(int(q['fold']))

        ev_scores = fscores['hybrid_bge_bm25_evprior_oof']
        ev_ranked = mv104._order_candidates(ev_scores, cand_idxs)
        ev_by_ei = {int(ei): float(sc) for ei, sc in zip(cand_idxs, ev_scores)}
        s1_map_per_q.append(ev_by_ei)

        # 1. Baseline: mv104_evprior_oof
        ms_base = mv112._per_query_metrics_k40(ev_ranked, pos_set, q_doc_sec, eval_rows)
        for mk, val in ms_base.items():
            arm_metrics['mv104_evprior_oof'][mk][q_idx] = val

        # 2. MV-110 top-20 rerank features & mv110_evprior_rerank_2m_qwen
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

        ms_2m = mv112._per_query_metrics_k40(r_2m + tail20, pos_set, q_doc_sec, eval_rows)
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

        # 3. Top-40 candidate alignment with MV-112 and zeroshot_scores.npz
        top40_cands = q['xenc_candidates']
        top40_eis = [int(c['eval_idx']) for c in top40_cands]
        top40_set = set(top40_eis)
        tail40 = [ei for ei in ev_ranked if ei not in top40_set]
        top40_eis_per_q.append(top40_eis)
        tail40_per_q.append(tail40)

        off0 = int(zs_offsets[q_idx])
        off1 = int(zs_offsets[q_idx + 1])
        if zs_cand_eis[off0:off1].tolist() != top40_eis:
            raise SystemExit(f'refused: zeroshot_scores.npz candidate_eval_idxs mismatch on {qid}')

        fcg_40 = zs_factcg_logit[off0:off1]
        nli_ent_40 = zs_nli_entail[off0:off1]
        nli_con_40 = zs_nli_contra[off0:off1]
        nli_diff_40 = zs_nli_diff[off0:off1]

        # Primary arm 1: factcg_zeroshot_top40
        fcg_by_ei = {ei: float(sc) for ei, sc in zip(top40_eis, fcg_40)}
        fcg_ranked = sorted(top40_eis, key=lambda ei: (-fcg_by_ei[ei], -ev_by_ei[ei], int(ei)))
        ms_fcg = mv112._per_query_metrics_k40(fcg_ranked + tail40, pos_set, q_doc_sec, eval_rows)
        for mk, val in ms_fcg.items():
            arm_metrics['factcg_zeroshot_top40'][mk][q_idx] = val

        # Primary arm 2: deberta_nli_zeroshot_top40
        nli_by_ei = {ei: float(sc) for ei, sc in zip(top40_eis, nli_diff_40)}
        nli_ranked = sorted(top40_eis, key=lambda ei: (-nli_by_ei[ei], -ev_by_ei[ei], int(ei)))
        ms_nli = mv112._per_query_metrics_k40(nli_ranked + tail40, pos_set, q_doc_sec, eval_rows)
        for mk, val in ms_nli.items():
            arm_metrics['deberta_nli_zeroshot_top40'][mk][q_idx] = val

        # Shared top-40 features
        s1_40 = np.asarray([ev_by_ei[ei] for ei in top40_eis], dtype=np.float64)
        in_top20_40 = np.asarray([1.0 if ei in top20_set else 0.0 for ei in top40_eis], dtype=np.float64)
        q4_rr_40 = np.asarray(
            [(1.0 / float(rank_q4_map[ei])) if ei in rank_q4_map else 0.0 for ei in top40_eis],
            dtype=np.float64,
        )
        q38_rr_40 = np.asarray(
            [(1.0 / float(rank_q38_map[ei])) if ei in rank_q38_map else 0.0 for ei in top40_eis],
            dtype=np.float64,
        )
        y40_list.append(np.asarray([1.0 if ei in pos_set else 0.0 for ei in top40_eis], dtype=np.float64))

        # MV-112 OOF cross-encoder logits for baseline parity & paired deltas
        oof_entry = oof112_q_map.get(qid)
        if not isinstance(oof_entry, dict):
            raise SystemExit(f'refused: missing mv112 oof_xenc_scores entry for {qid}')
        xenc112_by_ei: dict[int, float] = {}
        for rec in oof_entry.get('candidates') or []:
            ei_val = int(rec['eval_idx'])
            lg = _finite_float(rec.get('xenc_logit'))
            if lg is None:
                raise SystemExit(f'refused: non-finite mv112 xenc_logit for {qid} eval_idx={ei_val}')
            xenc112_by_ei[ei_val] = lg
        if set(xenc112_by_ei.keys()) != top40_set:
            raise SystemExit(f'refused: mv112 oof_xenc_scores candidate set mismatch for {qid}')
        xenc112_40 = np.asarray([xenc112_by_ei[ei] for ei in top40_eis], dtype=np.float64)
        X112_2m_list.append(np.column_stack([s1_40, xenc112_40, in_top20_40, q4_rr_40, q38_rr_40]))

        # MV-115 top-40 two-layer fusion feature matrices
        X115_fast_list.append(np.column_stack([s1_40, fcg_40, nli_ent_40, nli_con_40]))
        X115_q38_list.append(np.column_stack([s1_40, fcg_40, nli_ent_40, nli_con_40, q38_rr_40, in_top20_40]))
        X115_2m_list.append(np.column_stack([s1_40, fcg_40, nli_ent_40, nli_con_40, q4_rr_40, q38_rr_40, in_top20_40]))

    # Reconstruct MV-110 two-layer baselines (top-20)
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
            ms = mv112._per_query_metrics_k40(
                top_ranked + tail20_per_q[q_idx],
                set(q['pos_eval_idxs']),
                (q['doc'], q['section']),
                eval_rows,
            )
            for mk, val in ms.items():
                arm_metrics[b_arm][mk][q_idx] = val

    # Reconstruct MV-112 baseline (top-40)
    probs112_per_q, _ = mv110._fit_two_layer_oof(
        X112_2m_list, y40_list, q_folds, arm_name='mv112_two_layer_evprior_xenc_qwen2m_oof', n_folds=N_FOLDS,
    )
    for q_idx, (q, probs) in enumerate(zip(queries, probs112_per_q)):
        top40_eis = top40_eis_per_q[q_idx]
        ev_by_ei = s1_map_per_q[q_idx]
        order = sorted(
            range(len(top40_eis)),
            key=lambda i: (-float(probs[i]), -float(ev_by_ei[top40_eis[i]]), int(top40_eis[i])),
        )
        top_ranked = [top40_eis[i] for i in order]
        ms = mv112._per_query_metrics_k40(
            top_ranked + tail40_per_q[q_idx],
            set(q['pos_eval_idxs']),
            (q['doc'], q['section']),
            eval_rows,
        )
        for mk, val in ms.items():
            arm_metrics['mv112_two_layer_evprior_xenc_qwen2m_oof'][mk][q_idx] = val

    all_idx = list(range(n_q))
    b2_idx = [i for i, q in enumerate(queries) if q['in_mv94_b2_slice']]

    # Parity-check MV-110 baselines against mv110/results.json (<= 1e-12)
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

    # Parity-check MV-112 baseline against mv112/results.json (<= 1e-12)
    mv112_parity_checks: dict[str, dict[str, float]] = {}
    mv112_max_diff = 0.0
    for slice_name, sl_idx in (('all_eligible', all_idx), ('mv94_b2_74_slice', b2_idx)):
        ref_arm = (
            ((res112.get('slices') or {}).get(slice_name) or {})
            .get('arms', {})
            .get('two_layer_evprior_xenc_qwen2m_oof', {})
        )
        for m_name in ('recall_at_5', 'mrr', 'ndcg_at_5'):
            obs = (
                float(np.mean(arm_metrics['mv112_two_layer_evprior_xenc_qwen2m_oof'][m_name][sl_idx]))
                if sl_idx else float('nan')
            )
            ref = _finite_float((ref_arm.get(m_name) or {}).get('figure'))
            if ref is None or not math.isfinite(obs):
                raise SystemExit(
                    f'refused: missing/non-finite MV-112 parity reference for {slice_name}.two_layer_evprior_xenc_qwen2m_oof.{m_name}'
                )
            diff = abs(obs - ref)
            mv112_max_diff = max(mv112_max_diff, diff)
            mv112_parity_checks[f'{slice_name}.two_layer_evprior_xenc_qwen2m_oof.{m_name}'] = {
                'observed': obs,
                'mv112_ref': ref,
                'abs_diff': diff,
            }
            if diff > PARITY_ATOL:
                raise SystemExit(
                    f'refused: MV-112 parity mismatch on {slice_name}.two_layer_evprior_xenc_qwen2m_oof.{m_name}: '
                    f'obs={obs:.15f} vs ref={ref:.15f} (diff={diff:.3e} > {PARITY_ATOL:.1e})'
                )
    mv112_parity = {
        'ok': True,
        'atol': PARITY_ATOL,
        'max_abs_diff': mv112_max_diff,
        'checks': mv112_parity_checks,
    }

    # Fit 3 strictly doc-held-out 5-fold L2-logistic MV-115 two-layer fusion arms (top-40)
    two_layer_fold_info: dict[str, dict] = {}
    for tl_arm, X_list in (
        ('two_layer_evprior_nli_fast_oof', X115_fast_list),
        ('two_layer_evprior_nli_qwen38_oof', X115_q38_list),
        ('two_layer_evprior_nli_qwen2m_oof', X115_2m_list),
    ):
        probs_per_q, f_info = mv110._fit_two_layer_oof(X_list, y40_list, q_folds, arm_name=tl_arm, n_folds=N_FOLDS)
        two_layer_fold_info[tl_arm] = f_info
        for q_idx, (q, probs) in enumerate(zip(queries, probs_per_q)):
            top40_eis = top40_eis_per_q[q_idx]
            ev_by_ei = s1_map_per_q[q_idx]
            order = sorted(
                range(len(top40_eis)),
                key=lambda i: (-float(probs[i]), -float(ev_by_ei[top40_eis[i]]), int(top40_eis[i])),
            )
            top_ranked = [top40_eis[i] for i in order]
            ms = mv112._per_query_metrics_k40(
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
            b2_idx, q_docs, all_docs, arm_metrics, draws=bootstrap_draws, seed=B2_SLICE_BOOT_SEED,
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
        'mv112_parity': mv112_parity,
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
        description=f'{ROW}: D-112 G-07.2 Zero-Shot Pretrained Factual-Grounding & NLI Cross-Encoder Support Rescue',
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
        p.add_argument('--mv112-dir', type=Path, default=MV112_DIR)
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
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            mv112_dir=args.mv112_dir,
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
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            mv112_dir=args.mv112_dir,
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
            mv90_results_path=args.mv90_results,
            mv92_dir=args.mv92_dir,
            mv94_dir=args.mv94_dir,
            mv104_dir=args.mv104_dir,
            mv110_dir=args.mv110_dir,
            mv112_dir=args.mv112_dir,
            factcg_dir=args.factcg_dir,
            nli_dir=args.nli_dir,
            record_path=args.record,
            expected_sha256=DEFAULT_EXPECTED_SHA256,
            batch_size=args.batch_size,
        )
        print(json.dumps({
            'ok': True,
            'n_queries': s['n_queries'],
            'n_pairs': s['n_pairs'],
            'min_median_ms': (s.get('latency_benchmark') or {}).get('min_median_ms'),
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
            mv112_dir=args.mv112_dir,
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
