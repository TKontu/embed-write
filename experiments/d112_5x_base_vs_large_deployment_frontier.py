"""MV-95: D-112 5x ModernBERT-base (MV-88) vs ModernBERT-large (MV-84) Live-Editor Deployment Frontier.

Settles the live-editor fast-layer deployment trade-off between 5x ModernBERT-base (149M, MV-88)
and 5x ModernBERT-large (395M, MV-84) across K=1 vs K=3 on all 24 non-MV-33 discovery docs
(6,037 zero-overlap eval sents / 327 unique sections / 5 verbatim folds, private test_half untouched):
  - Part A (G-04.2 / G-04.4 / LY-03 / LY-07 on MV-88 + paired MV-88 vs MV-84, PART_A_SEED = 95100):
    full 10-head visibility bands (<=0.10 show_provisional, (0.10, 0.30] cautious, >0.30 hide_provisional),
    safeguarded OOF Newton-bisection temperature scaling (log(T) in [-3, 3], |g| <= 1e-12, fit strictly on
    fold != k), error_auroc, 10-bin ECE, NLL, Brier, AURC/E-AURC, OOF g04_10pct_policy, K=1 (seed-0 &
    3-seed mean) vs K=3 on MV-88, exact paired MV-88 - MV-84 (K=3 and K=1) & MV-84 K=1 - MV-88 K=3 with
    2,000-draw whole-document cluster bootstrap 95% CIs, and <= 1e-12 parity check of MV-84 figures
    against pinned mv90-r313/results.json.
  - Part B (G-03.3 / G-03.4 / EX-02 mv88_oof_hidden 768-d OOF representation, PART_B_SEED = 95200):
    strictly OOF 768-d 3-seed mean-pooled last-hidden-state extraction from MV-88 fold-{k} checkpoints on
    held-out fold k docs only (bf16, RTX 3090), Task 1 OOF L2 multinomial logistic (lambda=1.0,
    ||g||_inf <= 1e-10) and Task 2 cross-doc exemplar retrieval (P@1, P@5, MRR, strictly same_doc_hits==0)
    for mv88_oof_hidden (raw, doc_centred), exact paired mv88_oof_hidden(raw) - bge_m3_indep(doc_centred)
    and mv88_oof_hidden(raw) - mv84_oof_hidden(raw), and <= 1e-12 parity check of bge_m3_indep and
    mv84_oof_hidden against pinned mv92-r313/results.json.
  - Part C (LY-01 < 100 ms/section live single-section streaming latency & peak VRAM, PART_C_SEED = 95300):
    batch_size = 1 single-section benchmark (10 warmup sections excluded, torch.cuda.synchronize() around
    each section, MV-88 & MV-84 fold-0 checkpoints for both K=1 seed-0 and K=3 3-seed ensemble), reporting
    median_ms_per_section, p95_ms_per_section, mean_ms_per_section, share_sections_under_100ms, and
    peak_vram_mb with 2,000-draw whole-document cluster bootstrap 95% CIs.

Strictly LLM-built/provisional (D-110, D-112, D-115, D-034, D-039, D-023, I9) — NOT a G-03/G-04 pass,
NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides nothing
for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned upstream
and local offline model files as raw bytes and verify structural metadata/index/fold/alignment integrity.
They NEVER call ``numpy.load``, NEVER import ``torch``/``transformers``/``tokenizers``/``safetensors``,
NEVER run GPU inference, and NEVER read or parse real labels, predictions, vector values, or upstream
``results.json`` contents. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv95-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-03/G-04 pass::

    python -m experiments.d112_5x_base_vs_large_deployment_frontier freeze --out /work/embed-write/output/moves/mv95-r313
    python -m experiments.d112_5x_base_vs_large_deployment_frontier verify-freeze --out /work/embed-write/output/moves/mv95-r313
    python -m experiments.d112_5x_base_vs_large_deployment_frontier extract --out /work/embed-write/output/moves/mv95-r313
    python -m experiments.d112_5x_base_vs_large_deployment_frontier evaluate --out /work/embed-write/output/moves/mv95-r313

Memory: Step 2 ``extract`` streams 1 section/chunk at a time with bounded memory (<= 8 GB VRAM) and zero
new training fits; Step 2 ``evaluate`` runs in O(N) RAM (< 200 MB) across 6,037 rows.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from experiments import d112_5x_g04_operational_discovery as op
from experiments import d112_confidence_triage_discovery as ct
from experiments import d112_g03_embedding_discovery as g03
from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_placement_discovery as pd
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-95'
GATE = 'd112_5x_base_vs_large_deployment_frontier'
DECISION = 'D-112'
VERSION = 'd112-5x-base-vs-large-deployment-frontier-v1'

MV88_DIR = Path('/work/embed-write/output/moves/mv88-r313')
MV84_DIR = Path('/work/embed-write/output/moves/mv84-r313')
MV90_DIR = Path('/work/embed-write/output/moves/mv90-r313')
MV92_DIR = Path('/work/embed-write/output/moves/mv92-r313')
MV33_DIR = Path('/work/embed-write/output/moves/mv33-r313')
MODERNBERT_BASE_DIR = d112p3.MODERNBERT_DIR
MODERNBERT_LARGE_DIR = g03.MODERNBERT_LARGE_DIR
OUT = Path('/work/embed-write/output/moves/mv95-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = op.NUM_ROLES
NUM_SEEDS = op.NUM_SEEDS
N_FOLDS = op.N_FOLDS
MV88_SEEDS: tuple[int, ...] = (88001, 88002, 88003)
MV84_SEEDS: tuple[int, ...] = (84001, 84002, 84003)
MARKS: tuple[str, ...] = op.MARKS
PASSING_MARKS: tuple[str, ...] = op.PASSING_MARKS
RARE_MARKS: tuple[str, ...] = op.RARE_MARKS
COVERAGE_GRID: tuple[float, ...] = op.COVERAGE_GRID
THRESHOLD_GRID: list[float] = list(op.THRESHOLD_GRID)
G04_TARGET_ERR = op.G04_TARGET_ERR
VISIBILITY_SHOW_BAR = op.VISIBILITY_SHOW_BAR
VISIBILITY_CAUTIOUS_BAR = op.VISIBILITY_CAUTIOUS_BAR
LOGISTIC_L2_LAMBDA = g03.LOGISTIC_L2_LAMBDA
LOGISTIC_GRAD_TOL = g03.LOGISTIC_GRAD_TOL
MAX_TOKENS = g03.MAX_TOKENS

LATENCY_WARMUP_SECTIONS = 10
LATENCY_BUDGET_MS = 100.0
LATENCY_CONFIGS: tuple[str, ...] = ('mv88_base_k1', 'mv88_base_k3', 'mv84_large_k1', 'mv84_large_k3')
PARITY_ATOL = 1e-12

BOOTSTRAP_DRAWS = 2000
PART_A_SEED = 95100
PART_B_SEED = 95200
PART_C_SEED = 95300

# Pinned raw-byte SHA-256s for all 19 listed upstream files + 36 fold checkpoints + 10 local offline model files (65 total).
MV88_SHA256: dict[str, str] = {
    'freeze.json': '7e8f6e5ca7fd9c3a80da69d453c8762acd35e7b1dd417d3f24017c2ff4949a2e',
    'plan.json': 'd2b6adf6cb8f38a64d553cefbd2e89017d8227faec24f83de5017c609e91baa6',
    'config.json': '369cd224693ea1b3c1e75c10c76c568cc5370cee0a105117029970688597e6f9',
    'predictions.npz': '923878d23afd760ce7a2009f6795e3a0c3e4bc15d02673f6a79a3f50d72ebf63',
    'predictions.json': '963eb0da376b4e7e59f39cc6ff7108239e439e6e9741b4189624f78151580eb4',
    'results.json': 'cf4a5eae66df44b3180b808850e7efd589141cb710846b792926ed91855de422',
    'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
    'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    'slice_map.json': '534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3',
    'fold-0/shared-s88001.safetensors': '10f93560fb61bf8f30a2c0df9cc88f9a66cb5e8512109fb016db2447e8e755d2',
    'fold-0/shared-s88001.json': '3136fd79e80238863977b6020983b2810dc33cd470a12afebf768262b5b57075',
    'fold-0/shared-s88002.safetensors': 'fed2adf31877f11af8b834e3e51233be1b11da39b5e62e0f2669f31063af584c',
    'fold-0/shared-s88002.json': 'c4a400b1c6d5b7e91907e01c8fbea9dbc903a5fd297ef59847c0a52eae959fb0',
    'fold-0/shared-s88003.safetensors': '1ae50736c2b06683e5aa7052ae94dee34c3c685cddff8d06b8d0d83e33592316',
    'fold-0/shared-s88003.json': 'b67ad9581ba8a5b7068247bc5a568d4cbdb2f1a6e22521af955b9c383adf196c',
    'fold-1/shared-s88001.safetensors': '44207b75dc65650741850933a5e1211ac956c41285705518d78f70417c021c2a',
    'fold-1/shared-s88001.json': 'd3b4850a7adb01082e3b98e3639f67e88ca12dd5aa580b9f875066a7574ed63e',
    'fold-1/shared-s88002.safetensors': '0f1517da446a744f04953e466ffcbe5ce410bbe5b7288bc7a939377b0f51f99c',
    'fold-1/shared-s88002.json': '8a9c034bbf1490c4411f9b7460260c978d8cc8f58333a333c27a81bdbedf7148',
    'fold-1/shared-s88003.safetensors': '89ed4e955331c6bd4aed059bd63a4a2315af2f73f74a7d1ff553c66e22695da3',
    'fold-1/shared-s88003.json': 'e621d48a84de50786d16eedae4dc22fdabef234149898670bffa2168976a3471',
    'fold-2/shared-s88001.safetensors': '9428775e55d6645da319d68f1a606f5a42948b494172e85403d7b68fe936b412',
    'fold-2/shared-s88001.json': '1fd4654b152e22d4f95af57e5329434c74661786701dd81da027ce1029891bf8',
    'fold-2/shared-s88002.safetensors': '64c6547752a884dec9955d1bb9ed4fb973655a76d527c3b7ef4b3ee8c3ff0d08',
    'fold-2/shared-s88002.json': '53849211d5f2f6a76837e432101edad74a38c1a05b9c4b3b84449ff057c0f7fc',
    'fold-2/shared-s88003.safetensors': '673a00c1a5a55cfbf24b9e9370f21339a6b312c26ad17db93f86a455d218d927',
    'fold-2/shared-s88003.json': '3d01369acb9acb8fab21153224f2a555d48148fd4efdf4dd2272aead1b0256bb',
    'fold-3/shared-s88001.safetensors': '3d030fef3cc81e06e90f4f141311e65b13f4f969765096fc0103775f56eeb682',
    'fold-3/shared-s88001.json': 'd07d8b3a4fc081452923f3abb75a878cd5c88da2c47e1bf19180b6917b59eb56',
    'fold-3/shared-s88002.safetensors': 'b44c2010b9a1a80a938ad10acfd6b67b39e6563b11121abea809bd5e4e4b2bce',
    'fold-3/shared-s88002.json': 'b2e2d865749910af518ad3ac1008f52c6e3b187bc98a898efa4990accbbb3336',
    'fold-3/shared-s88003.safetensors': 'b83e068a867a0f301dd3012d6d9b1ab0be83b2aecfde449c15ac04a77ba2c691',
    'fold-3/shared-s88003.json': '6fef1fec3238e0ec6dcea7cee55b6caf60a52a5954d3e406892e5cb78af60891',
    'fold-4/shared-s88001.safetensors': 'b81da7a18e385d148a9d27c398dffe04c839445bb34a0170436ea2486ac8c6ad',
    'fold-4/shared-s88001.json': '94f0ea7528b0b55ef9d1ac31482be41d65d79c10bf0408ee0a7c0055766964c6',
    'fold-4/shared-s88002.safetensors': 'd85ad757dc53cf20fbd311edb68a28e35596d3029ece0fd5d49b8090e4a032cd',
    'fold-4/shared-s88002.json': '634d89a6cb54f833cf94a556f52f88173e0f2a9543a58312ebb82a5b107979e8',
    'fold-4/shared-s88003.safetensors': 'c163e861e7c7e49b4946bb3098e6e9eb7cb28366f30061a3baa51c711405b94c',
    'fold-4/shared-s88003.json': 'dd77a0697ade2393d3dd953ac4cf1f877cd9ff6dbacaf3b2444cb3aa4e8230a2',
}
MV84_SHA256: dict[str, str] = {
    'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
    'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
    'config.json': '27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527',
    'predictions.npz': '8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8',
    'predictions.json': '4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0',
    'results.json': 'd6f15ca7243609b2fe78e782c1ecb14591ee3bcf2621d842b5339fbb870fbe45',
    'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    'fold-0/shared-s84001.safetensors': '3d8cd63a4bc0d6dafb48115538110ae53fe4ed2fb3210a4d02db6fbe87c0e0b1',
    'fold-0/shared-s84001.json': '7ed182f099ab7be891144e5acb4a4a99852f84a5a1e93bc83940c389187c589a',
    'fold-0/shared-s84002.safetensors': '7ed21ded6faee0669ed41da197b74825b13ae26b9a755be3930d8585dbef8f2b',
    'fold-0/shared-s84002.json': '6f50353127db89e7925924622421c6bea4c743918c19eeb0f23939644af907d2',
    'fold-0/shared-s84003.safetensors': '2372add3c2e2e6355089af1800df2fe404d9bb5dd4ea976f03d4400f7c220bcf',
    'fold-0/shared-s84003.json': '4eb15a1cceffb656f99dfe44def2f4b872b5890dcbb333bbc9d7f58b44136f5b',
}
MV90_SHA256: dict[str, str] = {
    'results.json': '78e11937dfb0060e7e8903ff8edd998c75f808dd10fae651c1693df260292e03',
}
MV92_SHA256: dict[str, str] = {
    'results.json': '65afe839826c3b444cc15d340338557c9abe9b3c9f4d45634b36b936da7b8db2',
    'vectors.npz': '9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939',
}
MODERNBERT_BASE_SHA256: dict[str, str] = dict(d112p3.MODERNBERT_SHA256)
MODERNBERT_LARGE_SHA256: dict[str, str] = dict(g03.MODERNBERT_LARGE_SHA256)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv88': MV88_SHA256,
    'mv84': MV84_SHA256,
    'mv90': MV90_SHA256,
    'mv92': MV92_SHA256,
    'modernbert_base': MODERNBERT_BASE_SHA256,
    'modernbert_large': MODERNBERT_LARGE_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 5x ModernBERT-base (149M, MV-88) vs ModernBERT-large '
    '(395M, MV-84) live-editor deployment frontier across G-04 operational triage, G-03.3/G-03.4 '
    '(EX-02) OOF hidden exemplar retrieval, and LY-01 (< 100 ms/section) single-section RTX 3090 '
    'streaming latency on all 24 non-MV-33 discovery docs (6,037 zero-overlap eval sents / 327 '
    'unique sections / 5 verbatim folds, 100% locally cached offline models, invariant I9, $0.00 '
    'USD, 0 LLM requests, 0 new training fits; D-023, D-034, D-039, D-069, D-081, D-102, D-110, '
    'D-112, D-115). NOT a G-03/G-04 pass and NOT MV-46 final operator-edited scheme; carries zero '
    'expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-95 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 '
        'GPU extract and CPU evaluate.'
    ),
}
VERDICT_RULES = {
    'base_triage_viability_verdict': {
        'target': 'MV-88 role_err, 7 passing marks err@0.50, and paired MV-88 - MV-84 g04_10pct_coverage',
        'base_clears_g04_bounds_and_triage_close_to_large': (
            'mv88_role_err <= 0.30 AND all(m_err <= 0.10 for m in 7 passing marks) '
            'AND paired_mv88_minus_mv84_g04_10pct_coverage_ci_lo >= -0.10'
        ),
        'base_clears_g04_bounds_with_wider_triage_gap': (
            'mv88_role_err <= 0.30 AND all(m_err <= 0.10 for m in 7 passing marks), else'
        ),
        'base_fails_g04_visibility_bounds': 'otherwise',
    },
    'base_exemplar_retrieval_verdict': {
        'target': 'Paired mv88_oof_hidden(raw) vs bge_m3_indep(doc_centred) & mv84_oof_hidden(raw) on Task 2',
        'base_oof_matches_large_and_beats_bge': (
            'mv88_minus_bge_delta_p5_ci_lo > 0.0 AND mv88_minus_bge_delta_mrr_ci_lo > 0.0 '
            'AND mv88_minus_mv84_delta_p5_ci_lo >= -0.03'
        ),
        'base_oof_beats_bge_but_trails_large': (
            'mv88_minus_bge_delta_p5_ci_lo > 0.0 AND mv88_minus_bge_delta_mrr_ci_lo > 0.0, else'
        ),
        'base_oof_fails_to_beat_bge': 'otherwise',
    },
    'live_latency_budget_verdict': {
        'target': 'LY-01 < 100 ms/section p95_ms_per_section for MV-88 & MV-84 (K=3 and K=1)',
        'both_k3_under_100ms': 'mv88_k3_p95_ms <= 100.0 AND mv84_k3_p95_ms <= 100.0',
        'base_k3_or_k1_unlocks_100ms_budget': (
            'mv88_k3_p95_ms <= 100.0 OR (mv88_k1_p95_ms <= 100.0 AND mv84_k3_p95_ms > 100.0)'
        ),
        'only_k1_or_neither_under_100ms': 'otherwise',
    },
    'recommended_fast_layer_verdict': {
        'target': 'Live-editor fast-layer recommendation across MV-84/MV-88 x K=3/K=1',
        'deploy_large_k3': 'mv84_k3_p95_ms <= 100.0',
        'deploy_large_k1': 'mv84_k1_p95_ms <= 100.0 AND mv84_k1_mean_minus_mv88_k3_role_kappa_ci_lo > 0.0',
        'deploy_base_k3': 'mv88_k3_p95_ms <= 100.0',
        'deploy_base_k1': 'otherwise',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(op.__file__).name: mtm._sha256_file(op.__file__),
        Path(g03.__file__).name: mtm._sha256_file(g03.__file__),
        Path(ct.__file__).name: mtm._sha256_file(ct.__file__),
        Path(d112cal.__file__).name: mtm._sha256_file(d112cal.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(d112p3.__file__).name: mtm._sha256_file(d112p3.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_boot': PART_A_SEED,
        'part_b_boot': PART_B_SEED,
        'part_c_boot': PART_C_SEED,
    }


def _latency_spec_dict() -> dict:
    return {
        'batch_size': 1,
        'warmup_sections_excluded': LATENCY_WARMUP_SECTIONS,
        'budget_ms_per_section': LATENCY_BUDGET_MS,
        'cuda_synchronize_per_section': True,
        'precision': 'bf16',
        'checkpoint_fold': 0,
        'configs': list(LATENCY_CONFIGS),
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-95 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_5x_base_vs_large_deployment_frontier '
            f'verify-freeze --out {out}{rec_flag}'
        ),
        'extract': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:8GB cpu:2" -e 15m -n "embed-write MV-95 Step 2 extract" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write-train/venv/bin/python -m experiments.d112_5x_base_vs_large_deployment_frontier '
            f'extract --out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-95 Step 2 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_5x_base_vs_large_deployment_frontier '
            f'evaluate --out {out}{rec_flag}'
        ),
    }


def _read_structural_sections_only(path: Path, label: str) -> dict:
    """Read ONLY structural (doc, section, n_paragraphs, n_sentences) counts (ZERO text stored)."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {label} is missing')
    n_sections = 0
    n_paragraphs = 0
    n_context_sentences = 0
    seen_secs: set[tuple[str, str]] = set()
    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = mtm._req(obj, 'doc', mtm._is_str, f'{label} line {i}')
            sec = mtm._req(obj, 'section', mtm._is_str, f'{label} line {i}')
            paras = obj.get('paragraphs')
            if not isinstance(paras, list) or not paras:
                raise SystemExit(f'refused: {label} line {i} missing paragraphs')
            key = (doc, sec)
            if key in seen_secs:
                raise SystemExit(f'refused: {label} line {i} duplicate section key')
            seen_secs.add(key)
            n_sections += 1
            n_paragraphs += len(paras)
            for para in paras:
                frame = para.get('frame')
                if not isinstance(frame, list):
                    raise SystemExit(f'refused: {label} line {i} malformed paragraph frame')
                n_context_sentences += len(frame)
    if n_sections == 0:
        raise SystemExit(f'refused: {label} is empty')
    return {
        'sections': n_sections,
        'paragraphs': n_paragraphs,
        'context_sentences': n_context_sentences,
    }


def _reset_cuda_peak_memory(torch_mod: object, device: str) -> None:
    """Synchronize CUDA before AND after reset_peak_memory_stats (fixes MV-92 line-order nit)."""
    cuda = getattr(torch_mod, 'cuda', None)
    if cuda is None:
        return
    cuda.synchronize(device)
    cuda.reset_peak_memory_stats(device)
    cuda.synchronize(device)


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label/vector/metric reads, ZERO np.load, ZERO torch) ----

def verify_inputs(
    mv88_dir: Path = MV88_DIR,
    mv84_dir: Path = MV84_DIR,
    mv90_dir: Path = MV90_DIR,
    mv92_dir: Path = MV92_DIR,
    mb_base_dir: Path = MODERNBERT_BASE_DIR,
    mb_large_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all pinned upstream & model files as raw bytes + structural metadata ONLY (zero label/metric reads)."""
    mv88_dir = Path(mv88_dir)
    mv84_dir = Path(mv84_dir)
    mv90_dir = Path(mv90_dir)
    mv92_dir = Path(mv92_dir)
    mb_base_dir = Path(mb_base_dir)
    mb_large_dir = Path(mb_large_dir)

    exp = expected_sha256 or {}
    upstream_sha256 = {
        'mv88': ct._verify_file_hashes(mv88_dir, tuple(MV88_SHA256), exp.get('mv88'), 'mv88'),
        'mv84': ct._verify_file_hashes(mv84_dir, tuple(MV84_SHA256), exp.get('mv84'), 'mv84'),
        'mv90': ct._verify_file_hashes(mv90_dir, tuple(MV90_SHA256), exp.get('mv90'), 'mv90'),
        'mv92': ct._verify_file_hashes(mv92_dir, tuple(MV92_SHA256), exp.get('mv92'), 'mv92'),
        'modernbert_base': ct._verify_file_hashes(
            mb_base_dir, tuple(MODERNBERT_BASE_SHA256), exp.get('modernbert_base'), 'modernbert_base',
        ),
        'modernbert_large': ct._verify_file_hashes(
            mb_large_dir, tuple(MODERNBERT_LARGE_SHA256), exp.get('modernbert_large'), 'modernbert_large',
        ),
    }

    if upstream_sha256['mv88']['table_compat.jsonl'] != upstream_sha256['mv84']['table_compat.jsonl']:
        raise SystemExit('refused: mv88/table_compat.jsonl and mv84/table_compat.jsonl sha256 mismatch')

    p88 = mtm._load_json(mv88_dir / 'plan.json', 'mv88/plan.json')
    p84 = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    pred88 = mtm._load_json(mv88_dir / 'predictions.json', 'mv88/predictions.json')
    pred84 = mtm._load_json(mv84_dir / 'predictions.json', 'mv84/predictions.json')
    sm88 = mtm._load_json(mv88_dir / 'slice_map.json', 'mv88/slice_map.json')

    roles88 = ct._extract_role_classes(p88, 'mv88')
    roles84 = ct._extract_role_classes(p84, 'mv84')
    if roles88 != roles84:
        raise SystemExit('refused: mv88 and mv84 role classes differ')

    marks88 = op._extract_marks(p88, 'mv88')
    marks84 = op._extract_marks(p84, 'mv84')
    if marks88 != marks84:
        raise SystemExit('refused: mv88 and mv84 marks differ')

    if p88.get('folds') != N_FOLDS or p84.get('folds') != N_FOLDS:
        raise SystemExit(f'refused: mv88/mv84 plan.json must have folds == {N_FOLDS}')
    if (p88.get('files_sha256') or {}).get('table') != upstream_sha256['mv88']['table_compat.jsonl']:
        raise SystemExit('refused: mv88/plan.json table sha256 mismatch')
    if (p84.get('files_sha256') or {}).get('table') != upstream_sha256['mv84']['table_compat.jsonl']:
        raise SystemExit('refused: mv84/plan.json table sha256 mismatch')
    sec88_sha = (p88.get('files_sha256') or {}).get('sections')
    sec84_sha = (p84.get('files_sha256') or {}).get('sections')
    if sec88_sha and sec84_sha and sec88_sha != sec84_sha:
        raise SystemExit('refused: mv88/plan.json and mv84/plan.json sections sha256 mismatch')

    for lbl, pred_meta, p_sha, npz_sha in (
        ('mv88', pred88, upstream_sha256['mv88']['plan.json'], upstream_sha256['mv88']['predictions.npz']),
        ('mv84', pred84, upstream_sha256['mv84']['plan.json'], upstream_sha256['mv84']['predictions.npz']),
    ):
        if pred_meta.get('complete') is not True or pred_meta.get('short') or pred_meta.get('nonfinite'):
            raise SystemExit(f'refused: {lbl}/predictions.json is incomplete or has short/nonfinite entries')
        if pred_meta.get('plan_sha256') != p_sha:
            raise SystemExit(f'refused: {lbl}/predictions.json plan_sha256 mismatch')
        if pred_meta.get('predictions_sha256') != npz_sha:
            raise SystemExit(f'refused: {lbl}/predictions.json predictions_sha256 mismatch')

    tbl88 = op._read_structural_table_only(mv88_dir / 'table_compat.jsonl', 'mv88/table_compat.jsonl')
    sec_counts = _read_structural_sections_only(mv88_dir / 'sections_compat.jsonl', 'mv88/sections_compat.jsonl')

    entries = sm88.get('entries')
    if not isinstance(entries, dict) or not entries:
        raise SystemExit('refused: mv88/slice_map.json missing entries')
    sm_all_keys: set[tuple[str, str, int]] = set()
    for k_str in entries:
        parts = k_str.split('\t')
        if len(parts) != 3:
            raise SystemExit('refused: mv88/slice_map.json malformed key')
        sm_all_keys.add((parts[0], parts[1], int(parts[2])))
    if sm_all_keys != set(tbl88['key_to_fold']):
        raise SystemExit('refused: mv88/slice_map.json key set does not match mv88/table_compat.jsonl')

    mv33_docs_checked = 0
    mv33_docs_overlap = 0
    if mv33_dir is not None and Path(mv33_dir).is_dir():
        mv33_docs = d112p3._collect_mv33_docs(mv33_dir)
        mv33_docs_checked = len(mv33_docs)
        mv33_docs_overlap = len(set(tbl88['fold_of_doc']) & mv33_docs)
        if mv33_docs_overlap != 0:
            raise SystemExit(f'refused: MV-88/MV-84 overlaps {mv33_docs_overlap} MV-33 document(s)')

    structural_counts = {
        'dataset_5x': tbl88['counts'],
        'sections_compat': sec_counts,
        'mv88_fold_checkpoints_pinned': len(MV88_SEEDS) * N_FOLDS,
        'mv84_fold0_checkpoints_pinned': len(MV84_SEEDS),
        'pinned_files_total': sum(len(v) for v in upstream_sha256.values()),
        'mv33_docs_checked': mv33_docs_checked,
        'mv33_docs_overlap': mv33_docs_overlap,
        'document_fold_leakage': 0,
        'mv88_mv84_table_sha256_identical': True,
    }
    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': roles88,
        'marks': marks88,
        'structural_counts': structural_counts,
    }


def freeze(
    mv88_dir: Path = MV88_DIR,
    mv84_dir: Path = MV84_DIR,
    mv90_dir: Path = MV90_DIR,
    mv92_dir: Path = MV92_DIR,
    mb_base_dir: Path = MODERNBERT_BASE_DIR,
    mb_large_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Execute MV-95 Step 1 blind freeze (pure CPU, ZERO label/metric/vector reads, ZERO np.load, strictly 1 file)."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json already exists')

    verified = verify_inputs(
        mv88_dir=mv88_dir,
        mv84_dir=mv84_dir,
        mv90_dir=mv90_dir,
        mv92_dir=mv92_dir,
        mb_base_dir=mb_base_dir,
        mb_large_dir=mb_large_dir,
        mv33_dir=mv33_dir,
        expected_sha256=expected_sha256,
    )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    code_sha = _code_hashes()
    seeds = _seeds_dict()
    latency_spec = _latency_spec_dict()
    step2_cmds = _step2_commands(out, record_path)

    freeze_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g03_pass': True,
        'not_g04_pass': True,
        'not_mv46_final_scheme': True,
        'offline_only_i9': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npz_loaded': False,
        'results_json_inspected': False,
        'labels_inspected': False,
        'gpu_runs': 0,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'coverage_grid': list(COVERAGE_GRID),
        'threshold_grid': list(THRESHOLD_GRID),
        'g04_target_err': G04_TARGET_ERR,
        'visibility_bars': {
            'show_provisional_max': VISIBILITY_SHOW_BAR,
            'cautious_max': VISIBILITY_CAUTIOUS_BAR,
        },
        'logistic_l2_lambda': LOGISTIC_L2_LAMBDA,
        'logistic_grad_tol': LOGISTIC_GRAD_TOL,
        'parity_atol': PARITY_ATOL,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': seeds,
        'latency_benchmark_spec': latency_spec,
        'role_classes': verified['role_classes'],
        'marks': verified['marks'],
        'passing_marks': list(PASSING_MARKS),
        'rare_marks': list(RARE_MARKS),
        'structural_counts': verified['structural_counts'],
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': code_sha,
        'verdict_rules': VERDICT_RULES,
        'step2_preconditions': STEP2_PRECONDITIONS,
        'step2_commands': step2_cmds,
    }
    frz_path = out / 'freeze.json'
    mtm._atomic_json(frz_path, freeze_obj)
    frz_sha = mtm._sha256_file(frz_path)

    record_sha = None
    if record_path is not None:
        record_path = Path(record_path)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_obj = {
            'gate': GATE,
            'row': ROW,
            'decision': DECISION,
            'version': VERSION,
            'provisional_rehearsal': True,
            'not_g03_pass': True,
            'not_g04_pass': True,
            'not_mv46_final_scheme': True,
            'offline_only_i9': True,
            'status': (
                'Step 1 review-gated D-034 blind freeze (D-110, D-112, D-115, D-039, D-102, I9). '
                'Strictly LLM-built provisional 5x ModernBERT-base (MV-88) vs ModernBERT-large (MV-84) '
                'complete G-04 / G-03 (EX-02) / LY-01 live-editor deployment frontier across all 24 '
                'non-MV-33 discovery docs (6,037 zero-overlap eval sents / 327 unique sections / 5 '
                'verbatim folds). Strict Step-1 blindness: zero real-data label/prediction/vector/metric '
                'reads, zero np.load calls, zero torch imports, zero GPU runs, zero LLM requests, '
                '$0.00 USD. NOT a G-03/G-04 pass, NOT MV-46 final scheme, decides nothing for MV-33, '
                'MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'predictions_npz_loaded': False,
            'vectors_npz_loaded': False,
            'results_json_inspected': False,
            'labels_inspected': False,
            'gpu_runs': 0,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'coverage_grid': list(COVERAGE_GRID),
            'threshold_grid': list(THRESHOLD_GRID),
            'g04_target_err': G04_TARGET_ERR,
            'visibility_bars': {
                'show_provisional_max': VISIBILITY_SHOW_BAR,
                'cautious_max': VISIBILITY_CAUTIOUS_BAR,
            },
            'logistic_l2_lambda': LOGISTIC_L2_LAMBDA,
            'logistic_grad_tol': LOGISTIC_GRAD_TOL,
            'parity_atol': PARITY_ATOL,
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'seeds': seeds,
            'latency_benchmark_spec': latency_spec,
            'role_classes': verified['role_classes'],
            'marks': verified['marks'],
            'passing_marks': list(PASSING_MARKS),
            'rare_marks': list(RARE_MARKS),
            'structural_counts': verified['structural_counts'],
            'verdict_rules': VERDICT_RULES,
            'step2_preconditions': STEP2_PRECONDITIONS,
            'upstream_sha256': verified['upstream_sha256'],
            'freeze_sha256': frz_sha,
            'code_sha256': code_sha,
            'step2_commands': step2_cmds,
        }
        mtm._atomic_json(record_path, record_obj)
        record_sha = mtm._sha256_file(record_path)

    return {
        'row': ROW,
        'gate': GATE,
        'out': str(out),
        'files': sorted(p.name for p in out.iterdir()),
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'code_sha256': code_sha,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npz_loaded': False,
        'results_json_inspected': False,
        'labels_inspected': False,
        'gpu_runs': 0,
        'cloud_spend_usd': 0.0,
        'role_classes': verified['role_classes'],
        'marks': verified['marks'],
        'structural_counts': verified['structural_counts'],
    }


def verify_freeze(
    out: Path = OUT,
    mv88_dir: Path = MV88_DIR,
    mv84_dir: Path = MV84_DIR,
    mv90_dir: Path = MV90_DIR,
    mv92_dir: Path = MV92_DIR,
    mb_base_dir: Path = MODERNBERT_BASE_DIR,
    mb_large_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-95 Step 1 blind freeze (ZERO label/vector/metric reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv95/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    if frz.get('step2_run') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record step2_run=false')
    if (
        frz.get('predictions_npz_loaded') is not False
        or frz.get('vectors_npz_loaded') is not False
        or frz.get('results_json_inspected') is not False
        or frz.get('labels_inspected') is not False
        or frz.get('gpu_runs') != 0
    ):
        raise SystemExit('refused: Step 1 freeze.json blindness flags violated')
    if frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json cloud_spend_usd must be 0.0')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv88', 'mv84', 'mv90', 'mv92', 'modernbert_base', 'modernbert_large'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv88_dir=mv88_dir,
        mv84_dir=mv84_dir,
        mv90_dir=mv90_dir,
        mv92_dir=mv92_dir,
        mb_base_dir=mb_base_dir,
        mb_large_dir=mb_large_dir,
        mv33_dir=mv33_dir,
        expected_sha256=check_expected,
    )
    if verified['upstream_sha256'] != pinned_upstream:
        raise SystemExit('refused: upstream_sha256 drifted from freeze.json')
    if frz.get('role_classes') != verified['role_classes']:
        raise SystemExit('refused: role_classes in freeze.json does not match disk')
    if frz.get('marks') != verified['marks']:
        raise SystemExit('refused: marks in freeze.json does not match disk')
    if frz.get('structural_counts') != verified['structural_counts']:
        raise SystemExit('refused: structural_counts in freeze.json does not match disk')

    frz_sha = mtm._sha256_file(frz_path)
    record_sha = None
    if record_path is not None:
        rp = Path(record_path)
        rec = mtm._load_json(rp, str(rp))
        if rec.get('freeze_sha256') != frz_sha:
            raise SystemExit('refused: preregistration freeze_sha256 mismatch')
        if rec.get('code_sha256') != cur_code:
            raise SystemExit('refused: preregistration code_sha256 mismatch')
        if rec.get('upstream_sha256') != pinned_upstream:
            raise SystemExit('refused: preregistration upstream_sha256 mismatch')
        shared_spec_keys = (
            'row', 'gate', 'decision', 'version',
            'provisional_rehearsal', 'not_g03_pass', 'not_g04_pass', 'not_mv46_final_scheme', 'offline_only_i9',
            'step2_run', 'predictions_npz_loaded', 'vectors_npz_loaded', 'results_json_inspected',
            'labels_inspected', 'gpu_runs', 'fits_run', 'requests_sent', 'cloud_spend_usd',
            'coverage_grid', 'threshold_grid', 'g04_target_err', 'visibility_bars',
            'logistic_l2_lambda', 'logistic_grad_tol', 'parity_atol', 'bootstrap_draws',
            'seeds', 'latency_benchmark_spec', 'role_classes', 'marks', 'passing_marks', 'rare_marks',
            'structural_counts', 'verdict_rules', 'step2_preconditions', 'step2_commands',
        )
        for key in shared_spec_keys:
            if rec.get(key) != frz.get(key):
                raise SystemExit(f'refused: preregistration {key} mismatch vs freeze.json')
        expected_bytes = (json.dumps(rec, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
        if rp.read_bytes() != expected_bytes:
            raise SystemExit('refused: preregistration record bytes mutated')
        record_sha = mtm._sha256_file(rp)

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npz_loaded': False,
        'results_json_inspected': False,
        'labels_inspected': False,
        'gpu_runs': 0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'code_sha256': cur_code,
        'files': present,
        'role_classes': verified['role_classes'],
        'marks': verified['marks'],
        'structural_counts': verified['structural_counts'],
        'freeze': frz,
    }


# --- Exhaustive 4-axis pre-registered verdicts --------------------------------------------------------------------

def _finite_float(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def evaluate_verdicts(
    *,
    mv88_role_err: float | None,
    mv88_passing_mark_errs: dict[str, float | None],
    mv88_minus_mv84_g04_cov_ci_lo: float | None,
    mv88_minus_bge_p5_ci_lo: float | None,
    mv88_minus_bge_mrr_ci_lo: float | None,
    mv88_minus_mv84_p5_ci_lo: float | None,
    mv88_k3_p95_ms: float | None,
    mv88_k1_p95_ms: float | None,
    mv84_k3_p95_ms: float | None,
    mv84_k1_p95_ms: float | None,
    mv84_k1_minus_mv88_k3_role_kappa_ci_lo: float | None,
) -> dict[str, str]:
    """Evaluate all 4 exhaustive pre-registered deployment frontier verdicts."""
    role_err = _finite_float(mv88_role_err)
    mark_vals = [_finite_float(mv88_passing_mark_errs.get(m)) for m in PASSING_MARKS]
    clears_g04 = (
        role_err is not None
        and role_err <= VISIBILITY_CAUTIOUS_BAR
        and all(v is not None and v <= VISIBILITY_SHOW_BAR for v in mark_vals)
    )
    cov_lo = _finite_float(mv88_minus_mv84_g04_cov_ci_lo)
    if clears_g04 and cov_lo is not None and cov_lo >= -0.10:
        v_triage = 'base_clears_g04_bounds_and_triage_close_to_large'
    elif clears_g04:
        v_triage = 'base_clears_g04_bounds_with_wider_triage_gap'
    else:
        v_triage = 'base_fails_g04_visibility_bounds'

    bge_p5_lo = _finite_float(mv88_minus_bge_p5_ci_lo)
    bge_mrr_lo = _finite_float(mv88_minus_bge_mrr_ci_lo)
    mv84_p5_lo = _finite_float(mv88_minus_mv84_p5_ci_lo)
    beats_bge = (
        bge_p5_lo is not None and bge_p5_lo > 0.0
        and bge_mrr_lo is not None and bge_mrr_lo > 0.0
    )
    if beats_bge and mv84_p5_lo is not None and mv84_p5_lo >= -0.03:
        v_retrieval = 'base_oof_matches_large_and_beats_bge'
    elif beats_bge:
        v_retrieval = 'base_oof_beats_bge_but_trails_large'
    else:
        v_retrieval = 'base_oof_fails_to_beat_bge'

    b_k3 = _finite_float(mv88_k3_p95_ms)
    b_k1 = _finite_float(mv88_k1_p95_ms)
    l_k3 = _finite_float(mv84_k3_p95_ms)
    l_k1 = _finite_float(mv84_k1_p95_ms)
    b_k3_ok = b_k3 is not None and b_k3 <= LATENCY_BUDGET_MS
    b_k1_ok = b_k1 is not None and b_k1 <= LATENCY_BUDGET_MS
    l_k3_ok = l_k3 is not None and l_k3 <= LATENCY_BUDGET_MS
    l_k1_ok = l_k1 is not None and l_k1 <= LATENCY_BUDGET_MS

    if b_k3_ok and l_k3_ok:
        v_latency = 'both_k3_under_100ms'
    elif b_k3_ok or (b_k1_ok and l_k3 is not None and l_k3 > LATENCY_BUDGET_MS):
        v_latency = 'base_k3_or_k1_unlocks_100ms_budget'
    else:
        v_latency = 'only_k1_or_neither_under_100ms'

    l1_vs_b3_lo = _finite_float(mv84_k1_minus_mv88_k3_role_kappa_ci_lo)
    if l_k3_ok:
        v_rec = 'deploy_large_k3'
    elif l_k1_ok and l1_vs_b3_lo is not None and l1_vs_b3_lo > 0.0:
        v_rec = 'deploy_large_k1'
    elif b_k3_ok:
        v_rec = 'deploy_base_k3'
    else:
        v_rec = 'deploy_base_k1'

    return {
        'base_triage_viability_verdict': v_triage,
        'base_exemplar_retrieval_verdict': v_retrieval,
        'live_latency_budget_verdict': v_latency,
        'recommended_fast_layer_verdict': v_rec,
    }


# --- Part C: Latency summary & whole-document cluster bootstrap ---------------------------------------------------

def summarize_latency_timings(
    per_section_ms: np.ndarray | list[float],
    section_docs: list[str],
    *,
    peak_vram_mb: float,
    warmup_sections: int = LATENCY_WARMUP_SECTIONS,
    budget_ms: float = LATENCY_BUDGET_MS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    seed: int = PART_C_SEED,
) -> dict:
    """Compute LY-01 latency summary stats + whole-document cluster bootstrap 95% CIs."""
    ms = np.asarray(per_section_ms, dtype=np.float64)
    if ms.ndim != 1 or len(ms) == 0 or len(ms) != len(section_docs):
        raise ValueError('per_section_ms and section_docs must be 1D, non-empty, and aligned')
    if not np.all(np.isfinite(ms)):
        raise ValueError('per_section_ms contains non-finite values')

    under = (ms <= float(budget_ms)).astype(np.float64)
    pt_mean = float(np.mean(ms))
    pt_share = float(np.mean(under))
    pt_median = float(np.median(ms))
    pt_p95 = float(np.percentile(ms, 95))

    boot_w, n_docs = op._make_doc_bootstrap_weights(section_docs, draws=bootstrap_draws, seed=seed)
    b_mean: list[float] = []
    b_share: list[float] = []
    for d in range(bootstrap_draws):
        w = boot_w[d]
        wt = float(np.sum(w))
        b_mean.append(float(np.sum(w * ms)) / wt if wt > 0 else float('nan'))
        b_share.append(float(np.sum(w * under)) / wt if wt > 0 else float('nan'))

    return {
        'n_sections': int(len(ms)),
        'warmup_sections': int(warmup_sections),
        'median_ms_per_section': pt_median,
        'p95_ms_per_section': pt_p95,
        'mean_ms_per_section': op._summarize_boot(pt_mean, b_mean, n_docs=n_docs),
        'share_sections_under_100ms': op._summarize_boot(pt_share, b_share, n_docs=n_docs),
        'peak_vram_mb': round(float(peak_vram_mb), 2),
        '_boot_mean': (pt_mean, b_mean),
        '_boot_share': (pt_share, b_share),
    }


def _strip_latency_private(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if not k.startswith('_')}


# --- Step 2 GPU extract (lazy-imports torch/transformers ONLY here; NEVER called in Step 1) ----------------------

def _extract_mv88_oof_hidden(corpus: dict, mv88_dir: Path, mb_base_dir: Path, device: str) -> tuple[np.ndarray, dict]:
    """Extract strictly OOF 768-d MV-88 last-hidden-state sentence representations on held-out fold-k docs only."""
    g03._enforce_offline_hf_env()
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import AutoModel

    is_cuda = device.startswith('cuda')
    if is_cuda:
        _reset_cuda_peak_memory(torch, device)

    t0 = time.perf_counter()
    hf_tok = Tokenizer.from_file(str(mb_base_dir / 'tokenizer.json'))
    base_encoder, loading_info = AutoModel.from_pretrained(
        str(mb_base_dir),
        local_files_only=True,
        attn_implementation='sdpa',
        use_kernels=False,
        output_loading_info=True,
    )
    g03._validate_loaded_hf_model(base_encoder, loading_info, 'mv88_oof_hidden')
    base_encoder = base_encoder.to(device)
    if is_cuda:
        torch.cuda.synchronize(device)

    enc_cfg = {'kind': 'hf', 'model_dir': str(mb_base_dir)}
    inp_cfg = {'max_tokens': MAX_TOKENS, 'include_heading_and_para_marks': False}

    fold_of_doc = corpus['fold_of_doc']
    units_by_fold: dict[int, list[tuple[str, str, dict]]] = {k: [] for k in range(N_FOLDS)}
    for sec in corpus['sections']:
        f_k = fold_of_doc[sec['doc']]
        for u in mtm.tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer=hf_tok):
            units_by_fold[f_k].append((sec['doc'], sec['section'], u))

    n_eval = len(corpus['eval_rows'])
    key_to_eval = corpus['key_to_eval_idx']
    hidden_dim = int(base_encoder.config.hidden_size)
    accum = np.zeros((n_eval, hidden_dim), dtype=np.float64)
    seen_counts = np.zeros(n_eval, dtype=np.int64)

    for k in range(N_FOLDS):
        fold_units = units_by_fold[k]
        for seed in MV88_SEEDS:
            ckpt_path = mv88_dir / f'fold-{k}' / f'shared-s{seed}.safetensors'
            state = load_file(str(ckpt_path), device='cpu')
            enc_state = {
                name[len('encoder.'):]: tensor
                for name, tensor in state.items()
                if name.startswith('encoder.')
            }
            base_encoder.load_state_dict(enc_state, strict=True)
            base_encoder.eval()
            del state, enc_state
            if is_cuda:
                torch.cuda.synchronize(device)

            with torch.inference_mode():
                for doc, sec_id, u in fold_units:
                    ids = torch.tensor(u['ids'], dtype=torch.long, device=device)
                    marks = torch.tensor(u['marks'], dtype=torch.long, device=device)
                    span_start, _ = u['local_span']
                    cast_ctx = (
                        torch.autocast('cuda', dtype=torch.bfloat16)
                        if is_cuda else torch.autocast('cpu', enabled=False)
                    )
                    with cast_ctx:
                        hs = base_encoder(input_ids=ids[None]).last_hidden_state[0][marks].float().cpu().numpy()
                    hs_norm = g03._l2_normalize_rows(hs)
                    for local_i in range(hs_norm.shape[0]):
                        ev_i = key_to_eval.get((doc, sec_id, span_start + local_i))
                        if ev_i is not None:
                            accum[ev_i] += hs_norm[local_i]
                            seen_counts[ev_i] += 1

    if not np.all(seen_counts == len(MV88_SEEDS)):
        raise SystemExit(
            f'refused: mv88_oof_hidden seed count mismatch '
            f'(min={int(seen_counts.min())}, max={int(seen_counts.max())})'
        )
    vecs = g03._l2_normalize_rows(accum / float(len(MV88_SEEDS))).astype(np.float32)
    if not np.all(np.isfinite(vecs)):
        raise SystemExit('refused: mv88_oof_hidden produced non-finite vectors')

    if is_cuda:
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if is_cuda else 0.0

    del base_encoder, hf_tok
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    meta = {
        'device': device,
        'hidden_dim': hidden_dim,
        'n_eval_sentences': n_eval,
        'wall_seconds': round(wall_s, 4),
        'peak_vram_mb': round(float(peak_mb), 2),
    }
    return vecs, meta


def _head_classes_from_plan(plan_doc: dict) -> dict[str, list[str]]:
    """Derive per-head class lists from a move_tagger_multi plan.json (matching mtm.build_plan)."""
    if isinstance(plan_doc.get('heads'), dict):
        return {h: list(spec['classes']) for h, spec in plan_doc['heads'].items()}
    if isinstance(plan_doc.get('head_classes'), dict):
        return {h: list(cls) for h, cls in plan_doc['head_classes'].items()}
    roles = ct._extract_role_classes(plan_doc, 'mv88')
    marks = op._extract_marks(plan_doc, 'mv88')
    active_heads = plan_doc.get('active_heads') or ['role', *marks]
    return {h: (list(roles) if h == 'role' else list(mtm.MARK_CLASSES)) for h in active_heads}


def _benchmark_single_section_latency(
    corpus: dict,
    mv88_dir: Path,
    mv84_dir: Path,
    mb_base_dir: Path,
    mb_large_dir: Path,
    device: str,
) -> dict:
    """Benchmark LY-01 live single-section (batch_size=1) latency & peak VRAM for MV-88 & MV-84 (K=1 & K=3)."""
    g03._enforce_offline_hf_env()
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import AutoModel

    is_cuda = device.startswith('cuda')
    sections = corpus['sections']
    sec_docs = [s['doc'] for s in sections]
    n_warmup = min(LATENCY_WARMUP_SECTIONS, len(sections))

    plan88 = mtm._load_json(mv88_dir / 'plan.json', 'mv88/plan.json')
    head_classes = _head_classes_from_plan(plan88)

    def _load_tagger(mb_dir: Path, ckpt_path: Path, label: str) -> torch.nn.Module:
        enc, loading_info = AutoModel.from_pretrained(
            str(mb_dir),
            local_files_only=True,
            attn_implementation='sdpa',
            use_kernels=False,
            output_loading_info=True,
        )
        g03._validate_loaded_hf_model(enc, loading_info, label)
        hidden_size = int(enc.config.hidden_size)

        class _LiveTagger(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = enc
                self.drop = torch.nn.Dropout(0.0)
                self.heads = torch.nn.ModuleDict({
                    h: torch.nn.Linear(hidden_size, len(cls))
                    for h, cls in head_classes.items()
                })

            def forward(self, ids: torch.Tensor, marks: torch.Tensor) -> dict[str, torch.Tensor]:
                cast_ctx = (
                    torch.autocast('cuda', dtype=torch.bfloat16)
                    if is_cuda else torch.autocast('cpu', enabled=False)
                )
                with cast_ctx:
                    states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
                pooled = states[marks].float()
                return {h: layer(pooled) for h, layer in self.heads.items()}

        net = _LiveTagger()
        state = load_file(str(ckpt_path), device='cpu')
        net.load_state_dict(state, strict=True)
        del state
        net = net.to(device)
        net.eval()
        return net

    def _run_config(cfg_name: str, mb_dir: Path, ckpt_dir: Path, seeds: tuple[int, ...]) -> dict:
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
            _reset_cuda_peak_memory(torch, device)

        hf_tok = Tokenizer.from_file(str(mb_dir / 'tokenizer.json'))
        enc_cfg = {'kind': 'hf', 'model_dir': str(mb_dir)}
        inp_cfg = {'max_tokens': MAX_TOKENS, 'include_heading_and_para_marks': False}
        nets = [
            _load_tagger(mb_dir, ckpt_dir / 'fold-0' / f'shared-s{s}.safetensors', f'{cfg_name}_s{s}')
            for s in seeds
        ]
        if is_cuda:
            torch.cuda.synchronize(device)

        def _infer_one_section(sec: dict) -> None:
            units = mtm.tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer=hf_tok)
            for u in units:
                ids = torch.tensor(u['ids'], dtype=torch.long, device=device)
                marks = torch.tensor(u['marks'], dtype=torch.long, device=device)
                for net in nets:
                    logits = net(ids, marks)
                    _ = {h: torch.softmax(v, dim=-1) for h, v in logits.items()}

        with torch.inference_mode():
            for w_sec in sections[:n_warmup]:
                _infer_one_section(w_sec)
            if is_cuda:
                torch.cuda.synchronize(device)

            per_sec_ms: list[float] = []
            for sec in sections:
                if is_cuda:
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _infer_one_section(sec)
                if is_cuda:
                    torch.cuda.synchronize(device)
                per_sec_ms.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if is_cuda else 0.0
        del nets, hf_tok
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        return {
            'per_section_ms': [round(v, 4) for v in per_sec_ms],
            'peak_vram_mb': round(float(peak_mb), 2),
        }

    configs = {
        'mv88_base_k1': _run_config('mv88_base_k1', mb_base_dir, mv88_dir, (MV88_SEEDS[0],)),
        'mv88_base_k3': _run_config('mv88_base_k3', mb_base_dir, mv88_dir, MV88_SEEDS),
        'mv84_large_k1': _run_config('mv84_large_k1', mb_large_dir, mv84_dir, (MV84_SEEDS[0],)),
        'mv84_large_k3': _run_config('mv84_large_k3', mb_large_dir, mv84_dir, MV84_SEEDS),
    }
    return {
        'device': device,
        'warmup_sections': n_warmup,
        'n_sections': len(sections),
        'section_docs': sec_docs,
        'configs': configs,
    }


def extract(
    out: Path = OUT,
    mv88_dir: Path = MV88_DIR,
    mv84_dir: Path = MV84_DIR,
    mv90_dir: Path = MV90_DIR,
    mv92_dir: Path = MV92_DIR,
    mb_base_dir: Path = MODERNBERT_BASE_DIR,
    mb_large_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    device: str | None = None,
    oof_extractor: Callable | None = None,
    latency_benchmarker: Callable | None = None,
) -> dict:
    """Step 2 GPU extract: OOF MV-88 768-d vectors + LY-01 live single-section latency benchmark."""
    out = Path(out)
    vf = verify_freeze(
        out=out,
        mv88_dir=mv88_dir,
        mv84_dir=mv84_dir,
        mv90_dir=mv90_dir,
        mv92_dir=mv92_dir,
        mb_base_dir=mb_base_dir,
        mb_large_dir=mb_large_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    if device is None:
        if oof_extractor is None or latency_benchmarker is None:
            import torch
            dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        else:
            dev = 'cpu'
    else:
        dev = device

    corpus = g03._load_mv84_corpus_index(Path(mv88_dir), vf['role_classes'])
    ext_fn = oof_extractor or _extract_mv88_oof_hidden
    lat_fn = latency_benchmarker or _benchmark_single_section_latency

    vecs, vec_meta = ext_fn(corpus, Path(mv88_dir), Path(mb_base_dir), dev)
    vecs = np.asarray(vecs, dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[0] != len(corpus['eval_rows']):
        raise SystemExit(f'refused: mv88_oof_hidden unexpected shape {vecs.shape}')
    if not np.all(np.isfinite(vecs)):
        raise SystemExit('refused: mv88_oof_hidden contains non-finite values')

    vec_path = out / 'mv88_oof_vectors.npz'
    np.savez(vec_path, mv88_oof_hidden=vecs)
    vec_sha = mtm._sha256_file(vec_path)

    lat_raw = lat_fn(corpus, Path(mv88_dir), Path(mv84_dir), Path(mb_base_dir), Path(mb_large_dir), dev)
    lat_payload = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': vf['freeze_sha256'],
        'mv88_oof_vectors_sha256': vec_sha,
        'oof_extraction_meta': vec_meta,
        'latency': lat_raw,
    }
    mtm._atomic_json(out / 'latency.json', lat_payload)
    return {
        'row': ROW,
        'gate': GATE,
        'device': dev,
        'freeze_sha256': vf['freeze_sha256'],
        'mv88_oof_vectors_sha256': vec_sha,
        'oof_shape': list(vecs.shape),
        'n_sections_benchmarked': int(lat_raw['n_sections']),
    }


# --- Step 2 CPU evaluate (Part A + Part B + Part C + Parity checks + 4 Verdicts) ---------------------------------

def _compute_part_a_single_model(
    model_dir: Path,
    *,
    role_classes: list[str],
    marks: list[str],
    bootstrap_draws: int,
    seed: int,
    label: str,
    boot_all: np.ndarray | None = None,
    n_docs: int | None = None,
    harmonic: np.ndarray | None = None,
    preloaded_records: tuple | None = None,
) -> dict:
    """Compute full 10-head visibility, OOF calibration, selective triage, and K=1 vs K=3 for one 5x model."""
    if preloaded_records is not None:
        rec, idx, hc = preloaded_records
    else:
        rec, idx, hc = op._load_full_records(Path(model_dir), role_classes=role_classes, marks=marks, label=label)
    role_p_seeds, mark_p_seeds = op._load_all_head_probs(
        Path(model_dir) / 'predictions.npz',
        marks=marks, head_classes=hc, eval_indices=idx, label=f'{label}/predictions.npz',
    )
    role_p_bar = np.mean(role_p_seeds, axis=0)
    mark_p_bar = {m: np.mean(mark_p_seeds[m], axis=0) for m in marks}

    if boot_all is None or n_docs is None:
        docs_all = [r['doc'] for r in rec]
        boot_all, n_docs = op._make_doc_bootstrap_weights(docs_all, draws=bootstrap_draws, seed=seed)
    if harmonic is None:
        max_w = max(
            int(np.max(np.sum(boot_all, axis=1))) if bootstrap_draws > 0 else len(rec),
            len(rec),
        )
        harmonic = op._harmonic_table(max_w)

    # Role visibility + calibration + triage
    role_mask = np.array([r['y_role'] is not None for r in rec], dtype=bool)
    role_y = np.array([r['y_role'] for r in rec if r['y_role'] is not None], dtype=np.int64)
    role_f = np.array([r['fold'] for r in rec if r['y_role'] is not None], dtype=np.int64)
    role_p_ag = role_p_bar[role_mask]
    role_yhat = np.argmax(role_p_ag, axis=1)
    role_err = (role_yhat != role_y).astype(np.int8)
    boot_role = boot_all[:, role_mask]

    pt_role_err = float(np.mean(role_err))
    pt_role_kap = float(op.multiclass_kappa(role_yhat, role_y))
    pt_per_role = op.per_role_visibility_metrics(role_yhat, role_y, role_classes)

    b_role_err: list[float] = []
    b_role_kap: list[float] = []
    for d in range(bootstrap_draws):
        w = boot_role[d]
        wt = float(np.sum(w))
        b_role_err.append(float(np.sum(w * role_err)) / wt if wt > 0 else float('nan'))
        b_role_kap.append(op.multiclass_kappa(role_yhat, role_y, weights=w))

    role_temp = op.fit_temperature_oof(role_p_ag, role_y, role_f, n_folds=N_FOLDS)
    role_scores = np.clip(np.max(role_p_ag, axis=1), 0.0, 1.0)
    role_cutoffs = op._fit_oof_triage_cutoffs(
        role_scores, role_err, role_f, n_folds=N_FOLDS, coverage_grid=COVERAGE_GRID, target_err=G04_TARGET_ERR,
    )
    k3_role_res, k3_role_cache = op._eval_role_block(
        role_p_ag, role_y, role_f,
        role_temp['fold_temperatures'], role_temp['fold_grad_norms'],
        role_cutoffs, boot_role, n_docs, harmonic,
    )

    # K=1 single seeds on role
    k1_role_keys = (
        'kappa', 'overall_err', 'error_auroc', 'nll_scaled', 'ece_scaled', 'aurc',
        'g04_10pct_coverage', 'g04_10pct_err', 'kappa@0.70', 'err@0.70',
    )
    seed_role_res: dict[str, dict] = {}
    seed_role_caches: list[dict] = []
    for s in range(NUM_SEEDS):
        ps_ag = role_p_seeds[s][role_mask]
        ts = op.fit_temperature_oof(ps_ag, role_y, role_f, n_folds=N_FOLDS)
        sc_s = np.clip(np.max(ps_ag, axis=1), 0.0, 1.0)
        er_s = (np.argmax(ps_ag, axis=1) != role_y).astype(np.int8)
        ct_s = op._fit_oof_triage_cutoffs(
            sc_s, er_s, role_f, n_folds=N_FOLDS, coverage_grid=COVERAGE_GRID, target_err=G04_TARGET_ERR,
        )
        sr, sc_cache = op._eval_role_block(
            ps_ag, role_y, role_f, ts['fold_temperatures'], ts['fold_grad_norms'],
            ct_s, boot_role, n_docs, harmonic,
        )
        seed_role_res[f'seed_{s}'] = sr
        seed_role_caches.append(sc_cache)
    k1_mean_role_cache = op._mean_caches(seed_role_caches, k1_role_keys)

    # Marks visibility + calibration + triage + K=1
    mark_keys = ('ece_scaled', 'nll_scaled', 'err_050', 'kappa_050')
    marks_vis_out: dict[str, dict] = {}
    k3_marks_res: dict[str, dict] = {}
    k3_marks_caches: dict[str, dict] = {}
    seed_marks_res: dict[str, dict[str, dict]] = {f'seed_{s}': {} for s in range(NUM_SEEDS)}
    seed0_marks_caches: dict[str, dict] = {}
    k1_mean_marks_caches: dict[str, dict] = {}
    paired_seed0_marks: dict[str, dict] = {}
    paired_k1mean_marks: dict[str, dict] = {}

    for m in marks:
        m_mask = np.array([r['y_marks'][m] is not None for r in rec], dtype=bool)
        m_y = np.array([r['y_marks'][m] for r in rec if r['y_marks'][m] is not None], dtype=np.int8)
        m_f = np.array([r['fold'] for r in rec if r['y_marks'][m] is not None], dtype=np.int64)
        m_p = mark_p_bar[m][m_mask]
        boot_m = boot_all[:, m_mask]

        vis = op.evaluate_binary_mark_visibility(m_p, m_y, m_f, n_folds=N_FOLDS, grid=THRESHOLD_GRID)
        pred_050 = (m_p >= 0.50).astype(np.int8)
        _, pred_oof = d112cal.nested_cv_calibrate(m_p, m_y, m_f, n_folds=N_FOLDS, grid=THRESHOLD_GRID)
        for mode, preds in (('at_050', pred_050), ('at_t_oof', pred_oof)):
            b_e, b_k = [], []
            for d in range(bootstrap_draws):
                bm = op._binary_point_metrics(preds, m_y, weights=boot_m[d])
                b_e.append(bm['overall_err'])
                b_k.append(bm['kappa'])
            vis[mode]['overall_err_ci'] = op._summarize_boot(vis[mode]['overall_err'], b_e, n_docs=n_docs)
            vis[mode]['kappa_ci'] = op._summarize_boot(vis[mode]['kappa'], b_k, n_docs=n_docs)
            for k_float in ('overall_err', 'overall_acc', 'f1', 'pos_f1_err', 'tpr', 'tnr', 'balanced_err', 'kappa'):
                if not math.isfinite(vis[mode][k_float]):
                    vis[mode][k_float] = None
        marks_vis_out[m] = vis

        mt = op.fit_binary_temperature_oof(m_p, m_y, m_f, n_folds=N_FOLDS)
        mtaus = op._fit_binary_g04_taus(m_p, m_y, m_f)
        k3_m_res, k3_m_cache = op._eval_binary_mark_block(
            m_p, m_y, m_f, mt['fold_temperatures'], mt['fold_grad_norms'],
            mtaus, boot_m, n_docs, harmonic,
        )
        k3_marks_res[m] = k3_m_res
        k3_marks_caches[m] = k3_m_cache

        s_caches: list[dict] = []
        for s in range(NUM_SEEDS):
            ps_m = mark_p_seeds[m][s][m_mask]
            ts_m = op.fit_binary_temperature_oof(ps_m, m_y, m_f, n_folds=N_FOLDS)
            taus_s = op._fit_binary_g04_taus(ps_m, m_y, m_f)
            sm_res, sm_cache = op._eval_binary_mark_block(
                ps_m, m_y, m_f, ts_m['fold_temperatures'], ts_m['fold_grad_norms'],
                taus_s, boot_m, n_docs, harmonic,
            )
            seed_marks_res[f'seed_{s}'][m] = sm_res
            s_caches.append(sm_cache)
        seed0_marks_caches[m] = s_caches[0]
        k1_mean_m_cache = op._mean_caches(s_caches, mark_keys)
        k1_mean_marks_caches[m] = k1_mean_m_cache
        paired_seed0_marks[m] = op._paired_diff_cache(s_caches[0], k3_m_cache, mark_keys, n_docs=n_docs)
        paired_k1mean_marks[m] = op._paired_diff_cache(k1_mean_m_cache, k3_m_cache, mark_keys, n_docs=n_docs)

    paired_seed0_role = op._paired_diff_cache(seed_role_caches[0], k3_role_cache, k1_role_keys, n_docs=n_docs)
    paired_k1mean_role = op._paired_diff_cache(k1_mean_role_cache, k3_role_cache, k1_role_keys, n_docs=n_docs)

    vis_role = {
        'n_agreed': int(len(role_y)),
        'overall_err': op._summarize_boot(pt_role_err, b_role_err, n_docs=n_docs),
        'overall_acc': float(1.0 - pt_role_err),
        'overall_kappa': op._summarize_boot(pt_role_kap, b_role_kap, n_docs=n_docs),
        'visibility_band': op.visibility_band(pt_role_err),
        'per_role': {
            rc: {
                'n_true': pt_per_role[rc]['n_true'],
                'n_pred': pt_per_role[rc]['n_pred'],
                'recall_err': pt_per_role[rc]['recall_err'] if math.isfinite(pt_per_role[rc]['recall_err']) else None,
                'recall_err_band': pt_per_role[rc]['recall_err_band'],
                'precision_err': pt_per_role[rc]['precision_err'] if math.isfinite(pt_per_role[rc]['precision_err']) else None,
                'precision_err_band': pt_per_role[rc]['precision_err_band'],
            }
            for rc in role_classes
        },
    }

    mv90_parity_view = {
        'block1_visibility_audit': {'role': vis_role, 'marks': marks_vis_out},
        'block2_calibration_and_triage': {'full_5x': {'role': k3_role_res, 'marks': k3_marks_res}},
        'block3_k1_vs_k3': {
            'single_seeds': {
                f'seed_{s}': {'role': seed_role_res[f'seed_{s}'], 'marks': seed_marks_res[f'seed_{s}']}
                for s in range(NUM_SEEDS)
            },
        },
    }
    return {
        'visibility': {'role': vis_role, 'marks': marks_vis_out},
        'k3_ensemble': {'role': k3_role_res, 'marks': k3_marks_res},
        'single_seeds': {
            f'seed_{s}': {'role': seed_role_res[f'seed_{s}'], 'marks': seed_marks_res[f'seed_{s}']}
            for s in range(NUM_SEEDS)
        },
        'k1_vs_k3_paired': {
            'seed_0_minus_k3': {'role': paired_seed0_role, 'marks': paired_seed0_marks},
            'k1_mean_minus_k3': {'role': paired_k1mean_role, 'marks': paired_k1mean_marks},
        },
        'caches': {
            'k3_role': k3_role_cache,
            'seed0_role': seed_role_caches[0],
            'k1_mean_role': k1_mean_role_cache,
            'k3_marks': k3_marks_caches,
            'seed0_marks': seed0_marks_caches,
            'k1_mean_marks': k1_mean_marks_caches,
        },
        'mv90_parity_view': mv90_parity_view,
        'rec': rec,
    }


def _check_parity_pairs(pairs: list[tuple[str, float | None, float | None]], *, label: str, atol: float = PARITY_ATOL) -> float:
    max_diff = 0.0
    for name, got, ref in pairs:
        g_val = _finite_float(got)
        r_val = _finite_float(ref)
        if g_val is None or r_val is None:
            if g_val != r_val:
                raise SystemExit(f'refused: {label} parity mismatch on {name}: got={got!r}, ref={ref!r}')
            continue
        diff = abs(g_val - r_val)
        if diff > max_diff:
            max_diff = diff
        if diff > atol:
            raise SystemExit(
                f'refused: {label} parity mismatch on {name}: got={g_val!r}, ref={r_val!r}, diff={diff:.3e} > {atol:.1e}'
            )
    return max_diff


def _verify_mv90_parity(mv84_part_a: dict, mv90_results: dict, marks: list[str]) -> float:
    b1_ref = mv90_results['block1_visibility_audit']
    b2_ref = mv90_results['block2_calibration_and_triage']['full_5x']
    b3_ref = mv90_results['block3_k1_vs_k3']['single_seeds']['seed_0']['role']

    v_got = mv84_part_a['visibility']
    k3_got = mv84_part_a['k3_ensemble']
    s0_got = mv84_part_a['single_seeds']['seed_0']['role']

    pairs: list[tuple[str, float | None, float | None]] = [
        ('role.overall_err', v_got['role']['overall_err']['figure'], b1_ref['role']['overall_err']['figure']),
        ('role.overall_kappa', v_got['role']['overall_kappa']['figure'], b1_ref['role']['overall_kappa']['figure']),
        ('role.oof_temp_scaled.nll', k3_got['role']['temperature_scaling']['oof_temp_scaled']['nll']['figure'], b2_ref['role']['temperature_scaling']['oof_temp_scaled']['nll']['figure']),
        ('role.oof_temp_scaled.ece', k3_got['role']['temperature_scaling']['oof_temp_scaled']['ece']['figure'], b2_ref['role']['temperature_scaling']['oof_temp_scaled']['ece']['figure']),
        ('role.oof_temp_scaled.brier', k3_got['role']['temperature_scaling']['oof_temp_scaled']['brier']['figure'], b2_ref['role']['temperature_scaling']['oof_temp_scaled']['brier']['figure']),
        ('role.error_auroc', k3_got['role']['error_detection']['error_auroc']['figure'], b2_ref['role']['error_detection']['error_auroc']['figure']),
        ('role.aurc', k3_got['role']['selective_triage']['aurc']['figure'], b2_ref['role']['selective_triage']['aurc']['figure']),
        ('role.e_aurc', k3_got['role']['selective_triage']['e_aurc']['figure'], b2_ref['role']['selective_triage']['e_aurc']['figure']),
        ('role.g04_10pct_cov', k3_got['role']['selective_triage']['g04_10pct_policy']['realized_coverage']['figure'], b2_ref['role']['selective_triage']['g04_10pct_policy']['realized_coverage']['figure']),
        ('role.g04_10pct_err', k3_got['role']['selective_triage']['g04_10pct_policy']['err_accepted']['figure'], b2_ref['role']['selective_triage']['g04_10pct_policy']['err_accepted']['figure']),
        ('role.seed0.g04_10pct_cov', s0_got['selective_triage']['g04_10pct_policy']['realized_coverage']['figure'], b3_ref['selective_triage']['g04_10pct_policy']['realized_coverage']['figure']),
    ]
    for m in marks:
        pairs.append((f'mark.{m}.err_050', v_got['marks'][m]['at_050']['overall_err'], b1_ref['marks'][m]['at_050']['overall_err']))
        pairs.append((f'mark.{m}.kappa_050', v_got['marks'][m]['at_050']['kappa'], b1_ref['marks'][m]['at_050']['kappa']))
        for k_cal in ('nll', 'ece', 'brier'):
            pairs.append((
                f'mark.{m}.scaled.{k_cal}',
                k3_got['marks'][m]['temperature_scaling']['oof_temp_scaled'][k_cal]['figure'],
                b2_ref['marks'][m]['temperature_scaling']['oof_temp_scaled'][k_cal]['figure'],
            ))
    return _check_parity_pairs(pairs, label='mv90/mv84')


def _verify_mv92_parity(bge_t1: dict, bge_t2: dict, mv84_t1: dict, mv84_t2: dict, mv92_results: dict) -> float:
    ref_bge = mv92_results['arms']['bge_m3_indep']['doc_centred']
    ref_84 = mv92_results['arms']['mv84_oof_hidden']['raw']
    pairs: list[tuple[str, float | None, float | None]] = [
        ('bge.task1.macro_f1', bge_t1['macro_f1']['figure'], ref_bge['task1']['macro_f1']['figure']),
        ('bge.task1.cohen_kappa', bge_t1['cohen_kappa']['figure'], ref_bge['task1']['cohen_kappa']['figure']),
        ('bge.task2.p_at_1', bge_t2['p_at_1']['figure'], ref_bge['task2']['p_at_1']['figure']),
        ('bge.task2.p_at_5', bge_t2['p_at_5']['figure'], ref_bge['task2']['p_at_5']['figure']),
        ('bge.task2.mrr', bge_t2['mrr']['figure'], ref_bge['task2']['mrr']['figure']),
        ('mv84.task1.macro_f1', mv84_t1['macro_f1']['figure'], ref_84['task1']['macro_f1']['figure']),
        ('mv84.task1.cohen_kappa', mv84_t1['cohen_kappa']['figure'], ref_84['task1']['cohen_kappa']['figure']),
        ('mv84.task2.p_at_1', mv84_t2['p_at_1']['figure'], ref_84['task2']['p_at_1']['figure']),
        ('mv84.task2.p_at_5', mv84_t2['p_at_5']['figure'], ref_84['task2']['p_at_5']['figure']),
        ('mv84.task2.mrr', mv84_t2['mrr']['figure'], ref_84['task2']['mrr']['figure']),
    ]
    return _check_parity_pairs(pairs, label='mv92/bge_and_mv84')


def evaluate(
    out: Path = OUT,
    mv88_dir: Path = MV88_DIR,
    mv84_dir: Path = MV84_DIR,
    mv90_dir: Path = MV90_DIR,
    mv92_dir: Path = MV92_DIR,
    mb_base_dir: Path = MODERNBERT_BASE_DIR,
    mb_large_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 CPU evaluate: Part A + Part B + Part C + <= 1e-12 parity checks + 4 verdicts."""
    out = Path(out)
    vf = verify_freeze(
        out=out,
        mv88_dir=mv88_dir,
        mv84_dir=mv84_dir,
        mv90_dir=mv90_dir,
        mv92_dir=mv92_dir,
        mb_base_dir=mb_base_dir,
        mb_large_dir=mb_large_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    vec_path = out / 'mv88_oof_vectors.npz'
    lat_path = out / 'latency.json'
    if not vec_path.is_file() or not lat_path.is_file():
        raise SystemExit('refused: Step 2 extract outputs (mv88_oof_vectors.npz, latency.json) are missing')

    lat_doc = mtm._load_json(lat_path, 'mv95/latency.json')
    if lat_doc.get('freeze_sha256') != vf['freeze_sha256']:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')
    if lat_doc.get('mv88_oof_vectors_sha256') != mtm._sha256_file(vec_path):
        raise SystemExit('refused: mv88_oof_vectors.npz sha256 mismatch vs latency.json')

    role_classes = vf['role_classes']
    marks = vf['marks']

    # --- Part A: G-04.2 / G-04.4 / LY-03 / LY-07 on MV-88 & MV-84 + Paired diffs ---------------------------------
    rec88, idx88, hc88 = op._load_full_records(Path(mv88_dir), role_classes=role_classes, marks=marks, label='mv88')
    docs_all = [r['doc'] for r in rec88]
    boot_a_all, n_docs_a = op._make_doc_bootstrap_weights(docs_all, draws=bootstrap_draws, seed=PART_A_SEED)
    max_w_a = max(int(np.max(np.sum(boot_a_all, axis=1))) if bootstrap_draws > 0 else len(rec88), len(rec88))
    h_tab_a = op._harmonic_table(max_w_a)

    part_a_mv88 = _compute_part_a_single_model(
        Path(mv88_dir), role_classes=role_classes, marks=marks,
        bootstrap_draws=bootstrap_draws, seed=PART_A_SEED, label='mv88',
        boot_all=boot_a_all, n_docs=n_docs_a, harmonic=h_tab_a,
        preloaded_records=(rec88, idx88, hc88),
    )
    part_a_mv84 = _compute_part_a_single_model(
        Path(mv84_dir), role_classes=role_classes, marks=marks,
        bootstrap_draws=bootstrap_draws, seed=PART_A_SEED, label='mv84',
        boot_all=boot_a_all, n_docs=n_docs_a, harmonic=h_tab_a,
        preloaded_records=(rec88, idx88, hc88),
    )

    mv90_results = mtm._load_json(Path(mv90_dir) / 'results.json', 'mv90/results.json')
    mv90_max_diff = _verify_mv90_parity(part_a_mv84, mv90_results, marks)

    role_diff_keys = (
        'kappa', 'overall_err', 'error_auroc', 'ece_scaled', 'nll_scaled', 'aurc',
        'g04_10pct_coverage', 'g04_10pct_err', 'kappa@0.70', 'err@0.70',
    )
    mark_diff_keys = ('ece_scaled', 'nll_scaled', 'err_050', 'kappa_050')

    c88 = part_a_mv88['caches']
    c84 = part_a_mv84['caches']
    paired_a = {
        'mv88_k3_minus_mv84_k3': {
            'role': op._paired_diff_cache(c88['k3_role'], c84['k3_role'], role_diff_keys, n_docs=n_docs_a),
            'marks': {m: op._paired_diff_cache(c88['k3_marks'][m], c84['k3_marks'][m], mark_diff_keys, n_docs=n_docs_a) for m in marks},
        },
        'mv88_seed0_minus_mv84_seed0': {
            'role': op._paired_diff_cache(c88['seed0_role'], c84['seed0_role'], role_diff_keys, n_docs=n_docs_a),
            'marks': {m: op._paired_diff_cache(c88['seed0_marks'][m], c84['seed0_marks'][m], mark_diff_keys, n_docs=n_docs_a) for m in marks},
        },
        'mv88_k1_mean_minus_mv84_k1_mean': {
            'role': op._paired_diff_cache(c88['k1_mean_role'], c84['k1_mean_role'], role_diff_keys, n_docs=n_docs_a),
            'marks': {m: op._paired_diff_cache(c88['k1_mean_marks'][m], c84['k1_mean_marks'][m], mark_diff_keys, n_docs=n_docs_a) for m in marks},
        },
        'mv84_k1_mean_minus_mv88_k3': {
            'role': op._paired_diff_cache(c84['k1_mean_role'], c88['k3_role'], role_diff_keys, n_docs=n_docs_a),
            'marks': {m: op._paired_diff_cache(c84['k1_mean_marks'][m], c88['k3_marks'][m], mark_diff_keys, n_docs=n_docs_a) for m in marks},
        },
        'mv84_seed0_minus_mv88_k3': {
            'role': op._paired_diff_cache(c84['seed0_role'], c88['k3_role'], role_diff_keys, n_docs=n_docs_a),
            'marks': {m: op._paired_diff_cache(c84['seed0_marks'][m], c88['k3_marks'][m], mark_diff_keys, n_docs=n_docs_a) for m in marks},
        },
    }

    # --- Part B: G-03.3 / G-03.4 / EX-02 OOF Hidden Representation & Parity ---------------------------------------
    corpus = g03._load_mv84_corpus_index(Path(mv88_dir), role_classes)
    eval_rows = corpus['eval_rows']
    docs_eval = [r['doc'] for r in eval_rows]
    folds_eval = np.array([r['fold'] for r in eval_rows], dtype=np.int64)
    agreed_mask = np.array([r['agreed_role_idx'] is not None for r in eval_rows], dtype=bool)
    agreed_y = np.array([r['agreed_role_idx'] for r in eval_rows if r['agreed_role_idx'] is not None], dtype=np.int64)
    agreed_docs = [r['doc'] for r in eval_rows if r['agreed_role_idx'] is not None]
    agreed_folds = folds_eval[agreed_mask]
    sorted_agreed_docs = sorted(set(agreed_docs))

    with np.load(vec_path) as npz88:
        mv88_raw_in = np.asarray(npz88['mv88_oof_hidden'], dtype=np.float64)
    with np.load(Path(mv92_dir) / 'vectors.npz') as npz92:
        bge_in = np.asarray(npz92['bge_m3_indep'], dtype=np.float64)
        mv84_in = np.asarray(npz92['mv84_oof_hidden'], dtype=np.float64)

    mv88_raw = g03.normalize_raw(mv88_raw_in)
    mv88_dc = g03.normalize_doc_centred(mv88_raw, docs_eval)
    bge_dc = g03.normalize_doc_centred(g03.normalize_raw(bge_in), docs_eval)
    mv84_raw = g03.normalize_raw(mv84_in)

    def _eval_part_b_arm(X: np.ndarray) -> tuple[dict, dict]:
        t1 = g03.evaluate_task1_classification(
            X[agreed_mask], agreed_y, agreed_docs, agreed_folds,
            n_classes=NUM_ROLES, l2_lambda=LOGISTIC_L2_LAMBDA,
            bootstrap_draws=bootstrap_draws, bootstrap_seed=PART_B_SEED,
        )
        t2 = g03.evaluate_task2_retrieval(
            X[agreed_mask], agreed_y, agreed_docs,
            bootstrap_draws=bootstrap_draws, bootstrap_seed=PART_B_SEED,
        )
        if t2['same_doc_hits'] != 0:
            raise SystemExit(f'refused: Part B Task 2 same_doc_hits={t2["same_doc_hits"]} != 0')
        return t1, t2

    mv88_raw_t1, mv88_raw_t2 = _eval_part_b_arm(mv88_raw)
    mv88_dc_t1, mv88_dc_t2 = _eval_part_b_arm(mv88_dc)
    bge_dc_t1, bge_dc_t2 = _eval_part_b_arm(bge_dc)
    mv84_raw_t1, mv84_raw_t2 = _eval_part_b_arm(mv84_raw)

    mv92_results = mtm._load_json(Path(mv92_dir) / 'results.json', 'mv92/results.json')
    mv92_max_diff = _verify_mv92_parity(bge_dc_t1, bge_dc_t2, mv84_raw_t1, mv84_raw_t2, mv92_results)

    def _paired_part_b(a_t1: dict, a_t2: dict, b_t1: dict, b_t2: dict) -> dict:
        f1_diff, k_diff = g03._cluster_bootstrap_confusion_diff(
            sorted_agreed_docs, a_t1['doc_cms'], b_t1['doc_cms'], draws=bootstrap_draws, seed=PART_B_SEED,
        )
        p1_diff = pd._cluster_bootstrap_ratio_diff(
            sorted_agreed_docs,
            a_t2['_doc_stats']['p1_num'], a_t2['_doc_stats']['den'],
            b_t2['_doc_stats']['p1_num'], b_t2['_doc_stats']['den'],
            draws=bootstrap_draws, seed=PART_B_SEED,
        )
        p5_diff = pd._cluster_bootstrap_ratio_diff(
            sorted_agreed_docs,
            a_t2['_doc_stats']['p5_num'], a_t2['_doc_stats']['den'],
            b_t2['_doc_stats']['p5_num'], b_t2['_doc_stats']['den'],
            draws=bootstrap_draws, seed=PART_B_SEED,
        )
        mrr_diff = pd._cluster_bootstrap_ratio_diff(
            sorted_agreed_docs,
            a_t2['_doc_stats']['mrr_num'], a_t2['_doc_stats']['den'],
            b_t2['_doc_stats']['mrr_num'], b_t2['_doc_stats']['den'],
            draws=bootstrap_draws, seed=PART_B_SEED,
        )
        return {
            'task1_macro_f1': f1_diff,
            'task1_cohen_kappa': k_diff,
            'task2_p_at_1': p1_diff,
            'task2_p_at_5': p5_diff,
            'task2_mrr': mrr_diff,
        }

    paired_b = {
        'mv88_raw_minus_bge_doc_centred': _paired_part_b(mv88_raw_t1, mv88_raw_t2, bge_dc_t1, bge_dc_t2),
        'mv88_raw_minus_mv84_raw': _paired_part_b(mv88_raw_t1, mv88_raw_t2, mv84_raw_t1, mv84_raw_t2),
        'mv88_doc_centred_minus_bge_doc_centred': _paired_part_b(mv88_dc_t1, mv88_dc_t2, bge_dc_t1, bge_dc_t2),
        'mv88_doc_centred_minus_mv84_raw': _paired_part_b(mv88_dc_t1, mv88_dc_t2, mv84_raw_t1, mv84_raw_t2),
    }

    # --- Part C: LY-01 Live Single-Section Streaming Latency & Peak VRAM ------------------------------------------
    lat_data = lat_doc['latency']
    sec_docs = lat_data['section_docs']
    n_docs_c = len(set(sec_docs))
    warmup_n = int(lat_data['warmup_sections'])
    lat_summaries_full: dict[str, dict] = {}
    for cfg_name in LATENCY_CONFIGS:
        cfg_raw = lat_data['configs'][cfg_name]
        lat_summaries_full[cfg_name] = summarize_latency_timings(
            cfg_raw['per_section_ms'],
            sec_docs,
            peak_vram_mb=cfg_raw['peak_vram_mb'],
            warmup_sections=warmup_n,
            budget_ms=LATENCY_BUDGET_MS,
            bootstrap_draws=bootstrap_draws,
            seed=PART_C_SEED,
        )

    def _paired_lat(a_name: str, b_name: str) -> dict:
        ca = {'mean_ms': lat_summaries_full[a_name]['_boot_mean'], 'share_under_100ms': lat_summaries_full[a_name]['_boot_share']}
        cb = {'mean_ms': lat_summaries_full[b_name]['_boot_mean'], 'share_under_100ms': lat_summaries_full[b_name]['_boot_share']}
        diff = op._paired_diff_cache(ca, cb, ('mean_ms', 'share_under_100ms'), n_docs=n_docs_c)
        pt_a = lat_summaries_full[a_name]['mean_ms_per_section']['figure']
        pt_b = lat_summaries_full[b_name]['mean_ms_per_section']['figure']
        diff['speedup_ratio_b_over_a'] = (pt_b / pt_a) if (pt_a and pt_b and pt_a > 0) else None
        return diff

    paired_c = {
        'mv88_base_k3_minus_mv84_large_k3': _paired_lat('mv88_base_k3', 'mv84_large_k3'),
        'mv88_base_k1_minus_mv84_large_k1': _paired_lat('mv88_base_k1', 'mv84_large_k1'),
        'mv88_base_k3_minus_mv84_large_k1': _paired_lat('mv88_base_k3', 'mv84_large_k1'),
    }

    # --- 4 Exhaustive Pre-Registered Verdicts ---------------------------------------------------------------------
    verdicts = evaluate_verdicts(
        mv88_role_err=part_a_mv88['visibility']['role']['overall_err']['figure'],
        mv88_passing_mark_errs={m: part_a_mv88['visibility']['marks'][m]['at_050']['overall_err'] for m in PASSING_MARKS},
        mv88_minus_mv84_g04_cov_ci_lo=paired_a['mv88_k3_minus_mv84_k3']['role']['g04_10pct_coverage']['ci_lo'],
        mv88_minus_bge_p5_ci_lo=paired_b['mv88_raw_minus_bge_doc_centred']['task2_p_at_5']['ci_lo'],
        mv88_minus_bge_mrr_ci_lo=paired_b['mv88_raw_minus_bge_doc_centred']['task2_mrr']['ci_lo'],
        mv88_minus_mv84_p5_ci_lo=paired_b['mv88_raw_minus_mv84_raw']['task2_p_at_5']['ci_lo'],
        mv88_k3_p95_ms=lat_summaries_full['mv88_base_k3']['p95_ms_per_section'],
        mv88_k1_p95_ms=lat_summaries_full['mv88_base_k1']['p95_ms_per_section'],
        mv84_k3_p95_ms=lat_summaries_full['mv84_large_k3']['p95_ms_per_section'],
        mv84_k1_p95_ms=lat_summaries_full['mv84_large_k1']['p95_ms_per_section'],
        mv84_k1_minus_mv88_k3_role_kappa_ci_lo=paired_a['mv84_k1_mean_minus_mv88_k3']['role']['kappa']['ci_lo'],
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g03_pass': True,
        'not_g04_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'record_sha256': vf['record_sha256'],
        'code_sha256': _code_hashes(),
        'upstream_sha256': vf['freeze']['upstream_sha256'],
        'bootstrap_draws': int(bootstrap_draws),
        'seeds': _seeds_dict(),
        'parity_checks': {
            'atol': PARITY_ATOL,
            'mv90_mv84_parity_ok': True,
            'mv90_max_abs_diff': mv90_max_diff,
            'mv92_bge_and_mv84_parity_ok': True,
            'mv92_max_abs_diff': mv92_max_diff,
        },
        'part_a_g04_triage': {
            'mv88': {
                'visibility': part_a_mv88['visibility'],
                'k3_ensemble': part_a_mv88['k3_ensemble'],
                'single_seeds': part_a_mv88['single_seeds'],
                'k1_vs_k3_paired': part_a_mv88['k1_vs_k3_paired'],
            },
            'mv84': {
                'visibility': part_a_mv84['visibility'],
                'k3_ensemble': part_a_mv84['k3_ensemble'],
                'single_seeds': part_a_mv84['single_seeds'],
                'k1_vs_k3_paired': part_a_mv84['k1_vs_k3_paired'],
            },
            'paired': paired_a,
        },
        'part_b_exemplar_retrieval': {
            'mv88_oof_hidden': {
                'raw': {'task1': g03._strip_private_keys(mv88_raw_t1), 'task2': g03._strip_private_keys(mv88_raw_t2)},
                'doc_centred': {'task1': g03._strip_private_keys(mv88_dc_t1), 'task2': g03._strip_private_keys(mv88_dc_t2)},
            },
            'bge_m3_indep': {
                'doc_centred': {'task1': g03._strip_private_keys(bge_dc_t1), 'task2': g03._strip_private_keys(bge_dc_t2)},
            },
            'mv84_oof_hidden': {
                'raw': {'task1': g03._strip_private_keys(mv84_raw_t1), 'task2': g03._strip_private_keys(mv84_raw_t2)},
            },
            'paired': paired_b,
        },
        'part_c_live_latency': {
            'device': lat_data['device'],
            'warmup_sections': warmup_n,
            'n_sections': int(lat_data['n_sections']),
            'budget_ms_per_section': LATENCY_BUDGET_MS,
            'configs': {k: _strip_latency_private(v) for k, v in lat_summaries_full.items()},
            'paired': paired_c,
        },
        'verdicts': verdicts,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results)
    results['results_sha256'] = mtm._sha256_file(res_path)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='MV-95: D-112 5x ModernBERT-base vs ModernBERT-large deployment frontier')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'extract', 'evaluate'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=OUT)
        sp.add_argument('--mv88-dir', type=Path, default=MV88_DIR)
        sp.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        sp.add_argument('--mv90-dir', type=Path, default=MV90_DIR)
        sp.add_argument('--mv92-dir', type=Path, default=MV92_DIR)
        sp.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
        sp.add_argument('--mb-base-dir', type=Path, default=MODERNBERT_BASE_DIR)
        sp.add_argument('--mb-large-dir', type=Path, default=MODERNBERT_LARGE_DIR)
        sp.add_argument('--record', type=Path, default=RECORD)
        if name == 'extract':
            sp.add_argument('--device', type=str, default=None)
        if name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    common = dict(
        mv88_dir=args.mv88_dir,
        mv84_dir=args.mv84_dir,
        mv90_dir=args.mv90_dir,
        mv92_dir=args.mv92_dir,
        mb_base_dir=args.mb_base_dir,
        mb_large_dir=args.mb_large_dir,
        mv33_dir=args.mv33_dir,
        out=args.out,
        record_path=args.record,
    )
    if args.cmd == 'freeze':
        res = freeze(**common)
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(**common)
        res = {k: v for k, v in res.items() if k != 'freeze'}
    elif args.cmd == 'extract':
        res = extract(**common, device=args.device)
    else:
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
