"""MV-92: D-112 G-03 (G-03.2-G-03.5) Late-Chunking, Per-Level Whitening & MV-84 OOF Representation Embedding Benchmark.

Evaluates five 100% locally cached offline embedding arms (invariant I9, $0.00 USD) across all 24
non-MV-33 discovery documents (6,037 zero-overlap eval sentences / 327 unique sections / 5 verbatim
document folds, zero document leakage):
1. ``bge_m3_indep`` (1,024d stored independent-sentence BAAI/bge-m3 baseline from v3-vectors),
2. ``bge_m3_late`` (1,024d whole-section late-chunked BAAI/bge-m3 rev 5617a9f6..., max_tokens=2048,
   bf16 on RTX 3090, local_files_only=True, sentence-span token mean-pooling),
3. ``minilm_indep`` (384d independent-sentence paraphrase-multilingual-MiniLM-L12-v2, bf16 on
   RTX 3090, local_files_only=True, attention-masked mean pooling),
4. ``modernbert_large_late`` (1,024d frozen pretrained ModernBERT-large rev 45bb4654...,
   max_tokens=2048, bf16 on RTX 3090, local_files_only=True, sentence-span mean-pooling matching
   MV-84's exact windowing),
5. ``mv84_oof_hidden`` (1,024d strictly OOF last-hidden-state sentence representations extracted
   from MV-84's audited fold-{k} 3-seed checkpoints shared-s8400{1,2,3} evaluated ONLY on held-out
   fold-k documents, L2-normalized per seed then averaged & L2-normalized; zero document leakage).

Each arm is evaluated under three geometric normalizations:
- ``raw`` (L2-normalized),
- ``doc_centred`` (subtract document mean over that doc's sentences, L2-normalized),
- ``zca_whitened`` (regularized eps=1e-2 ZCA whitening fit strictly OOF on fold != k, applied to
  fold k, L2-normalized).

Four tasks (2,000-draw whole-document cluster bootstrap, 24 docs, linear quantiles [0.025, 0.975],
seeds 92100..92400):
- Task 1 (G-03.3 Move Classification): deterministic OOF L2 multinomial logistic (lambda=1.0,
  exact L-BFGS ||g||_inf <= 1e-10) macro-F1 & Cohen's kappa across 9 classes (8 substantive roles
  + other/outside) on agreed-role sentences (4,102 sents / 24 docs).
- Task 2 (G-03.4 Cross-Document Exemplar Retrieval, EX-02): cosine top-k retrieval strictly
  excluding same-document sentences (0 same-doc hits), reporting Precision@1, Precision@5, and MRR.
- Task 3 (MV-86 / G-05 Cross-Paragraph Placement): exact deterministic MV-86 Task A
  (home_pair_acc) & size-matched Task B (intruder_auc) across all eligible multi-paragraph sections.
- Task 4 (G-03.5 Truncated Dimensions & Latency): real RTX 3090 cold/warm s per 1,000 words & peak
  VRAM vs G-03's < 2.0 s cold bar, plus strictly OOF PCA projection to d in {128, 256, 512, full}.

Strictly LLM-built/provisional (D-110, D-112, D-115, D-034, D-039, D-023, I9) — NOT a G-03 pass,
NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides nothing
for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned local
model files and upstream artifacts as raw bytes and verify structural metadata/fold/bijection
integrity. They NEVER call ``numpy.load``, NEVER import ``torch``/``transformers``, NEVER run GPU
inference, and NEVER read labels, predictions, or vector values. Step 1 writes strictly 1 private
file: ``/work/embed-write/output/moves/mv92-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-03 passes::

    python -m experiments.d112_g03_embedding_discovery freeze --out /work/embed-write/output/moves/mv92-r313
    python -m experiments.d112_g03_embedding_discovery verify-freeze --out /work/embed-write/output/moves/mv92-r313
    python -m experiments.d112_g03_embedding_discovery embed --out /work/embed-write/output/moves/mv92-r313
    python -m experiments.d112_g03_embedding_discovery evaluate --out /work/embed-write/output/moves/mv92-r313

Memory: ``embed`` streams sections in batches (<= 8 sections / max_tokens=2048), keeping VRAM
< 10 GB and RAM < 200 MB across 6,037 vectors (6,037 x 1,024 float32 = 24.7 MB per arm).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import membership
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-92'
GATE = 'd112_g03_embedding_discovery'
DECISION = 'D-112'
VERSION = 'd112-g03-embedding-discovery-v1'

MV84_DIR = Path('/work/embed-write/output/moves/mv84-r313')
MV33_DIR = Path('/work/embed-write/output/moves/mv33-r313')
UNITS_PATH = Path('/work/embed-write/output/epistemic-corpus-v3/units/units-sentence.jsonl')
VECTORS_DIR = Path('/work/embed-write/output/epistemic-dims/v3-vectors')
BGE_M3_DIR = Path(
    '/home/dev/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/5617a9f61b028005a4858fdac845db406aefb181'
)
BGE_M3_ST_DIR = Path(
    '/home/dev/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots/9a0624b896d81da7492a910ffa53731274b6cf3d'
)
MINILM_DIR = Path(
    '/home/dev/.cache/huggingface/hub/models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2'
    '/snapshots/e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
)
MODERNBERT_LARGE_DIR = Path(
    '/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13'
)
OUT = Path('/work/embed-write/output/moves/mv92-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

ARMS: tuple[str, ...] = (
    'bge_m3_indep',
    'bge_m3_late',
    'minilm_indep',
    'modernbert_large_late',
    'mv84_oof_hidden',
)
NORMALIZATIONS: tuple[str, ...] = ('raw', 'doc_centred', 'zca_whitened')
TRUNCATED_DIMS: tuple[int | str, ...] = (128, 256, 512, 'full')

NUM_ROLES = 9
N_FOLDS = 5
MV84_SEEDS: tuple[int, ...] = (84001, 84002, 84003)
MAX_TOKENS = 2048
EMBED_BATCH_SECTIONS = 8
MINILM_BATCH_SENTS = 64

ZCA_EPS = 1e-2
LOGISTIC_L2_LAMBDA = 1.0
LOGISTIC_GRAD_TOL = 1e-10
LOGISTIC_MAX_ITER = 500
BOOTSTRAP_DRAWS = 2000
TIE_ATOL = 1e-12
NORM_ATOL = 1e-12
MIN_PARA_SENTS = 2
MIN_ELIGIBLE_PARAS = 2
EXPECTED_V3_UNITS_ROWS = 40791
LATENCY_COLD_BAR_S_PER_1K = 2.0

TASK1_BOOT_SEED = 92100
TASK2_BOOT_SEED = 92200
TASK3_BOOT_SEED = 92300
TASK3_INTRUDER_SEED = 92301
TASK3_INTRUDER_BOOT_SEED = 92302
TASK4_BOOT_SEED = 92400

BGE_M3_FILES: tuple[str, ...] = (
    'config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'special_tokens_map.json',
    'sentencepiece.bpe.model',
    'pytorch_model.bin',
)
BGE_M3_ST_FILES: tuple[str, ...] = ('model.safetensors',)
MINILM_FILES: tuple[str, ...] = (
    'config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'special_tokens_map.json',
    'model.safetensors',
)
MODERNBERT_LARGE_FILES: tuple[str, ...] = (
    'config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'special_tokens_map.json',
    'model.safetensors',
)

BGE_M3_SHA256: dict[str, str] = {
    'config.json': '26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa',
    'tokenizer.json': '21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08',
    'tokenizer_config.json': 'a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4',
    'special_tokens_map.json': '8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835',
    'sentencepiece.bpe.model': 'cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865',
    'pytorch_model.bin': 'b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38',
}
BGE_M3_ST_SHA256: dict[str, str] = {
    'model.safetensors': '993b2248881724788dcab8c644a91dfd63584b6e5604ff2037cb5541e1e38e7e',
}
MINILM_SHA256: dict[str, str] = {
    'config.json': '6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e',
    'tokenizer.json': '2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8',
    'tokenizer_config.json': '5036ea374ffedd706e3bef33e2e0d6953cb868ef8a490e76e32ba0faa37a6b9b',
    'special_tokens_map.json': '378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d',
    'model.safetensors': 'eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b',
}
MODERNBERT_LARGE_SHA256: dict[str, str] = {
    'config.json': '55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca',
    'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
    'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
    'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
    'model.safetensors': '44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f',
}
MV84_SHA256: dict[str, str] = {
    'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
    'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
    'config.json': '27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527',
    'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
    'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    'slice_map.json': '534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3',
    'fold-0/shared-s84001.safetensors': '3d8cd63a4bc0d6dafb48115538110ae53fe4ed2fb3210a4d02db6fbe87c0e0b1',
    'fold-0/shared-s84001.json': '7ed182f099ab7be891144e5acb4a4a99852f84a5a1e93bc83940c389187c589a',
    'fold-0/shared-s84002.safetensors': '7ed21ded6faee0669ed41da197b74825b13ae26b9a755be3930d8585dbef8f2b',
    'fold-0/shared-s84002.json': '6f50353127db89e7925924622421c6bea4c743918c19eeb0f23939644af907d2',
    'fold-0/shared-s84003.safetensors': '2372add3c2e2e6355089af1800df2fe404d9bb5dd4ea976f03d4400f7c220bcf',
    'fold-0/shared-s84003.json': '4eb15a1cceffb656f99dfe44def2f4b872b5890dcbb333bbc9d7f58b44136f5b',
    'fold-1/shared-s84001.safetensors': 'd3a71a831a7f496cd189c59df34038a521da6540283c11a275f2ed4570527e40',
    'fold-1/shared-s84001.json': '1de9273accc71a8c8c51ffb617d933047c3f16850e7c1885352de6ffa1c020b1',
    'fold-1/shared-s84002.safetensors': '24b78a6cf5ffe4f06e7fc3dc6e807248dd9cc62559a5cce6b0224d46bf2285fb',
    'fold-1/shared-s84002.json': '231bba96c38c78e73ef445c3b43a0fd1005039d412f2ae200bd13ab992a76fb8',
    'fold-1/shared-s84003.safetensors': '789daeef3b7cc81efcde533f1efa7d00d82ad3f7a4002089ee31fa21800c37cd',
    'fold-1/shared-s84003.json': '37f6a160bd40404c024fd066dade2072fda0001c269bcbd7ee876d0ca41e7416',
    'fold-2/shared-s84001.safetensors': 'e2d7c3e019d40ad3c44208d73e5c44bafcec2795510889c8d112e0a89d34cd80',
    'fold-2/shared-s84001.json': '44553e61c6f78841abff6f972e75c56c3c04fce0d3121c9b7f97fcf541515549',
    'fold-2/shared-s84002.safetensors': '7a770cf2487f0e9b1cb230cc5ecb7989edbb10c31ea2da50c10d69f1a5ed3acf',
    'fold-2/shared-s84002.json': '6b71ca9a970124c15e8974dfde7d703b1e9b1c720a30320ff05ba752facd9385',
    'fold-2/shared-s84003.safetensors': '589be7e7326227aaec8fbe700d16630a33d8631e8dd6541f0e80ad918e5b5f81',
    'fold-2/shared-s84003.json': '38366ce491132426861687bd6a80f09b9acef454afe32bfdb9248fc2159b3b07',
    'fold-3/shared-s84001.safetensors': 'e750d6565e4f034db90045551818a667660ee759464df02a7e6d9dc6cd0b669b',
    'fold-3/shared-s84001.json': '8b4490a51cc647389050f51ff368cdf0a2fd375a1683ac88224eaf67f90c6cc7',
    'fold-3/shared-s84002.safetensors': 'a949da9e8dbd447d2d5452fe788d54d5d920ed88bd70e0b6a4a32bca3bae5e15',
    'fold-3/shared-s84002.json': '98d0ee996da406fc188b64cbab7ba88f9a44a2c6ec6c45d333168f6c55f8f92f',
    'fold-3/shared-s84003.safetensors': 'bf38895f86b71a3bbeb1c955ddaa13ed60882ca1c36ef759ce7310652426adad',
    'fold-3/shared-s84003.json': 'a0ebac51cc094f7cd517108f6d5e321689cfad154758e068c15685f01fa9799a',
    'fold-4/shared-s84001.safetensors': '7c659588dfb55b71a4374f57d2889b105e8650f407b371a5d1aeea16bb9ec084',
    'fold-4/shared-s84001.json': '7af582ac19422592bff897be93889c05c4ea16682f135683f672ab0e4f6e859e',
    'fold-4/shared-s84002.safetensors': 'd573e59a88aae067a15621b2019e693e1329b71ec8e2a319677f963b33bcdcee',
    'fold-4/shared-s84002.json': 'ee0e4f6d73726c2dc9ff3f608a7a5b90b1d44589206111025b959aa87e613e28',
    'fold-4/shared-s84003.safetensors': '70fff0270ad1b04c7b76b758e6fac3e402369621687021c19fd9ed8bed180b83',
    'fold-4/shared-s84003.json': 'bd32ea1ecf6b498982f2a7fce6585beacae7bdbf6a2312de47f283b3ec845a8b',
}
V3_UNITS_SHA256: dict[str, str] = dict(pr.V3_UNITS_SHA256)
V3_VECTORS_SHA256: dict[str, str] = dict(pr.V3_VECTORS_SHA256)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': MV84_SHA256,
    'v3_units': V3_UNITS_SHA256,
    'v3_vectors': V3_VECTORS_SHA256,
    'bge_m3': BGE_M3_SHA256,
    'bge_m3_safetensors': BGE_M3_ST_SHA256,
    'minilm': MINILM_SHA256,
    'modernbert_large': MODERNBERT_LARGE_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional Stage-1 D-112 G-03 (G-03.2-G-03.5) late-chunking, '
    'per-level whitening & MV-84 OOF representation embedding discovery across all 24 non-MV-33 '
    'discovery docs (6,037 zero-overlap eval sentences / 327 unique sections / 5 verbatim folds, '
    '100% locally cached offline models, invariant I9, $0.00 USD; D-023, D-034, D-039, D-069, '
    'D-081, D-102, D-110, D-112, D-115). NOT a G-03 pass and NOT MV-46 final operator-edited '
    'scheme; carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-92 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 '
        'GPU embed and CPU evaluate.'
    ),
}
VERDICT_RULES = {
    'late_chunking_verdict': {
        'target': 'Paired bge_m3_late - bge_m3_indep under doc_centred on Tasks 1 (macro-F1) & 2 (P@5)',
        'late_chunking_beats_independent': (
            'delta_cls_macro_f1_ci_lo > 0.0 AND delta_ret_p5_ci_lo > 0.0'
        ),
        'late_chunking_hurts_vs_independent': (
            'delta_cls_macro_f1_ci_hi < 0.0 OR delta_ret_p5_ci_hi < 0.0'
        ),
        'late_chunking_mixed_or_marginal': 'otherwise',
    },
    'whitening_verdict': {
        'target': 'Paired zca_whitened - doc_centred on bge_m3_indep Tasks 1, 2 (P@5), & 3 (home_pair_acc)',
        'whitening_helps_broadly': (
            'delta_ret_p5_ci_lo > 0.0 AND delta_place_acc_ci_lo >= -0.01'
        ),
        'whitening_hurts': (
            'delta_ret_p5_ci_hi < 0.0 AND delta_place_acc_ci_hi < 0.0'
        ),
        'whitening_mixed_or_marginal': 'otherwise',
    },
    'oof_representation_retrieval_verdict': {
        'target': 'Paired mv84_oof_hidden(raw) - best_frozen_bge(doc_centred) on Task 2 P@5 & MRR',
        'mv84_oof_beats_frozen_for_exemplars': (
            'delta_ret_p5_ci_lo > 0.0 AND delta_ret_mrr_ci_lo > 0.0'
        ),
        'frozen_bge_matches_or_beats_mv84_oof': 'otherwise',
    },
    'placement_embedding_verdict': {
        'target': 'Paired best non-baseline arm minus bge_m3_indep(doc_centred) on Task 3 home_pair_acc',
        'new_arm_beats_bge_m3_indep_on_placement': 'delta_place_acc_ci_lo > 0.0',
        'bge_m3_indep_remains_best_on_placement': 'otherwise',
    },
    'latency_bar_verdict': {
        'target': 'Task 4 RTX 3090 cold_s_per_1k_words vs G-03 < 2.0 s bar for winning arm',
        'winning_arm_clears_2s_cold_bar': 'winner_cold_s_per_1k_words < 2.0',
        'winning_arm_exceeds_2s_cold_bar': 'otherwise',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(pr.__file__).name: mtm._sha256_file(pr.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(d112p3.__file__).name: mtm._sha256_file(d112p3.__file__),
        Path(membership.__file__).name: mtm._sha256_file(membership.__file__),
    }


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _seeds_dict() -> dict[str, int]:
    return {
        'task1_boot': TASK1_BOOT_SEED,
        'task2_boot': TASK2_BOOT_SEED,
        'task3_boot': TASK3_BOOT_SEED,
        'task3_intruder': TASK3_INTRUDER_SEED,
        'task3_intruder_boot': TASK3_INTRUDER_BOOT_SEED,
        'task4_boot': TASK4_BOOT_SEED,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-92 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g03_embedding_discovery verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'embed': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:14GB cpu:2" -e 20m -n "embed-write MV-92 Step 2 embed" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write-train/venv/bin/python -m experiments.d112_g03_embedding_discovery embed '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-92 Step 2 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g03_embedding_discovery evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


def _l2_normalize_rows(X: np.ndarray, *, norm_atol: float = NORM_ATOL) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return (arr / n) if n > norm_atol else np.zeros_like(arr)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.zeros_like(arr)
    mask = norms[:, 0] > norm_atol
    out[mask] = arr[mask] / norms[mask]
    return out


# --- Late-chunking span pooling -----------------------------------------------------------------------------------

def build_section_text_and_spans(sentences: list[str], sep: str = ' ') -> tuple[str, list[tuple[int, int]]]:
    """Join sentences with sep and return exact (char_start, char_end) span per sentence."""
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for i, s in enumerate(sentences):
        if i > 0:
            parts.append(sep)
            pos += len(sep)
        start = pos
        parts.append(s)
        pos += len(s)
        spans.append((start, pos))
    return ''.join(parts), spans


def pool_late_chunked_spans(
    hidden_states: np.ndarray,
    token_offsets: list[tuple[int, int]],
    sentence_char_spans: list[tuple[int, int]],
    *,
    norm_atol: float = NORM_ATOL,
) -> np.ndarray:
    """Mean-pool token hidden states overlapping each sentence char span with boundary fallback + L2 norm."""
    H = np.asarray(hidden_states, dtype=np.float64)
    if H.ndim != 2:
        raise ValueError(f'hidden_states must be 2D (T, D), got shape {H.shape}')
    n_toks, dim = H.shape
    if len(token_offsets) != n_toks:
        raise ValueError(f'token_offsets length ({len(token_offsets)}) != T ({n_toks})')

    non_special = [
        (t, int(a), int(b))
        for t, (a, b) in enumerate(token_offsets)
        if int(b) > int(a)
    ]

    pooled = np.zeros((len(sentence_char_spans), dim), dtype=np.float64)
    for s_i, (s_start, s_end) in enumerate(sentence_char_spans):
        idxs = [t for t, a, b in non_special if b > s_start and a < s_end]
        if not idxs:
            if non_special:
                s_mid = 0.5 * (s_start + s_end)
                best_t = min(
                    non_special,
                    key=lambda item: (abs(0.5 * (item[1] + item[2]) - s_mid), item[0]),
                )[0]
                idxs = [best_t]
            elif n_toks > 0:
                idxs = [0]
        if idxs:
            vec = H[idxs].mean(axis=0)
            pooled[s_i] = _l2_normalize_rows(vec, norm_atol=norm_atol)
    return pooled


# --- Geometric normalizations (raw, doc_centred, strictly OOF zca_whitened) ---------------------------------------

def normalize_raw(X: np.ndarray, *, norm_atol: float = NORM_ATOL) -> np.ndarray:
    """L2-normalize every sentence vector."""
    return _l2_normalize_rows(X, norm_atol=norm_atol)


def normalize_doc_centred(
    X: np.ndarray,
    docs: list[str],
    *,
    norm_atol: float = NORM_ATOL,
) -> np.ndarray:
    """Subtract each document's mean vector over that document's sentences, then L2-normalize."""
    arr = np.asarray(X, dtype=np.float64)
    if len(docs) != arr.shape[0]:
        raise ValueError('docs length must match X rows')
    out = np.zeros_like(arr)
    by_doc: dict[str, list[int]] = {}
    for i, d in enumerate(docs):
        by_doc.setdefault(d, []).append(i)
    for idxs in by_doc.values():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        sub = arr[idx_arr]
        centered = sub - sub.mean(axis=0, keepdims=True)
        out[idx_arr] = _l2_normalize_rows(centered, norm_atol=norm_atol)
    return out


def normalize_oof_zca_whitened(
    X: np.ndarray,
    folds: np.ndarray,
    *,
    eps: float = ZCA_EPS,
    norm_atol: float = NORM_ATOL,
    return_transforms: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Strictly OOF regularized ZCA whitening: fit (mu_k, W_k) on fold != k, apply to fold k, L2-normalize."""
    arr = np.asarray(X, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    if arr.shape[0] != f_arr.shape[0]:
        raise ValueError('folds length must match X rows')
    out = np.zeros_like(arr)
    transforms: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    unique_folds = sorted(int(f) for f in np.unique(f_arr))

    for k in unique_folds:
        val_mask = f_arr == k
        train_mask = ~val_mask
        X_tr = arr[train_mask]
        if X_tr.shape[0] == 0:
            raise ValueError(f'no training rows available for fold {k}')
        mu_k = X_tr.mean(axis=0)
        Xc = X_tr - mu_k
        denom = float(max(1, Xc.shape[0] - 1))
        cov_k = (Xc.T @ Xc) / denom
        cov_k = 0.5 * (cov_k + cov_k.T)
        evals, evecs = np.linalg.eigh(cov_k)
        evals = np.maximum(evals, 0.0)
        inv_sqrt = 1.0 / np.sqrt(evals + float(eps))
        W_k = (evecs * inv_sqrt[None, :]) @ evecs.T
        transforms[k] = (mu_k, W_k)

        X_val_w = (arr[val_mask] - mu_k) @ W_k
        out[val_mask] = _l2_normalize_rows(X_val_w, norm_atol=norm_atol)

    if return_transforms:
        return out, transforms
    return out


# --- Task 1: Deterministic OOF L2 Multinomial Logistic Regression (L-BFGS) ----------------------------------------

def fit_multinomial_logistic_lbfgs(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_classes: int = NUM_ROLES,
    l2_lambda: float = LOGISTIC_L2_LAMBDA,
    grad_tol: float = LOGISTIC_GRAD_TOL,
    max_iter: int = LOGISTIC_MAX_ITER,
    history_size: int = 10,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit exact L2-regularized multinomial logistic regression via two-loop L-BFGS until ||g||_inf <= grad_tol."""
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.int64)
    n, d = X64.shape
    c = int(n_classes)
    if n == 0:
        return np.zeros((d, c), dtype=np.float64), np.zeros(c, dtype=np.float64), 0.0

    # Mean-scaled objective: (1/n) * sum_i CE(x_i W + b, y_i) + 0.5 * (lambda / n) * ||W||_F^2
    # Exact same unique global minimizer as sum_i CE + 0.5 * lambda * ||W||_F^2.
    inv_n = 1.0 / float(n)
    reg = float(l2_lambda) * inv_n

    Y_onehot = np.zeros((n, c), dtype=np.float64)
    Y_onehot[np.arange(n), y64] = 1.0

    w_size = d * c
    theta = np.zeros(w_size + c, dtype=np.float64)

    def _loss_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        W = th[:w_size].reshape(d, c)
        b = th[w_size:]
        logits = X64 @ W + b[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        sum_exp = exp_l.sum(axis=1, keepdims=True)
        probs = exp_l / sum_exp

        # Exact log-sum-exp cross-entropy loss (no exp underflow / 1e-300 clipping)
        log_z = np.log(sum_exp[:, 0])
        loss = -float(np.mean(logits[np.arange(n), y64] - log_z)) + 0.5 * reg * float(np.sum(W * W))

        diff = (probs - Y_onehot) * inv_n
        gW = X64.T @ diff + reg * W
        gb = diff.sum(axis=0)
        g = np.concatenate([gW.ravel(), gb])
        return loss, g

    f_val, g = _loss_and_grad(theta)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for _ in range(max_iter):
        g_inf = float(np.max(np.abs(g)))
        if g_inf <= grad_tol:
            break

        # Two-loop L-BFGS direction
        q = g.copy()
        alphas: list[float] = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_k = rho_k * float(np.dot(s_k, q))
            alphas.append(a_k)
            q -= a_k * y_k

        if s_hist:
            sy = float(np.dot(s_hist[-1], y_hist[-1]))
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = sy / yy if yy > 1e-30 else 1.0
        else:
            gamma = 1.0
        r = gamma * q

        for s_k, y_k, rho_k, a_k in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            beta = rho_k * float(np.dot(y_k, r))
            r += s_k * (a_k - beta)

        direction = -r
        dg = float(np.dot(direction, g))
        if dg >= 0.0:
            # Fallback to steepest descent if numerical curvature degrades
            direction = -g
            dg = float(np.dot(direction, g))
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()

        # Armijo backtracking line search
        step = 1.0
        c1 = 1e-4
        accepted = False
        for _ls in range(40):
            th_new = theta + step * direction
            f_new, g_new = _loss_and_grad(th_new)
            if math.isfinite(f_new) and f_new <= f_val + c1 * step * dg + 1e-13 * max(1.0, abs(f_val)):
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break

        s_vec = th_new - theta
        y_vec = g_new - g
        sy = float(np.dot(s_vec, y_vec))
        if sy > 1e-20:
            if len(s_hist) >= history_size:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / sy)

        theta = th_new
        f_val = f_new
        g = g_new

    W_out = theta[:w_size].reshape(d, c)
    b_out = theta[w_size:]
    return W_out, b_out, float(np.max(np.abs(g)))


def _confusion_metrics(cm: np.ndarray) -> tuple[float, float]:
    """Compute (macro_f1, cohen_kappa) from a weighted C x C confusion matrix."""
    total = float(cm.sum())
    if total <= 0.0:
        return float('nan'), float('nan')
    tp = np.diag(cm)
    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)

    denom = 2.0 * tp + (row_sum - tp) + (col_sum - tp)
    f1s = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)
    active = (row_sum > 0.0) | (col_sum > 0.0)
    macro_f1 = float(f1s[active].mean()) if np.any(active) else 0.0

    po = float(tp.sum()) / total
    pe = float(np.dot(row_sum, col_sum)) / (total * total)
    if abs(1.0 - pe) <= 1e-15:
        kappa = 1.0 if abs(po - 1.0) <= 1e-15 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    return macro_f1, kappa


def _cluster_bootstrap_confusion(
    sorted_docs: list[str],
    doc_cms: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> tuple[dict, dict]:
    """Whole-document cluster bootstrap for macro-F1 and Cohen's kappa from per-doc confusion matrices."""
    n_docs = len(sorted_docs)
    if n_docs == 0:
        empty = {'figure': None, 'ci_lo': None, 'ci_hi': None, 'n_docs': 0, 'valid_draws': 0}
        return dict(empty), dict(empty)

    full_cm = doc_cms.sum(axis=0)
    fig_f1, fig_k = _confusion_metrics(full_cm)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_docs, size=(draws, n_docs))
    f1_vals: list[float] = []
    k_vals: list[float] = []
    for row in idx_mat:
        w = np.bincount(row, minlength=n_docs).astype(np.float64)
        cm_w = np.tensordot(w, doc_cms, axes=(0, 0))
        f1_w, k_w = _confusion_metrics(cm_w)
        if math.isfinite(f1_w):
            f1_vals.append(f1_w)
        if math.isfinite(k_w):
            k_vals.append(k_w)

    def _pack(fig: float, vals: list[float]) -> dict:
        if not vals:
            return {'figure': fig if math.isfinite(fig) else None, 'ci_lo': None, 'ci_hi': None,
                    'n_docs': n_docs, 'valid_draws': 0}
        lo, hi = np.quantile(np.asarray(vals, dtype=np.float64), [0.025, 0.975], method='linear')
        return {'figure': fig, 'ci_lo': float(lo), 'ci_hi': float(hi), 'n_docs': n_docs, 'valid_draws': len(vals)}

    return _pack(fig_f1, f1_vals), _pack(fig_k, k_vals)


def _cluster_bootstrap_confusion_diff(
    sorted_docs: list[str],
    doc_cms_a: np.ndarray,
    doc_cms_b: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> tuple[dict, dict]:
    """Paired whole-document cluster bootstrap for (A - B) macro-F1 and Cohen's kappa."""
    n_docs = len(sorted_docs)
    if n_docs == 0:
        empty = {'delta': None, 'ci_lo': None, 'ci_hi': None, 'n_docs': 0, 'valid_draws': 0}
        return dict(empty), dict(empty)

    f1_a, k_a = _confusion_metrics(doc_cms_a.sum(axis=0))
    f1_b, k_b = _confusion_metrics(doc_cms_b.sum(axis=0))
    d_f1_fig = f1_a - f1_b
    d_k_fig = k_a - k_b

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_docs, size=(draws, n_docs))
    df1_vals: list[float] = []
    dk_vals: list[float] = []
    for row in idx_mat:
        w = np.bincount(row, minlength=n_docs).astype(np.float64)
        f1_aw, k_aw = _confusion_metrics(np.tensordot(w, doc_cms_a, axes=(0, 0)))
        f1_bw, k_bw = _confusion_metrics(np.tensordot(w, doc_cms_b, axes=(0, 0)))
        if math.isfinite(f1_aw) and math.isfinite(f1_bw):
            df1_vals.append(f1_aw - f1_bw)
        if math.isfinite(k_aw) and math.isfinite(k_bw):
            dk_vals.append(k_aw - k_bw)

    def _pack(delta: float, vals: list[float]) -> dict:
        if not vals:
            return {'delta': delta if math.isfinite(delta) else None, 'ci_lo': None, 'ci_hi': None,
                    'n_docs': n_docs, 'valid_draws': 0}
        lo, hi = np.quantile(np.asarray(vals, dtype=np.float64), [0.025, 0.975], method='linear')
        return {'delta': delta, 'ci_lo': float(lo), 'ci_hi': float(hi), 'n_docs': n_docs, 'valid_draws': len(vals)}

    return _pack(d_f1_fig, df1_vals), _pack(d_k_fig, dk_vals)


def evaluate_task1_classification(
    X: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    folds: np.ndarray,
    *,
    n_classes: int = NUM_ROLES,
    l2_lambda: float = LOGISTIC_L2_LAMBDA,
    grad_tol: float = LOGISTIC_GRAD_TOL,
    max_iter: int = LOGISTIC_MAX_ITER,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = TASK1_BOOT_SEED,
) -> dict:
    """Task 1 (G-03.3): OOF L2 multinomial logistic regression -> macro-F1 & Cohen's kappa."""
    arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    f_arr = np.asarray(folds, dtype=np.int64)
    n = arr.shape[0]
    oof_preds = np.full(n, -1, dtype=np.int64)
    max_grad_inf = 0.0

    for k in sorted(int(f) for f in np.unique(f_arr)):
        val_mask = f_arr == k
        tr_mask = ~val_mask
        W, b, g_inf = fit_multinomial_logistic_lbfgs(
            arr[tr_mask], y_arr[tr_mask],
            n_classes=n_classes, l2_lambda=l2_lambda, grad_tol=grad_tol, max_iter=max_iter,
        )
        if not math.isfinite(g_inf) or g_inf > grad_tol:
            raise SystemExit(
                f'refused: Task 1 L-BFGS failed to converge on fold {k} '
                f'(||g||_inf={g_inf:.3e} > grad_tol={grad_tol:.3e})'
            )
        max_grad_inf = max(max_grad_inf, g_inf)
        logits = arr[val_mask] @ W + b[None, :]
        oof_preds[val_mask] = np.argmax(logits, axis=1)

    sorted_docs = sorted(set(docs))
    doc_to_i = {d: i for i, d in enumerate(sorted_docs)}
    doc_cms = np.zeros((len(sorted_docs), n_classes, n_classes), dtype=np.float64)
    for i in range(n):
        doc_cms[doc_to_i[docs[i]], y_arr[i], oof_preds[i]] += 1.0

    macro_f1, cohen_kappa = _cluster_bootstrap_confusion(
        sorted_docs, doc_cms, draws=bootstrap_draws, seed=bootstrap_seed,
    )
    return {
        'n_eval': int(n),
        'n_docs': len(sorted_docs),
        'max_grad_inf': float(max_grad_inf),
        'macro_f1': macro_f1,
        'cohen_kappa': cohen_kappa,
        'doc_cms': doc_cms,
        'oof_preds': oof_preds,
    }


# --- Task 2: Cross-Document Exemplar Retrieval (EX-02) ------------------------------------------------------------

def evaluate_task2_retrieval(
    X: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    *,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = TASK2_BOOT_SEED,
) -> dict:
    """Task 2 (G-03.4 / EX-02): cross-document cosine retrieval strictly excluding same-doc sentences."""
    arr = _l2_normalize_rows(X)
    y_arr = np.asarray(y, dtype=np.int64)
    n = arr.shape[0]
    sorted_docs = sorted(set(docs))
    doc_to_i = {d: i for i, d in enumerate(sorted_docs)}
    doc_ids_arr = np.array([doc_to_i[d] for d in docs], dtype=np.int64)

    sim = arr @ arr.T

    p1_num = {d: 0.0 for d in sorted_docs}
    p5_num = {d: 0.0 for d in sorted_docs}
    mrr_num = {d: 0.0 for d in sorted_docs}
    den = {d: 0.0 for d in sorted_docs}
    same_doc_hits = 0

    for i in range(n):
        d_i = doc_ids_arr[i]
        d_name = docs[i]
        cand_mask = doc_ids_arr != d_i
        cand_idxs = np.flatnonzero(cand_mask)
        if cand_idxs.size == 0:
            continue
        scores = sim[i, cand_idxs]
        order = np.argsort(-scores, kind='mergesort')
        ranked_cands = cand_idxs[order]

        # Defensive invariant check: zero same-doc hits
        if np.any(doc_ids_arr[ranked_cands[:5]] == d_i):
            same_doc_hits += int(np.sum(doc_ids_arr[ranked_cands[:5]] == d_i))

        q_role = y_arr[i]
        matches = (y_arr[ranked_cands] == q_role)
        p1 = 1.0 if bool(matches[0]) else 0.0
        k5 = min(5, int(matches.size))
        p5 = float(np.sum(matches[:k5])) / float(k5)
        hit_pos = np.flatnonzero(matches)
        mrr = (1.0 / float(hit_pos[0] + 1)) if hit_pos.size > 0 else 0.0

        p1_num[d_name] += p1
        p5_num[d_name] += p5
        mrr_num[d_name] += mrr
        den[d_name] += 1.0

    return {
        'n_queries': int(sum(den.values())),
        'n_docs': len(sorted_docs),
        'same_doc_hits': int(same_doc_hits),
        'p_at_1': pd._cluster_bootstrap_ratio(sorted_docs, p1_num, den, draws=bootstrap_draws, seed=bootstrap_seed),
        'p_at_5': pd._cluster_bootstrap_ratio(sorted_docs, p5_num, den, draws=bootstrap_draws, seed=bootstrap_seed),
        'mrr': pd._cluster_bootstrap_ratio(sorted_docs, mrr_num, den, draws=bootstrap_draws, seed=bootstrap_seed),
        '_doc_stats': {'p1_num': p1_num, 'p5_num': p5_num, 'mrr_num': mrr_num, 'den': den},
    }


# --- Task 3: MV-86 / G-05 Cross-Paragraph Placement ---------------------------------------------------------------

def evaluate_task3_placement(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    all_docs: list[str],
    vecs: dict[int, np.ndarray],
    *,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    boot_seed: int = TASK3_BOOT_SEED,
    intruder_seed: int = TASK3_INTRUDER_SEED,
    intruder_boot_seed: int = TASK3_INTRUDER_BOOT_SEED,
) -> dict:
    """Task 3 (MV-86 / G-05): exact deterministic Task A (home_pair_acc) & size-matched Task B (intruder_auc)."""
    sorted_docs = sorted(all_docs)

    # Task A: Home-paragraph ranking
    pair_num = {d: 0.0 for d in sorted_docs}
    pair_den = {d: 0.0 for d in sorted_docs}
    top1_num = {d: 0.0 for d in sorted_docs}
    top1_den = {d: 0.0 for d in sorted_docs}

    n_elig_paras = 0
    n_elig_sents = 0

    for (doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        n_elig_paras += len(para_ids)
        vec_stats: dict[int, tuple[np.ndarray, int]] = {}
        for p_id in para_ids:
            recs_p = paras[p_id]
            n_elig_sents += len(recs_p)
            v_sum = None
            for r in recs_p:
                v = vecs[r['sent_idx']]
                v_sum = v.copy() if v_sum is None else (v_sum + v)
            vec_stats[p_id] = (v_sum, len(recs_p))

        for p_home in para_ids:
            vh_sum, n_home = vec_stats[p_home]
            other_ids = [p_id for p_id in para_ids if p_id != p_home]
            for r in paras[p_home]:
                v_s = vecs[r['sent_idx']]
                h_sc = pr.score_bge_loo(v_s, vh_sum - v_s, n_home - 1, norm_atol=NORM_ATOL)
                o_scs = [
                    pr.score_bge_loo(v_s, vec_stats[p_o][0], vec_stats[p_o][1], norm_atol=NORM_ATOL)
                    for p_o in other_ids
                ]
                for os_val in o_scs:
                    diff = h_sc - os_val
                    if diff > TIE_ATOL:
                        pair_num[doc] += 1.0
                    elif abs(diff) <= TIE_ATOL:
                        pair_num[doc] += 0.5
                    pair_den[doc] += 1.0

                max_other = max(o_scs)
                if h_sc >= max_other - TIE_ATOL:
                    n_ties = sum(1 for os_val in o_scs if abs(h_sc - os_val) <= TIE_ATOL)
                    top1_num[doc] += 1.0 / (1.0 + n_ties)
                top1_den[doc] += 1.0

    # Task B: Planted cross-paragraph intruder detection (size-matched)
    rng = np.random.default_rng(intruder_seed)
    auc_num = {d: 0.0 for d in sorted_docs}
    auc_den = {d: 0.0 for d in sorted_docs}
    b_top1_num = {d: 0.0 for d in sorted_docs}
    b_top1_den = {d: 0.0 for d in sorted_docs}

    for (doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        p_src = para_ids[int(rng.integers(0, len(para_ids)))]
        src_recs = paras[p_src]
        intruder = src_recs[int(rng.integers(0, len(src_recs)))]
        dest_cands = [p_id for p_id in para_ids if p_id != p_src]
        p_dest = dest_cands[int(rng.integers(0, len(dest_cands)))]

        perturbed = [*paras[p_dest], intruder]
        n_pert = len(perturbed)
        v_tot = None
        for u in perturbed:
            v = vecs[u['sent_idx']]
            v_tot = v.copy() if v_tot is None else (v_tot + v)

        sc_vals = [
            pr.score_bge_loo(vecs[u['sent_idx']], v_tot - vecs[u['sent_idx']], n_pert - 1, norm_atol=NORM_ATOL)
            for u in perturbed
        ]
        intr_score = sc_vals[-1]
        native_scores = sc_vals[:-1]
        wins = 0.0
        for ns in native_scores:
            diff = ns - intr_score
            if diff > TIE_ATOL:
                wins += 1.0
            elif abs(diff) <= TIE_ATOL:
                wins += 0.5
        auc_num[doc] += wins / float(len(native_scores))
        auc_den[doc] += 1.0

        min_native = min(native_scores)
        if intr_score <= min_native + TIE_ATOL:
            n_ties = sum(1 for ns in native_scores if abs(ns - intr_score) <= TIE_ATOL)
            b_top1_num[doc] += 1.0 / (1.0 + n_ties)
        b_top1_den[doc] += 1.0

    return {
        'counts': {
            'docs': len(sorted_docs),
            'eligible_sections': len(eligible_sections),
            'eligible_paragraphs': n_elig_paras,
            'eligible_sentences': n_elig_sents,
        },
        'home_pair_acc': pd._cluster_bootstrap_ratio(
            sorted_docs, pair_num, pair_den, draws=bootstrap_draws, seed=boot_seed,
        ),
        'home_top1_acc': pd._cluster_bootstrap_ratio(
            sorted_docs, top1_num, top1_den, draws=bootstrap_draws, seed=boot_seed,
        ),
        'intruder_auc': pd._cluster_bootstrap_ratio(
            sorted_docs, auc_num, auc_den, draws=bootstrap_draws, seed=intruder_boot_seed,
        ),
        'intruder_top1': pd._cluster_bootstrap_ratio(
            sorted_docs, b_top1_num, b_top1_den, draws=bootstrap_draws, seed=intruder_boot_seed,
        ),
        '_doc_stats': {
            'pair_num': pair_num,
            'pair_den': pair_den,
            'auc_num': auc_num,
            'auc_den': auc_den,
        },
    }


# --- Task 4: Strictly OOF PCA Truncation & Latency Formula --------------------------------------------------------

def project_oof_pca(
    X: np.ndarray,
    folds: np.ndarray,
    target_dim: int | str,
    *,
    norm_atol: float = NORM_ATOL,
    return_transforms: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Strictly OOF PCA projection to target_dim (fit on fold != k, applied to fold k, L2-normalized)."""
    arr = np.asarray(X, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    n, d = arr.shape
    if target_dim == 'full' or int(target_dim) >= d:
        normed = _l2_normalize_rows(arr, norm_atol=norm_atol)
        if return_transforms:
            eye = np.eye(d, dtype=np.float64)
            zeros = np.zeros(d, dtype=np.float64)
            return normed, {int(k): (zeros, eye) for k in sorted(int(f) for f in np.unique(f_arr))}
        return normed

    tdim = int(target_dim)
    if tdim <= 0:
        raise ValueError(f'target_dim must be positive, got {target_dim!r}')

    out = np.zeros((n, tdim), dtype=np.float64)
    transforms: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in sorted(int(f) for f in np.unique(f_arr)):
        val_mask = f_arr == k
        X_tr = arr[~val_mask]
        mu_k = X_tr.mean(axis=0)
        Xc = X_tr - mu_k
        denom = float(max(1, Xc.shape[0] - 1))
        cov_k = (Xc.T @ Xc) / denom
        cov_k = 0.5 * (cov_k + cov_k.T)
        evals, evecs = np.linalg.eigh(cov_k)
        # Top tdim eigenvectors in descending eigenvalue order
        order = np.argsort(evals)[::-1][:tdim]
        V_k = evecs[:, order]
        transforms[k] = (mu_k, V_k)
        Z_val = (arr[val_mask] - mu_k) @ V_k
        out[val_mask] = _l2_normalize_rows(Z_val, norm_atol=norm_atol)

    if return_transforms:
        return out, transforms
    return out


def latency_seconds_per_1k_words(elapsed_seconds: float, total_words: int) -> float:
    """Compute latency in seconds per 1,000 words."""
    if total_words <= 0 or not _is_finite_num(elapsed_seconds) or float(elapsed_seconds) < 0.0:
        return float('nan')
    return float(elapsed_seconds) / (float(total_words) / 1000.0)


# --- Exhaustive Pre-Registered Verdicts (5 axes) ------------------------------------------------------------------

def evaluate_verdicts(
    *,
    late_delta_cls_f1_ci_lo: float | None,
    late_delta_cls_f1_ci_hi: float | None,
    late_delta_ret_p5_ci_lo: float | None,
    late_delta_ret_p5_ci_hi: float | None,
    white_delta_ret_p5_ci_lo: float | None,
    white_delta_ret_p5_ci_hi: float | None,
    white_delta_place_acc_ci_lo: float | None,
    white_delta_place_acc_ci_hi: float | None,
    oof_delta_ret_p5_ci_lo: float | None,
    oof_delta_ret_mrr_ci_lo: float | None,
    place_best_delta_acc_ci_lo: float | None,
    winner_cold_s_per_1k_words: float | None,
) -> dict[str, str]:
    """Apply all 5 exhaustive pre-registered MV-92 verdicts."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _lt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) < bar

    # 1. late_chunking_verdict
    if _gt(late_delta_cls_f1_ci_lo, 0.0) and _gt(late_delta_ret_p5_ci_lo, 0.0):
        late_v = 'late_chunking_beats_independent'
    elif _lt(late_delta_cls_f1_ci_hi, 0.0) or _lt(late_delta_ret_p5_ci_hi, 0.0):
        late_v = 'late_chunking_hurts_vs_independent'
    else:
        late_v = 'late_chunking_mixed_or_marginal'

    # 2. whitening_verdict
    if _gt(white_delta_ret_p5_ci_lo, 0.0) and _ge(white_delta_place_acc_ci_lo, -0.01):
        white_v = 'whitening_helps_broadly'
    elif _lt(white_delta_ret_p5_ci_hi, 0.0) and _lt(white_delta_place_acc_ci_hi, 0.0):
        white_v = 'whitening_hurts'
    else:
        white_v = 'whitening_mixed_or_marginal'

    # 3. oof_representation_retrieval_verdict
    if _gt(oof_delta_ret_p5_ci_lo, 0.0) and _gt(oof_delta_ret_mrr_ci_lo, 0.0):
        oof_v = 'mv84_oof_beats_frozen_for_exemplars'
    else:
        oof_v = 'frozen_bge_matches_or_beats_mv84_oof'

    # 4. placement_embedding_verdict
    if _gt(place_best_delta_acc_ci_lo, 0.0):
        place_v = 'new_arm_beats_bge_m3_indep_on_placement'
    else:
        place_v = 'bge_m3_indep_remains_best_on_placement'

    # 5. latency_bar_verdict
    if _lt(winner_cold_s_per_1k_words, LATENCY_COLD_BAR_S_PER_1K):
        lat_v = 'winning_arm_clears_2s_cold_bar'
    else:
        lat_v = 'winning_arm_exceeds_2s_cold_bar'

    return {
        'late_chunking_verdict': late_v,
        'whitening_verdict': white_v,
        'oof_representation_retrieval_verdict': oof_v,
        'placement_embedding_verdict': place_v,
        'latency_bar_verdict': lat_v,
    }


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label/vector reads, ZERO np.load, ZERO torch) ------------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    bge_dir: Path = BGE_M3_DIR,
    bge_st_dir: Path = BGE_M3_ST_DIR,
    minilm_dir: Path = MINILM_DIR,
    mb_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all pinned local model files, MV-84 checkpoints, v3 vectors, zero MV-33 overlap, and exact bijection."""
    mv84_dir = Path(mv84_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)
    bge_dir = Path(bge_dir)
    bge_st_dir = Path(bge_st_dir)
    minilm_dir = Path(minilm_dir)
    mb_dir = Path(mb_dir)

    exp = expected_sha256 or {}
    mv84_rel_files = tuple(MV84_SHA256.keys())
    upstream_sha256 = {
        'mv84': pd._verify_file_hashes(mv84_dir, mv84_rel_files, exp.get('mv84'), 'mv84'),
        'v3_units': pd._verify_file_hashes(units_path.parent, (units_path.name,), exp.get('v3_units'), 'v3_units'),
        'v3_vectors': pd._verify_file_hashes(vectors_dir, tuple(V3_VECTORS_SHA256), exp.get('v3_vectors'), 'v3_vectors'),
        'bge_m3': pd._verify_file_hashes(bge_dir, BGE_M3_FILES, exp.get('bge_m3'), 'bge_m3'),
        'bge_m3_safetensors': pd._verify_file_hashes(
            bge_st_dir, BGE_M3_ST_FILES, exp.get('bge_m3_safetensors'), 'bge_m3_safetensors',
        ),
        'minilm': pd._verify_file_hashes(minilm_dir, MINILM_FILES, exp.get('minilm'), 'minilm'),
        'modernbert_large': pd._verify_file_hashes(
            mb_dir, MODERNBERT_LARGE_FILES, exp.get('modernbert_large'), 'modernbert_large',
        ),
    }

    # Verify MV-84 plan.json metadata links (ZERO label reads, ZERO np.load)
    plan84 = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    roles = pd._extract_role_classes(plan84, 'mv84')
    marks = pd._extract_mark_names(plan84, 'mv84')
    if plan84.get('folds') != N_FOLDS:
        raise SystemExit(f'refused: mv84/plan.json folds must be {N_FOLDS}')
    fsha = plan84.get('files_sha256') or {}
    if fsha.get('table') != upstream_sha256['mv84']['table_compat.jsonl']:
        raise SystemExit('refused: mv84/plan.json table sha256 mismatch')
    if fsha.get('sections') != upstream_sha256['mv84']['sections_compat.jsonl']:
        raise SystemExit('refused: mv84/plan.json sections sha256 mismatch')
    if fsha.get('config') != upstream_sha256['mv84']['config.json']:
        raise SystemExit('refused: mv84/plan.json config sha256 mismatch')

    # Verify vectors-sentence.json metadata (ZERO np.load)
    vec_meta = mtm._load_json(vectors_dir / 'vectors-sentence.json', 'v3_vectors/vectors-sentence.json')
    if vec_meta.get('units_sha256') != upstream_sha256['v3_units'][units_path.name]:
        raise SystemExit('refused: vectors-sentence.json units_sha256 mismatch')
    if vec_meta.get('vectors_sha256') != upstream_sha256['v3_vectors']['vectors-sentence.npy']:
        raise SystemExit('refused: vectors-sentence.json vectors_sha256 mismatch')
    done_rows = vec_meta.get('done')
    if not mtm._is_int(done_rows) or done_rows <= 0:
        raise SystemExit(f'refused: vectors-sentence.json invalid done count ({done_rows!r})')
    if expected_sha256 == DEFAULT_EXPECTED_SHA256 and done_rows != EXPECTED_V3_UNITS_ROWS:
        raise SystemExit(f'refused: vectors-sentence.json done={done_rows} != expected {EXPECTED_V3_UNITS_ROWS}')

    # Structural section & table alignment ONLY (NEVER reads role/marks/labels)
    sec_para_lens, _ = pd._read_structural_sections(mv84_dir / 'sections_compat.jsonl', 'mv84/sections_compat.jsonl')
    tbl = pd._read_structural_table(mv84_dir / 'table_compat.jsonl', 'mv84/table_compat.jsonl', 'fold', sec_para_lens)

    # Verify 0 doc overlap with MV-33 on disk if present
    mv33_docs_checked = 0
    mv33_docs_overlap = 0
    if mv33_dir is not None and Path(mv33_dir).is_dir():
        mv33_docs = d112p3._collect_mv33_docs(mv33_dir)
        mv33_docs_checked = len(mv33_docs)
        mv33_docs_overlap = len(set(tbl['fold_of_doc']) & mv33_docs)
        if mv33_docs_overlap != 0:
            raise SystemExit(f'refused: MV-84 overlaps {mv33_docs_overlap} MV-33 document(s)')

    # Verify exact 1-to-1 bijection from mv84/sections_compat.jsonl to units-sentence.jsonl (zero vector reads)
    key_to_rows, _doc_to_rows, n_units_rows = pr._index_v3_units(units_path)
    if n_units_rows != done_rows:
        raise SystemExit(
            f'refused: units-sentence.jsonl row count ({n_units_rows}) != vectors-sentence.json done ({done_rows})'
        )
    _, mv84_matched = pr._match_sections_to_units(
        mv84_dir / 'sections_compat.jsonl', key_to_rows, 'mv84/sections_compat.jsonl',
    )

    structural_counts = {
        'mv84': tbl['counts'],
        'bijection': {
            'v3_units_rows': n_units_rows,
            'vectors_meta_done': int(done_rows),
            'mv84_context_sentences_matched': mv84_matched,
            'mv84_misses': 0,
            'mv84_duplicates': 0,
            'bijection_exact_1_to_1': True,
        },
        'mv33_docs_checked': mv33_docs_checked,
        'mv33_docs_overlap': mv33_docs_overlap,
        'document_fold_leakage': 0,
        'mv84_checkpoints_pinned': len(MV84_SEEDS) * N_FOLDS,
    }

    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': roles,
        'mark_names': marks,
        'structural_counts': structural_counts,
    }


def freeze(
    mv84_dir: Path = MV84_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    bge_dir: Path = BGE_M3_DIR,
    bge_st_dir: Path = BGE_M3_ST_DIR,
    minilm_dir: Path = MINILM_DIR,
    mb_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Execute MV-92 Step 1 freeze (pure CPU, ZERO label/vector reads, ZERO np.load, ZERO torch, strictly 1 file)."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json already exists')

    verified = verify_inputs(
        mv84_dir=mv84_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        bge_dir=bge_dir,
        bge_st_dir=bge_st_dir,
        minilm_dir=minilm_dir,
        mb_dir=mb_dir,
        mv33_dir=mv33_dir,
        expected_sha256=expected_sha256,
    )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    code_sha = _code_hashes()
    seeds = _seeds_dict()
    step2_cmds = _step2_commands(out, record_path)

    freeze_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g03_pass': True,
        'not_mv46_final_scheme': True,
        'offline_only_i9': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'gpu_runs': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'arms': list(ARMS),
        'normalizations': list(NORMALIZATIONS),
        'truncated_dims': list(TRUNCATED_DIMS),
        'max_tokens': MAX_TOKENS,
        'zca_eps': ZCA_EPS,
        'logistic_l2_lambda': LOGISTIC_L2_LAMBDA,
        'logistic_grad_tol': LOGISTIC_GRAD_TOL,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'latency_cold_bar_s_per_1k_words': LATENCY_COLD_BAR_S_PER_1K,
        'seeds': seeds,
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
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
            'not_mv46_final_scheme': True,
            'offline_only_i9': True,
            'status': (
                'Step 1 review-gated D-034 freeze (D-110, D-112, D-115, D-039, D-102, I9). '
                'Strictly LLM-built provisional D-112 G-03 (G-03.2-G-03.5) late-chunking, '
                'per-level whitening & MV-84 OOF representation embedding benchmark across all 24 '
                'non-MV-33 discovery docs (6,037 zero-overlap eval sents / 327 unique sections / '
                '5 verbatim folds, 100% locally cached offline models). Strict Step-1 blindness: '
                'zero real-data vector/label/prediction reads, zero np.load calls, zero torch imports, '
                'zero GPU runs, zero LLM requests, $0.00 USD. NOT a G-03 pass, NOT MV-46 final scheme, '
                'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'vectors_npy_loaded': False,
            'labels_inspected': False,
            'gpu_runs': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'arms': list(ARMS),
            'normalizations': list(NORMALIZATIONS),
            'truncated_dims': list(TRUNCATED_DIMS),
            'max_tokens': MAX_TOKENS,
            'zca_eps': ZCA_EPS,
            'logistic_l2_lambda': LOGISTIC_L2_LAMBDA,
            'logistic_grad_tol': LOGISTIC_GRAD_TOL,
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'latency_cold_bar_s_per_1k_words': LATENCY_COLD_BAR_S_PER_1K,
            'seeds': seeds,
            'role_classes': verified['role_classes'],
            'mark_names': verified['mark_names'],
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
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'gpu_runs': 0,
        'cloud_spend_usd': 0.0,
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'structural_counts': verified['structural_counts'],
    }


def verify_freeze(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    bge_dir: Path = BGE_M3_DIR,
    bge_st_dir: Path = BGE_M3_ST_DIR,
    minilm_dir: Path = MINILM_DIR,
    mb_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-92 Step 1 freeze (ZERO label/vector reads, ZERO np.load, ZERO torch)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv92/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    if frz.get('step2_run') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record step2_run=false')
    if (
        frz.get('vectors_npy_loaded') is not False
        or frz.get('labels_inspected') is not False
        or frz.get('gpu_runs') != 0
    ):
        raise SystemExit(
            'refused: Step 1 freeze.json must record vectors_npy_loaded=false, labels_inspected=false, gpu_runs=0'
        )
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
    req_groups = {
        'mv84', 'v3_units', 'v3_vectors', 'bge_m3', 'bge_m3_safetensors', 'minilm', 'modernbert_large',
    }
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        bge_dir=bge_dir,
        bge_st_dir=bge_st_dir,
        minilm_dir=minilm_dir,
        mb_dir=mb_dir,
        mv33_dir=mv33_dir,
        expected_sha256=check_expected,
    )
    if verified['upstream_sha256'] != pinned_upstream:
        raise SystemExit('refused: upstream_sha256 drifted from freeze.json')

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
            'provisional_rehearsal', 'not_g03_pass', 'not_mv46_final_scheme', 'offline_only_i9',
            'step2_run', 'vectors_npy_loaded', 'labels_inspected', 'gpu_runs', 'requests_sent', 'cloud_spend_usd',
            'arms', 'normalizations', 'truncated_dims', 'max_tokens', 'zca_eps',
            'logistic_l2_lambda', 'logistic_grad_tol', 'bootstrap_draws', 'latency_cold_bar_s_per_1k_words',
            'seeds', 'role_classes', 'mark_names', 'structural_counts',
            'verdict_rules', 'step2_preconditions', 'step2_commands',
        )
        for key in shared_spec_keys:
            if rec.get(key) != frz.get(key):
                raise SystemExit(f'refused: preregistration {key} mismatch vs freeze.json')
        # Strict byte-level canonical check against trailing/extra tampering
        expected_bytes = (json.dumps(rec, indent=2) + '\n').encode('utf-8')
        if rp.read_bytes() != expected_bytes:
            raise SystemExit('refused: preregistration record bytes mutated')
        record_sha = mtm._sha256_file(rp)

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'code_sha256': cur_code,
        'files': present,
    }


# --- Step 2: Data loading helpers (ONLY invoked in embed / evaluate, NEVER in Step 1) ----------------------------

def _load_mv84_corpus_index(mv84_dir: Path, roles: list[str]) -> dict:
    """Load ordered MV-84 sections & eval table rows (ONLY called in Step 2 embed/evaluate)."""
    role_to_idx = {r: i for i, r in enumerate(roles)}
    sections: list[dict] = []
    sec_by_key: dict[tuple[str, str], dict] = {}
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            key = (obj['doc'], obj['section'])
            sents: list[str] = []
            sent_to_para: list[int] = []
            for p_i, para in enumerate(obj['paragraphs']):
                for text in para['frame']:
                    sents.append(text)
                    sent_to_para.append(p_i)
            entry = {
                'doc': obj['doc'],
                'section': obj['section'],
                'paragraphs': obj['paragraphs'],
                'sentences': sents,
                'sent_to_para': sent_to_para,
            }
            sections.append(entry)
            sec_by_key[key] = entry

    eval_rows: list[dict] = []
    fold_of_doc: dict[str, int] = {}
    with (mv84_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = obj['doc']
            sec = obj['section']
            sent_i = int(obj['sentence'])
            fold = int(obj['fold'])
            fold_of_doc[doc] = fold

            # Extract agreed role (supports both MV-84 dict format {'A','B','soft'} and synthetic str format)
            role_cell = obj.get('role')
            agreed_idx: int | None = None
            if isinstance(role_cell, dict):
                ra, rb = role_cell.get('A'), role_cell.get('B')
                if ra is not None and ra == rb and ra in role_to_idx:
                    agreed_idx = role_to_idx[ra]
            elif isinstance(obj.get('agreed_role'), str) and obj['agreed_role'] in role_to_idx:
                agreed_idx = role_to_idx[obj['agreed_role']]

            sec_entry = sec_by_key[(doc, sec)]
            eval_rows.append({
                'sent_idx': len(eval_rows),
                'doc': doc,
                'section': sec,
                'sentence': sent_i,
                'para': sec_entry['sent_to_para'][sent_i],
                'fold': fold,
                'text': sec_entry['sentences'][sent_i],
                'agreed_role_idx': agreed_idx,
            })

    key_to_eval_idx = {
        (r['doc'], r['section'], r['sentence']): r['sent_idx']
        for r in eval_rows
    }
    total_words = sum(len(s.split()) for sec in sections for s in sec['sentences'])
    return {
        'sections': sections,
        'sec_by_key': sec_by_key,
        'eval_rows': eval_rows,
        'key_to_eval_idx': key_to_eval_idx,
        'fold_of_doc': fold_of_doc,
        'total_words': total_words,
    }


def _extract_bge_m3_indep(corpus: dict, units_path: Path, vectors_dir: Path) -> np.ndarray:
    """Memory-map v3-vectors and gather 6,037 eval sentence vectors in exact eval_rows order."""
    key_to_rows, _, _ = pr._index_v3_units(units_path)
    mmap = np.load(vectors_dir / 'vectors-sentence.npy', mmap_mode='r')
    dim = int(mmap.shape[1])
    out = np.zeros((len(corpus['eval_rows']), dim), dtype=np.float32)
    for r in corpus['eval_rows']:
        matches = key_to_rows.get((r['doc'], membership.norm(r['text'])), [])
        if len(matches) != 1:
            raise SystemExit(f'refused: bijection mismatch for eval sentence {r["sent_idx"]}')
        out[r['sent_idx']] = np.asarray(mmap[matches[0]], dtype=np.float32)
    del mmap
    return out


# --- Step 2 GPU embed (lazy-imports torch/transformers ONLY here; NEVER called in Step 1) ------------------------

def _enforce_offline_hf_env() -> None:
    """Enforce invariant I9 offline HF/transformers env and disable hub kernelize (transformers 5.x bug)."""
    os.environ.update(
        HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
        USE_HUB_KERNELS='NO',
    )


def _validate_loaded_hf_model(model: object, loading_info: dict, arm_name: str) -> None:
    """Fail closed if local HF weights have missing/mismatched keys or enabled hub kernels."""
    if not isinstance(loading_info, dict):
        raise SystemExit(f'refused: {arm_name} AutoModel.from_pretrained did not return loading_info dict')
    if loading_info.get('missing_keys') or loading_info.get('mismatched_keys'):
        raise SystemExit(
            f'refused: {arm_name} local HF weights incomplete '
            f'(missing={len(loading_info.get("missing_keys") or [])}, '
            f'mismatched={len(loading_info.get("mismatched_keys") or [])})'
        )
    if getattr(model, 'use_kernels', False):
        raise SystemExit(f'refused: {arm_name} HF transformers attempted to use external kernels')


def _embed_bge_m3_late(corpus: dict, bge_dir: Path, device: str) -> tuple[np.ndarray, dict]:
    _enforce_offline_hf_env()
    import torch
    from transformers import AutoModel, AutoTokenizer

    is_cuda = device.startswith('cuda')
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_cold0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(bge_dir), local_files_only=True, use_fast=True)
    model, loading_info = AutoModel.from_pretrained(
        str(bge_dir),
        local_files_only=True,
        use_safetensors=False,
        use_kernels=False,
        output_loading_info=True,
    )
    _validate_loaded_hf_model(model, loading_info, 'bge_m3_late')
    model = model.to(device)
    model.eval()
    if is_cuda:
        torch.cuda.synchronize(device)
    model_load_s = time.perf_counter() - t_cold0

    def _run_pass() -> np.ndarray:
        n_eval = len(corpus['eval_rows'])
        hidden_dim = int(model.config.hidden_size)
        vecs = np.zeros((n_eval, hidden_dim), dtype=np.float32)
        seen_counts = np.zeros(n_eval, dtype=np.int64)
        key_to_eval = corpus['key_to_eval_idx']

        with torch.inference_mode():
            for sec in corpus['sections']:
                paras = [p['frame'] for p in sec['paragraphs'] if p['frame']]
                # Split paragraphs into windows <= MAX_TOKENS using token counts
                sizes = [
                    (len(p), sum(len(tokenizer.encode(s, add_special_tokens=False)) + 1 for s in p))
                    for p in paras
                ]
                sent_offset = 0
                for a, b in mtm._parts(sizes, MAX_TOKENS - 4):
                    win_sents = [s for p in paras[a:b] for s in p]
                    joined, spans = build_section_text_and_spans(win_sents, sep=' ')
                    enc = tokenizer(
                        joined,
                        return_offsets_mapping=True,
                        truncation=True,
                        max_length=MAX_TOKENS,
                        return_tensors='pt',
                    )
                    offsets = [(int(x[0]), int(x[1])) for x in enc['offset_mapping'][0].tolist()]
                    input_ids = enc['input_ids'].to(device)
                    attention_mask = enc['attention_mask'].to(device)
                    cast_ctx = (
                        torch.autocast('cuda', dtype=torch.bfloat16)
                        if is_cuda else torch.autocast('cpu', enabled=False)
                    )
                    with cast_ctx:
                        hs = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[0]
                    pooled = pool_late_chunked_spans(hs.float().cpu().numpy(), offsets, spans)
                    for local_i in range(len(win_sents)):
                        ev_i = key_to_eval.get((sec['doc'], sec['section'], sent_offset + local_i))
                        if ev_i is not None:
                            vecs[ev_i] = pooled[local_i].astype(np.float32)
                            seen_counts[ev_i] += 1
                    sent_offset += len(win_sents)
        if not np.all(seen_counts == 1):
            raise SystemExit(
                f'refused: bge_m3_late seen_counts mismatch '
                f'(min={int(seen_counts.min())}, max={int(seen_counts.max())})'
            )
        if not np.all(np.isfinite(vecs)):
            raise SystemExit('refused: bge_m3_late produced non-finite vectors')
        return vecs

    vecs = _run_pass()
    if is_cuda:
        torch.cuda.synchronize(device)
    cold_s = time.perf_counter() - t_cold0

    t_warm0 = time.perf_counter()
    _ = _run_pass()
    if is_cuda:
        torch.cuda.synchronize(device)
    warm_s = time.perf_counter() - t_warm0

    peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if is_cuda else 0.0
    del model, tokenizer
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    timing = {
        'model_load_seconds': round(model_load_s, 4),
        'cold_seconds': round(cold_s, 4),
        'warm_seconds': round(warm_s, 4),
        'total_words': int(corpus['total_words']),
        'cold_s_per_1k_words': round(latency_seconds_per_1k_words(cold_s, corpus['total_words']), 4),
        'cold_s_per_1k_words_basis': 'full_corpus_amortized_cold',
        'warm_s_per_1k_words': round(latency_seconds_per_1k_words(warm_s, corpus['total_words']), 4),
        'peak_vram_mb': round(float(peak_mb), 2),
    }
    return vecs, timing


def _embed_minilm_indep(corpus: dict, minilm_dir: Path, device: str) -> tuple[np.ndarray, dict]:
    _enforce_offline_hf_env()
    import torch
    from transformers import AutoModel, AutoTokenizer

    is_cuda = device.startswith('cuda')
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_cold0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(minilm_dir), local_files_only=True, use_fast=True)
    model, loading_info = AutoModel.from_pretrained(
        str(minilm_dir),
        local_files_only=True,
        use_kernels=False,
        output_loading_info=True,
    )
    _validate_loaded_hf_model(model, loading_info, 'minilm_indep')
    model = model.to(device)
    model.eval()
    if is_cuda:
        torch.cuda.synchronize(device)
    model_load_s = time.perf_counter() - t_cold0

    texts = [r['text'] for r in corpus['eval_rows']]
    eval_words = sum(len(t.split()) for t in texts)

    def _run_pass() -> np.ndarray:
        n_eval = len(texts)
        hidden_dim = int(model.config.hidden_size)
        vecs = np.zeros((n_eval, hidden_dim), dtype=np.float32)
        seen_counts = np.zeros(n_eval, dtype=np.int64)
        with torch.inference_mode():
            for start in range(0, n_eval, MINILM_BATCH_SENTS):
                end = min(n_eval, start + MINILM_BATCH_SENTS)
                batch = texts[start:end]
                enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt')
                input_ids = enc['input_ids'].to(device)
                attention_mask = enc['attention_mask'].to(device)
                cast_ctx = (
                    torch.autocast('cuda', dtype=torch.bfloat16)
                    if is_cuda else torch.autocast('cpu', enabled=False)
                )
                with cast_ctx:
                    hs = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hs.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                vecs[start:end] = _l2_normalize_rows(pooled.cpu().numpy()).astype(np.float32)
                seen_counts[start:end] += 1
        if not np.all(seen_counts == 1):
            raise SystemExit(
                f'refused: minilm_indep seen_counts mismatch '
                f'(min={int(seen_counts.min())}, max={int(seen_counts.max())})'
            )
        if not np.all(np.isfinite(vecs)):
            raise SystemExit('refused: minilm_indep produced non-finite vectors')
        return vecs

    vecs = _run_pass()
    if is_cuda:
        torch.cuda.synchronize(device)
    cold_s = time.perf_counter() - t_cold0

    t_warm0 = time.perf_counter()
    _ = _run_pass()
    if is_cuda:
        torch.cuda.synchronize(device)
    warm_s = time.perf_counter() - t_warm0

    peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if is_cuda else 0.0
    del model, tokenizer
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    timing = {
        'model_load_seconds': round(model_load_s, 4),
        'cold_seconds': round(cold_s, 4),
        'warm_seconds': round(warm_s, 4),
        'total_words': int(eval_words),
        'cold_s_per_1k_words': round(latency_seconds_per_1k_words(cold_s, eval_words), 4),
        'cold_s_per_1k_words_basis': 'full_corpus_amortized_cold',
        'warm_s_per_1k_words': round(latency_seconds_per_1k_words(warm_s, eval_words), 4),
        'peak_vram_mb': round(float(peak_mb), 2),
    }
    return vecs, timing


def _embed_modernbert_large_late(corpus: dict, mb_dir: Path, device: str) -> tuple[np.ndarray, dict]:
    _enforce_offline_hf_env()
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModel

    is_cuda = device.startswith('cuda')
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_cold0 = time.perf_counter()
    hf_tok = Tokenizer.from_file(str(mb_dir / 'tokenizer.json'))
    model, loading_info = AutoModel.from_pretrained(
        str(mb_dir),
        local_files_only=True,
        attn_implementation='sdpa',
        use_kernels=False,
        output_loading_info=True,
    )
    _validate_loaded_hf_model(model, loading_info, 'modernbert_large_late')
    model = model.to(device)
    model.eval()
    if is_cuda:
        torch.cuda.synchronize(device)
    model_load_s = time.perf_counter() - t_cold0

    enc_cfg = {'kind': 'hf', 'model_dir': str(mb_dir)}
    inp_cfg = {'max_tokens': MAX_TOKENS, 'include_heading_and_para_marks': False}

    def _run_pass() -> np.ndarray:
        n_eval = len(corpus['eval_rows'])
        hidden_dim = int(model.config.hidden_size)
        vecs = np.zeros((n_eval, hidden_dim), dtype=np.float32)
        seen_counts = np.zeros(n_eval, dtype=np.int64)
        key_to_eval = corpus['key_to_eval_idx']

        with torch.inference_mode():
            for sec in corpus['sections']:
                units = mtm.tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer=hf_tok)
                for u in units:
                    ids = torch.tensor(u['ids'], dtype=torch.long, device=device)
                    marks = u['marks']
                    span_start, _ = u['local_span']
                    cast_ctx = (
                        torch.autocast('cuda', dtype=torch.bfloat16)
                        if is_cuda else torch.autocast('cpu', enabled=False)
                    )
                    with cast_ctx:
                        hs = model(input_ids=ids[None]).last_hidden_state[0].float().cpu().numpy()
                    # Sentence token span is (prev_mark + 1 .. mark) excluding SEP (fallback to mark if empty)
                    prev = 1
                    for local_i, m_pos in enumerate(marks):
                        if m_pos > prev:
                            vec = hs[prev:m_pos].mean(axis=0)
                        else:
                            vec = hs[m_pos]
                        ev_i = key_to_eval.get((sec['doc'], sec['section'], span_start + local_i))
                        if ev_i is not None:
                            vecs[ev_i] = _l2_normalize_rows(vec).astype(np.float32)
                            seen_counts[ev_i] += 1
                        prev = m_pos + 1
        if not np.all(seen_counts == 1):
            raise SystemExit(
                f'refused: modernbert_large_late seen_counts mismatch '
                f'(min={int(seen_counts.min())}, max={int(seen_counts.max())})'
            )
        if not np.all(np.isfinite(vecs)):
            raise SystemExit('refused: modernbert_large_late produced non-finite vectors')
        return vecs

    vecs = _run_pass()
    if is_cuda:
        torch.cuda.synchronize(device)
    cold_s = time.perf_counter() - t_cold0

    t_warm0 = time.perf_counter()
    _ = _run_pass()
    if is_cuda:
        torch.cuda.synchronize(device)
    warm_s = time.perf_counter() - t_warm0

    peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if is_cuda else 0.0
    del model, hf_tok
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    timing = {
        'model_load_seconds': round(model_load_s, 4),
        'cold_seconds': round(cold_s, 4),
        'warm_seconds': round(warm_s, 4),
        'total_words': int(corpus['total_words']),
        'cold_s_per_1k_words': round(latency_seconds_per_1k_words(cold_s, corpus['total_words']), 4),
        'cold_s_per_1k_words_basis': 'full_corpus_amortized_cold',
        'warm_s_per_1k_words': round(latency_seconds_per_1k_words(warm_s, corpus['total_words']), 4),
        'peak_vram_mb': round(float(peak_mb), 2),
    }
    return vecs, timing


def _embed_mv84_oof_hidden(corpus: dict, mv84_dir: Path, mb_dir: Path, device: str) -> tuple[np.ndarray, dict]:
    """Extract strictly OOF MV-84 last-hidden-state sentence representations on held-out fold-k docs only."""
    _enforce_offline_hf_env()
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import AutoModel

    is_cuda = device.startswith('cuda')
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t_cold0 = time.perf_counter()
    hf_tok = Tokenizer.from_file(str(mb_dir / 'tokenizer.json'))
    base_encoder, loading_info = AutoModel.from_pretrained(
        str(mb_dir),
        local_files_only=True,
        attn_implementation='sdpa',
        use_kernels=False,
        output_loading_info=True,
    )
    _validate_loaded_hf_model(base_encoder, loading_info, 'mv84_oof_hidden')
    base_encoder = base_encoder.to(device)
    if is_cuda:
        torch.cuda.synchronize(device)
    base_load_s = time.perf_counter() - t_cold0

    enc_cfg = {'kind': 'hf', 'model_dir': str(mb_dir)}
    inp_cfg = {'max_tokens': MAX_TOKENS, 'include_heading_and_para_marks': False}

    # Pre-tokenize sections grouped by held-out fold k (zero document leakage), timed consistently
    t_tok0 = time.perf_counter()
    fold_of_doc = corpus['fold_of_doc']
    units_by_fold: dict[int, list[tuple[str, str, dict]]] = {k: [] for k in range(N_FOLDS)}
    for sec in corpus['sections']:
        f_k = fold_of_doc[sec['doc']]
        for u in mtm.tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer=hf_tok):
            units_by_fold[f_k].append((sec['doc'], sec['section'], u))
    tokenize_s = time.perf_counter() - t_tok0

    n_eval = len(corpus['eval_rows'])
    key_to_eval = corpus['key_to_eval_idx']
    hidden_dim = int(base_encoder.config.hidden_size)
    accum = np.zeros((n_eval, hidden_dim), dtype=np.float64)
    seen_counts = np.zeros(n_eval, dtype=np.int64)
    ckpt_load_total_s = 0.0
    infer_3seed_s = 0.0

    for k in range(N_FOLDS):
        fold_units = units_by_fold[k]
        for seed in MV84_SEEDS:
            t_ck0 = time.perf_counter()
            ckpt_path = mv84_dir / f'fold-{k}' / f'shared-s{seed}.safetensors'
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
            ckpt_load_total_s += time.perf_counter() - t_ck0

            tw0 = time.perf_counter()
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
                    hs_norm = _l2_normalize_rows(hs)
                    for local_i in range(hs_norm.shape[0]):
                        ev_i = key_to_eval.get((doc, sec_id, span_start + local_i))
                        if ev_i is not None:
                            accum[ev_i] += hs_norm[local_i]
                            seen_counts[ev_i] += 1
            if is_cuda:
                torch.cuda.synchronize(device)
            infer_3seed_s += time.perf_counter() - tw0

    if not np.all(seen_counts == len(MV84_SEEDS)):
        raise SystemExit(
            f'refused: mv84_oof_hidden seed count mismatch (min={int(seen_counts.min())}, max={int(seen_counts.max())})'
        )
    vecs = _l2_normalize_rows(accum / float(len(MV84_SEEDS))).astype(np.float32)
    if not np.all(np.isfinite(vecs)):
        raise SystemExit('refused: mv84_oof_hidden produced non-finite vectors')

    if is_cuda:
        torch.cuda.synchronize(device)
    oof_3seed_wall_s = time.perf_counter() - t_cold0
    peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if is_cuda else 0.0

    del base_encoder, hf_tok
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    # Clean single-model/single-pass latency estimate (tokenizer + base encoder + 1 checkpoint load +
    # tokenization + 1-seed inference) alongside the actual 3-seed OOF extraction wall time.
    n_ckpts = float(N_FOLDS * len(MV84_SEEDS))
    model_load_s = base_load_s + (ckpt_load_total_s / n_ckpts)
    warm_single_pass_s = tokenize_s + (infer_3seed_s / float(len(MV84_SEEDS)))
    cold_single_pass_s = model_load_s + warm_single_pass_s
    warm_3seed_s = tokenize_s + infer_3seed_s

    timing = {
        'model_load_seconds': round(model_load_s, 4),
        'tokenize_seconds': round(tokenize_s, 4),
        'cold_seconds': round(cold_single_pass_s, 4),
        'cold_seconds_3seed_oof_wall': round(oof_3seed_wall_s, 4),
        'warm_seconds': round(warm_single_pass_s, 4),
        'warm_seconds_3seed': round(warm_3seed_s, 4),
        'total_words': int(corpus['total_words']),
        'cold_s_per_1k_words': round(latency_seconds_per_1k_words(cold_single_pass_s, corpus['total_words']), 4),
        'cold_s_per_1k_words_basis': 'single_model_single_pass_full_corpus_amortized_cold',
        'cold_3seed_oof_wall_s_per_1k_words': round(
            latency_seconds_per_1k_words(oof_3seed_wall_s, corpus['total_words']), 4,
        ),
        'warm_s_per_1k_words': round(latency_seconds_per_1k_words(warm_single_pass_s, corpus['total_words']), 4),
        'warm_3seed_s_per_1k_words': round(latency_seconds_per_1k_words(warm_3seed_s, corpus['total_words']), 4),
        'peak_vram_mb': round(float(peak_mb), 2),
    }
    return vecs, timing


def embed(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    bge_dir: Path = BGE_M3_DIR,
    bge_st_dir: Path = BGE_M3_ST_DIR,
    minilm_dir: Path = MINILM_DIR,
    mb_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    device: str | None = None,
) -> dict:
    """Step 2 GPU embed: extract all 5 arms + real RTX 3090 timings into private out/vectors.npz & timings.json."""
    out = Path(out)
    vf = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        bge_dir=bge_dir,
        bge_st_dir=bge_st_dir,
        minilm_dir=minilm_dir,
        mb_dir=mb_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    _enforce_offline_hf_env()
    import torch

    dev = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    plan84 = mtm._load_json(Path(mv84_dir) / 'plan.json', 'mv84/plan.json')
    roles = pd._extract_role_classes(plan84, 'mv84')
    corpus = _load_mv84_corpus_index(Path(mv84_dir), roles)

    t0 = time.perf_counter()
    bge_indep = _extract_bge_m3_indep(corpus, Path(units_path), Path(vectors_dir))
    t_indep = time.perf_counter() - t0
    bge_late, tim_bge_late = _embed_bge_m3_late(corpus, Path(bge_dir), dev)
    minilm, tim_minilm = _embed_minilm_indep(corpus, Path(minilm_dir), dev)
    mb_late, tim_mb_late = _embed_modernbert_large_late(corpus, Path(mb_dir), dev)
    mv84_oof, tim_mv84_oof = _embed_mv84_oof_hidden(corpus, Path(mv84_dir), Path(mb_dir), dev)

    vec_path = out / 'vectors.npz'
    np.savez(
        vec_path,
        bge_m3_indep=bge_indep,
        bge_m3_late=bge_late,
        minilm_indep=minilm,
        modernbert_large_late=mb_late,
        mv84_oof_hidden=mv84_oof,
    )
    vec_sha = mtm._sha256_file(vec_path)

    timings = {
        'row': ROW,
        'gate': GATE,
        'device': dev,
        'freeze_sha256': vf['freeze_sha256'],
        'vectors_npz_sha256': vec_sha,
        'n_eval_sentences': len(corpus['eval_rows']),
        'total_context_words': int(corpus['total_words']),
        'arms': {
            'bge_m3_indep': {
                'source': 'stored_v3_vectors',
                'load_seconds': round(t_indep, 4),
                'cold_s_per_1k_words': None,
                'warm_s_per_1k_words': None,
                'peak_vram_mb': 0.0,
            },
            'bge_m3_late': tim_bge_late,
            'minilm_indep': tim_minilm,
            'modernbert_large_late': tim_mb_late,
            'mv84_oof_hidden': tim_mv84_oof,
        },
    }
    mtm._atomic_json(out / 'timings.json', timings)
    return timings


# --- Step 2 CPU evaluate (fail-closed on verify_freeze + vectors.npz) ---------------------------------------------

def _build_eligible_sections(eval_rows: list[dict]) -> list[tuple[tuple[str, str], dict[int, list[dict]]]]:
    by_sec: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for r in eval_rows:
        by_sec.setdefault((r['doc'], r['section']), {}).setdefault(r['para'], []).append(r)
    eligible: list[tuple[tuple[str, str], dict[int, list[dict]]]] = []
    for sec_key in sorted(by_sec):
        paras = {p_id: recs for p_id, recs in by_sec[sec_key].items() if len(recs) >= MIN_PARA_SENTS}
        if len(paras) >= MIN_ELIGIBLE_PARAS:
            eligible.append((sec_key, paras))
    return eligible


def _strip_private_keys(obj: dict) -> dict:
    return {k: v for k, v in obj.items() if not k.startswith('_') and k not in ('doc_cms', 'oof_preds')}


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    bge_dir: Path = BGE_M3_DIR,
    bge_st_dir: Path = BGE_M3_ST_DIR,
    minilm_dir: Path = MINILM_DIR,
    mb_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 CPU evaluate: run Tasks 1-4 across all 5 arms x 3 normalizations + OOF PCA + 5 verdicts."""
    out = Path(out)
    vf = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        bge_dir=bge_dir,
        bge_st_dir=bge_st_dir,
        minilm_dir=minilm_dir,
        mb_dir=mb_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    vec_path = out / 'vectors.npz'
    tim_path = out / 'timings.json'
    if not vec_path.is_file() or not tim_path.is_file():
        raise SystemExit('refused: Step 2 embed outputs (vectors.npz, timings.json) are missing')

    timings = mtm._load_json(tim_path, 'mv92/timings.json')
    if timings.get('freeze_sha256') != vf['freeze_sha256']:
        raise SystemExit('refused: timings.json freeze_sha256 mismatch')
    if timings.get('vectors_npz_sha256') != mtm._sha256_file(vec_path):
        raise SystemExit('refused: vectors.npz sha256 mismatch vs timings.json')

    plan84 = mtm._load_json(Path(mv84_dir) / 'plan.json', 'mv84/plan.json')
    roles = pd._extract_role_classes(plan84, 'mv84')
    corpus = _load_mv84_corpus_index(Path(mv84_dir), roles)
    eval_rows = corpus['eval_rows']
    all_docs = sorted({r['doc'] for r in eval_rows})
    docs_all = [r['doc'] for r in eval_rows]
    folds_all = np.array([r['fold'] for r in eval_rows], dtype=np.int64)

    agreed_mask = np.array([r['agreed_role_idx'] is not None for r in eval_rows], dtype=bool)
    agreed_y = np.array([r['agreed_role_idx'] for r in eval_rows if r['agreed_role_idx'] is not None], dtype=np.int64)
    agreed_docs = [r['doc'] for r in eval_rows if r['agreed_role_idx'] is not None]
    agreed_folds = folds_all[agreed_mask]
    sorted_agreed_docs = sorted(set(agreed_docs))
    eligible_sections = _build_eligible_sections(eval_rows)

    npz = np.load(vec_path)
    raw_arms = {arm: np.asarray(npz[arm], dtype=np.float64) for arm in ARMS}
    npz.close()

    norm_vecs: dict[tuple[str, str], np.ndarray] = {}
    t1_full: dict[tuple[str, str], dict] = {}
    t2_full: dict[tuple[str, str], dict] = {}
    t3_full: dict[tuple[str, str], dict] = {}

    for arm in ARMS:
        X_arm = raw_arms[arm]
        if not np.all(np.isfinite(X_arm)):
            raise SystemExit(f'refused: non-finite values in arm {arm} vectors')
        X_raw = normalize_raw(X_arm)
        norm_vecs[(arm, 'raw')] = X_raw
        norm_vecs[(arm, 'doc_centred')] = normalize_doc_centred(X_raw, docs_all)
        norm_vecs[(arm, 'zca_whitened')] = normalize_oof_zca_whitened(X_raw, folds_all, eps=ZCA_EPS)

        for norm_name in NORMALIZATIONS:
            Xn = norm_vecs[(arm, norm_name)]
            t1_full[(arm, norm_name)] = evaluate_task1_classification(
                Xn[agreed_mask], agreed_y, agreed_docs, agreed_folds,
                n_classes=NUM_ROLES, l2_lambda=LOGISTIC_L2_LAMBDA,
                bootstrap_draws=bootstrap_draws, bootstrap_seed=TASK1_BOOT_SEED,
            )
            t2_full[(arm, norm_name)] = evaluate_task2_retrieval(
                Xn[agreed_mask], agreed_y, agreed_docs,
                bootstrap_draws=bootstrap_draws, bootstrap_seed=TASK2_BOOT_SEED,
            )
            vec_map = {i: Xn[i] for i in range(Xn.shape[0])}
            t3_full[(arm, norm_name)] = evaluate_task3_placement(
                eligible_sections, all_docs, vec_map,
                bootstrap_draws=bootstrap_draws,
                boot_seed=TASK3_BOOT_SEED,
                intruder_seed=TASK3_INTRUDER_SEED,
                intruder_boot_seed=TASK3_INTRUDER_BOOT_SEED,
            )

    # Paired bootstrap comparisons
    # 1. Late-chunking: bge_m3_late(doc_centred) - bge_m3_indep(doc_centred)
    lc_f1_diff, lc_k_diff = _cluster_bootstrap_confusion_diff(
        sorted_agreed_docs,
        t1_full[('bge_m3_late', 'doc_centred')]['doc_cms'],
        t1_full[('bge_m3_indep', 'doc_centred')]['doc_cms'],
        draws=bootstrap_draws, seed=TASK1_BOOT_SEED,
    )
    lc_p5_diff = pd._cluster_bootstrap_ratio_diff(
        sorted_agreed_docs,
        t2_full[('bge_m3_late', 'doc_centred')]['_doc_stats']['p5_num'],
        t2_full[('bge_m3_late', 'doc_centred')]['_doc_stats']['den'],
        t2_full[('bge_m3_indep', 'doc_centred')]['_doc_stats']['p5_num'],
        t2_full[('bge_m3_indep', 'doc_centred')]['_doc_stats']['den'],
        draws=bootstrap_draws, seed=TASK2_BOOT_SEED,
    )

    # 2. Whitening: zca_whitened - doc_centred on bge_m3_indep
    wh_f1_diff, wh_k_diff = _cluster_bootstrap_confusion_diff(
        sorted_agreed_docs,
        t1_full[('bge_m3_indep', 'zca_whitened')]['doc_cms'],
        t1_full[('bge_m3_indep', 'doc_centred')]['doc_cms'],
        draws=bootstrap_draws, seed=TASK1_BOOT_SEED,
    )
    wh_p5_diff = pd._cluster_bootstrap_ratio_diff(
        sorted_agreed_docs,
        t2_full[('bge_m3_indep', 'zca_whitened')]['_doc_stats']['p5_num'],
        t2_full[('bge_m3_indep', 'zca_whitened')]['_doc_stats']['den'],
        t2_full[('bge_m3_indep', 'doc_centred')]['_doc_stats']['p5_num'],
        t2_full[('bge_m3_indep', 'doc_centred')]['_doc_stats']['den'],
        draws=bootstrap_draws, seed=TASK2_BOOT_SEED,
    )
    wh_place_diff = pd._cluster_bootstrap_ratio_diff(
        all_docs,
        t3_full[('bge_m3_indep', 'zca_whitened')]['_doc_stats']['pair_num'],
        t3_full[('bge_m3_indep', 'zca_whitened')]['_doc_stats']['pair_den'],
        t3_full[('bge_m3_indep', 'doc_centred')]['_doc_stats']['pair_num'],
        t3_full[('bge_m3_indep', 'doc_centred')]['_doc_stats']['pair_den'],
        draws=bootstrap_draws, seed=TASK3_BOOT_SEED,
    )

    # 3. Best frozen BGE (doc_centred) vs mv84_oof_hidden(raw) on Task 2
    bge_indep_score = 0.5 * (
        (t1_full[('bge_m3_indep', 'doc_centred')]['macro_f1']['figure'] or 0.0)
        + (t2_full[('bge_m3_indep', 'doc_centred')]['p_at_5']['figure'] or 0.0)
    )
    bge_late_score = 0.5 * (
        (t1_full[('bge_m3_late', 'doc_centred')]['macro_f1']['figure'] or 0.0)
        + (t2_full[('bge_m3_late', 'doc_centred')]['p_at_5']['figure'] or 0.0)
    )
    best_frozen_bge = 'bge_m3_late' if bge_late_score > bge_indep_score else 'bge_m3_indep'

    oof_p5_diff = pd._cluster_bootstrap_ratio_diff(
        sorted_agreed_docs,
        t2_full[('mv84_oof_hidden', 'raw')]['_doc_stats']['p5_num'],
        t2_full[('mv84_oof_hidden', 'raw')]['_doc_stats']['den'],
        t2_full[(best_frozen_bge, 'doc_centred')]['_doc_stats']['p5_num'],
        t2_full[(best_frozen_bge, 'doc_centred')]['_doc_stats']['den'],
        draws=bootstrap_draws, seed=TASK2_BOOT_SEED,
    )
    oof_mrr_diff = pd._cluster_bootstrap_ratio_diff(
        sorted_agreed_docs,
        t2_full[('mv84_oof_hidden', 'raw')]['_doc_stats']['mrr_num'],
        t2_full[('mv84_oof_hidden', 'raw')]['_doc_stats']['den'],
        t2_full[(best_frozen_bge, 'doc_centred')]['_doc_stats']['mrr_num'],
        t2_full[(best_frozen_bge, 'doc_centred')]['_doc_stats']['den'],
        draws=bootstrap_draws, seed=TASK2_BOOT_SEED,
    )

    # 4. Best non-baseline arm on Task 3 vs bge_m3_indep(doc_centred)
    non_baseline_keys = [
        (a, n) for a in ARMS for n in NORMALIZATIONS
        if a != 'bge_m3_indep'
    ]
    best_place_key = max(
        non_baseline_keys,
        key=lambda k: t3_full[k]['home_pair_acc']['figure'] or -1.0,
    )
    place_best_diff = pd._cluster_bootstrap_ratio_diff(
        all_docs,
        t3_full[best_place_key]['_doc_stats']['pair_num'],
        t3_full[best_place_key]['_doc_stats']['pair_den'],
        t3_full[('bge_m3_indep', 'doc_centred')]['_doc_stats']['pair_num'],
        t3_full[('bge_m3_indep', 'doc_centred')]['_doc_stats']['pair_den'],
        draws=bootstrap_draws, seed=TASK3_BOOT_SEED,
    )

    # 5. Task 4: OOF PCA truncation for winning general-purpose arm & mv84_oof_hidden
    truncation_results: dict[str, dict] = {}
    for arm_name, base_norm in ((best_frozen_bge, 'doc_centred'), ('mv84_oof_hidden', 'raw')):
        X_base = norm_vecs[(arm_name, base_norm)]
        dim_map: dict[str, dict] = {}
        for tdim in TRUNCATED_DIMS:
            X_proj = project_oof_pca(X_base, folds_all, tdim)
            t1_d = evaluate_task1_classification(
                X_proj[agreed_mask], agreed_y, agreed_docs, agreed_folds,
                n_classes=NUM_ROLES, l2_lambda=LOGISTIC_L2_LAMBDA,
                bootstrap_draws=bootstrap_draws, bootstrap_seed=TASK4_BOOT_SEED,
            )
            t2_d = evaluate_task2_retrieval(
                X_proj[agreed_mask], agreed_y, agreed_docs,
                bootstrap_draws=bootstrap_draws, bootstrap_seed=TASK4_BOOT_SEED,
            )
            t3_d = evaluate_task3_placement(
                eligible_sections, all_docs, {i: X_proj[i] for i in range(X_proj.shape[0])},
                bootstrap_draws=bootstrap_draws,
                boot_seed=TASK4_BOOT_SEED,
                intruder_seed=TASK3_INTRUDER_SEED,
                intruder_boot_seed=TASK4_BOOT_SEED,
            )
            dim_map[str(tdim)] = {
                'task1': _strip_private_keys(t1_d),
                'task2': _strip_private_keys(t2_d),
                'task3': _strip_private_keys(t3_d),
            }
        truncation_results[f'{arm_name}__{base_norm}'] = dim_map

    # Winning arm cold latency (for timed GPU arms; if bge_m3_indep won, use bge_m3_late's measured GPU cold latency
    # or best timed arm's cold latency — here report best_frozen_bge's GPU cold latency when timed, else bge_m3_late)
    tim_arms = timings.get('arms') or {}
    winner_tim_arm = best_frozen_bge if tim_arms.get(best_frozen_bge, {}).get('cold_s_per_1k_words') is not None else 'bge_m3_late'
    winner_cold_s = (tim_arms.get(winner_tim_arm) or {}).get('cold_s_per_1k_words')

    verdicts = evaluate_verdicts(
        late_delta_cls_f1_ci_lo=lc_f1_diff['ci_lo'],
        late_delta_cls_f1_ci_hi=lc_f1_diff['ci_hi'],
        late_delta_ret_p5_ci_lo=lc_p5_diff['ci_lo'],
        late_delta_ret_p5_ci_hi=lc_p5_diff['ci_hi'],
        white_delta_ret_p5_ci_lo=wh_p5_diff['ci_lo'],
        white_delta_ret_p5_ci_hi=wh_p5_diff['ci_hi'],
        white_delta_place_acc_ci_lo=wh_place_diff['ci_lo'],
        white_delta_place_acc_ci_hi=wh_place_diff['ci_hi'],
        oof_delta_ret_p5_ci_lo=oof_p5_diff['ci_lo'],
        oof_delta_ret_mrr_ci_lo=oof_mrr_diff['ci_lo'],
        place_best_delta_acc_ci_lo=place_best_diff['ci_lo'],
        winner_cold_s_per_1k_words=winner_cold_s,
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'version': VERSION,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'timings': timings,
        'best_frozen_bge': best_frozen_bge,
        'best_non_baseline_placement_arm': {'arm': best_place_key[0], 'normalization': best_place_key[1]},
        'winner_latency_arm': winner_tim_arm,
        'arms': {
            arm: {
                norm_name: {
                    'task1': _strip_private_keys(t1_full[(arm, norm_name)]),
                    'task2': _strip_private_keys(t2_full[(arm, norm_name)]),
                    'task3': _strip_private_keys(t3_full[(arm, norm_name)]),
                }
                for norm_name in NORMALIZATIONS
            }
            for arm in ARMS
        },
        'paired_diffs': {
            'late_minus_indep_doc_centred': {
                'task1_macro_f1': lc_f1_diff,
                'task1_cohen_kappa': lc_k_diff,
                'task2_p_at_5': lc_p5_diff,
            },
            'zca_minus_doc_centred_bge_indep': {
                'task1_macro_f1': wh_f1_diff,
                'task1_cohen_kappa': wh_k_diff,
                'task2_p_at_5': wh_p5_diff,
                'task3_home_pair_acc': wh_place_diff,
            },
            'mv84_oof_raw_minus_best_frozen_bge_doc_centred': {
                'task2_p_at_5': oof_p5_diff,
                'task2_mrr': oof_mrr_diff,
            },
            'best_non_baseline_minus_bge_indep_doc_centred': {
                'task3_home_pair_acc': place_best_diff,
            },
        },
        'task4_oof_pca_truncation': truncation_results,
        'verdicts': verdicts,
    }
    mtm._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='MV-92: D-112 G-03 embedding discovery benchmark')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'embed', 'evaluate'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=OUT)
        sp.add_argument('--record', type=Path, default=RECORD)
        if name == 'embed':
            sp.add_argument('--device', type=str, default=None)

    args = ap.parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze(out=args.out, record_path=args.record)
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(out=args.out, record_path=args.record)
    elif args.cmd == 'embed':
        res = embed(out=args.out, record_path=args.record, device=args.device)
    else:
        res = evaluate(out=args.out, record_path=args.record)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
