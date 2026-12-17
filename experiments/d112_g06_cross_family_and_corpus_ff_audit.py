"""MV-120: D-112 G-06 Register-Fit True Cross-Family Generalization (gemma-26b + granite-4.1-30b) &
Full-Corpus Unperturbed False-Flag Audit (6,037 Natural Sentences across 24 Discovery Docs).

Directly stress-tests audited MV-109 (PR #1606, 0.8049 within-Qwen-family qwen4 <-> qwen38 ROC-AUC)
on two completely unseen non-Qwen model families — Google Gemma (llm=gemma-26b) and IBM Granite
(llm=granite-4.1-30b) — plus full-corpus unperturbed false-flag calibration across all 6,037
natural MV-84 discovery sentences (24 non-MV-33 docs / 5 verbatim MV-84 folds; private test_half
completely untouched; 100% offline invariant I9; $0.00 USD cloud spend).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110,
D-112, D-115, I9) — NOT a G-06 pass, NOT MV-46's final operator-edited scheme, carries zero
expert/operator judgment, keeps private test_half completely untouched, and decides nothing for
MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 32 pinned
upstream files as raw bytes (resolving symlinks via ``os.path.realpath``). They NEVER parse any
upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER load model weights, run 0 GPU fits,
and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv120-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-06 passes::

    python -m experiments.d112_g06_cross_family_and_corpus_ff_audit freeze --out /work/embed-write/output/moves/mv120-r313
    python -m experiments.d112_g06_cross_family_and_corpus_ff_audit verify-freeze --out /work/embed-write/output/moves/mv120-r313
    python -m experiments.d112_g06_cross_family_and_corpus_ff_audit generate --model-arm gemma_26b --out /work/embed-write/output/moves/mv120-r313
    python -m experiments.d112_g06_cross_family_and_corpus_ff_audit generate --model-arm granite_30b --out /work/embed-write/output/moves/mv120-r313
    python -m experiments.d112_g06_cross_family_and_corpus_ff_audit embed-rewrites --device cpu --out /work/embed-write/output/moves/mv120-r313
    python -m experiments.d112_g06_cross_family_and_corpus_ff_audit fit --out /work/embed-write/output/moves/mv120-r313
    python -m experiments.d112_g06_cross_family_and_corpus_ff_audit evaluate --out /work/embed-write/output/moves/mv120-r313
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g03_embedding_discovery as mv92
from experiments import d112_g06_register_fit_discovery as mv106
from experiments import d112_g06_register_fit_rescue as mv109
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_placement_discovery as pd
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-120'
GATE = 'd112_g06_cross_family_and_corpus_ff_audit'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g06-cross-family-and-corpus-ff-audit-v1'

MV84_DIR = mv99.MV84_DIR
MV92_DIR = mv92.OUT
MV106_DIR = mv106.OUT
MV109_DIR = mv109.OUT
MODEL_DIR = mv99.MODEL_DIR
BGE_M3_DIR = mv92.BGE_M3_DIR
TRAIN_PYTHON = mv99.TRAIN_PYTHON
OUT = Path('/work/embed-write/output/moves/mv120-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MV84_INIT_SEED = mv99.MV84_INIT_SEED  # 84001
EXPECTED_MV84_ENCODER_KEYS_COUNT = mv109.EXPECTED_MV84_ENCODER_KEYS_COUNT  # 170
EXPECTED_MV84_IGNORED_HEAD_KEYS_COUNT = 20

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'rewrites_gemma_26b.jsonl',
    'rewrite_summary_gemma_26b.json',
    'rewrites_granite_30b.jsonl',
    'rewrite_summary_granite_30b.json',
    'cross_family_embeddings.npz',
    'embed_summary.json',
    'cross_family_oof_predictions.npz',
    'fit_summary.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'plan.json',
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

MV92_PINNED_FILES = ('vectors.npz',)

MV106_PINNED_FILES = (
    'pairs_manifest.json',
    'rewrites_qwen4_35b.jsonl',
    'rewrites_qwen38_27b.jsonl',
    'rewrite_embeddings.npz',
    'results.json',
)

MV109_PINNED_FILES = (
    'modernbert_oof_predictions.npz',
    'results.json',
)

MODERNBERT_LARGE_PINNED_FILES = mv99.MODERNBERT_LARGE_FILES
BGE_M3_PINNED_FILES = mv92.BGE_M3_FILES

TOTAL_PINNED_UPSTREAM_FILES = (
    len(MV84_PINNED_FILES)
    + len(MV92_PINNED_FILES)
    + len(MV106_PINNED_FILES)
    + len(MV109_PINNED_FILES)
    + len(MODERNBERT_LARGE_PINNED_FILES)
    + len(BGE_M3_PINNED_FILES)
)  # 32

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {
        'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
        'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
        'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
        'fold-0/shared-s84001.safetensors': '3d8cd63a4bc0d6dafb48115538110ae53fe4ed2fb3210a4d02db6fbe87c0e0b1',
        'fold-0/shared-s84001.json': '7ed182f099ab7be891144e5acb4a4a99852f84a5a1e93bc83940c389187c589a',
        'fold-1/shared-s84001.safetensors': 'd3a71a831a7f496cd189c59df34038a521da6540283c11a275f2ed4570527e40',
        'fold-1/shared-s84001.json': '1de9273accc71a8c8c51ffb617d933047c3f16850e7c1885352de6ffa1c020b1',
        'fold-2/shared-s84001.safetensors': 'e2d7c3e019d40ad3c44208d73e5c44bafcec2795510889c8d112e0a89d34cd80',
        'fold-2/shared-s84001.json': '44553e61c6f78841abff6f972e75c56c3c04fce0d3121c9b7f97fcf541515549',
        'fold-3/shared-s84001.safetensors': 'e750d6565e4f034db90045551818a667660ee759464df02a7e6d9dc6cd0b669b',
        'fold-3/shared-s84001.json': '8b4490a51cc647389050f51ff368cdf0a2fd375a1683ac88224eaf67f90c6cc7',
        'fold-4/shared-s84001.safetensors': '7c659588dfb55b71a4374f57d2889b105e8650f407b371a5d1aeea16bb9ec084',
        'fold-4/shared-s84001.json': '7af582ac19422592bff897be93889c05c4ea16682f135683f672ab0e4f6e859e',
    },
    'mv92': {
        'vectors.npz': '9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939',
    },
    'mv106': {
        'pairs_manifest.json': '70d29f5a1373dedf4b479d0cfd31c1387fbd0d802fac403c8b159d7435d65b06',
        'rewrites_qwen4_35b.jsonl': 'ff293221f2c3daaebdfdaf840bb238542c4f6f30fc65453971c0c679d26de376',
        'rewrites_qwen38_27b.jsonl': '74db8c87415656671bb3c10b6d0ab8cedce522bdaa95b2129059e55a57da7381',
        'rewrite_embeddings.npz': '524057632702c117d3df2c24a1354c6c5e087b1c6ceefab0d45aebde36d81d21',
        'results.json': 'cac43ca955ad8393265545bc123f6d5447fef1bd3294466b3447b16073e0af1f',
    },
    'mv109': {
        'modernbert_oof_predictions.npz': '943689982e3f4ae6c058f20fe508af1da84d4a90c4b7c8f13de0e068a1bc3df5',
        'results.json': '3052a317d8bb24b3ce764d029129d55412f89f333b2c0234bc00ba77978e4684',
    },
    'modernbert_large': dict(mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']),
    'bge_m3': dict(mv92.BGE_M3_SHA256),
}

# Unseen non-Qwen model arms for Step 2 rewrite generation
MODEL_ARMS = ('gemma_26b', 'granite_30b')
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'gemma_26b': {
        'family': 'google_gemma',
        'claim': 'llm=gemma-26b',
        'default_alias': 'c0.gemma-26b',
        'estimate': '120m',
        'max_tokens': 2048,
    },
    'granite_30b': {
        'family': 'ibm_granite',
        'claim': 'llm=granite-4.1-30b',
        'default_alias': 'c0.granite-4.1-30b',
        'estimate': '90m',
        'max_tokens': 2048,
    },
}

ALL_GENERATORS = ('qwen4_35b', 'qwen38_27b', 'gemma_26b', 'granite_30b')

FIT_REGIMES = (
    'qwen_only',
    'lofo_train_qwen_gemma',
    'lofo_train_qwen_granite',
    'lofo_train_gemma_granite',
)

FIT_REGIME_TRAIN_GENS: dict[str, tuple[str, ...]] = {
    'qwen_only': ('qwen4_35b', 'qwen38_27b'),
    'lofo_train_qwen_gemma': ('qwen4_35b', 'qwen38_27b', 'gemma_26b'),
    'lofo_train_qwen_granite': ('qwen4_35b', 'qwen38_27b', 'granite_30b'),
    'lofo_train_gemma_granite': ('gemma_26b', 'granite_30b'),
}

EVAL_ARMS_UNSEEN = (
    'bge_doc_centred_qwen_only',
    'bge_doc_centred_lofo',
    'modernbert_qwen_only',
    'modernbert_lofo_multifamily',
)

MODERNBERT_UNSEEN_ARMS = (
    'modernbert_qwen_only',
    'modernbert_lofo_multifamily',
)

PAIRED_DIFF_SPECS: tuple[tuple[str, str, str], ...] = (
    ('modernbert_lofo_multifamily_minus_modernbert_qwen_only', 'modernbert_lofo_multifamily', 'modernbert_qwen_only'),
    ('modernbert_qwen_only_minus_bge_doc_centred_qwen_only', 'modernbert_qwen_only', 'bge_doc_centred_qwen_only'),
    ('modernbert_lofo_multifamily_minus_bge_doc_centred_lofo', 'modernbert_lofo_multifamily', 'bge_doc_centred_lofo'),
    ('bge_doc_centred_lofo_minus_bge_doc_centred_qwen_only', 'bge_doc_centred_lofo', 'bge_doc_centred_qwen_only'),
)

N_FOLDS = rescue.N_FOLDS  # 5
FIT_SEED = 120001
QUERY_SHUFFLE_SEED = 120002
BOOT_SEED = 120100
BOOTSTRAP_DRAWS = 2000

# LLM rewrite generation constants (reusing MV-106 exact prompt & SP-04 validators)
TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS = 2048
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0
MIN_VALID_RATE = 0.80  # Fail-closed floor per MV-120 spec

# Embedding constants (CPU float32 default matching mv92/mv106 parity)
EMBED_DEVICE_DEFAULT = 'cpu'
EMBED_BATCH_SIZE = mv106.EMBED_BATCH_SIZE  # 32
EMBED_MAX_LENGTH = mv106.EMBED_MAX_LENGTH  # 512
EMBED_PARITY_SUBSET_N = 32
EMBED_PARITY_MAX_ABS_DIFF = mv106.EMBED_PARITY_MAX_ABS_DIFF  # 1e-3
EMBED_PARITY_MIN_COSINE = mv106.EMBED_PARITY_MIN_COSINE  # 0.9999

# ModernBERT-large 5-fold training hyperparameters (matching MV-109)
HIDDEN_SIZE = mv109.HIDDEN_SIZE  # 1024
MAX_LENGTH = mv109.MAX_LENGTH  # 256
EPOCHS = mv109.EPOCHS  # 6
BATCH_SIZE = mv109.BATCH_SIZE  # 16
ENCODER_LEARNING_RATE = mv109.ENCODER_LEARNING_RATE  # 2e-5
HEAD_LEARNING_RATE = mv109.HEAD_LEARNING_RATE  # 1e-4
WEIGHT_DECAY = mv109.WEIGHT_DECAY  # 0.01
WARMUP_SHARE = mv109.WARMUP_SHARE  # 0.10
DROPOUT = mv109.DROPOUT  # 0.10
MAX_GRAD_NORM = mv109.MAX_GRAD_NORM  # 1.0

# Evaluation constants
PARITY_ATOL = 1e-12
LOGISTIC_LAMBDA = 1.0
FIXED_THRESHOLDS: tuple[tuple[str, float], ...] = (
    ('p050', 0.50),
    ('p070', 0.70),
    ('p080', 0.80),
    ('p090', 0.90),
)
CALIBRATED_FF_BUDGETS: tuple[tuple[str, float], ...] = (
    ('1ff', 1.0),
    ('3ff', 3.0),
    ('5ff', 5.0),
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-06 register-fit true cross-family generalization '
    '(Google Gemma gemma-26b + IBM Granite granite-4.1-30b) & full-corpus unperturbed false-flag '
    'audit (6,037 natural MV-84 discovery sentences across 24 non-MV-33 docs / 5 verbatim MV-84 '
    'folds, 100% offline I9, $0.00 USD, Round 249, D-023, D-034, D-039, D-069, D-074, D-081, '
    'D-089, D-102, D-108, D-110, D-112, D-115, I9). Private test_half completely untouched. '
    'NOT a G-06 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator '
    'judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-120 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_leases_and_d089_unloads': (
        'Step 2 generate for gemma_26b (llm=gemma-26b) and granite_30b (llm=granite-4.1-30b) must run '
        'under card-agnostic gq leases using $GQ_MODEL and execute placement-safe D-089 conditional '
        'unloads on exit; embed-rewrites runs under gq -c cpu:8 with /work/embed-write-train/venv/bin/python '
        '(--device cpu float32 parity); fit runs under gq -c "gpu.3090:1 cpu:4" with '
        '/work/embed-write-train/venv/bin/python (HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO).'
    ),
}

VERDICT_RULES = {
    'g06_cross_family_transfer_verdict': {
        'target': 'modernbert_qwen_only on pooled_unseen_gemma_granite, gemma_26b, and granite_30b',
        'qwen_transfers_cross_family': (
            'modernbert_qwen_only on pooled_unseen_gemma_granite achieves roc_auc >= 0.75, ci_lo >= 0.70, '
            '|r_topic| <= 0.25, AND both gemma_26b & granite_30b individually have roc_auc >= 0.70'
        ),
        'partial_cross_family_transfer': (
            'else if modernbert_qwen_only on pooled_unseen_gemma_granite achieves roc_auc >= 0.65 AND ci_lo >= 0.60'
        ),
        'qwen_family_overfit_or_null': 'otherwise',
    },
    'g06_lofo_multifamily_gain_verdict': {
        'target': 'modernbert_lofo_multifamily - modernbert_qwen_only on pooled_unseen_gemma_granite',
        'lofo_beats_qwen_only': 'delta_roc_auc.ci_lo > 0.0 on pooled_unseen_gemma_granite',
        'lofo_matches_or_trails_qwen_only': 'otherwise',
    },
    'g06_unperturbed_ff_volume_verdict': {
        'target': 'Best cross-family-verified ModernBERT arm (roc_auc >= 0.65 & ci_lo >= 0.60) on 6,037 natural sentences',
        'actionable_corpus_ff_volume': (
            'best cross-family-verified arm has unperturbed_ff_per_doc_at_p050 <= 5.0 '
            'OR recall_at_5ff_per_doc >= 0.50 on pooled_unseen_gemma_granite'
        ),
        'high_conf_actionable_ff_volume': (
            'else if unperturbed_ff_per_doc_at_p080 <= 5.0 AND recall_at_p080 >= 0.40'
        ),
        'corpus_ff_volume_too_high': 'otherwise',
    },
    'g06_topic_confound_cross_family_verdict': {
        'target': 'Best unseen-family arm by finite ROC-AUC on pooled_unseen_gemma_granite',
        'content_controlled_cross_family': (
            'best unseen-family arm achieves roc_auc >= 0.65, ci_lo >= 0.60, AND |r_topic| <= 0.25'
        ),
        'topic_confounded_or_weak': 'otherwise',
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
        Path(mv109.__file__).name: mtm._sha256_file(mv109.__file__),
        Path(mv106.__file__).name: mtm._sha256_file(mv106.__file__),
        Path(mv99.__file__).name: mtm._sha256_file(mv99.__file__),
        Path(mv92.__file__).name: mtm._sha256_file(mv92.__file__),
        Path(slow.__file__).name: mtm._sha256_file(slow.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'fit': FIT_SEED,
        'query_shuffle': QUERY_SHUFFLE_SEED,
        'boot': BOOT_SEED,
        'mv84_init': MV84_INIT_SEED,
    }


def _escape_ere(text: str) -> str:
    return re.sub(r'([.[\\*^$()+?{}|])', r'\\\1', text)


def _verify_file_hashes_realpath(
    base_dir: Path,
    rel_files: tuple[str, ...],
    expected: dict[str, str] | None,
    label: str,
) -> dict[str, str]:
    """Hash files strictly as raw bytes after resolving symlinks via os.path.realpath (zero JSON/NPZ/weight loads)."""
    actual: dict[str, str] = {}
    for rel in rel_files:
        raw_path = Path(base_dir) / rel
        real_path = Path(os.path.realpath(raw_path))
        if not real_path.is_file():
            raise SystemExit(f'refused: {label}/{rel} is missing (realpath={real_path})')
        digest = mtm._sha256_file(real_path)
        if expected is not None and rel in expected and digest != expected[rel]:
            raise SystemExit(
                f'refused: {label}/{rel} sha256 mismatch (got {digest}, expected {expected[rel]})'
            )
        actual[rel] = digest
    return actual


def build_d089_unload_command(
    arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
) -> str:
    """Return card-agnostic, placement-safe D-089 conditional unload command with escaped ERE regex."""
    if arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model arm {arm!r}')
    spec = MODEL_ARM_SPECS[arm]
    plain_claim = str(spec['claim']).removeprefix('llm=')
    plain_claim_re = _escape_ere(plain_claim)
    note = f'embed-write MV-120 {arm} unload'
    if model_id is None:
        summary_path = Path(out) / f'rewrite_summary_{arm}.json'
        prefix = (
            'MODEL_ID=$(/work/embed-write/.venv/bin/python -c '
            f'"import json, pathlib; p = pathlib.Path(\'{summary_path}\'); '
            f'print((json.loads(p.read_text()) if p.is_file() else {{}}).get(\'model\') or \'{plain_claim}\')") && '
            '[ -n "$MODEL_ID" ] && '
        )
        target = '"$MODEL_ID"'
    else:
        prefix = ''
        target = model_id
    inner = (
        'base="${1#c[02].}"; '
        f'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02]\\.)?{plain_claim_re}(->c[02]\\.{plain_claim_re})?( |$)"); '
        '[ "$n" = 1 ] || { echo "left loaded: $n leases name $base"; exit 0; }; '
        '. /work/gpuqueue/.env; '
        'running_json=$(printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
        'curl -fsS -m 30 -K - "$LLAMASWAP_URL/running") && '
        'cids=$(/work/embed-write/.venv/bin/python -c '
        '"import json, re, sys; base = sys.argv[1]; data = json.loads(sys.argv[2]); '
        'items = data.get(\\"running\\", data) if isinstance(data, dict) else data; '
        'pat = re.compile(r\\"^(c[02]\\.)?\\" + re.escape(base) + r\\"\\Z\\"); '
        'ids = [m for it in (items if isinstance(items, list) else []) if isinstance(it, dict) '
        'for m in (it.get(\\"model\\") or it.get(\\"id\\"),) if isinstance(m, str) and pat.match(m)]; '
        'print(\\"\\n\\".join(dict.fromkeys(ids)))" "$base" "$running_json") || '
        '{ case "$1" in c[02].*) cids="$1" ;; *) cids="" ;; esac; }; '
        '[ -n "$cids" ] || { echo "already unloaded: $base"; exit 0; }; '
        'for cid in $cids; do '
        'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
        'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$cid"; '
        'done'
    )
    return (
        f'{prefix}'
        f'/work/gpuqueue/bin/gq run -c llm={target} -e 1m -n "{note}" -- bash -c \'{inner}\' _ '
        f'{target}'
    )


def _step2_commands(out: Path, record_path: Path | None) -> dict[str, str]:
    rec_flag = ''
    if record_path is not None:
        rp = Path(record_path)
        try:
            rp_display = rp.resolve().relative_to(mtm.REPO)
        except ValueError:
            rp_display = rp
        rec_flag = f' --record {rp_display}'
    cmds: dict[str, str] = {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-120 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'generate_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-120 Step 2 generate {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} generate '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['embed_rewrites'] = (
        '/work/gpuqueue/bin/gq run -c cpu:8 -e 20m -n "embed-write MV-120 Step 2 embed-rewrites" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 '
        'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
        f'{TRAIN_PYTHON} -m experiments.{GATE} embed-rewrites --device cpu '
        f'--out {out}{rec_flag}'
    )
    cmds['fit'] = (
        '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 120m -n "embed-write MV-120 Step 2 fit" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
        f'{TRAIN_PYTHON} -m experiments.{GATE} fit '
        f'--out {out}{rec_flag}'
    )
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:4 -e 15m -n "embed-write MV-120 Step 2 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    mv106_dir: Path = MV106_DIR,
    mv109_dir: Path = MV109_DIR,
    model_dir: Path = MODEL_DIR,
    bge_dir: Path = BGE_M3_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 32 pinned upstream files strictly by raw-byte SHA-256 via os.path.realpath (0 JSON/NPZ/weight loads)."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv92', Path(mv92_dir), MV92_PINNED_FILES),
        ('mv106', Path(mv106_dir), MV106_PINNED_FILES),
        ('mv109', Path(mv109_dir), MV109_PINNED_FILES),
        ('modernbert_large', Path(model_dir), MODERNBERT_LARGE_PINNED_FILES),
        ('bge_m3', Path(bge_dir), BGE_M3_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = _verify_file_hashes_realpath(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    mv106_dir: Path = MV106_DIR,
    mv109_dir: Path = MV109_DIR,
    model_dir: Path = MODEL_DIR,
    bge_dir: Path = BGE_M3_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 32 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        mv92_dir=mv92_dir,
        mv106_dir=mv106_dir,
        mv109_dir=mv109_dir,
        model_dir=model_dir,
        bge_dir=bge_dir,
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
        'not_g06_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'model_weights_loaded': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'total_pinned_upstream_files': TOTAL_PINNED_UPSTREAM_FILES,
        'model_arms': MODEL_ARM_SPECS,
        'llm_spec': {
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'max_tokens': MAX_TOKENS,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 2,
            'strip_think_before_json': True,
            'd089_unload_required': True,
            'min_valid_rate': MIN_VALID_RATE,
        },
        'prompts': {
            'reused_from': 'MV-106 verbatim',
            'blinded_sentence_only': True,
            'system': mv106.REWRITE_SYSTEM_PROMPT,
            'user_template': mv106.REWRITE_USER_TEMPLATE,
            'json_schema': mv106.REWRITE_JSON_SCHEMA,
        },
        'content_preservation_spec': {
            'max_chars': mv106.REWRITE_MAX_CHARS,
            'non_identical_norm': True,
            'min_length_ratio': mv106.MIN_LENGTH_RATIO,
            'max_length_ratio': mv106.MAX_LENGTH_RATIO,
            'bidirectional_sp04_numbers': True,
            'min_valid_rate_per_arm': MIN_VALID_RATE,
        },
        'embedding_spec': {
            'model': 'BAAI/bge-m3',
            'default_device': EMBED_DEVICE_DEFAULT,
            'local_files_only': True,
            'pooling': 'cls',
            'l2_normalized': True,
            'batch_size': EMBED_BATCH_SIZE,
            'max_length': EMBED_MAX_LENGTH,
            'parity_subset_n': EMBED_PARITY_SUBSET_N,
            'parity_max_abs_diff': EMBED_PARITY_MAX_ABS_DIFF,
            'parity_min_cosine': EMBED_PARITY_MIN_COSINE,
        },
        'fit_spec': {
            'backbone': 'ModernBERT-large (395M)',
            'mv84_fold_matched_init': True,
            'mv84_init_seed': MV84_INIT_SEED,
            'expected_mv84_encoder_keys': EXPECTED_MV84_ENCODER_KEYS_COUNT,
            'expected_mv84_ignored_head_keys': EXPECTED_MV84_IGNORED_HEAD_KEYS_COUNT,
            'ignored_key_prefix': 'heads.',
            'pooling': 'mean_non_pad_tokens',
            'hidden_size': HIDDEN_SIZE,
            'max_length': MAX_LENGTH,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'encoder_lr': ENCODER_LEARNING_RATE,
            'head_lr': HEAD_LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_share': WARMUP_SHARE,
            'dropout': DROPOUT,
            'max_grad_norm': MAX_GRAD_NORM,
            'precision_cuda': 'bfloat16_autocast',
            'regimes': {r: list(FIT_REGIME_TRAIN_GENS[r]) for r in FIT_REGIMES},
            'n_folds': N_FOLDS,
            'total_fold_fits': N_FOLDS * len(FIT_REGIMES),
            'fit_seed': FIT_SEED,
            'scores_all_6037_natural_sentences_oof': True,
        },
        'evaluation_spec': {
            'n_folds': N_FOLDS,
            'parity_atol': PARITY_ATOL,
            'eval_arms_unseen': list(EVAL_ARMS_UNSEEN),
            'paired_diffs': [spec[0] for spec in PAIRED_DIFF_SPECS],
            'fixed_thresholds': {k: v for k, v in FIXED_THRESHOLDS},
            'calibrated_ff_budgets_per_doc': {k: v for k, v in CALIBRATED_FF_BUDGETS},
            'oof_calibration_rule': 'tau_k calibrated strictly on natural sentences in fold != k (zero leakage)',
            'logistic_lambda': LOGISTIC_LAMBDA,
            'topic_cosine_control': 'abs_pearson_r_with_topic_cosine on corpus sentences (MV-106 verbatim)',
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
    mv92_dir: Path = MV92_DIR,
    mv106_dir: Path = MV106_DIR,
    mv109_dir: Path = MV109_DIR,
    model_dir: Path = MODEL_DIR,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-120 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ/weight loads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv120/freeze.json')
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
    req_groups = {'mv84', 'mv92', 'mv106', 'mv109', 'modernbert_large', 'bge_m3'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv92_dir=mv92_dir,
        mv106_dir=mv106_dir,
        mv109_dir=mv109_dir,
        model_dir=model_dir,
        bge_dir=bge_dir,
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


# --- Step 2 Data Loading Helpers (NEVER called in Step 1) ---------------------------------------------------------

def _load_mv84_natural_sentences(mv84_dir: Path) -> dict[str, Any]:
    """Align all 6,037 natural MV-84 discovery sentences from table_compat.jsonl & sections_compat.jsonl (no predictions.npz)."""
    mv84_dir = Path(mv84_dir)
    _ = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')

    table_rows: list[dict] = []
    used_secs: set[tuple[str, str]] = set()
    fold_of_doc: dict[str, int] = {}
    with (mv84_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc, sec = str(row['doc']), str(row['section'])
            fold = int(row['fold'])
            if doc in fold_of_doc and fold_of_doc[doc] != fold:
                raise SystemExit(f'refused: inconsistent fold for doc {doc} in mv84/table_compat.jsonl')
            fold_of_doc[doc] = fold
            used_secs.add((doc, sec))
            table_rows.append(row)

    sec_text_by_key: dict[tuple[str, str, int], str] = {}
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc, sec = str(obj['doc']), str(obj['section'])
            if (doc, sec) not in used_secs:
                continue
            local_sent = 0
            for para in obj['paragraphs']:
                for text in para['frame']:
                    sec_text_by_key[(doc, sec, local_sent)] = str(text).strip()
                    local_sent += 1

    eval_idxs: list[int] = []
    doc_ids: list[str] = []
    fold_ids: list[int] = []
    texts: list[str] = []
    for idx, row in enumerate(table_rows):
        key = (str(row['doc']), str(row['section']), int(row['sentence']))
        if key not in sec_text_by_key:
            raise SystemExit(f'refused: mv84 table_compat row {key} missing from sections_compat.jsonl')
        eval_idxs.append(idx)
        doc_ids.append(str(row['doc']))
        fold_ids.append(int(row['fold']))
        texts.append(sec_text_by_key[key])

    return {
        'eval_idxs': np.asarray(eval_idxs, dtype=np.int64),
        'doc_ids': doc_ids,
        'fold_ids': np.asarray(fold_ids, dtype=np.int64),
        'texts': texts,
        'all_docs': sorted(fold_of_doc),
        'fold_of_doc': fold_of_doc,
    }


def _load_mv120_arm_rewrites(out: Path, arm: str, item_ids: list[str]) -> tuple[list[str], np.ndarray]:
    """Load validated rewrites for gemma_26b or granite_30b aligned 1-to-1 with MV-106 n_both_valid item_ids."""
    jmap = mv106._load_latest_rewrite_journal(Path(out) / f'rewrites_{arm}.jsonl')
    texts: list[str] = []
    valid_mask = np.zeros(len(item_ids), dtype=bool)
    for i, iid in enumerate(item_ids):
        row = jmap.get(iid)
        if (
            row is not None
            and row.get('status') == 'ok'
            and row.get('valid_content_preserved') is True
            and isinstance(row.get('rewritten_sentence'), str)
            and row['rewritten_sentence'].strip()
        ):
            valid_mask[i] = True
            texts.append(row['rewritten_sentence'].strip())
        else:
            texts.append('')
    valid_rate = float(np.mean(valid_mask)) if len(valid_mask) > 0 else 0.0
    if valid_rate < MIN_VALID_RATE:
        raise SystemExit(
            f'refused: {arm} valid_rate={valid_rate:.4f} < floor {MIN_VALID_RATE:.2f} '
            f'({int(np.sum(valid_mask))}/{len(item_ids)})'
        )
    return texts, valid_mask


# --- Step 2 Stage 1: generate (Unseen-Family Local LLM Rewrites via $GQ_MODEL) ------------------------------------

def generate(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    mv106_dir: Path = MV106_DIR,
    mv109_dir: Path = MV109_DIR,
    model_dir: Path = MODEL_DIR,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2 Stage 1: Generate default-style rewrites for gemma_26b / granite_30b on MV-106's 459 source sentences."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir, mv106_dir=mv106_dir,
        mv109_dir=mv109_dir, model_dir=model_dir, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    spec = MODEL_ARM_SPECS[model_arm]
    resolved_url, api_key, is_loopback = slow._resolve_gateway_config(base_url)
    lease_id = slow._active_lease_id()
    env_model = (os.environ.get('GQ_MODEL') or '').strip()
    expected_base = str(spec['claim']).removeprefix('llm=')
    allowed_models = (expected_base, f'c0.{expected_base}', f'c2.{expected_base}')
    if not (allow_loopback_test and is_loopback):
        if not lease_id:
            raise SystemExit('refused: active gq lease required (GQ_LEASE_ID/GQ_LEASE missing)')
        if not env_model:
            raise SystemExit('refused: GQ_MODEL environment variable missing')
        if model is not None and model != env_model:
            raise SystemExit(f'refused: --model {model!r} does not match GQ_MODEL {env_model!r}')
        resolved_model = env_model
        if resolved_model not in allowed_models:
            raise SystemExit(
                f'refused: GQ_MODEL {resolved_model!r} does not match arm {model_arm!r} '
                f'(expected one of {list(allowed_models)})'
            )
    else:
        resolved_model = model or env_model or str(spec['default_alias'])
    arm_max_tokens = int(spec['max_tokens'])

    ds = mv109._load_mv106_both_valid_dataset(mv106_dir)
    ordered_items = list(ds['sel_items'])
    random.Random(QUERY_SHUFFLE_SEED).shuffle(ordered_items)

    journal_path = out / f'rewrites_{model_arm}.jsonl'
    existing = mv106._load_latest_rewrite_journal(journal_path)
    done_ids = {iid for iid, row in existing.items() if row.get('status') == 'ok'}
    pending = [it for it in ordered_items if str(it['item_id']) not in done_ids]
    skipped_resume = len(ordered_items) - len(pending)

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
        'items_skipped_resume': skipped_resume,
    }
    smoke_ok = True
    client = slow._LocalVerifierClient(resolved_url, api_key)

    def _query_one(item: dict) -> tuple[str | None, dict]:
        usr_p = mv106.format_rewrite_prompt(item)
        prompt_chars = slow._assert_prompt_within_cap(mv106.REWRITE_SYSTEM_PROMPT, usr_p, cap=PROMPT_MAX_CHARS)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                mv106.REWRITE_SYSTEM_PROMPT,
                usr_p,
                json_schema=mv106.REWRITE_JSON_SCHEMA,
                max_tokens=arm_max_tokens,
                timeout=HTTP_TIMEOUT,
            )
            if fb:
                counters['schema_fallbacks'] += 1
                used_fallback = True
            if resp is None:
                counters['http_errors'] += 1
                last_err = err
                if attempt < MAX_ATTEMPTS and backoff_base > 0:
                    time.sleep(backoff_base * (2 ** (attempt - 1)))
                continue
            last_finish = resp.get('finish_reason')
            last_latency = float(resp.get('latency_s') or 0.0)
            obj, repaired = slow._extract_json_object(resp.get('text', ''))
            if repaired:
                counters['parse_repairs'] += 1
                repaired_any = True
            rew_text = mv106.validate_rewrite_schema(obj) if obj is not None else None
            if rew_text is not None:
                cval = mv106.validate_rewrite_content(str(item['original_text']), rew_text)
                return rew_text, {
                    'item_id': str(item['item_id']),
                    'model_arm': model_arm,
                    'status': 'ok',
                    'rewritten_sentence': rew_text,
                    'valid_content_preserved': bool(cval['valid']),
                    'rejection_reasons': list(cval['reasons']),
                    'length_ratio': cval['length_ratio'],
                    'attempts': attempt,
                    'schema_fallback': used_fallback,
                    'parse_repaired': repaired_any,
                    'finish_reason': last_finish,
                    'error': None,
                    'model': resolved_model,
                    'lease_id': lease_id,
                    'prompt_chars': prompt_chars,
                    'latency_s': last_latency,
                }
            last_err = 'truncated_max_tokens' if last_finish == 'length' else 'schema_validation_failed'

        return None, {
            'item_id': str(item['item_id']),
            'model_arm': model_arm,
            'status': 'error',
            'rewritten_sentence': None,
            'valid_content_preserved': False,
            'rejection_reasons': [last_err or 'request_failed'],
            'length_ratio': None,
            'attempts': MAX_ATTEMPTS,
            'schema_fallback': used_fallback,
            'parse_repaired': repaired_any,
            'finish_reason': last_finish,
            'error': last_err,
            'model': resolved_model,
            'lease_id': lease_id,
            'prompt_chars': prompt_chars,
            'latency_s': last_latency,
        }

    # 2-item synthetic smoke batch before any real corpus prompt
    if pending:
        for s_item in mv106._synthetic_smoke_items():
            rew_text, meta = _query_one(s_item)
            if rew_text is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic smoke item {s_item["item_id"]} failed for {model_arm} ({meta["error"]})'
                )

    with journal_path.open('a', encoding='utf-8') as jf:
        for it in pending:
            _, entry = _query_one(it)
            jf.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jf.flush()

    final_map = mv106._load_latest_rewrite_journal(journal_path)
    n_total = len(ordered_items)
    n_ok = 0
    n_valid = 0
    n_failed = 0
    n_truncated = 0
    n_identical = 0
    n_length_out_of_range = 0
    n_number_mismatch = 0
    for it in ordered_items:
        row = final_map.get(str(it['item_id']))
        if row is None or row.get('status') != 'ok':
            n_failed += 1
            if row and row.get('finish_reason') == 'length':
                n_truncated += 1
            continue
        n_ok += 1
        if row.get('finish_reason') == 'length':
            n_truncated += 1
        if row.get('valid_content_preserved'):
            n_valid += 1
        else:
            reasons = set(row.get('rejection_reasons') or [])
            if 'identical' in reasons:
                n_identical += 1
            if 'length_out_of_range' in reasons:
                n_length_out_of_range += 1
            if 'number_mismatch' in reasons:
                n_number_mismatch += 1

    valid_rate = (n_valid / n_total) if n_total > 0 else 0.0
    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'model_arm': model_arm,
        'family': str(spec['family']),
        'model': resolved_model,
        'max_tokens': arm_max_tokens,
        'lease_id': lease_id,
        'smoke_ok': smoke_ok,
        'n_total': n_total,
        'n_ok': n_ok,
        'n_valid': n_valid,
        'valid_rate': float(valid_rate),
        'min_valid_rate_floor': MIN_VALID_RATE,
        'n_failed': n_failed,
        'n_truncated': n_truncated,
        'n_identical': n_identical,
        'n_length_out_of_range': n_length_out_of_range,
        'n_number_mismatch': n_number_mismatch,
        'queried_this_run': len(pending),
        **counters,
    }
    ood._atomic_json(out / f'rewrite_summary_{model_arm}.json', summary)
    if valid_rate < MIN_VALID_RATE:
        raise SystemExit(
            f'refused: {model_arm} valid_rate={valid_rate:.4f} < {MIN_VALID_RATE:.2f} '
            f'({n_valid}/{n_total})'
        )
    return summary


# --- Step 2 Stage 2: embed-rewrites (Offline CPU float32 BAAI/bge-m3 + parity check) ------------------------------

def embed_rewrites(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    mv106_dir: Path = MV106_DIR,
    mv109_dir: Path = MV109_DIR,
    model_dir: Path = MODEL_DIR,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    device: str = EMBED_DEVICE_DEFAULT,
    batch_size: int = EMBED_BATCH_SIZE,
    parity_subset_n: int = EMBED_PARITY_SUBSET_N,
    encoder_fn: Callable[[list[str], Path, str, int], np.ndarray] | None = None,
) -> dict:
    """Step 2 Stage 2: Offline float32 BAAI/bge-m3 encoding of gemma_26b & granite_30b rewrites + mv92 parity check."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir, mv106_dir=mv106_dir,
        mv109_dir=mv109_dir, model_dir=model_dir, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    ds = mv109._load_mv106_both_valid_dataset(mv106_dir)
    item_ids = ds['item_ids']
    eval_idxs = np.asarray([int(it['eval_idx']) for it in ds['sel_items']], dtype=np.int64)
    n_items = len(item_ids)

    with np.load(Path(mv92_dir) / 'vectors.npz', allow_pickle=False) as vnpz:
        if 'bge_m3_indep' not in vnpz:
            raise SystemExit('refused: mv92/vectors.npz missing bge_m3_indep')
        bge_all = np.asarray(vnpz['bge_m3_indep'], dtype=np.float64)
    if not np.all(np.isfinite(bge_all)):
        raise SystemExit('refused: non-finite values in mv92/vectors.npz bge_m3_indep')
    bge_all_norm = mv106._l2_normalize_rows(bge_all)
    dim = int(bge_all_norm.shape[1])

    gemma_texts, gemma_mask = _load_mv120_arm_rewrites(out, 'gemma_26b', item_ids)
    granite_texts, granite_mask = _load_mv120_arm_rewrites(out, 'granite_30b', item_ids)

    gemma_pos = np.where(gemma_mask)[0].tolist()
    granite_pos = np.where(granite_mask)[0].tolist()
    gemma_valid_texts = [gemma_texts[i] for i in gemma_pos]
    granite_valid_texts = [granite_texts[i] for i in granite_pos]

    k_par = min(int(parity_subset_n), n_items)
    parity_orig_texts = ds['orig_texts'][:k_par]
    parity_eval_idxs = eval_idxs[:k_par]

    enc = mv106.encode_texts_bge_m3 if encoder_fn is None else encoder_fn
    all_to_encode = parity_orig_texts + gemma_valid_texts + granite_valid_texts
    encoded = np.asarray(enc(all_to_encode, Path(bge_dir), device, batch_size), dtype=np.float32)
    if encoded.shape != (len(all_to_encode), dim):
        raise SystemExit(f'refused: encoded shape {encoded.shape} != ({len(all_to_encode)}, {dim})')
    if not np.all(np.isfinite(encoded)):
        raise SystemExit('refused: non-finite values from BAAI/bge-m3 encoder')
    encoded = mv106._l2_normalize_rows(encoded).astype(np.float32)

    fresh_par64 = mv106._l2_normalize_rows(encoded[:k_par])
    pinned_par64 = bge_all_norm[parity_eval_idxs]
    max_abs_diff = float(np.max(np.abs(fresh_par64 - pinned_par64)))
    min_cosine = float(np.min(np.sum(fresh_par64 * pinned_par64, axis=1)))
    if not (max_abs_diff <= EMBED_PARITY_MAX_ABS_DIFF and min_cosine >= EMBED_PARITY_MIN_COSINE):
        raise SystemExit(
            f'refused: BGE-M3 parity check failed (max_abs_diff={max_abs_diff:.6g}, min_cosine={min_cosine:.6g})'
        )

    off1 = k_par
    off2 = off1 + len(gemma_valid_texts)
    gemma_vecs = np.zeros((n_items, dim), dtype=np.float32)
    if gemma_pos:
        gemma_vecs[gemma_pos] = encoded[off1:off2]
    granite_vecs = np.zeros((n_items, dim), dtype=np.float32)
    if granite_pos:
        granite_vecs[granite_pos] = encoded[off2:]

    npz_path = out / 'cross_family_embeddings.npz'
    np.savez(
        npz_path,
        item_ids=np.asarray(item_ids),
        eval_idxs=eval_idxs,
        gemma_26b_vecs=gemma_vecs,
        granite_30b_vecs=granite_vecs,
        gemma_26b_valid_mask=gemma_mask,
        granite_30b_valid_mask=granite_mask,
    )
    emb_summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'embeddings_sha256': mtm._sha256_file(npz_path),
        'lease_id': slow._active_lease_id(),
        'device': device,
        'n_items': n_items,
        'dim': dim,
        'n_gemma_26b_valid': int(np.sum(gemma_mask)),
        'n_granite_30b_valid': int(np.sum(granite_mask)),
        'n_all_four_valid': int(np.sum(gemma_mask & granite_mask)),
        'parity_ok': True,
        'parity_subset_n': k_par,
        'parity_max_abs_diff': max_abs_diff,
        'parity_min_cosine': min_cosine,
    }
    ood._atomic_json(out / 'embed_summary.json', emb_summary)
    return emb_summary


# --- Step 2 Stage 3: fit (4 Strictly 5-Fold Doc-Held-Out ModernBERT-large Regimes + 6,037 Natural OOF) -----------

def build_regime_fold_training_examples(
    regime: str,
    *,
    fold: int,
    folds: np.ndarray,
    item_docs: list[str],
    orig_texts: list[str],
    rew_texts_by_gen: dict[str, list[str]],
    valid_masks_by_gen: dict[str, np.ndarray],
) -> tuple[list[tuple[str, float]], list[str], list[str]]:
    """Build strictly fold != k, 1:1 balanced (orig=0.0, rewrite=1.0) training examples for a LOFO/Qwen regime."""
    if regime not in FIT_REGIME_TRAIN_GENS:
        raise SystemExit(f'refused: unknown fit regime {regime!r}')
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]
    train_docs = sorted({item_docs[i] for i in tr_idx})
    val_docs = sorted({item_docs[i] for i in va_idx})
    if not set(train_docs).isdisjoint(set(val_docs)):
        raise SystemExit(f'refused: doc leakage detected between train and val in regime={regime} fold={fold}')

    train_gens = FIT_REGIME_TRAIN_GENS[regime]
    examples: list[tuple[str, float]] = []
    for gen in train_gens:
        r_texts = rew_texts_by_gen[gen]
        v_mask = valid_masks_by_gen[gen]
        for i in tr_idx:
            if bool(v_mask[i]):
                examples.append((orig_texts[i], 0.0))
                examples.append((r_texts[i], 1.0))
    if not examples:
        raise SystemExit(f'refused: empty training set for regime={regime} fold={fold}')
    return examples, train_docs, val_docs


def _train_and_predict_modernbert_fold(
    regime: str,
    fold: int,
    train_examples: list[tuple[str, float]],
    val_text_groups: dict[str, list[str]],
    natural_val_texts: list[str],
    model_dir: Path,
    ckpt_path: Path,
    seed: int,
    epochs: int,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """Train one fold-matched MV-84-init ModernBERT-large classifier and emit OOF logits on pairs & natural sentences."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch

    fold_t0 = time.perf_counter()
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    use_bf16 = device_str.startswith('cuda')

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_bf16:
        torch.cuda.manual_seed_all(seed)

    tokenizer, encoder, n_enc_keys, ignored_heads = mv109._load_mv84_init_modernbert_large(model_dir, ckpt_path)
    if len(ignored_heads) != EXPECTED_MV84_IGNORED_HEAD_KEYS_COUNT:
        raise SystemExit(
            f'refused: expected {EXPECTED_MV84_IGNORED_HEAD_KEYS_COUNT} ignored heads.* keys, got {len(ignored_heads)}'
        )
    model = mv109._make_sentence_classifier(encoder, dropout=DROPOUT).to(device)

    loss_fn = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(
        [
            {'params': list(model.encoder.parameters()), 'lr': ENCODER_LEARNING_RATE, 'base_lr': ENCODER_LEARNING_RATE},
            {'params': list(model.head.parameters()), 'lr': HEAD_LEARNING_RATE, 'base_lr': HEAD_LEARNING_RATE},
        ],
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
                raise RuntimeError(
                    f'non-finite training loss at regime={regime} fold={fold} step={step_done}: {loss.item()}'
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scale = mv109._cosine_warmup_lr_scale(step_done, total_updates, warmup_updates)
            for pg in opt.param_groups:
                pg['lr'] = float(pg['base_lr']) * scale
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

    def _predict_texts(txts: list[str]) -> np.ndarray:
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(txts), batch_size):
                batch = txts[start:start + batch_size]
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

    model.eval()
    val_preds = {k: _predict_texts(v) for k, v in val_text_groups.items()}
    nat_preds = _predict_texts(natural_val_texts)

    del model, encoder
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return val_preds, nat_preds, {
        'mv84_encoder_keys_loaded': n_enc_keys,
        'mv84_ignored_head_keys': len(ignored_heads),
        'epoch_losses': epoch_losses,
        'wall_seconds': time.perf_counter() - fold_t0,
    }


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    mv106_dir: Path = MV106_DIR,
    mv109_dir: Path = MV109_DIR,
    model_dir: Path = MODEL_DIR,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    fold_trainer_fn: Callable[..., tuple[dict[str, np.ndarray], np.ndarray, dict]] | None = None,
) -> dict:
    """Step 2 Stage 3: 4x 5-fold doc-held-out MV-84-init ModernBERT-large regimes + 6,037 natural OOF scoring."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir, mv106_dir=mv106_dir,
        mv109_dir=mv109_dir, model_dir=model_dir, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    t_start = time.perf_counter()

    ds = mv109._load_mv106_both_valid_dataset(mv106_dir)
    item_ids = ds['item_ids']
    eval_idxs = np.asarray([int(it['eval_idx']) for it in ds['sel_items']], dtype=np.int64)
    folds = ds['folds']
    item_docs = ds['item_docs']
    orig_texts = ds['orig_texts']
    n_items = len(item_ids)

    gemma_texts, gemma_mask = _load_mv120_arm_rewrites(out, 'gemma_26b', item_ids)
    granite_texts, granite_mask = _load_mv120_arm_rewrites(out, 'granite_30b', item_ids)

    rew_texts_by_gen = {
        'qwen4_35b': ds['q4_texts'],
        'qwen38_27b': ds['q38_texts'],
        'gemma_26b': gemma_texts,
        'granite_30b': granite_texts,
    }
    valid_masks_by_gen = {
        'qwen4_35b': np.ones(n_items, dtype=bool),
        'qwen38_27b': np.ones(n_items, dtype=bool),
        'gemma_26b': gemma_mask,
        'granite_30b': granite_mask,
    }

    natural = _load_mv84_natural_sentences(mv84_dir)
    nat_folds = natural['fold_ids']
    nat_docs = natural['doc_ids']
    nat_texts = natural['texts']
    n_natural = len(nat_texts)
    mv84_table_folds = natural['fold_of_doc']

    for d, f in zip(item_docs, folds.tolist()):
        if mv84_table_folds.get(d) != int(f):
            raise SystemExit(f'refused: mv106 fold mismatch vs mv84/table_compat.jsonl for doc {d}')
    mv84_plan_sha = ver['freeze']['upstream_sha256']['mv84']['plan.json']

    trainer = _train_and_predict_modernbert_fold if fold_trainer_fn is None else fold_trainer_fn

    oof_pair_logits: dict[str, dict[str, np.ndarray]] = {
        reg: {
            key: np.full(n_items, np.nan, dtype=np.float64)
            for key in ('orig', *ALL_GENERATORS)
        }
        for reg in FIT_REGIMES
    }
    oof_nat_logits: dict[str, np.ndarray] = {
        reg: np.full(n_natural, np.nan, dtype=np.float64)
        for reg in FIT_REGIMES
    }
    fold_summaries: dict[str, dict[str, dict]] = {reg: {} for reg in FIT_REGIMES}

    for reg_idx, regime in enumerate(FIT_REGIMES):
        for fold in range(N_FOLDS):
            seed = FIT_SEED + reg_idx * 10 + fold
            train_examples, train_docs, val_docs = build_regime_fold_training_examples(
                regime,
                fold=fold,
                folds=folds,
                item_docs=item_docs,
                orig_texts=orig_texts,
                rew_texts_by_gen=rew_texts_by_gen,
                valid_masks_by_gen=valid_masks_by_gen,
            )

            ckpt_rel = f'fold-{fold}/shared-s{MV84_INIT_SEED}.safetensors'
            meta_rel = f'fold-{fold}/shared-s{MV84_INIT_SEED}.json'
            ckpt_path = mv84_dir / ckpt_rel
            ckpt_meta = mtm._load_json(mv84_dir / meta_rel, f'mv84/{meta_rel}')
            expected_weights_sha = ver['freeze']['upstream_sha256']['mv84'][ckpt_rel]
            mv109.assert_mv84_fold_match(
                fold=fold,
                train_docs=train_docs,
                val_docs=val_docs,
                mv84_fold_of_doc=mv84_table_folds,
                ckpt_meta=ckpt_meta,
                expected_plan_sha256=mv84_plan_sha,
                expected_weights_sha256=expected_weights_sha,
            )

            va_idx = np.where(folds == fold)[0]
            nat_va_idx = np.where(nat_folds == fold)[0]
            # Verify zero doc overlap between train_docs and natural validation docs
            nat_val_docs = {nat_docs[j] for j in nat_va_idx}
            if not set(train_docs).isdisjoint(nat_val_docs):
                raise SystemExit(f'refused: natural doc leakage in regime={regime} fold={fold}')

            val_groups: dict[str, list[str]] = {'orig': [orig_texts[i] for i in va_idx]}
            val_pos_by_gen: dict[str, list[int]] = {}
            for gen in ALL_GENERATORS:
                g_pos = [int(i) for i in va_idx if bool(valid_masks_by_gen[gen][i])]
                val_pos_by_gen[gen] = g_pos
                val_groups[gen] = [rew_texts_by_gen[gen][i] for i in g_pos]

            nat_val_texts = [nat_texts[j] for j in nat_va_idx]
            val_preds, nat_preds, fmeta = trainer(
                regime,
                fold,
                train_examples,
                val_groups,
                nat_val_texts,
                Path(model_dir),
                ckpt_path,
                seed,
                epochs,
                batch_size,
            )

            oof_pair_logits[regime]['orig'][va_idx] = val_preds['orig']
            for gen in ALL_GENERATORS:
                g_pos = val_pos_by_gen[gen]
                if g_pos:
                    oof_pair_logits[regime][gen][g_pos] = val_preds[gen]
            oof_nat_logits[regime][nat_va_idx] = nat_preds

            fold_summaries[regime][str(fold)] = {
                'seed': seed,
                'mv84_init_checkpoint': ckpt_rel,
                'n_train_docs': len(train_docs),
                'n_val_docs': len(val_docs),
                'n_train_examples': len(train_examples),
                'n_val_pairs': int(len(va_idx)),
                'n_val_natural': int(len(nat_va_idx)),
                **fmeta,
            }

    # Verify all required OOF predictions are finite
    npz_arrays: dict[str, np.ndarray] = {
        'item_ids': np.asarray(item_ids),
        'eval_idxs': eval_idxs,
        'fold_ids': folds,
        'doc_ids': np.asarray(item_docs),
        'gemma_26b_valid_mask': gemma_mask,
        'granite_30b_valid_mask': granite_mask,
        'natural_eval_idxs': natural['eval_idxs'],
        'natural_fold_ids': nat_folds,
        'natural_doc_ids': np.asarray(nat_docs),
    }
    for reg in FIT_REGIMES:
        orig_l = oof_pair_logits[reg]['orig']
        if not np.all(np.isfinite(orig_l)):
            raise SystemExit(f'refused: non-finite orig OOF logits in {reg}')
        npz_arrays[f'{reg}__orig_logits'] = orig_l
        npz_arrays[f'{reg}__orig_probs'] = g05._sigmoid(orig_l)
        for gen in ALL_GENERATORS:
            gen_l = oof_pair_logits[reg][gen]
            vm = valid_masks_by_gen[gen]
            if not np.all(np.isfinite(gen_l[vm])):
                raise SystemExit(f'refused: non-finite {gen} OOF logits in {reg}')
            gen_p = np.full(n_items, np.nan, dtype=np.float64)
            gen_p[vm] = g05._sigmoid(gen_l[vm])
            npz_arrays[f'{reg}__{gen}_logits'] = gen_l
            npz_arrays[f'{reg}__{gen}_probs'] = gen_p
        nat_l = oof_nat_logits[reg]
        if not np.all(np.isfinite(nat_l)):
            raise SystemExit(f'refused: non-finite natural OOF logits in {reg}')
        npz_arrays[f'{reg}__natural_logits'] = nat_l
        npz_arrays[f'{reg}__natural_probs'] = g05._sigmoid(nat_l)

    npz_path = out / 'cross_family_oof_predictions.npz'
    np.savez(npz_path, **npz_arrays)

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'oof_predictions_sha256': mtm._sha256_file(npz_path),
        'lease_id': slow._active_lease_id(),
        'zero_doc_leakage_verified': True,
        'mv84_fold_doc_match_verified': True,
        'n_docs': len(natural['all_docs']),
        'n_pairs': n_items,
        'n_natural_sentences': n_natural,
        'n_folds': N_FOLDS,
        'regimes': list(FIT_REGIMES),
        'epochs': epochs,
        'batch_size': batch_size,
        'wall_seconds': time.perf_counter() - t_start,
        'fold_summaries': fold_summaries,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2 Stage 4: OOF FF/doc Calibration, Parity Lock, Bootstrap & 4-Axis Verdicts -----------------------------

def calibrate_oof_ff_thresholds(
    natural_probs: np.ndarray,
    natural_folds: np.ndarray,
    natural_docs: list[str],
    *,
    target_ff_per_doc: float,
    n_folds: int = N_FOLDS,
) -> dict[int, float]:
    """Calibrate per-fold threshold tau_k strictly on fold != k natural sentences (zero validation leakage)."""
    taus: dict[int, float] = {}
    for k in range(n_folds):
        tr_mask = natural_folds != k
        tr_probs = np.asarray(natural_probs[tr_mask], dtype=np.float64)
        n_tr_docs = len({d for d, m in zip(natural_docs, tr_mask) if m})
        if len(tr_probs) == 0 or n_tr_docs == 0:
            taus[k] = float('inf')
            continue
        budget_count = int(math.floor(float(target_ff_per_doc) * float(n_tr_docs) + 1e-12))
        if budget_count <= 0:
            taus[k] = float('inf')
        elif budget_count >= len(tr_probs):
            taus[k] = float('-inf')
        else:
            desc = np.sort(tr_probs)[::-1]
            cand = float(desc[budget_count - 1])
            if int(np.sum(tr_probs >= cand)) <= budget_count:
                taus[k] = cand
            else:
                # Ties at cand would exceed budget_count; step strictly above cand so train FF/doc <= target
                taus[k] = float(np.nextafter(cand, np.inf))
    return taus


def _compute_corpus_ff_and_recall(
    rew_probs: np.ndarray,
    rew_folds: np.ndarray,
    rew_item_docs: list[str],
    natural_probs: np.ndarray,
    natural_folds: np.ndarray,
    natural_docs: list[str],
    all_docs: list[str],
    boot_w_items: np.ndarray,
) -> dict[str, Any]:
    """Compute fixed-threshold FF/doc + recall and OOF-calibrated Recall@{1,3,5}FF/doc with cluster bootstrap CIs."""
    n_docs = len(all_docs)
    unit_w = np.ones(len(rew_probs), dtype=np.float64)
    out: dict[str, Any] = {}

    def _boot_rate(hits: np.ndarray) -> tuple[dict, float, list[float]]:
        pt = float(np.sum(unit_w * hits) / np.sum(unit_w)) if np.sum(unit_w) > 0 else None
        draws: list[float] = []
        for b in range(boot_w_items.shape[0]):
            wb = boot_w_items[b]
            ws = float(np.sum(wb))
            if ws > 0.0:
                draws.append(float(np.sum(wb * hits) / ws))
        return mv106._summarize_boot(pt, draws), (pt if pt is not None else float('nan')), draws

    raw_recalls: dict[str, tuple[float | None, list[float | None]]] = {}

    # Fixed thresholds: p >= 0.50, 0.70, 0.80, 0.90
    for tag, thr in FIXED_THRESHOLDS:
        nat_flags = natural_probs >= thr
        ff_per_doc = float(np.sum(nat_flags)) / float(n_docs)
        out[f'unperturbed_ff_per_doc_at_{tag}'] = ff_per_doc
        out[f'unperturbed_ff_count_at_{tag}'] = int(np.sum(nat_flags))
        out[f'unperturbed_ff_rate_at_{tag}'] = float(np.mean(nat_flags))

        rew_hits = (rew_probs >= thr).astype(np.float64)
        box, pt_r, dr_r = _boot_rate(rew_hits)
        out[f'recall_at_{tag}'] = box
        raw_recalls[f'recall_at_{tag}'] = (pt_r, dr_r)

    # Strictly doc-held-out OOF-calibrated budgets: 1, 3, 5 FF/doc
    for tag, budget in CALIBRATED_FF_BUDGETS:
        taus = calibrate_oof_ff_thresholds(
            natural_probs, natural_folds, natural_docs, target_ff_per_doc=budget, n_folds=N_FOLDS,
        )
        nat_hits = np.zeros(len(natural_probs), dtype=bool)
        rew_hits = np.zeros(len(rew_probs), dtype=np.float64)
        for k, tau_k in taus.items():
            nm = natural_folds == k
            nat_hits[nm] = natural_probs[nm] >= tau_k
            rm = rew_folds == k
            rew_hits[rm] = (rew_probs[rm] >= tau_k).astype(np.float64)

        out[f'oof_thresholds_{tag}'] = {str(k): (float(v) if math.isfinite(v) else str(v)) for k, v in taus.items()}
        out[f'achieved_unperturbed_ff_per_doc_at_{tag}'] = float(np.sum(nat_hits)) / float(n_docs)
        box, pt_r, dr_r = _boot_rate(rew_hits)
        out[f'recall_at_{tag}_per_doc'] = box
        raw_recalls[f'recall_at_{tag}_per_doc'] = (pt_r, dr_r)

    out['_raw_recalls'] = raw_recalls
    return out


def _score_bge_cross_family_oof(
    orig_vecs: np.ndarray,
    gen_vecs: dict[str, np.ndarray],
    valid_masks: dict[str, np.ndarray],
    mu_per_item: np.ndarray,
    folds: np.ndarray,
    natural_vecs: np.ndarray,
    natural_mu: np.ndarray,
    natural_folds: np.ndarray,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """5-fold doc-held-out doc-centred BGE-M3 L2-logreg across all 4 MV-120 regimes + natural corpus scoring."""
    n_items = len(orig_vecs)
    orig_dc = mv106._l2_normalize_rows(mv106._l2_normalize_rows(orig_vecs) - mu_per_item)
    gen_dc: dict[str, np.ndarray] = {}
    for g, v in gen_vecs.items():
        gen_dc[g] = mv106._l2_normalize_rows(mv106._l2_normalize_rows(v) - mu_per_item)
    nat_dc = mv106._l2_normalize_rows(mv106._l2_normalize_rows(natural_vecs) - natural_mu)

    pair_probs: dict[str, dict[str, np.ndarray]] = {
        reg: {k: np.full(n_items, np.nan, dtype=np.float64) for k in ('orig', *ALL_GENERATORS)}
        for reg in FIT_REGIMES
    }
    nat_probs: dict[str, np.ndarray] = {
        reg: np.full(len(natural_vecs), np.nan, dtype=np.float64)
        for reg in FIT_REGIMES
    }

    for reg in FIT_REGIMES:
        tr_gens = FIT_REGIME_TRAIN_GENS[reg]
        for k in range(N_FOLDS):
            tr_idx = np.where(folds != k)[0]
            va_idx = np.where(folds == k)[0]
            nat_va_idx = np.where(natural_folds == k)[0]

            X_pos_list: list[np.ndarray] = []
            X_neg_list: list[np.ndarray] = []
            for g in tr_gens:
                g_tr = [int(i) for i in tr_idx if bool(valid_masks[g][i])]
                if g_tr:
                    X_neg_list.append(orig_dc[g_tr])
                    X_pos_list.append(gen_dc[g][g_tr])
            X_neg = np.vstack(X_neg_list)
            X_pos = np.vstack(X_pos_list)
            X_tr = np.vstack([X_neg, X_pos])
            y_tr = np.concatenate([np.zeros(len(X_neg)), np.ones(len(X_pos))])
            model, mu_s, sd_s = mv106._fit_std_logreg(X_tr, y_tr, lam=LOGISTIC_LAMBDA)

            pair_probs[reg]['orig'][va_idx] = mv106._predict_std_logreg(model, mu_s, sd_s, orig_dc[va_idx])
            for g in ALL_GENERATORS:
                g_va = [int(i) for i in va_idx if bool(valid_masks[g][i])]
                if g_va:
                    pair_probs[reg][g][g_va] = mv106._predict_std_logreg(model, mu_s, sd_s, gen_dc[g][g_va])
            if len(nat_va_idx) > 0:
                nat_probs[reg][nat_va_idx] = mv106._predict_std_logreg(model, mu_s, sd_s, nat_dc[nat_va_idx])

    return pair_probs, nat_probs


def _verify_mv109_parity(
    mv109_dir: Path,
    ds: dict[str, Any],
    boot_w_full: np.ndarray,
) -> dict[str, Any]:
    """Verify <= 1e-12 parity against pinned mv109-r313/results.json from mv109/modernbert_oof_predictions.npz."""
    mv109_dir = Path(mv109_dir)
    mv109_res = mtm._load_json(mv109_dir / 'results.json', 'mv109/results.json')
    if int(mv109_res.get('n_both_valid', -1)) != len(ds['item_ids']):
        raise SystemExit(
            f'refused: mv109 n_both_valid mismatch ({len(ds["item_ids"])} vs {mv109_res.get("n_both_valid")})'
        )
    with np.load(mv109_dir / 'modernbert_oof_predictions.npz', allow_pickle=False) as npz:
        ids = [str(x) for x in npz['item_ids'].tolist()]
        if ids != ds['item_ids']:
            raise SystemExit('refused: mv109/modernbert_oof_predictions.npz item_ids mismatch')
        q4_o = np.asarray(npz['trained_on_qwen4_orig_probs'], dtype=np.float64)
        q4_4 = np.asarray(npz['trained_on_qwen4_qwen4_probs'], dtype=np.float64)
        q4_38 = np.asarray(npz['trained_on_qwen4_qwen38_probs'], dtype=np.float64)
        q38_o = np.asarray(npz['trained_on_qwen38_orig_probs'], dtype=np.float64)
        q38_38 = np.asarray(npz['trained_on_qwen38_qwen38_probs'], dtype=np.float64)
        q38_4 = np.asarray(npz['trained_on_qwen38_qwen4_probs'], dtype=np.float64)

    arm_t = ('mv109_modernbert_large_oof',)
    tc = ds['topic_cos']
    _, rc438 = mv109._evaluate_regime_arms({'mv109_modernbert_large_oof': {'orig': q4_o, 'rew': q4_38}}, arm_t, tc, boot_w_full)
    _, rc384 = mv109._evaluate_regime_arms({'mv109_modernbert_large_oof': {'orig': q38_o, 'rew': q38_4}}, arm_t, tc, boot_w_full)
    _, rs4 = mv109._evaluate_regime_arms({'mv109_modernbert_large_oof': {'orig': q4_o, 'rew': q4_4}}, arm_t, tc, boot_w_full)
    _, rs38 = mv109._evaluate_regime_arms({'mv109_modernbert_large_oof': {'orig': q38_o, 'rew': q38_38}}, arm_t, tc, boot_w_full)
    pc = mv109._evaluate_pooled_arms(rc438, rc384, arm_t, ())
    ps = mv109._evaluate_pooled_arms(rs4, rs38, arm_t, ())

    metric_names = ('roc_auc', 'pr_auc', 'within_pair_accuracy', 'mean_score_gap', 'abs_pearson_r_with_topic_cosine')
    max_diff = 0.0
    n_checked = 0
    for reg_name, computed in (('pooled_cross_generator', pc), ('pooled_same_generator', ps)):
        for m in metric_names:
            got = computed['arms']['mv109_modernbert_large_oof'][m]['figure']
            exp = mv109_res[reg_name]['arms']['mv109_modernbert_large_oof'][m]['figure']
            if not (_is_finite_num(got) and _is_finite_num(exp)):
                raise SystemExit(f'refused: non-finite MV-109 parity metric {reg_name}/{m}')
            diff = abs(float(got) - float(exp))
            max_diff = max(max_diff, diff)
            n_checked += 1
            if diff > PARITY_ATOL:
                raise SystemExit(
                    f'refused: MV-109 parity check failed on {reg_name}/{m}: '
                    f'got={got}, expected={exp}, diff={diff:.3e} > {PARITY_ATOL:.1e}'
                )
    return {'ok': True, 'n_checked': n_checked, 'max_abs_diff': max_diff, 'atol': PARITY_ATOL}


def evaluate_verdicts(
    pooled_unseen: dict,
    gemma_eval: dict,
    granite_eval: dict,
) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdicts for MV-120 (strictly fail-closed on None/NaN/inf/bool)."""
    p_arms = pooled_unseen.get('arms', {}) if isinstance(pooled_unseen, dict) else {}
    p_diffs = pooled_unseen.get('paired_diffs', {}) if isinstance(pooled_unseen, dict) else {}
    g_arms = gemma_eval.get('arms', {}) if isinstance(gemma_eval, dict) else {}
    gr_arms = granite_eval.get('arms', {}) if isinstance(granite_eval, dict) else {}

    def _box_val(arms_d: dict, arm: str, metric: str, field: str) -> object:
        a = arms_d.get(arm)
        if not isinstance(a, dict):
            return None
        m = a.get(metric)
        if not isinstance(m, dict):
            return None
        return m.get(field)

    def _scalar_val(arms_d: dict, arm: str, key: str) -> object:
        a = arms_d.get(arm)
        if not isinstance(a, dict):
            return None
        return a.get(key)

    # 1. g06_cross_family_transfer_verdict
    q_roc = _box_val(p_arms, 'modernbert_qwen_only', 'roc_auc', 'figure')
    q_lo = _box_val(p_arms, 'modernbert_qwen_only', 'roc_auc', 'ci_lo')
    q_rt = _box_val(p_arms, 'modernbert_qwen_only', 'abs_pearson_r_with_topic_cosine', 'figure')
    gm_roc = _box_val(g_arms, 'modernbert_qwen_only', 'roc_auc', 'figure')
    gr_roc = _box_val(gr_arms, 'modernbert_qwen_only', 'roc_auc', 'figure')
    if (
        _is_finite_num(q_roc) and _is_finite_num(q_lo) and _is_finite_num(q_rt)
        and _is_finite_num(gm_roc) and _is_finite_num(gr_roc)
        and float(q_roc) >= 0.75 and float(q_lo) >= 0.70 and float(q_rt) <= 0.25
        and float(gm_roc) >= 0.70 and float(gr_roc) >= 0.70
    ):
        v_transfer = 'qwen_transfers_cross_family'
    elif _is_finite_num(q_roc) and _is_finite_num(q_lo) and float(q_roc) >= 0.65 and float(q_lo) >= 0.60:
        v_transfer = 'partial_cross_family_transfer'
    else:
        v_transfer = 'qwen_family_overfit_or_null'

    # 2. g06_lofo_multifamily_gain_verdict
    diff_entry = p_diffs.get('modernbert_lofo_multifamily_minus_modernbert_qwen_only')
    d_lo = (diff_entry.get('delta_roc_auc') or {}).get('ci_lo') if isinstance(diff_entry, dict) else None
    if _is_finite_num(d_lo) and float(d_lo) > 0.0:
        v_lofo = 'lofo_beats_qwen_only'
    else:
        v_lofo = 'lofo_matches_or_trails_qwen_only'

    # 3. g06_unperturbed_ff_volume_verdict
    best_cf_arm: str | None = None
    best_cf_roc = -math.inf
    for arm in MODERNBERT_UNSEEN_ARMS:
        rf = _box_val(p_arms, arm, 'roc_auc', 'figure')
        rlo = _box_val(p_arms, arm, 'roc_auc', 'ci_lo')
        if _is_finite_num(rf) and _is_finite_num(rlo) and float(rf) >= 0.65 and float(rlo) >= 0.60:
            if float(rf) > best_cf_roc:
                best_cf_roc = float(rf)
                best_cf_arm = arm
    if best_cf_arm is None:
        v_ff = 'corpus_ff_volume_too_high'
    else:
        ff050 = _scalar_val(p_arms, best_cf_arm, 'unperturbed_ff_per_doc_at_p050')
        rec5ff = _box_val(p_arms, best_cf_arm, 'recall_at_5ff_per_doc', 'figure')
        ff080 = _scalar_val(p_arms, best_cf_arm, 'unperturbed_ff_per_doc_at_p080')
        rec080 = _box_val(p_arms, best_cf_arm, 'recall_at_p080', 'figure')
        cond_actionable = (
            (_is_finite_num(ff050) and float(ff050) <= 5.0)
            or (_is_finite_num(rec5ff) and float(rec5ff) >= 0.50)
        )
        cond_high_conf = (
            _is_finite_num(ff080) and float(ff080) <= 5.0
            and _is_finite_num(rec080) and float(rec080) >= 0.40
        )
        if cond_actionable:
            v_ff = 'actionable_corpus_ff_volume'
        elif cond_high_conf:
            v_ff = 'high_conf_actionable_ff_volume'
        else:
            v_ff = 'corpus_ff_volume_too_high'

    # 4. g06_topic_confound_cross_family_verdict
    best_any_arm: str | None = None
    best_any_roc = -math.inf
    for arm in EVAL_ARMS_UNSEEN:
        rf = _box_val(p_arms, arm, 'roc_auc', 'figure')
        if _is_finite_num(rf) and float(rf) > best_any_roc:
            best_any_roc = float(rf)
            best_any_arm = arm
    if best_any_arm is not None:
        b_roc = _box_val(p_arms, best_any_arm, 'roc_auc', 'figure')
        b_lo = _box_val(p_arms, best_any_arm, 'roc_auc', 'ci_lo')
        b_rt = _box_val(p_arms, best_any_arm, 'abs_pearson_r_with_topic_cosine', 'figure')
        if (
            _is_finite_num(b_roc) and _is_finite_num(b_lo) and _is_finite_num(b_rt)
            and float(b_roc) >= 0.65 and float(b_lo) >= 0.60 and float(b_rt) <= 0.25
        ):
            v_topic = 'content_controlled_cross_family'
        else:
            v_topic = 'topic_confounded_or_weak'
    else:
        v_topic = 'topic_confounded_or_weak'

    return {
        'g06_cross_family_transfer_verdict': v_transfer,
        'g06_lofo_multifamily_gain_verdict': v_lofo,
        'g06_unperturbed_ff_volume_verdict': v_ff,
        'g06_topic_confound_cross_family_verdict': v_topic,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    mv106_dir: Path = MV106_DIR,
    mv109_dir: Path = MV109_DIR,
    model_dir: Path = MODEL_DIR,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 Stage 4: MV-106/MV-109 parity lock, cross-family transfer, 6,037-sentence FF audit, & 4-axis verdicts."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir, mv106_dir=mv106_dir,
        mv109_dir=mv109_dir, model_dir=model_dir, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    frz_sha = ver['freeze_sha256']

    ds = mv109._load_mv106_both_valid_dataset(mv106_dir)
    mv106_results = mtm._load_json(Path(mv106_dir) / 'results.json', 'mv106/results.json')
    natural = _load_mv84_natural_sentences(mv84_dir)

    item_ids = ds['item_ids']
    item_docs = ds['item_docs']
    eval_idxs = np.asarray([int(it['eval_idx']) for it in ds['sel_items']], dtype=np.int64)
    folds = ds['folds']
    topic_cos = ds['topic_cos']
    n_both = len(item_ids)
    all_docs = natural['all_docs']
    nat_folds = natural['fold_ids']
    nat_docs = natural['doc_ids']

    # 1. Verify MV-106 & MV-109 <= 1e-12 parity
    mv106_scores = mv106._score_all_arms_oof(
        ds['orig_vecs'], ds['q4_vecs'], ds['q38_vecs'], ds['mu_per_item'],
        ds['orig_rg04'], ds['q4_rg04'], ds['q38_rg04'],
        ds['roles'], folds, item_docs, n_folds=N_FOLDS,
    )
    active_docs = sorted(set(item_docs))
    boot_w_full = mv106._build_doc_boot_weights(item_docs, active_docs, bootstrap_draws, BOOT_SEED)

    c438_b, rc438_b = mv106._evaluate_regime_single(mv106_scores['cross_qwen4_to_qwen38'], topic_cos, boot_w_full)
    c384_b, rc384_b = mv106._evaluate_regime_single(mv106_scores['cross_qwen38_to_qwen4'], topic_cos, boot_w_full)
    sq4_b, rsq4_b = mv106._evaluate_regime_single(mv106_scores['same_qwen4'], topic_cos, boot_w_full)
    sq38_b, rsq38_b = mv106._evaluate_regime_single(mv106_scores['same_qwen38'], topic_cos, boot_w_full)
    pc_b = mv106._evaluate_pooled_regime(rc438_b, rc384_b)
    ps_b = mv106._evaluate_pooled_regime(rsq4_b, rsq38_b)

    # Remap to mv109._verify_mv106_parity expected keys
    def _remap_mv106(reg_dict: dict) -> dict:
        return {
            'arms': {
                'mv106_bge_doc_centred_logreg_oof': reg_dict['arms']['bge_doc_centred_logreg_oof'],
                'mv106_combined_all_oof': reg_dict['arms']['combined_all_oof'],
            }
        }

    mv106_parity = mv109._verify_mv106_parity(
        mv106_results,
        n_both,
        {
            'pooled_cross_generator': _remap_mv106(pc_b),
            'pooled_same_generator': _remap_mv106(ps_b),
            'cross_qwen4_to_qwen38': _remap_mv106(c438_b),
            'cross_qwen38_to_qwen4': _remap_mv106(c384_b),
        },
    )
    mv109_parity = _verify_mv109_parity(mv109_dir, ds, boot_w_full)

    # 2. Load cross-family embeddings & verify summary/metadata
    emb_sum = mtm._load_json(out / 'embed_summary.json', 'mv120/embed_summary.json')
    if emb_sum.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: embed_summary.json freeze_sha256 mismatch')
    emb_path = out / 'cross_family_embeddings.npz'
    if mtm._sha256_file(emb_path) != emb_sum.get('embeddings_sha256'):
        raise SystemExit('refused: cross_family_embeddings.npz sha256 mismatch vs embed_summary.json')
    with np.load(emb_path, allow_pickle=False) as enpz:
        if [str(x) for x in enpz['item_ids'].tolist()] != item_ids:
            raise SystemExit('refused: cross_family_embeddings.npz item_ids mismatch')
        gemma_vecs = np.asarray(enpz['gemma_26b_vecs'], dtype=np.float64)
        granite_vecs = np.asarray(enpz['granite_30b_vecs'], dtype=np.float64)
        gemma_mask = np.asarray(enpz['gemma_26b_valid_mask'], dtype=bool)
        granite_mask = np.asarray(enpz['granite_30b_valid_mask'], dtype=bool)

    # 3. Load ModernBERT cross-family OOF predictions & cross-check ALL embedded metadata
    fit_sum = mtm._load_json(out / 'fit_summary.json', 'mv120/fit_summary.json')
    if fit_sum.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    oof_path = out / 'cross_family_oof_predictions.npz'
    if mtm._sha256_file(oof_path) != fit_sum.get('oof_predictions_sha256'):
        raise SystemExit('refused: cross_family_oof_predictions.npz sha256 mismatch vs fit_summary.json')

    mb_pair_probs: dict[str, dict[str, np.ndarray]] = {}
    mb_nat_probs: dict[str, np.ndarray] = {}
    with np.load(oof_path, allow_pickle=False) as onpz:
        if [str(x) for x in onpz['item_ids'].tolist()] != item_ids:
            raise SystemExit('refused: cross_family_oof_predictions.npz item_ids mismatch')
        if not np.array_equal(np.asarray(onpz['eval_idxs'], dtype=np.int64), eval_idxs):
            raise SystemExit('refused: cross_family_oof_predictions.npz eval_idxs mismatch')
        if not np.array_equal(np.asarray(onpz['fold_ids'], dtype=np.int64), folds):
            raise SystemExit('refused: cross_family_oof_predictions.npz fold_ids mismatch')
        if [str(x) for x in onpz['doc_ids'].tolist()] != item_docs:
            raise SystemExit('refused: cross_family_oof_predictions.npz doc_ids mismatch')
        if not np.array_equal(np.asarray(onpz['gemma_26b_valid_mask'], dtype=bool), gemma_mask):
            raise SystemExit('refused: cross_family_oof_predictions.npz gemma_26b_valid_mask mismatch')
        if not np.array_equal(np.asarray(onpz['granite_30b_valid_mask'], dtype=bool), granite_mask):
            raise SystemExit('refused: cross_family_oof_predictions.npz granite_30b_valid_mask mismatch')
        if not np.array_equal(np.asarray(onpz['natural_eval_idxs'], dtype=np.int64), natural['eval_idxs']):
            raise SystemExit('refused: cross_family_oof_predictions.npz natural_eval_idxs mismatch')
        if not np.array_equal(np.asarray(onpz['natural_fold_ids'], dtype=np.int64), nat_folds):
            raise SystemExit('refused: cross_family_oof_predictions.npz natural_fold_ids mismatch')
        if [str(x) for x in onpz['natural_doc_ids'].tolist()] != nat_docs:
            raise SystemExit('refused: cross_family_oof_predictions.npz natural_doc_ids mismatch')
        for reg in FIT_REGIMES:
            mb_pair_probs[reg] = {
                k: np.asarray(onpz[f'{reg}__{k}_probs'], dtype=np.float64)
                for k in ('orig', *ALL_GENERATORS)
            }
            mb_nat_probs[reg] = np.asarray(onpz[f'{reg}__natural_probs'], dtype=np.float64)

    # 4. Compute BGE-M3 doc-centred logreg cross-family transfer baseline
    with np.load(Path(mv92_dir) / 'vectors.npz', allow_pickle=False) as vnpz:
        nat_bge_vecs = np.asarray(vnpz['bge_m3_indep'], dtype=np.float64)
    if nat_bge_vecs.shape[0] != len(nat_docs):
        raise SystemExit(f'refused: mv92/vectors.npz rows {nat_bge_vecs.shape[0]} != natural sentences {len(nat_docs)}')
    doc_to_mean = {d: ds['mu_per_item'][i] for i, d in enumerate(item_docs)}
    # Fallback to computing doc mean directly from nat_bge_vecs for any doc not in item_docs
    nat_bge_unit = mv106._l2_normalize_rows(nat_bge_vecs)
    for d in all_docs:
        if d not in doc_to_mean:
            d_idxs = [j for j, nd in enumerate(nat_docs) if nd == d]
            doc_to_mean[d] = nat_bge_unit[d_idxs].mean(axis=0)
    nat_mu = np.asarray([doc_to_mean[d] for d in nat_docs], dtype=np.float64)

    valid_masks = {
        'qwen4_35b': np.ones(n_both, dtype=bool),
        'qwen38_27b': np.ones(n_both, dtype=bool),
        'gemma_26b': gemma_mask,
        'granite_30b': granite_mask,
    }
    bge_pair_probs, bge_nat_probs = _score_bge_cross_family_oof(
        ds['orig_vecs'],
        {
            'qwen4_35b': ds['q4_vecs'],
            'qwen38_27b': ds['q38_vecs'],
            'gemma_26b': gemma_vecs,
            'granite_30b': granite_vecs,
        },
        valid_masks,
        ds['mu_per_item'],
        folds,
        nat_bge_vecs,
        nat_mu,
        nat_folds,
    )

    # 5. Evaluate unseen non-Qwen targets: gemma_26b, granite_30b, and pooled_unseen_gemma_granite
    def _eval_unseen_target(target_gen: str, lofo_regime: str) -> tuple[dict, dict, dict]:
        mask = valid_masks[target_gen]
        idx = np.where(mask)[0]
        sub_docs = [item_docs[i] for i in idx]
        sub_folds = folds[idx]
        sub_tc = topic_cos[idx]
        sub_boot_w = boot_w_full[:, idx]

        arm_scores = {
            'bge_doc_centred_qwen_only': {
                'orig': bge_pair_probs['qwen_only']['orig'][idx],
                'rew': bge_pair_probs['qwen_only'][target_gen][idx],
            },
            'bge_doc_centred_lofo': {
                'orig': bge_pair_probs[lofo_regime]['orig'][idx],
                'rew': bge_pair_probs[lofo_regime][target_gen][idx],
            },
            'modernbert_qwen_only': {
                'orig': mb_pair_probs['qwen_only']['orig'][idx],
                'rew': mb_pair_probs['qwen_only'][target_gen][idx],
            },
            'modernbert_lofo_multifamily': {
                'orig': mb_pair_probs[lofo_regime]['orig'][idx],
                'rew': mb_pair_probs[lofo_regime][target_gen][idx],
            },
        }
        arm_nat_map = {
            'bge_doc_centred_qwen_only': bge_nat_probs['qwen_only'],
            'bge_doc_centred_lofo': bge_nat_probs[lofo_regime],
            'modernbert_qwen_only': mb_nat_probs['qwen_only'],
            'modernbert_lofo_multifamily': mb_nat_probs[lofo_regime],
        }

        reg_out, raw_draws = mv109._evaluate_regime_arms(arm_scores, EVAL_ARMS_UNSEEN, sub_tc, sub_boot_w)
        ff_raw: dict[str, dict] = {}
        for arm in EVAL_ARMS_UNSEEN:
            ff_info = _compute_corpus_ff_and_recall(
                arm_scores[arm]['rew'],
                sub_folds,
                sub_docs,
                arm_nat_map[arm],
                nat_folds,
                nat_docs,
                all_docs,
                sub_boot_w,
            )
            ff_raw[arm] = ff_info
            for k_ff, v_ff in ff_info.items():
                if k_ff != '_raw_recalls':
                    reg_out['arms'][arm][k_ff] = v_ff
        reg_out['n_valid_pairs'] = int(len(idx))
        return reg_out, raw_draws, ff_raw

    gemma_eval, raw_gemma, ff_gemma = _eval_unseen_target('gemma_26b', 'lofo_train_qwen_granite')
    granite_eval, raw_granite, ff_granite = _eval_unseen_target('granite_30b', 'lofo_train_qwen_gemma')
    pooled_unseen = mv109._evaluate_pooled_arms(raw_gemma, raw_granite, EVAL_ARMS_UNSEEN, PAIRED_DIFF_SPECS)

    # Macro-average FF/doc and OOF recalls across gemma_26b and granite_30b per bootstrap draw
    for arm in EVAL_ARMS_UNSEEN:
        fg, fgr = ff_gemma[arm], ff_granite[arm]
        for tag, _ in FIXED_THRESHOLDS:
            pooled_unseen['arms'][arm][f'unperturbed_ff_per_doc_at_{tag}'] = 0.5 * (
                fg[f'unperturbed_ff_per_doc_at_{tag}'] + fgr[f'unperturbed_ff_per_doc_at_{tag}']
            )
            p1, d1 = fg['_raw_recalls'][f'recall_at_{tag}']
            p2, d2 = fgr['_raw_recalls'][f'recall_at_{tag}']
            pt = 0.5 * (p1 + p2) if (_is_finite_num(p1) and _is_finite_num(p2)) else None
            dr = [0.5 * (a + b) for a, b in zip(d1, d2) if _is_finite_num(a) and _is_finite_num(b)]
            pooled_unseen['arms'][arm][f'recall_at_{tag}'] = mv106._summarize_boot(pt, dr)
        for tag, _ in CALIBRATED_FF_BUDGETS:
            pooled_unseen['arms'][arm][f'achieved_unperturbed_ff_per_doc_at_{tag}'] = 0.5 * (
                fg[f'achieved_unperturbed_ff_per_doc_at_{tag}'] + fgr[f'achieved_unperturbed_ff_per_doc_at_{tag}']
            )
            p1, d1 = fg['_raw_recalls'][f'recall_at_{tag}_per_doc']
            p2, d2 = fgr['_raw_recalls'][f'recall_at_{tag}_per_doc']
            pt = 0.5 * (p1 + p2) if (_is_finite_num(p1) and _is_finite_num(p2)) else None
            dr = [0.5 * (a + b) for a, b in zip(d1, d2) if _is_finite_num(a) and _is_finite_num(b)]
            pooled_unseen['arms'][arm][f'recall_at_{tag}_per_doc'] = mv106._summarize_boot(pt, dr)

    # 6. Evaluate lofo_train_gemma_granite on held-out unseen Qwen (qwen4_35b, qwen38_27b, pooled qwen)
    qwen_lofo_arms = ('bge_doc_centred_lofo_gemma_granite', 'modernbert_lofo_gemma_granite')
    q4_scores = {
        'bge_doc_centred_lofo_gemma_granite': {
            'orig': bge_pair_probs['lofo_train_gemma_granite']['orig'],
            'rew': bge_pair_probs['lofo_train_gemma_granite']['qwen4_35b'],
        },
        'modernbert_lofo_gemma_granite': {
            'orig': mb_pair_probs['lofo_train_gemma_granite']['orig'],
            'rew': mb_pair_probs['lofo_train_gemma_granite']['qwen4_35b'],
        },
    }
    q38_scores = {
        'bge_doc_centred_lofo_gemma_granite': {
            'orig': bge_pair_probs['lofo_train_gemma_granite']['orig'],
            'rew': bge_pair_probs['lofo_train_gemma_granite']['qwen38_27b'],
        },
        'modernbert_lofo_gemma_granite': {
            'orig': mb_pair_probs['lofo_train_gemma_granite']['orig'],
            'rew': mb_pair_probs['lofo_train_gemma_granite']['qwen38_27b'],
        },
    }
    q4_eval, rq4 = mv109._evaluate_regime_arms(q4_scores, qwen_lofo_arms, topic_cos, boot_w_full)
    q38_eval, rq38 = mv109._evaluate_regime_arms(q38_scores, qwen_lofo_arms, topic_cos, boot_w_full)
    pooled_qwen_from_gg = mv109._evaluate_pooled_arms(rq4, rq38, qwen_lofo_arms, ())

    # 7. Verdicts (exhaustive 4-axis fail-closed)
    verdicts = evaluate_verdicts(pooled_unseen, gemma_eval, granite_eval)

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
        'n_both_valid_mv106': n_both,
        'n_gemma_26b_valid': int(np.sum(gemma_mask)),
        'n_granite_30b_valid': int(np.sum(granite_mask)),
        'n_all_four_valid': int(np.sum(gemma_mask & granite_mask)),
        'n_natural_sentences': len(nat_docs),
        'parity_checks': {
            'mv106': mv106_parity,
            'mv109': mv109_parity,
        },
        'gemma_26b': gemma_eval,
        'granite_30b': granite_eval,
        'pooled_unseen_gemma_granite': pooled_unseen,
        'lofo_gemma_granite_on_qwen': {
            'qwen4_35b': q4_eval,
            'qwen38_27b': q38_eval,
            'pooled_qwen': pooled_qwen_from_gg,
        },
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-120: D-112 G-06 Cross-Family Generalization (gemma-26b + granite-4.1-30b) & Corpus FF Audit',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv92-dir', type=Path, default=MV92_DIR)
        p.add_argument('--mv106-dir', type=Path, default=MV106_DIR)
        p.add_argument('--mv109-dir', type=Path, default=MV109_DIR)
        p.add_argument('--model-dir', type=Path, default=MODEL_DIR)
        p.add_argument('--bge-dir', type=Path, default=BGE_M3_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'generate', 'embed-rewrites', 'fit', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'generate':
            sp.add_argument('--model-arm', required=True, choices=list(MODEL_ARMS))
            sp.add_argument('--base-url', default=None)
            sp.add_argument('--model', default=None)
        elif name == 'embed-rewrites':
            sp.add_argument('--device', default=EMBED_DEVICE_DEFAULT)
            sp.add_argument('--batch-size', type=int, default=EMBED_BATCH_SIZE)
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
        mv92_dir=args.mv92_dir,
        mv106_dir=args.mv106_dir,
        mv109_dir=args.mv109_dir,
        model_dir=args.model_dir,
        bge_dir=args.bge_dir,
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
    elif args.cmd == 'generate':
        res = generate(args.model_arm, **common, base_url=args.base_url, model=args.model)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'model_arm': res['model_arm'],
            'model': res['model'],
            'n_valid': res['n_valid'],
            'n_total': res['n_total'],
            'valid_rate': res['valid_rate'],
        }))
    elif args.cmd == 'embed-rewrites':
        res = embed_rewrites(**common, device=args.device, batch_size=args.batch_size)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'device': res['device'],
            'n_gemma_26b_valid': res['n_gemma_26b_valid'],
            'n_granite_30b_valid': res['n_granite_30b_valid'],
            'parity_max_abs_diff': res['parity_max_abs_diff'],
            'parity_min_cosine': res['parity_min_cosine'],
        }))
    elif args.cmd == 'fit':
        res = fit(**common, epochs=args.epochs, batch_size=args.batch_size)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_pairs': res['n_pairs'],
            'n_natural_sentences': res['n_natural_sentences'],
            'regimes': res['regimes'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_natural_sentences': res['n_natural_sentences'],
            'parity_mv106_max_abs_diff': res['parity_checks']['mv106']['max_abs_diff'],
            'parity_mv109_max_abs_diff': res['parity_checks']['mv109']['max_abs_diff'],
            'verdicts': res['verdicts'],
        }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
