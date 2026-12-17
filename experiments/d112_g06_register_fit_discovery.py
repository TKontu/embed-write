"""MV-106: D-112 G-06 Content-Controlled Register-Fit Discovery — Cross-Generator Local LLM Default-Style
Rewrites (qwen4-35b-a3b-iq4 + qwen3.8-27b-hq) & 5-Fold Doc-Held-Out Style-Profile / Classifier /
Surface-Feature Benchmark.

First operational measurement of G-06 register fit (docs/todo-01-experiments.md G-06.1-G-06.3, RG-01-RG-05)
on the 24-doc 5x MV-84 discovery corpus (6,037 zero-overlap eval sentences / 5 verbatim document folds,
private test_half completely untouched, 100% offline invariant I9, $0.00 USD cloud spend).

Constructs a deterministic balanced role-stratified draw of up to 480 eligible corpus sentences
(<= 20 per doc across 24 docs, strictly substantive MV-84 roles), rewrites each sentence into plain
neutral default LLM prose with two independent local RTX 3090 models (qwen4-35b-a3b-iq4 + qwen3.8-27b-hq)
under strict SP-04 bidirectional numerical preservation, length-ratio, and non-identical checks, encodes
all originals and valid rewrites offline with BAAI/bge-m3 (with parity check vs pinned mv92-r313/vectors.npz),
and evaluates 7 strictly 5-fold doc-held-out OOF arms across same-generator and cross-generator regimes:
1. ``bge_genre_profile_dist`` (RG-01/RG-05 cosine distance to training-fold per-role corpus centroid)
2. ``bge_doc_centred_profile_dist`` (same on topic-removed v_doc_centred = l2_norm(v - mu_d))
3. ``bge_corpus_vs_llm_logreg_oof`` (RG-03 5-fold OOF L2-logistic on raw BGE-M3 vectors)
4. ``bge_doc_centred_logreg_oof`` (RG-03 on topic-removed v_doc_centred)
5. ``rg04_surface_features_logreg_oof`` (RG-04 5-fold OOF L2-logistic on surface features)
6. ``combined_bge_profile_clf_oof`` (G-06.2 nested inner-fold OOF fusion of profile + BGE classifiers)
7. ``combined_all_oof`` (nested inner-fold OOF fusion of profile + BGE classifiers + RG-04 surface features)

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110,
D-112, D-115, I9) — NOT a G-06 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator
judgment, keeps private test_half completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 17 pinned upstream
files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER
load model weights, run 0 GPU fits, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private
file: ``/work/embed-write/output/moves/mv106-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-06 passes::

    python -m experiments.d112_g06_register_fit_discovery freeze --out /work/embed-write/output/moves/mv106-r313
    python -m experiments.d112_g06_register_fit_discovery verify-freeze --out /work/embed-write/output/moves/mv106-r313
    python -m experiments.d112_g06_register_fit_discovery build-pairs --out /work/embed-write/output/moves/mv106-r313
    python -m experiments.d112_g06_register_fit_discovery rewrite --model-arm qwen4_35b --out /work/embed-write/output/moves/mv106-r313
    python -m experiments.d112_g06_register_fit_discovery rewrite --model-arm qwen38_27b --out /work/embed-write/output/moves/mv106-r313
    python -m experiments.d112_g06_register_fit_discovery embed-rewrites --out /work/embed-write/output/moves/mv106-r313
    python -m experiments.d112_g06_register_fit_discovery evaluate --out /work/embed-write/output/moves/mv106-r313
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Callable

import numpy as np

from analysis import numbers as sp04
from analysis import register_features as rg04
from analysis import register_profile as rg01
from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g03_embedding_discovery as mv92
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_placement_discovery as pd
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-106'
GATE = 'd112_g06_register_fit_discovery'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g06-register-fit-discovery-v1'

MV84_DIR = mv92.MV84_DIR
MV92_DIR = mv92.OUT
UNITS_PATH = mv92.UNITS_PATH
BGE_M3_DIR = mv92.BGE_M3_DIR
OUT = Path('/work/embed-write/output/moves/mv106-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = ('qwen4_35b', 'qwen38_27b')
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'estimate': '90m',
        'max_tokens': 16384,
    },
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'estimate': '120m',
        'max_tokens': 8192,
    },
}

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'pairs_manifest.json',
    'rewrites_qwen4_35b.jsonl',
    'rewrite_summary_qwen4_35b.json',
    'rewrites_qwen38_27b.jsonl',
    'rewrite_summary_qwen38_27b.json',
    'rewrite_embeddings.npz',
    'embed_summary.json',
    'results.json',
)

MV84_PINNED_FILES = mv104.MV84_PINNED_FILES
MV92_PINNED_FILES = mv104.MV92_PINNED_FILES
V3_UNITS_PINNED_FILES = ('units-sentence.jsonl',)
BGE_M3_PINNED_FILES = mv92.BGE_M3_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': dict(mv104.DEFAULT_EXPECTED_SHA256['mv84']),
    'mv92': dict(mv104.DEFAULT_EXPECTED_SHA256['mv92']),
    'v3_units': dict(mv92.V3_UNITS_SHA256),
    'bge_m3': dict(mv92.BGE_M3_SHA256),
}

N_FOLDS = rescue.N_FOLDS  # 5
SUBSTANTIVE_ROLES_COUNT = g05.SUBSTANTIVE_ROLES  # 8

MIN_WORD_COUNT = 12
MAX_WORD_COUNT = 60
MAX_DIGIT_TOKEN_SHARE = 0.35
MAX_PER_DOC = 20
MAX_PAIRS = 480
MIN_SAMPLED_PAIRS = 240
MIN_SAMPLED_DOCS = 20

DRAW_SEED = 106001
QUERY_SHUFFLE_SEED = 106002
BOOT_SEED = 106100
BOOTSTRAP_DRAWS = 2000

TEMPERATURE = slow.TEMPERATURE  # 0.0
MAX_TOKENS_BY_ARM: dict[str, int] = {
    arm: int(spec['max_tokens']) for arm, spec in MODEL_ARM_SPECS.items()
}
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

REWRITE_MAX_CHARS = 2000
MIN_LENGTH_RATIO = 0.50
MAX_LENGTH_RATIO = 2.00
MIN_VALID_RATE = 0.85

EMBED_BATCH_SIZE = 32
EMBED_MAX_LENGTH = 512
EMBED_PARITY_MAX_ABS_DIFF = 1e-3
EMBED_PARITY_MIN_COSINE = 0.9999

LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
STD_ATOL = rescue.STD_ATOL
TIE_ATOL = 1e-12
MIN_ROLE_SUPPORT = 5

EVAL_ARMS = (
    'bge_genre_profile_dist',
    'bge_doc_centred_profile_dist',
    'bge_corpus_vs_llm_logreg_oof',
    'bge_doc_centred_logreg_oof',
    'rg04_surface_features_logreg_oof',
    'combined_bge_profile_clf_oof',
    'combined_all_oof',
)

PAIRED_DIFF_SPECS: tuple[tuple[str, str, str], ...] = (
    ('combined_all_oof_minus_bge_genre_profile_dist', 'combined_all_oof', 'bge_genre_profile_dist'),
    ('combined_all_oof_minus_rg04_surface_features_logreg_oof', 'combined_all_oof', 'rg04_surface_features_logreg_oof'),
    ('combined_all_oof_minus_bge_doc_centred_logreg_oof', 'combined_all_oof', 'bge_doc_centred_logreg_oof'),
    ('combined_bge_profile_clf_oof_minus_bge_genre_profile_dist', 'combined_bge_profile_clf_oof', 'bge_genre_profile_dist'),
    ('bge_doc_centred_logreg_oof_minus_rg04_surface_features_logreg_oof', 'bge_doc_centred_logreg_oof', 'rg04_surface_features_logreg_oof'),
    ('bge_doc_centred_logreg_oof_minus_bge_genre_profile_dist', 'bge_doc_centred_logreg_oof', 'bge_genre_profile_dist'),
    ('bge_corpus_vs_llm_logreg_oof_minus_bge_genre_profile_dist', 'bge_corpus_vs_llm_logreg_oof', 'bge_genre_profile_dist'),
    ('bge_doc_centred_logreg_oof_minus_bge_corpus_vs_llm_logreg_oof', 'bge_doc_centred_logreg_oof', 'bge_corpus_vs_llm_logreg_oof'),
    ('bge_doc_centred_profile_dist_minus_bge_genre_profile_dist', 'bge_doc_centred_profile_dist', 'bge_genre_profile_dist'),
)

REWRITE_SYSTEM_PROMPT = (
    'You are a careful prose editor. Rewrite the single input sentence in clear, plain, neutral '
    'default prose while keeping EVERY factual claim, named entity, relationship, and numerical '
    'quantity and unit completely intact.\n'
    'Rules:\n'
    '1. Change wording and phrasing style so the rewritten sentence is NOT verbatim identical to the input.\n'
    '2. Preserve every numerical value and unit exactly; never drop, alter, or invent numbers or facts.\n'
    '3. Keep the output as a single plain-text block of comparable length (roughly 0.5x to 2.0x words).\n'
    '4. Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"rewritten_sentence": "<string>"}'
)

REWRITE_USER_TEMPLATE = (
    'Rewrite the following sentence in clear, plain, neutral default prose while keeping every '
    'factual claim, entity, and numerical quantity/unit intact:\n\n'
    '<<<SENTENCE>>>\n{sentence}\n<<</SENTENCE>>>\n\n'
    'Return ONLY the JSON object with key "rewritten_sentence".'
)

REWRITE_JSON_SCHEMA = {
    'name': 'mv106_default_style_rewrite',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'rewritten_sentence': {'type': 'string'},
        },
        'required': ['rewritten_sentence'],
        'additionalProperties': False,
    },
}

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-06 content-controlled register-fit discovery '
    '(cross-generator local LLM default-style rewrites with qwen4-35b-a3b-iq4 + qwen3.8-27b-hq, '
    '100% offline I9, $0.00 USD, Round 212, D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, '
    'D-108, D-110, D-112, D-115, I9) on the 24-doc 5x MV-84 discovery corpus (5 verbatim document folds, '
    'private test_half completely untouched). NOT a G-06 pass and NOT MV-46 final operator-edited scheme; '
    'carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-106 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 rewrite for qwen4_35b and qwen38_27b must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'g06_register_bar_verdict': {
        'target': '7 arms on pooled same-generator and pooled cross-generator 5-fold doc-held-out OOF ROC-AUC',
        'clears_g06_bar_cross_generator': (
            'any of the 7 arms simultaneously achieves pooled same-generator roc_auc >= 0.80 (ci_lo >= 0.75) '
            'AND pooled cross-generator roc_auc >= 0.80 (ci_lo >= 0.75)'
        ),
        'clears_g06_bar_same_generator_only': (
            'else if any of the 7 arms achieves pooled same-generator roc_auc >= 0.80 (ci_lo >= 0.75)'
        ),
        'below_g06_bar': 'otherwise',
    },
    'g06_topic_confound_verdict': {
        'target': 'bge_doc_centred_logreg_oof or combined_all_oof on pooled cross-generator ROC-AUC & within-pair accuracy',
        'style_survives_topic_removal': (
            'bge_doc_centred_logreg_oof OR combined_all_oof achieves pooled cross-generator '
            'roc_auc >= 0.75 (ci_lo > 0.70) AND within_pair_accuracy >= 0.75'
        ),
        'partially_topic_confounded': (
            'else if bge_doc_centred_logreg_oof OR combined_all_oof achieves pooled cross-generator '
            'roc_auc >= 0.65 (ci_lo > 0.55)'
        ),
        'topic_dominated_or_null': 'otherwise',
    },
    'g06_arm_comparison_verdict': {
        'target': 'Pooled cross-generator paired delta ROC-AUC 95% cluster bootstrap CIs',
        'combined_beats_profile_and_surface': (
            'combined_all_oof achieves pooled cross-generator delta_roc_auc.ci_lo > 0.0 vs BOTH '
            'bge_genre_profile_dist AND rg04_surface_features_logreg_oof'
        ),
        'classifier_beats_profile_distance': (
            'else if bge_doc_centred_logreg_oof OR bge_corpus_vs_llm_logreg_oof achieves pooled '
            'cross-generator delta_roc_auc.ci_lo > 0.0 vs bge_genre_profile_dist'
        ),
        'profile_or_surface_competitive_or_mixed': 'otherwise',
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
        Path(rg04.__file__).name: mtm._sha256_file(rg04.__file__),
        Path(sp04.__file__).name: mtm._sha256_file(sp04.__file__),
        Path(rg01.__file__).name: mtm._sha256_file(rg01.__file__),
        Path(mv92.__file__).name: mtm._sha256_file(mv92.__file__),
        Path(mv104.__file__).name: mtm._sha256_file(mv104.__file__),
        Path(slow.__file__).name: mtm._sha256_file(slow.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'draw': DRAW_SEED,
        'query_shuffle': QUERY_SHUFFLE_SEED,
        'boot': BOOT_SEED,
    }


def _escape_ere(text: str) -> str:
    return re.sub(r'([.[\\*^$()+?{}|])', r'\\\1', text)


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
    note = f'embed-write MV-106 {arm} unload'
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
    cmds = {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-106 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_pairs': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write MV-106 build-pairs" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery build-pairs '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'rewrite_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-106 Step 2 rewrite {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery rewrite '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{arm}'] = build_d089_unload_command(arm, out=out)
    cmds['embed_rewrites'] = (
        '/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 15m -n "embed-write MV-106 embed-rewrites" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery embed-rewrites '
        f'--out {out}{rec_flag}'
    )
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-106 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_discovery evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return arr / safe


def _norm_ws_lower(text: str) -> str:
    return ' '.join(text.lower().split())


# --- Sentence Eligibility, Prompt Formatting & Content-Preservation Validation ------------------------------------

OUTSIDE_ROLE_NAMES = frozenset({'other', 'outside'})


def is_eligible_sentence(text: str, mv84_role: str) -> bool:
    """Filter eligible substantive prose sentences (12..60 words, capitalized, terminal punctuation, no URL, <=35% digit tokens)."""
    if not isinstance(text, str) or not isinstance(mv84_role, str):
        return False
    if mv84_role in OUTSIDE_ROLE_NAMES or not mv84_role.strip():
        return False
    s = text.strip()
    if not s:
        return False
    tokens = s.split()
    wc = len(tokens)
    if wc < MIN_WORD_COUNT or wc > MAX_WORD_COUNT:
        return False
    opening_quotes = '"\'\u201c\u2018'
    if not (s[0].isupper() or (s[0] in opening_quotes and len(s) >= 2 and s[1].isupper())):
        return False
    closing_quotes = '"\'\u201d\u2019)'
    ends_punct = s[-1] in '.!?' or (len(s) >= 2 and s[-1] in closing_quotes and s[-2] in '.!?')
    if not ends_punct:
        return False
    low = s.lower()
    if 'http' in low or 'www.' in low:
        return False
    digit_tokens = sum(1 for tok in tokens if any(ch.isdigit() for ch in tok))
    if (digit_tokens / wc) > MAX_DIGIT_TOKEN_SHARE:
        return False
    return True


def format_rewrite_prompt(item: dict) -> str:
    """Format strictly blinded rewrite prompt containing ONLY the sentence (zero doc IDs, section IDs, or role names)."""
    sent = str(item['original_text']).strip()
    if not sent:
        raise SystemExit(f'refused: empty original_text for {item.get("item_id")!r}')
    prompt = REWRITE_USER_TEMPLATE.format(sentence=sent)
    slow._assert_prompt_within_cap(REWRITE_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def validate_rewrite_schema(obj: dict) -> str | None:
    """Strictly validate JSON schema {'rewritten_sentence': str} (non-empty single-block <= 2000 chars)."""
    if not isinstance(obj, dict) or 'rewritten_sentence' not in obj:
        return None
    val = obj['rewritten_sentence']
    if not isinstance(val, str):
        return None
    cleaned = val.strip()
    if not cleaned or len(cleaned) > REWRITE_MAX_CHARS:
        return None
    if '\n\n' in cleaned or '\r\n\r\n' in cleaned:
        return None
    cleaned = ' '.join(cleaned.split())
    if not cleaned or len(cleaned) > REWRITE_MAX_CHARS:
        return None
    return cleaned


def validate_rewrite_content(original_text: str, rewritten_text: str | None) -> dict:
    """Fail-closed content-preservation check: schema, non-identical, length ratio [0.50, 2.00], bidirectional SP-04."""
    reasons: list[str] = []
    if not isinstance(rewritten_text, str) or not rewritten_text.strip() or len(rewritten_text.strip()) > REWRITE_MAX_CHARS:
        return {'valid': False, 'reasons': ['invalid_schema'], 'length_ratio': None}
    rew = ' '.join(rewritten_text.split())
    orig = ' '.join(original_text.split())
    if _norm_ws_lower(rew) == _norm_ws_lower(orig):
        reasons.append('identical')
    orig_words = orig.split()
    rew_words = rew.split()
    if not orig_words:
        return {'valid': False, 'reasons': ['invalid_original'], 'length_ratio': None}
    ratio = len(rew_words) / len(orig_words)
    if ratio < MIN_LENGTH_RATIO or ratio > MAX_LENGTH_RATIO:
        reasons.append('length_out_of_range')
    try:
        fwd = sp04.check_consistency(orig, [rew])
        bwd = sp04.check_consistency(rew, [orig])
        if not (fwd.ok and bwd.ok):
            reasons.append('number_mismatch')
    except ValueError:
        reasons.append('number_mismatch')
    return {
        'valid': len(reasons) == 0,
        'reasons': reasons,
        'length_ratio': float(ratio),
    }


def _synthetic_smoke_items() -> list[dict]:
    """2-item synthetic smoke batch run before any real corpus prompt."""
    return [
        {
            'item_id': 'smoke_rewrite_1',
            'original_text': (
                'Our synthetic smoke experiment recorded a 14.5 % gain in throughput across '
                '12 laboratory trials conducted at 25 degrees Celsius.'
            ),
        },
        {
            'item_id': 'smoke_rewrite_2',
            'original_text': (
                'Although the revised valve geometry may reduce turbulence, the prototype '
                'was tested only on 3 benchtop rigs over 48 hours.'
            ),
        },
    ]


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    units_path: Path = UNITS_PATH,
    bge_dir: Path = BGE_M3_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 17 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load, 0 weight loads)."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv92', Path(mv92_dir), MV92_PINNED_FILES),
        ('v3_units', Path(units_path).parent, (Path(units_path).name,)),
        ('bge_m3', Path(bge_dir), BGE_M3_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    units_path: Path = UNITS_PATH,
    bge_dir: Path = BGE_M3_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 17 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        units_path=units_path,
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
        'model_arms': MODEL_ARM_SPECS,
        'llm_spec': {
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'max_tokens_by_arm': MAX_TOKENS_BY_ARM,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 2,
            'strip_think_before_json': True,
            'd089_unload_required': True,
        },
        'prompts': {
            'blinded_sentence_only': True,
            'system': REWRITE_SYSTEM_PROMPT,
            'user_template': REWRITE_USER_TEMPLATE,
            'json_schema': REWRITE_JSON_SCHEMA,
        },
        'sampling_spec': {
            'min_word_count': MIN_WORD_COUNT,
            'max_word_count': MAX_WORD_COUNT,
            'max_digit_token_share': MAX_DIGIT_TOKEN_SHARE,
            'substantive_roles_only': True,
            'max_per_doc': MAX_PER_DOC,
            'max_pairs': MAX_PAIRS,
            'min_sampled_pairs': MIN_SAMPLED_PAIRS,
            'min_sampled_docs': MIN_SAMPLED_DOCS,
            'draw_seed': DRAW_SEED,
            'query_shuffle_seed': QUERY_SHUFFLE_SEED,
        },
        'content_preservation_spec': {
            'max_chars': REWRITE_MAX_CHARS,
            'non_identical_norm': True,
            'min_length_ratio': MIN_LENGTH_RATIO,
            'max_length_ratio': MAX_LENGTH_RATIO,
            'bidirectional_sp04_numbers': True,
            'min_valid_rate_both_generators': MIN_VALID_RATE,
        },
        'embedding_spec': {
            'model': 'BAAI/bge-m3',
            'local_files_only': True,
            'pooling': 'cls',
            'l2_normalized': True,
            'batch_size': EMBED_BATCH_SIZE,
            'max_length': EMBED_MAX_LENGTH,
            'parity_max_abs_diff': EMBED_PARITY_MAX_ABS_DIFF,
            'parity_min_cosine': EMBED_PARITY_MIN_COSINE,
        },
        'evaluation_spec': {
            'n_folds': N_FOLDS,
            'arms': list(EVAL_ARMS),
            'logistic_lambda': LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'min_role_support': MIN_ROLE_SUPPORT,
            'combined_stacking': 'nested_4fold_inner_oof_inside_each_outer_training_fold',
            'topic_centering': 'v_doc_centred = l2_norm(v - mu_d) using identical corpus doc mean mu_d for orig and rewrite',
            'rg04_features': list(rg04.FEATURES),
            'paired_diffs': [spec[0] for spec in PAIRED_DIFF_SPECS],
            'regimes': [
                'same_qwen4', 'same_qwen38', 'pooled_same_generator',
                'cross_qwen4_to_qwen38', 'cross_qwen38_to_qwen4', 'pooled_cross_generator',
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
    mv92_dir: Path = MV92_DIR,
    units_path: Path = UNITS_PATH,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-106 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ reads, 0 np.load, 0 weight loads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv106/freeze.json')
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
    req_groups = {'mv84', 'mv92', 'v3_units', 'bge_m3'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv92_dir=mv92_dir,
        units_path=units_path,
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


# --- Step 2 Data Alignment Helper (NEVER called in Step 1) --------------------------------------------------------

def _load_mv84_eval_rows(mv84_dir: Path) -> tuple[list[dict], list[str], dict[str, int], list[str]]:
    """Align mv84/{plan,sections_compat,table_compat,predictions.npz} 1-to-1."""
    mv84_dir = Path(mv84_dir)
    plan = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    role_classes = pd._extract_role_classes(plan, 'mv84')

    table_rows: list[dict] = []
    used_secs: set[tuple[str, str]] = set()
    fold_of_doc: dict[str, int] = {}
    with (mv84_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc, sec = str(row['doc']), str(row['section'])
            used_secs.add((doc, sec))
            fold_of_doc[doc] = int(row['fold'])
            table_rows.append(row)

    sec_meta_by_key: dict[tuple[str, str, int], tuple[int, str]] = {}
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
            for para in obj['paragraphs']:
                for text in para['frame']:
                    sec_meta_by_key[(doc, sec, local_sent)] = (global_idx, str(text))
                    local_sent += 1
                    global_idx += 1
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

    eval_rows: list[dict] = []
    for eval_idx, row in enumerate(table_rows):
        doc = str(row['doc'])
        sec = str(row['section'])
        sent = int(row['sentence'])
        key = (doc, sec, sent)
        if key not in sec_meta_by_key:
            raise SystemExit(f'refused: table_compat row {key} missing from sections_compat.jsonl')
        g_idx, text = sec_meta_by_key[key]
        r_vec = mean_role[g_idx]
        r_idx = int(np.argmax(r_vec))
        eval_rows.append({
            'eval_idx': eval_idx,
            'doc_id': doc,
            'section_id': sec,
            'sent_idx': sent,
            'fold': int(row['fold']),
            'mv84_role': role_classes[r_idx],
            'mv84_role_prob': float(np.clip(np.max(r_vec), 0.0, 1.0)),
            'word_count': len(text.strip().split()),
            'original_text': text.strip(),
        })

    substantive_roles = [r for r in role_classes if r not in OUTSIDE_ROLE_NAMES]
    return eval_rows, sorted(fold_of_doc), fold_of_doc, substantive_roles


# --- Step 2 Stage 1: build-pairs ----------------------------------------------------------------------------------

def build_pairs(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    units_path: Path = UNITS_PATH,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    max_per_doc: int = MAX_PER_DOC,
    max_pairs: int = MAX_PAIRS,
    min_sampled: int = MIN_SAMPLED_PAIRS,
    min_docs: int = MIN_SAMPLED_DOCS,
) -> dict:
    """Step 2 Stage 1: Deterministic balanced role-stratified draw of eligible corpus sentences."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    eval_rows, all_docs, _, substantive_roles = _load_mv84_eval_rows(mv84_dir)
    sub_set = set(substantive_roles)

    eligible_by_doc_role: dict[str, dict[str, list[dict]]] = {d: {} for d in all_docs}
    n_eligible = 0
    for r in eval_rows:
        if r['mv84_role'] in sub_set and is_eligible_sentence(r['original_text'], r['mv84_role']):
            n_eligible += 1
            eligible_by_doc_role[r['doc_id']].setdefault(r['mv84_role'], []).append(r)

    rng = random.Random(DRAW_SEED)
    sampled: list[dict] = []
    for doc_id in all_docs:
        role_map = eligible_by_doc_role[doc_id]
        avail_roles = sorted(role_map.keys())
        if not avail_roles:
            continue
        rng.shuffle(avail_roles)
        queues: dict[str, list[dict]] = {}
        for role in avail_roles:
            cands = list(role_map[role])
            rng.shuffle(cands)
            queues[role] = cands

        doc_drawn: list[dict] = []
        while len(doc_drawn) < max_per_doc:
            progressed = False
            for role in avail_roles:
                if len(doc_drawn) >= max_per_doc:
                    break
                if queues[role]:
                    doc_drawn.append(queues[role].pop(0))
                    progressed = True
            if not progressed:
                break
        sampled.extend(doc_drawn)

    if len(sampled) > max_pairs:
        rng.shuffle(sampled)
        sampled = sampled[:max_pairs]
        sampled.sort(key=lambda r: (r['doc_id'], r['eval_idx']))

    docs_rep = sorted({r['doc_id'] for r in sampled})
    if len(sampled) < min_sampled or len(docs_rep) < min_docs:
        raise SystemExit(
            f'refused: insufficient sampled pairs (n_sampled={len(sampled)} < {min_sampled} '
            f'or n_docs={len(docs_rep)} < {min_docs})'
        )

    items: list[dict] = []
    for idx, r in enumerate(sampled):
        items.append({
            'item_id': f'mv106_{idx:04d}',
            'eval_idx': int(r['eval_idx']),
            'doc_id': r['doc_id'],
            'fold': int(r['fold']),
            'section_id': r['section_id'],
            'sent_idx': int(r['sent_idx']),
            'mv84_role': r['mv84_role'],
            'mv84_role_prob': float(r['mv84_role_prob']),
            'word_count': int(r['word_count']),
            'original_text': r['original_text'],
        })

    query_order = [it['item_id'] for it in items]
    random.Random(QUERY_SHUFFLE_SEED).shuffle(query_order)

    counts_by_fold = Counter(int(it['fold']) for it in items)
    counts_by_role = Counter(str(it['mv84_role']) for it in items)
    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'draw_seed': DRAW_SEED,
        'query_shuffle_seed': QUERY_SHUFFLE_SEED,
        'max_per_doc': int(max_per_doc),
        'max_pairs': int(max_pairs),
        'n_eval_total': len(eval_rows),
        'n_eligible': n_eligible,
        'n_sampled': len(items),
        'n_docs_represented': len(docs_rep),
        'substantive_roles': substantive_roles,
        'counts_by_fold': {str(k): int(counts_by_fold.get(k, 0)) for k in range(N_FOLDS)},
        'counts_by_role': {r: int(counts_by_role.get(r, 0)) for r in substantive_roles},
        'query_order': query_order,
        'items': items,
    }
    ood._atomic_json(out / 'pairs_manifest.json', manifest)
    return manifest


# --- Step 2 Stage 2: rewrite (Local RTX 3090 LLM via $GQ_MODEL) ---------------------------------------------------

def _load_latest_rewrite_journal(journal_path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if not journal_path.is_file():
        return latest
    for row in ood._read_jsonl(journal_path, journal_path.name):
        iid = row.get('item_id')
        if isinstance(iid, str):
            latest[iid] = row
    return latest


def rewrite(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    units_path: Path = UNITS_PATH,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2 Stage 2: Generate default-style rewrites via local RTX 3090 LLM with SP-04 content checks."""
    if model_arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model_arm {model_arm!r}; expected one of {list(MODEL_ARMS)}')
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    resolved_url, api_key, is_loopback = slow._resolve_gateway_config(base_url)
    lease_id = slow._active_lease_id()
    env_model = (os.environ.get('GQ_MODEL') or '').strip()
    expected_base = str(MODEL_ARM_SPECS[model_arm]['claim']).removeprefix('llm=')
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
        resolved_model = model or env_model or str(MODEL_ARM_SPECS[model_arm]['default_alias'])
    arm_max_tokens = int(MODEL_ARM_SPECS[model_arm]['max_tokens'])

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv106/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    items_by_id = {it['item_id']: it for it in manifest['items']}
    ordered_items = [items_by_id[iid] for iid in manifest['query_order']]

    journal_path = out / f'rewrites_{model_arm}.jsonl'
    existing = _load_latest_rewrite_journal(journal_path)
    done_ids = {iid for iid, row in existing.items() if row.get('status') == 'ok'}

    pending = [it for it in ordered_items if it['item_id'] not in done_ids]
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
        usr_p = format_rewrite_prompt(item)
        prompt_chars = slow._assert_prompt_within_cap(REWRITE_SYSTEM_PROMPT, usr_p, cap=PROMPT_MAX_CHARS)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                REWRITE_SYSTEM_PROMPT,
                usr_p,
                json_schema=REWRITE_JSON_SCHEMA,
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
            rew_text = validate_rewrite_schema(obj) if obj is not None else None
            if rew_text is not None:
                cval = validate_rewrite_content(item['original_text'], rew_text)
                return rew_text, {
                    'item_id': item['item_id'],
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
            'item_id': item['item_id'],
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

    # Synthetic 2-item smoke batch before any real corpus prompt
    if pending:
        for s_item in _synthetic_smoke_items():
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

    # Recompute exact summary over all manifest items from full journal
    final_map = _load_latest_rewrite_journal(journal_path)
    n_total = len(ordered_items)
    n_ok = 0
    n_valid = 0
    n_failed = 0
    n_truncated = 0
    n_identical = 0
    n_length_out_of_range = 0
    n_number_mismatch = 0
    for it in ordered_items:
        row = final_map.get(it['item_id'])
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
        'model': resolved_model,
        'max_tokens': arm_max_tokens,
        'lease_id': lease_id,
        'smoke_ok': smoke_ok,
        'n_total': n_total,
        'n_ok': n_ok,
        'n_valid': n_valid,
        'valid_rate': float(valid_rate),
        'n_failed': n_failed,
        'n_truncated': n_truncated,
        'n_identical': n_identical,
        'n_length_out_of_range': n_length_out_of_range,
        'n_number_mismatch': n_number_mismatch,
        'queried_this_run': len(pending),
        **counters,
    }
    ood._atomic_json(out / f'rewrite_summary_{model_arm}.json', summary)
    return summary


# --- Step 2 Stage 3: embed-rewrites (Offline BAAI/bge-m3 + RG-04 features) ----------------------------------------

def encode_texts_bge_m3(
    texts: list[str],
    bge_dir: Path = BGE_M3_DIR,
    device: str = 'auto',
    batch_size: int = EMBED_BATCH_SIZE,
) -> np.ndarray:
    """Encode sentences offline using local BAAI/bge-m3 CLS pooling + L2 normalization (lazy-imports torch/transformers)."""
    mv92._enforce_offline_hf_env()
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device == 'auto':
        dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    else:
        dev = device
    is_cuda = dev.startswith('cuda')

    tokenizer = AutoTokenizer.from_pretrained(str(bge_dir), local_files_only=True, use_fast=True)
    model, loading_info = AutoModel.from_pretrained(
        str(bge_dir),
        local_files_only=True,
        use_safetensors=False,
        use_kernels=False,
        output_loading_info=True,
    )
    mv92._validate_loaded_hf_model(model, loading_info, 'bge_m3_indep_rewrite')
    model = model.to(dev)
    model.eval()

    hidden_dim = int(model.config.hidden_size)
    if not texts:
        return np.zeros((0, hidden_dim), dtype=np.float32)

    out_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=EMBED_MAX_LENGTH,
                return_tensors='pt',
            )
            input_ids = enc['input_ids'].to(dev)
            attention_mask = enc['attention_mask'].to(dev)
            cast_ctx = (
                torch.autocast('cuda', dtype=torch.bfloat16)
                if is_cuda else torch.autocast('cpu', enabled=False)
            )
            with cast_ctx:
                hs = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                cls_vecs = hs[:, 0, :].float()
            cls_np = cls_vecs.cpu().numpy()
            out_chunks.append(_l2_normalize_rows(cls_np).astype(np.float32))
    return np.vstack(out_chunks)


def _rg04_vector(text: str) -> list[float]:
    feats = rg04.sentence_features(text)
    return [float(feats[k]) for k in rg04.FEATURES]


def embed_rewrites(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    units_path: Path = UNITS_PATH,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    device: str = 'auto',
    batch_size: int = EMBED_BATCH_SIZE,
    encoder_fn: Callable[[list[str], Path, str, int], np.ndarray] | None = None,
) -> dict:
    """Step 2 Stage 3: Offline BAAI/bge-m3 encoding of originals + valid rewrites, parity check vs mv92, RG-04 features."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv106/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    eval_rows, all_docs, _, _ = _load_mv84_eval_rows(mv84_dir)
    with np.load(Path(mv92_dir) / 'vectors.npz', allow_pickle=False) as vnpz:
        if 'bge_m3_indep' not in vnpz:
            raise SystemExit('refused: mv92/vectors.npz missing bge_m3_indep')
        bge_all = np.asarray(vnpz['bge_m3_indep'], dtype=np.float64)
    if bge_all.shape[0] != len(eval_rows):
        raise SystemExit(f'refused: mv92 bge_m3_indep rows {bge_all.shape[0]} != mv84 eval rows {len(eval_rows)}')
    if not np.all(np.isfinite(bge_all)):
        raise SystemExit('refused: non-finite values in mv92/vectors.npz bge_m3_indep')
    bge_all_norm = _l2_normalize_rows(bge_all)
    dim = int(bge_all_norm.shape[1])

    # Document mean BGE-M3 vectors from ALL sentences of each doc in pinned mv92/vectors.npz
    doc_to_indices: dict[str, list[int]] = {d: [] for d in all_docs}
    for r in eval_rows:
        doc_to_indices[r['doc_id']].append(int(r['eval_idx']))
    doc_mean_bge_vecs = np.zeros((len(all_docs), dim), dtype=np.float32)
    for i, d in enumerate(all_docs):
        idxs = doc_to_indices[d]
        if not idxs:
            raise SystemExit(f'refused: empty doc {d} in mv84')
        doc_mean_bge_vecs[i] = bge_all_norm[idxs].mean(axis=0).astype(np.float32)

    items = manifest['items']
    n_items = len(items)
    eval_idxs = np.asarray([int(it['eval_idx']) for it in items], dtype=np.int64)
    item_ids = np.asarray([str(it['item_id']) for it in items])

    j_q4 = _load_latest_rewrite_journal(out / 'rewrites_qwen4_35b.jsonl')
    j_q38 = _load_latest_rewrite_journal(out / 'rewrites_qwen38_27b.jsonl')

    orig_texts = [str(it['original_text']) for it in items]
    q4_valid_mask = np.zeros(n_items, dtype=bool)
    q38_valid_mask = np.zeros(n_items, dtype=bool)
    q4_valid_texts: list[str] = []
    q4_valid_pos: list[int] = []
    q38_valid_texts: list[str] = []
    q38_valid_pos: list[int] = []

    for i, it in enumerate(items):
        iid = it['item_id']
        r4 = j_q4.get(iid)
        if r4 and r4.get('status') == 'ok' and r4.get('valid_content_preserved') and isinstance(r4.get('rewritten_sentence'), str):
            q4_valid_mask[i] = True
            q4_valid_pos.append(i)
            q4_valid_texts.append(r4['rewritten_sentence'])
        r38 = j_q38.get(iid)
        if r38 and r38.get('status') == 'ok' and r38.get('valid_content_preserved') and isinstance(r38.get('rewritten_sentence'), str):
            q38_valid_mask[i] = True
            q38_valid_pos.append(i)
            q38_valid_texts.append(r38['rewritten_sentence'])

    enc = encode_texts_bge_m3 if encoder_fn is None else encoder_fn
    all_to_encode = orig_texts + q4_valid_texts + q38_valid_texts
    encoded = np.asarray(enc(all_to_encode, Path(bge_dir), device, batch_size), dtype=np.float32)
    if encoded.shape != (len(all_to_encode), dim):
        raise SystemExit(f'refused: encoded shape {encoded.shape} != ({len(all_to_encode)}, {dim})')
    if not np.all(np.isfinite(encoded)):
        raise SystemExit('refused: non-finite values from BAAI/bge-m3 encoder')
    encoded = _l2_normalize_rows(encoded).astype(np.float32)

    orig_vecs = encoded[:n_items]
    off1 = n_items
    off2 = off1 + len(q4_valid_texts)
    q4_vecs = np.zeros((n_items, dim), dtype=np.float32)
    if q4_valid_pos:
        q4_vecs[q4_valid_pos] = encoded[off1:off2]
    q38_vecs = np.zeros((n_items, dim), dtype=np.float32)
    if q38_valid_pos:
        q38_vecs[q38_valid_pos] = encoded[off2:]

    # Parity check freshly encoded orig_vecs vs pinned mv92-r313/vectors.npz['bge_m3_indep']
    pinned_orig = bge_all_norm[eval_idxs]
    fresh_orig64 = _l2_normalize_rows(orig_vecs)
    max_abs_diff = float(np.max(np.abs(fresh_orig64 - pinned_orig)))
    min_cosine = float(np.min(np.sum(fresh_orig64 * pinned_orig, axis=1)))
    parity_ok = (max_abs_diff <= EMBED_PARITY_MAX_ABS_DIFF) or (min_cosine >= EMBED_PARITY_MIN_COSINE)
    if not parity_ok:
        raise SystemExit(
            f'refused: BGE-M3 parity check failed (max_abs_diff={max_abs_diff:.6g}, min_cosine={min_cosine:.6g})'
        )

    # Compute RG-04 surface features for all originals and valid rewrites
    n_rg = len(rg04.FEATURES)
    orig_rg04 = np.asarray([_rg04_vector(t) for t in orig_texts], dtype=np.float32)
    q4_rg04 = np.zeros((n_items, n_rg), dtype=np.float32)
    for pos, txt in zip(q4_valid_pos, q4_valid_texts):
        q4_rg04[pos] = np.asarray(_rg04_vector(txt), dtype=np.float32)
    q38_rg04 = np.zeros((n_items, n_rg), dtype=np.float32)
    for pos, txt in zip(q38_valid_pos, q38_valid_texts):
        q38_rg04[pos] = np.asarray(_rg04_vector(txt), dtype=np.float32)

    npz_path = out / 'rewrite_embeddings.npz'
    np.savez(
        npz_path,
        orig_vecs=orig_vecs,
        qwen4_vecs=q4_vecs,
        qwen38_vecs=q38_vecs,
        qwen4_valid_mask=q4_valid_mask,
        qwen38_valid_mask=q38_valid_mask,
        doc_mean_bge_vecs=doc_mean_bge_vecs,
        doc_ids=np.asarray(all_docs),
        item_ids=item_ids,
        eval_idxs=eval_idxs,
        orig_rg04=orig_rg04,
        qwen4_rg04=q4_rg04,
        qwen38_rg04=q38_rg04,
    )
    emb_summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'embeddings_sha256': mtm._sha256_file(npz_path),
        'n_items': n_items,
        'dim': dim,
        'n_qwen4_valid': int(np.sum(q4_valid_mask)),
        'n_qwen38_valid': int(np.sum(q38_valid_mask)),
        'n_both_valid': int(np.sum(q4_valid_mask & q38_valid_mask)),
        'parity_ok': True,
        'parity_max_abs_diff': max_abs_diff,
        'parity_min_cosine': min_cosine,
        'rg04_features': list(rg04.FEATURES),
    }
    ood._atomic_json(out / 'embed_summary.json', emb_summary)
    return emb_summary


# --- Step 2 Stage 4: 5-Fold Doc-Held-Out OOF Scoring, Bootstrap & Verdicts ----------------------------------------

def _fit_std_logreg(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    lam: float = LOGISTIC_LAMBDA,
) -> tuple[dict, np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0, ddof=0)
    sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
    X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
    model = g05.fit_logistic_l2(
        X_tr_s, y_tr, lam=float(lam), gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto',
    )
    if not model['converged'] or float(model['grad_norm']) > LOGISTIC_GTOL:
        raise SystemExit(f'refused: L2 logistic did not converge (grad_norm={model["grad_norm"]})')
    return model, mu, sd


def _predict_std_logreg(model: dict, mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> np.ndarray:
    X_s = (X - mu[None, :]) / sd[None, :]
    return g05._sigmoid(g05.predict_logistic_l2(model, X_s))


def _fit_profile_centroids(
    orig_vecs_tr: np.ndarray,
    roles_tr: list[str],
    docs_tr: list[str],
) -> tuple[rg01.GenreRegisterProfile, np.ndarray]:
    """Build RG-01 GenreRegisterProfile on training-fold corpus originals + global fallback centroid."""
    norm_tr = _l2_normalize_rows(orig_vecs_tr)
    samples = [
        rg01.StyleSample(
            document_id=str(d),
            genre='discovery',
            move=str(r),
            level='sentence',
            vector=tuple(float(x) for x in v),
        )
        for d, r, v in zip(docs_tr, roles_tr, norm_tr)
    ]
    profile = rg01.build_genre_profile(samples, genre='discovery', level='sentence', min_support=MIN_ROLE_SUPPORT)
    global_c = norm_tr.mean(axis=0)
    g_norm = float(np.linalg.norm(global_c))
    global_c = global_c / g_norm if g_norm > 1e-12 else norm_tr[0]
    return profile, global_c


def _score_profile_dist(
    profile: rg01.GenreRegisterProfile,
    global_centroid: np.ndarray,
    vecs: np.ndarray,
    roles: list[str],
) -> np.ndarray:
    """Cosine distance to per-role RG-01 corpus centroid (fallback to global centroid if role has < 5 train samples)."""
    norm_v = _l2_normalize_rows(vecs)
    out = np.zeros(len(norm_v), dtype=np.float64)
    for i, (v, r) in enumerate(zip(norm_v, roles)):
        mp = profile.profile_for(r)
        if mp is not None and mp.sample_count >= MIN_ROLE_SUPPORT:
            c = np.asarray(mp.centroid, dtype=np.float64)
        else:
            c = global_centroid
        cos = float(np.dot(v, c))
        out[i] = float(np.clip(1.0 - cos, 0.0, 2.0))
    return out


def _score_all_arms_oof(
    orig_vecs: np.ndarray,
    q4_vecs: np.ndarray,
    q38_vecs: np.ndarray,
    mu_per_item: np.ndarray,
    orig_rg04: np.ndarray,
    q4_rg04: np.ndarray,
    q38_rg04: np.ndarray,
    roles: list[str],
    folds: np.ndarray,
    docs: list[str],
    *,
    n_folds: int = N_FOLDS,
) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Compute strictly 5-fold doc-held-out OOF scores for all 7 arms across all 4 generator train->test regimes."""
    n = len(orig_vecs)
    orig_raw = _l2_normalize_rows(orig_vecs)
    q4_raw = _l2_normalize_rows(q4_vecs)
    q38_raw = _l2_normalize_rows(q38_vecs)

    # Identical mu_d subtracted from BOTH orig and rewrites (zero label leakage)
    orig_dc = _l2_normalize_rows(orig_raw - mu_per_item)
    q4_dc = _l2_normalize_rows(q4_raw - mu_per_item)
    q38_dc = _l2_normalize_rows(q38_raw - mu_per_item)

    gen_data = {
        'qwen4': {'raw': q4_raw, 'dc': q4_dc, 'rg04': np.asarray(q4_rg04, dtype=np.float64)},
        'qwen38': {'raw': q38_raw, 'dc': q38_dc, 'rg04': np.asarray(q38_rg04, dtype=np.float64)},
    }
    orig_rg64 = np.asarray(orig_rg04, dtype=np.float64)

    regimes = (
        ('same_qwen4', 'qwen4', 'qwen4'),
        ('same_qwen38', 'qwen38', 'qwen38'),
        ('cross_qwen4_to_qwen38', 'qwen4', 'qwen38'),
        ('cross_qwen38_to_qwen4', 'qwen38', 'qwen4'),
    )
    out: dict[str, dict[str, dict[str, np.ndarray]]] = {
        reg_name: {
            arm: {'orig': np.zeros(n, dtype=np.float64), 'rew': np.zeros(n, dtype=np.float64)}
            for arm in EVAL_ARMS
        }
        for reg_name, _, _ in regimes
    }

    def _fit_level1(tr_idx: np.ndarray, tr_gen: str) -> dict:
        roles_tr = [roles[i] for i in tr_idx]
        docs_tr = [docs[i] for i in tr_idx]
        prof_raw, glob_raw = _fit_profile_centroids(orig_raw[tr_idx], roles_tr, docs_tr)
        prof_dc, glob_dc = _fit_profile_centroids(orig_dc[tr_idx], roles_tr, docs_tr)

        gd = gen_data[tr_gen]
        y_bin = np.concatenate([np.zeros(len(tr_idx)), np.ones(len(tr_idx))])
        m_raw = _fit_std_logreg(np.vstack([orig_raw[tr_idx], gd['raw'][tr_idx]]), y_bin)
        m_dc = _fit_std_logreg(np.vstack([orig_dc[tr_idx], gd['dc'][tr_idx]]), y_bin)
        m_rg = _fit_std_logreg(np.vstack([orig_rg64[tr_idx], gd['rg04'][tr_idx]]), y_bin)
        return {
            'prof_raw': (prof_raw, glob_raw),
            'prof_dc': (prof_dc, glob_dc),
            'm_raw': m_raw,
            'm_dc': m_dc,
            'm_rg': m_rg,
        }

    def _score_level1(l1: dict, te_idx: np.ndarray, te_gen: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        roles_te = [roles[i] for i in te_idx]
        gd = gen_data[te_gen]
        p_raw, g_raw = l1['prof_raw']
        p_dc, g_dc = l1['prof_dc']
        return {
            'bge_genre_profile_dist': (
                _score_profile_dist(p_raw, g_raw, orig_raw[te_idx], roles_te),
                _score_profile_dist(p_raw, g_raw, gd['raw'][te_idx], roles_te),
            ),
            'bge_doc_centred_profile_dist': (
                _score_profile_dist(p_dc, g_dc, orig_dc[te_idx], roles_te),
                _score_profile_dist(p_dc, g_dc, gd['dc'][te_idx], roles_te),
            ),
            'bge_corpus_vs_llm_logreg_oof': (
                _predict_std_logreg(*l1['m_raw'], orig_raw[te_idx]),
                _predict_std_logreg(*l1['m_raw'], gd['raw'][te_idx]),
            ),
            'bge_doc_centred_logreg_oof': (
                _predict_std_logreg(*l1['m_dc'], orig_dc[te_idx]),
                _predict_std_logreg(*l1['m_dc'], gd['dc'][te_idx]),
            ),
            'rg04_surface_features_logreg_oof': (
                _predict_std_logreg(*l1['m_rg'], orig_rg64[te_idx]),
                _predict_std_logreg(*l1['m_rg'], gd['rg04'][te_idx]),
            ),
        }

    base_4 = (
        'bge_genre_profile_dist',
        'bge_doc_centred_profile_dist',
        'bge_corpus_vs_llm_logreg_oof',
        'bge_doc_centred_logreg_oof',
    )
    base_5 = (*base_4, 'rg04_surface_features_logreg_oof')

    # Fit once per (outer fold k, train_gen) and apply to both same-gen and cross-gen test sets!
    for tr_gen in ('qwen4', 'qwen38'):
        same_reg = f'same_{tr_gen}'
        other_gen = 'qwen38' if tr_gen == 'qwen4' else 'qwen4'
        cross_reg = f'cross_{tr_gen}_to_{other_gen}'

        for k in range(n_folds):
            tr_mask = folds != k
            va_mask = folds == k
            tr_idx = np.where(tr_mask)[0]
            va_idx = np.where(va_mask)[0]
            if len(va_idx) == 0:
                continue

            # Outer level-1 models fit strictly on folds != k
            outer_l1 = _fit_level1(tr_idx, tr_gen)

            # Nested inner-fold OOF level-1 predictions strictly inside outer training folds (zero overfitting!)
            inner_folds = sorted({int(folds[i]) for i in tr_idx})
            n_tr = len(tr_idx)
            pos_in_tr = {int(orig_i): p for p, orig_i in enumerate(tr_idx)}
            inner_orig = {a: np.zeros(n_tr, dtype=np.float64) for a in base_5}
            inner_rew = {a: np.zeros(n_tr, dtype=np.float64) for a in base_5}
            for j in inner_folds:
                in_tr = tr_idx[folds[tr_idx] != j]
                in_va = tr_idx[folds[tr_idx] == j]
                if len(in_tr) == 0 or len(in_va) == 0:
                    continue
                in_l1 = _fit_level1(in_tr, tr_gen)
                in_sc = _score_level1(in_l1, in_va, tr_gen)
                va_pos = [pos_in_tr[int(i)] for i in in_va]
                for a in base_5:
                    inner_orig[a][va_pos] = in_sc[a][0]
                    inner_rew[a][va_pos] = in_sc[a][1]

            y_meta = np.concatenate([np.zeros(n_tr), np.ones(n_tr)])
            X_meta4 = np.vstack([
                np.column_stack([inner_orig[a] for a in base_4]),
                np.column_stack([inner_rew[a] for a in base_4]),
            ])
            X_meta5 = np.vstack([
                np.column_stack([inner_orig[a] for a in base_5]),
                np.column_stack([inner_rew[a] for a in base_5]),
            ])
            meta_bge_clf = _fit_std_logreg(X_meta4, y_meta)
            meta_all = _fit_std_logreg(X_meta5, y_meta)

            for reg_name, te_gen in ((same_reg, tr_gen), (cross_reg, other_gen)):
                va_sc = _score_level1(outer_l1, va_idx, te_gen)
                for a in base_5:
                    out[reg_name][a]['orig'][va_idx] = va_sc[a][0]
                    out[reg_name][a]['rew'][va_idx] = va_sc[a][1]

                X_va4_o = np.column_stack([va_sc[a][0] for a in base_4])
                X_va4_r = np.column_stack([va_sc[a][1] for a in base_4])
                out[reg_name]['combined_bge_profile_clf_oof']['orig'][va_idx] = _predict_std_logreg(*meta_bge_clf, X_va4_o)
                out[reg_name]['combined_bge_profile_clf_oof']['rew'][va_idx] = _predict_std_logreg(*meta_bge_clf, X_va4_r)

                X_va5_o = np.column_stack([va_sc[a][0] for a in base_5])
                X_va5_r = np.column_stack([va_sc[a][1] for a in base_5])
                out[reg_name]['combined_all_oof']['orig'][va_idx] = _predict_std_logreg(*meta_all, X_va5_o)
                out[reg_name]['combined_all_oof']['rew'][va_idx] = _predict_std_logreg(*meta_all, X_va5_r)

    return out


def _weighted_pearson_abs(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float | None:
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return None
    mx = float(np.sum(w * x)) / w_sum
    my = float(np.sum(w * y)) / w_sum
    dx = x - mx
    dy = y - my
    vx = float(np.sum(w * dx * dx))
    vy = float(np.sum(w * dy * dy))
    if vx <= 1e-18 or vy <= 1e-18:
        return None
    r = float(np.sum(w * dx * dy)) / math.sqrt(vx * vy)
    if not math.isfinite(r):
        return None
    return abs(r)


def _metric_on_weights(
    orig_sc: np.ndarray,
    rew_sc: np.ndarray,
    topic_cos: np.ndarray,
    item_w: np.ndarray,
) -> dict[str, float | None]:
    scores = np.concatenate([orig_sc, rew_sc])
    y = np.concatenate([np.zeros(len(orig_sc), dtype=np.int8), np.ones(len(rew_sc), dtype=np.int8)])
    w2 = np.concatenate([item_w, item_w])
    roc = g05.compute_roc_auc(scores, y, w2)
    pr = g05.compute_pr_auc(scores, y, w2)
    w_sum = float(np.sum(item_w))
    if w_sum > 0.0:
        diff = rew_sc - orig_sc
        wins = np.where(diff > TIE_ATOL, 1.0, np.where(np.abs(diff) <= TIE_ATOL, 0.5, 0.0))
        wpa = float(np.sum(item_w * wins)) / w_sum
        gap = float(np.sum(item_w * diff)) / w_sum
    else:
        wpa = None
        gap = None
    abs_r = _weighted_pearson_abs(orig_sc, topic_cos, item_w)
    return {
        'roc_auc': roc,
        'pr_auc': pr,
        'within_pair_accuracy': wpa,
        'mean_score_gap': gap,
        'abs_pearson_r_with_topic_cosine': abs_r,
    }


def _summarize_boot(point: float | None, samples: list[float]) -> dict:
    if not samples:
        return {'figure': point, 'ci_lo': None, 'ci_hi': None, 'n_boot': 0}
    arr = np.asarray(samples, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975], method='linear')
    return {'figure': point, 'ci_lo': float(lo), 'ci_hi': float(hi), 'n_boot': int(len(arr))}


def _build_doc_boot_weights(item_docs: list[str], all_docs: list[str], draws: int, seed: int) -> np.ndarray:
    doc_to_idx = {d: i for i, d in enumerate(all_docs)}
    item_doc_idx = np.asarray([doc_to_idx[d] for d in item_docs], dtype=np.int64)
    n_docs = len(all_docs)
    rng = np.random.default_rng(seed)
    boot_w = np.zeros((draws, len(item_docs)), dtype=np.float64)
    for b in range(draws):
        drawn = rng.integers(0, n_docs, size=n_docs)
        counts = np.bincount(drawn, minlength=n_docs).astype(np.float64)
        boot_w[b] = counts[item_doc_idx]
    return boot_w


def _evaluate_regime_single(
    arm_scores: dict[str, dict[str, np.ndarray]],
    topic_cos: np.ndarray,
    boot_w: np.ndarray,
) -> tuple[dict, dict[str, dict[str, list[float | None]]]]:
    """Evaluate all 7 arms on one regime and return summary + raw per-draw arrays for pooling & paired diffs."""
    unit_w = np.ones(len(topic_cos), dtype=np.float64)
    metric_names = ('roc_auc', 'pr_auc', 'within_pair_accuracy', 'mean_score_gap', 'abs_pearson_r_with_topic_cosine')
    arms_out: dict[str, dict] = {}
    raw_draws: dict[str, dict[str, list[float | None]]] = {}
    for arm in EVAL_ARMS:
        orig_sc = arm_scores[arm]['orig']
        rew_sc = arm_scores[arm]['rew']
        pt = _metric_on_weights(orig_sc, rew_sc, topic_cos, unit_w)
        per_m: dict[str, list[float | None]] = {m: [] for m in metric_names}
        for b in range(boot_w.shape[0]):
            mb = _metric_on_weights(orig_sc, rew_sc, topic_cos, boot_w[b])
            for m in metric_names:
                per_m[m].append(mb[m])
        arms_out[arm] = {
            m: _summarize_boot(pt[m], [v for v in per_m[m] if v is not None])
            for m in metric_names
        }
        raw_draws[arm] = {'_point': pt, **per_m}
    return {'arms': arms_out}, raw_draws


def _evaluate_pooled_regime(
    raw1: dict[str, dict],
    raw2: dict[str, dict],
) -> dict:
    """Macro-average two regimes per bootstrap draw (exact paired cluster bootstrap CIs + paired arm deltas)."""
    metric_names = ('roc_auc', 'pr_auc', 'within_pair_accuracy', 'mean_score_gap', 'abs_pearson_r_with_topic_cosine')
    arms_out: dict[str, dict] = {}
    pooled_draws: dict[str, dict[str, list[float | None]]] = {}
    pooled_pts: dict[str, dict[str, float | None]] = {}

    for arm in EVAL_ARMS:
        p1 = raw1[arm]['_point']
        p2 = raw2[arm]['_point']
        arms_out[arm] = {}
        pooled_draws[arm] = {}
        pooled_pts[arm] = {}
        for m in metric_names:
            pt = (0.5 * (p1[m] + p2[m])) if (p1[m] is not None and p2[m] is not None) else None
            pooled_pts[arm][m] = pt
            d1 = raw1[arm][m]
            d2 = raw2[arm][m]
            p_list = [(0.5 * (a + b)) if (a is not None and b is not None) else None for a, b in zip(d1, d2)]
            pooled_draws[arm][m] = p_list
            arms_out[arm][m] = _summarize_boot(pt, [v for v in p_list if v is not None])

    paired_diffs: dict[str, dict] = {}
    for key, a_name, b_name in PAIRED_DIFF_SPECS:
        paired_diffs[key] = {}
        for m, out_k in (
            ('roc_auc', 'delta_roc_auc'),
            ('pr_auc', 'delta_pr_auc'),
            ('within_pair_accuracy', 'delta_within_pair_accuracy'),
        ):
            pa = pooled_pts[a_name][m]
            pb = pooled_pts[b_name][m]
            pt_d = (pa - pb) if (pa is not None and pb is not None) else None
            da = pooled_draws[a_name][m]
            db = pooled_draws[b_name][m]
            d_samps = [x - y for x, y in zip(da, db) if x is not None and y is not None]
            paired_diffs[key][out_k] = _summarize_boot(pt_d, d_samps)

    return {'arms': arms_out, 'paired_diffs': paired_diffs}


def evaluate_verdicts(pooled_same: dict, pooled_cross: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-106 (fail-closed on None/NaN/inf/bool)."""
    def _clears_roc_bar(arm_m: dict) -> bool:
        fig = arm_m['roc_auc']['figure']
        lo = arm_m['roc_auc']['ci_lo']
        return _is_finite_num(fig) and _is_finite_num(lo) and float(fig) >= 0.80 and float(lo) >= 0.75

    def _beats_roc(diffs: dict, key: str) -> bool:
        lo = diffs[key]['delta_roc_auc']['ci_lo']
        return _is_finite_num(lo) and float(lo) > 0.0

    # 1. g06_register_bar_verdict
    same_arms = pooled_same['arms']
    cross_arms = pooled_cross['arms']
    if any(_clears_roc_bar(same_arms[a]) and _clears_roc_bar(cross_arms[a]) for a in EVAL_ARMS):
        v_bar = 'clears_g06_bar_cross_generator'
    elif any(_clears_roc_bar(same_arms[a]) for a in EVAL_ARMS):
        v_bar = 'clears_g06_bar_same_generator_only'
    else:
        v_bar = 'below_g06_bar'

    # 2. g06_topic_confound_verdict
    topic_arms = ('bge_doc_centred_logreg_oof', 'combined_all_oof')
    survives = False
    partial = False
    for a in topic_arms:
        m = cross_arms[a]
        roc_f = m['roc_auc']['figure']
        roc_lo = m['roc_auc']['ci_lo']
        wpa_f = m['within_pair_accuracy']['figure']
        if (
            _is_finite_num(roc_f) and _is_finite_num(roc_lo) and _is_finite_num(wpa_f)
            and float(roc_f) >= 0.75 and float(roc_lo) > 0.70 and float(wpa_f) >= 0.75
        ):
            survives = True
        if _is_finite_num(roc_f) and _is_finite_num(roc_lo) and float(roc_f) >= 0.65 and float(roc_lo) > 0.55:
            partial = True
    if survives:
        v_topic = 'style_survives_topic_removal'
    elif partial:
        v_topic = 'partially_topic_confounded'
    else:
        v_topic = 'topic_dominated_or_null'

    # 3. g06_arm_comparison_verdict
    cross_diffs = pooled_cross['paired_diffs']
    if (
        _beats_roc(cross_diffs, 'combined_all_oof_minus_bge_genre_profile_dist')
        and _beats_roc(cross_diffs, 'combined_all_oof_minus_rg04_surface_features_logreg_oof')
    ):
        v_cmp = 'combined_beats_profile_and_surface'
    elif (
        _beats_roc(cross_diffs, 'bge_doc_centred_logreg_oof_minus_bge_genre_profile_dist')
        or _beats_roc(cross_diffs, 'bge_corpus_vs_llm_logreg_oof_minus_bge_genre_profile_dist')
    ):
        v_cmp = 'classifier_beats_profile_distance'
    else:
        v_cmp = 'profile_or_surface_competitive_or_mixed'

    return {
        'g06_register_bar_verdict': v_bar,
        'g06_topic_confound_verdict': v_topic,
        'g06_arm_comparison_verdict': v_cmp,
    }


def _serialize_rg04_report(report: rg04.FeatureReport) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for comp in report.features:
        out[comp.name] = {
            'corpus': {'n': comp.a.n, 'mean': comp.a.mean, 'median': comp.a.median},
            'rewrite': {'n': comp.b.n, 'mean': comp.b.mean, 'median': comp.b.median},
            'mean_diff': comp.mean_diff,
            'cohens_d': comp.cohens_d,
        }
    return out


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    units_path: Path = UNITS_PATH,
    bge_dir: Path = BGE_M3_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 Stage 4: 5-fold doc-held-out OOF evaluation, cross-generator transfer, RG-04 Cohen's d, 3-axis verdicts."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv106/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    sum_q4 = mtm._load_json(out / 'rewrite_summary_qwen4_35b.json', 'mv106/rewrite_summary_qwen4_35b.json')
    sum_q38 = mtm._load_json(out / 'rewrite_summary_qwen38_27b.json', 'mv106/rewrite_summary_qwen38_27b.json')
    emb_sum = mtm._load_json(out / 'embed_summary.json', 'mv106/embed_summary.json')

    if float(sum_q4.get('valid_rate', 0.0)) < MIN_VALID_RATE:
        raise SystemExit(
            f'refused: qwen4_35b valid_rate {sum_q4.get("valid_rate")} < {MIN_VALID_RATE}'
        )
    if float(sum_q38.get('valid_rate', 0.0)) < MIN_VALID_RATE:
        raise SystemExit(
            f'refused: qwen38_27b valid_rate {sum_q38.get("valid_rate")} < {MIN_VALID_RATE}'
        )

    npz_path = out / 'rewrite_embeddings.npz'
    if mtm._sha256_file(npz_path) != emb_sum.get('embeddings_sha256'):
        raise SystemExit('refused: rewrite_embeddings.npz sha256 mismatch vs embed_summary.json')

    with np.load(npz_path, allow_pickle=False) as npz:
        orig_vecs_all = np.asarray(npz['orig_vecs'], dtype=np.float64)
        q4_vecs_all = np.asarray(npz['qwen4_vecs'], dtype=np.float64)
        q38_vecs_all = np.asarray(npz['qwen38_vecs'], dtype=np.float64)
        q4_mask = np.asarray(npz['qwen4_valid_mask'], dtype=bool)
        q38_mask = np.asarray(npz['qwen38_valid_mask'], dtype=bool)
        doc_mean_vecs = np.asarray(npz['doc_mean_bge_vecs'], dtype=np.float64)
        doc_ids_arr = [str(x) for x in npz['doc_ids'].tolist()]
        orig_rg04_all = np.asarray(npz['orig_rg04'], dtype=np.float64)
        q4_rg04_all = np.asarray(npz['qwen4_rg04'], dtype=np.float64)
        q38_rg04_all = np.asarray(npz['qwen38_rg04'], dtype=np.float64)

    items = manifest['items']
    both_mask = q4_mask & q38_mask
    n_both = int(np.sum(both_mask))
    if n_both < 10:
        raise SystemExit(f'refused: too few paired items valid under both generators ({n_both})')

    sel_idx = np.where(both_mask)[0]
    sel_items = [items[i] for i in sel_idx]
    orig_vecs = orig_vecs_all[sel_idx]
    q4_vecs = q4_vecs_all[sel_idx]
    q38_vecs = q38_vecs_all[sel_idx]
    orig_rg04 = orig_rg04_all[sel_idx]
    q4_rg04 = q4_rg04_all[sel_idx]
    q38_rg04 = q38_rg04_all[sel_idx]

    doc_to_mean = {d: doc_mean_vecs[i] for i, d in enumerate(doc_ids_arr)}
    item_docs = [str(it['doc_id']) for it in sel_items]
    roles = [str(it['mv84_role']) for it in sel_items]
    folds = np.asarray([int(it['fold']) for it in sel_items], dtype=np.int64)
    mu_per_item = np.asarray([doc_to_mean[d] for d in item_docs], dtype=np.float64)

    # Topic cosine diagnostic: cosine(orig_vec, l2_norm(mu_d))
    orig_unit = _l2_normalize_rows(orig_vecs)
    mu_unit = _l2_normalize_rows(mu_per_item)
    topic_cos = np.sum(orig_unit * mu_unit, axis=1)

    all_scores = _score_all_arms_oof(
        orig_vecs, q4_vecs, q38_vecs, mu_per_item,
        orig_rg04, q4_rg04, q38_rg04, roles, folds, item_docs,
        n_folds=N_FOLDS,
    )

    active_docs = sorted(set(item_docs))
    boot_w = _build_doc_boot_weights(item_docs, active_docs, bootstrap_draws, BOOT_SEED)

    same_q4, raw_sq4 = _evaluate_regime_single(all_scores['same_qwen4'], topic_cos, boot_w)
    same_q38, raw_sq38 = _evaluate_regime_single(all_scores['same_qwen38'], topic_cos, boot_w)
    cross_4_38, raw_c438 = _evaluate_regime_single(all_scores['cross_qwen4_to_qwen38'], topic_cos, boot_w)
    cross_38_4, raw_c384 = _evaluate_regime_single(all_scores['cross_qwen38_to_qwen4'], topic_cos, boot_w)

    pooled_same = _evaluate_pooled_regime(raw_sq4, raw_sq38)
    pooled_cross = _evaluate_pooled_regime(raw_c438, raw_c384)

    # Per-role breakdown across all substantive roles (point estimates on pooled same & pooled cross)
    sub_roles = manifest['substantive_roles']
    per_role_breakdown: dict[str, dict[str, dict]] = {}
    for role in sub_roles:
        r_mask = np.asarray([r == role for r in roles], dtype=bool)
        n_r = int(np.sum(r_mask))
        r_out: dict[str, dict] = {'n_pairs': n_r, 'pooled_same_generator': {}, 'pooled_cross_generator': {}}
        if n_r > 0:
            w_r = np.ones(n_r, dtype=np.float64)
            tc_r = topic_cos[r_mask]
            for arm in EVAL_ARMS:
                m_s1 = _metric_on_weights(all_scores['same_qwen4'][arm]['orig'][r_mask], all_scores['same_qwen4'][arm]['rew'][r_mask], tc_r, w_r)
                m_s2 = _metric_on_weights(all_scores['same_qwen38'][arm]['orig'][r_mask], all_scores['same_qwen38'][arm]['rew'][r_mask], tc_r, w_r)
                m_c1 = _metric_on_weights(all_scores['cross_qwen4_to_qwen38'][arm]['orig'][r_mask], all_scores['cross_qwen4_to_qwen38'][arm]['rew'][r_mask], tc_r, w_r)
                m_c2 = _metric_on_weights(all_scores['cross_qwen38_to_qwen4'][arm]['orig'][r_mask], all_scores['cross_qwen38_to_qwen4'][arm]['rew'][r_mask], tc_r, w_r)
                r_out['pooled_same_generator'][arm] = {
                    'roc_auc': 0.5 * (m_s1['roc_auc'] + m_s2['roc_auc']) if (m_s1['roc_auc'] is not None and m_s2['roc_auc'] is not None) else None,
                    'within_pair_accuracy': 0.5 * (m_s1['within_pair_accuracy'] + m_s2['within_pair_accuracy']) if (m_s1['within_pair_accuracy'] is not None and m_s2['within_pair_accuracy'] is not None) else None,
                }
                r_out['pooled_cross_generator'][arm] = {
                    'roc_auc': 0.5 * (m_c1['roc_auc'] + m_c2['roc_auc']) if (m_c1['roc_auc'] is not None and m_c2['roc_auc'] is not None) else None,
                    'within_pair_accuracy': 0.5 * (m_c1['within_pair_accuracy'] + m_c2['within_pair_accuracy']) if (m_c1['within_pair_accuracy'] is not None and m_c2['within_pair_accuracy'] is not None) else None,
                }
        per_role_breakdown[role] = r_out

    # Full RG-04 analysis.register_features.compare() Cohen's d report on both-valid intersection
    j_q4 = _load_latest_rewrite_journal(out / 'rewrites_qwen4_35b.jsonl')
    j_q38 = _load_latest_rewrite_journal(out / 'rewrites_qwen38_27b.jsonl')
    orig_texts_sel = [str(it['original_text']) for it in sel_items]
    q4_texts_sel = [str(j_q4[it['item_id']]['rewritten_sentence']) for it in sel_items]
    q38_texts_sel = [str(j_q38[it['item_id']]['rewritten_sentence']) for it in sel_items]
    rg04_report = {
        'qwen4_35b': _serialize_rg04_report(rg04.compare(orig_texts_sel, q4_texts_sel)),
        'qwen38_27b': _serialize_rg04_report(rg04.compare(orig_texts_sel, q38_texts_sel)),
    }

    verdicts = evaluate_verdicts(pooled_same, pooled_cross)

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': ver['freeze_sha256'],
        'record_sha256': ver['record_sha256'],
        'bootstrap_draws': int(bootstrap_draws),
        'seeds': _seeds_dict(),
        'n_docs': len(active_docs),
        'n_sampled': len(items),
        'n_valid_qwen4': int(np.sum(q4_mask)),
        'valid_rate_qwen4': float(sum_q4['valid_rate']),
        'n_valid_qwen38': int(np.sum(q38_mask)),
        'valid_rate_qwen38': float(sum_q38['valid_rate']),
        'n_both_valid': n_both,
        'embed_parity': {
            'max_abs_diff': emb_sum['parity_max_abs_diff'],
            'min_cosine': emb_sum['parity_min_cosine'],
        },
        'same_qwen4': same_q4,
        'same_qwen38': same_q38,
        'pooled_same_generator': pooled_same,
        'cross_qwen4_to_qwen38': cross_4_38,
        'cross_qwen38_to_qwen4': cross_38_4,
        'pooled_cross_generator': pooled_cross,
        'per_role_breakdown': per_role_breakdown,
        'rg04_feature_report': rg04_report,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-106: D-112 G-06 Content-Controlled Register-Fit Discovery',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv92-dir', type=Path, default=MV92_DIR)
        p.add_argument('--units-path', type=Path, default=UNITS_PATH)
        p.add_argument('--bge-dir', type=Path, default=BGE_M3_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'build-pairs', 'rewrite', 'embed-rewrites', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'rewrite':
            sp.add_argument('--model-arm', required=True, choices=list(MODEL_ARMS))
            sp.add_argument('--base-url', default=None)
            sp.add_argument('--model', default=None)
        elif name == 'embed-rewrites':
            sp.add_argument('--device', default='auto')
            sp.add_argument('--batch-size', type=int, default=EMBED_BATCH_SIZE)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv92_dir=args.mv92_dir,
        units_path=args.units_path,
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
    elif args.cmd == 'build-pairs':
        res = build_pairs(**common)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_eligible': res['n_eligible'],
            'n_sampled': res['n_sampled'],
            'n_docs_represented': res['n_docs_represented'],
            'counts_by_fold': res['counts_by_fold'],
            'counts_by_role': res['counts_by_role'],
        }))
    elif args.cmd == 'rewrite':
        res = rewrite(args.model_arm, **common, base_url=args.base_url, model=args.model)
        print(json.dumps({
            'ok': res['n_failed'] == 0,
            'row': ROW,
            'model_arm': res['model_arm'],
            'model': res['model'],
            'n_total': res['n_total'],
            'n_valid': res['n_valid'],
            'valid_rate': res['valid_rate'],
            'n_failed': res['n_failed'],
        }))
    elif args.cmd == 'embed-rewrites':
        res = embed_rewrites(**common, device=args.device, batch_size=args.batch_size)
        print(json.dumps({
            'ok': res['parity_ok'],
            'row': ROW,
            'n_items': res['n_items'],
            'n_both_valid': res['n_both_valid'],
            'parity_max_abs_diff': res['parity_max_abs_diff'],
            'parity_min_cosine': res['parity_min_cosine'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_both_valid': res['n_both_valid'],
            'verdicts': res['verdicts'],
        }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
