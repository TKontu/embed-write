"""MV-109: D-112 G-06 Register-Fit Rescue — Fine-Tuned MV-84-Init ModernBERT-large Classifier &
Cross-Model Local-LLM Register Judge (qwen4-35b-a3b-iq4 + qwen3.8-27b-hq) on MV-106's Frozen
459-Pair Content-Controlled Dual-Generator Benchmark.

Directly follows audited MV-106 (PR #1596, where frozen BGE-M3 reached 0.8094 same-gen / 0.7456
cross-gen within-pair accuracy but only 0.6149 cross-gen ROC-AUC) to test whether:
  (a) a 5-fold doc-held-out fine-tuned MV-84-init ModernBERT-large (395M) sentence register
      classifier (trained separately per generator arm so cross-generator evaluation is strictly
      zero-generator-leakage, plus single-sentence RTX 3090 latency < 100 ms/sentence),
  (b) a strictly cross-model blinded local-LLM register judge (qwen4-35b-a3b-iq4 judges ONLY
      qwen38_27b vs corpus; qwen3.8-27b-hq judges ONLY qwen4_35b vs corpus — zero self-judging),
  (c) strictly OOF two-layer fusions (mv109_two_layer_modernbert_slow_oof, mv109_two_layer_all_oof)
rescue G-06 register fit to cross-generator ROC-AUC >= 0.80 (ci_lo >= 0.75) with |r_topic| <= 0.25
on MV-106's exact frozen 459 n_both_valid pairs across 24 non-MV-33 discovery docs / 5 verbatim
MV-84 folds (private test_half untouched; 100% offline I9; $0.00 USD; zero new rewrite generation).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110,
D-112, D-115, I9) — NOT a G-06 pass, NOT MV-46's final operator-edited scheme, carries zero
expert/operator judgment, keeps private test_half completely untouched, and decides nothing for
MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 23 pinned
upstream files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ file, NEVER call
``numpy.load``, NEVER load model weights, run 0 GPU fits, and send 0 LLM requests ($0.00 USD).
Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv109-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-06 passes::

    python -m experiments.d112_g06_register_fit_rescue freeze --out /work/embed-write/output/moves/mv109-r313
    python -m experiments.d112_g06_register_fit_rescue verify-freeze --out /work/embed-write/output/moves/mv109-r313
    python -m experiments.d112_g06_register_fit_rescue fit --out /work/embed-write/output/moves/mv109-r313
    python -m experiments.d112_g06_register_fit_rescue judge --judge-arm qwen4_on_qwen38 --out /work/embed-write/output/moves/mv109-r313
    python -m experiments.d112_g06_register_fit_rescue judge --judge-arm qwen38_on_qwen4 --out /work/embed-write/output/moves/mv109-r313
    python -m experiments.d112_g06_register_fit_rescue evaluate --out /work/embed-write/output/moves/mv109-r313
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
from typing import Any

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g06_register_fit_discovery as mv106
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_placement_discovery as pd
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-109'
GATE = 'd112_g06_register_fit_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g06-register-fit-rescue-v1'

MV84_DIR = mv99.MV84_DIR
MV106_DIR = mv106.OUT
MODEL_DIR = mv99.MODEL_DIR
TRAIN_PYTHON = mv99.TRAIN_PYTHON
OUT = Path('/work/embed-write/output/moves/mv109-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MV84_INIT_SEED = mv99.MV84_INIT_SEED  # 84001
EXPECTED_MV84_ENCODER_KEYS_COUNT = 170

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'modernbert_oof_predictions.npz',
    'fit_summary.json',
    'latency.json',
    'judge_qwen4_on_qwen38.jsonl',
    'judge_summary_qwen4_on_qwen38.json',
    'judge_qwen38_on_qwen4.jsonl',
    'judge_summary_qwen38_on_qwen4.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'plan.json',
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

MV106_PINNED_FILES = (
    'freeze.json',
    'pairs_manifest.json',
    'rewrites_qwen4_35b.jsonl',
    'rewrites_qwen38_27b.jsonl',
    'rewrite_embeddings.npz',
    'results.json',
)

MODERNBERT_LARGE_PINNED_FILES = mv99.MODERNBERT_LARGE_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {k: mv99.DEFAULT_EXPECTED_SHA256['mv84'][k] for k in MV84_PINNED_FILES},
    'mv106': {
        'freeze.json': 'c894e4eccabebbc5eb637f209749fdf0e21ca20612d4a2a88dcf4599059384fb',
        'pairs_manifest.json': '70d29f5a1373dedf4b479d0cfd31c1387fbd0d802fac403c8b159d7435d65b06',
        'rewrites_qwen4_35b.jsonl': 'ff293221f2c3daaebdfdaf840bb238542c4f6f30fc65453971c0c679d26de376',
        'rewrites_qwen38_27b.jsonl': '74db8c87415656671bb3c10b6d0ab8cedce522bdaa95b2129059e55a57da7381',
        'rewrite_embeddings.npz': '524057632702c117d3df2c24a1354c6c5e087b1c6ceefab0d45aebde36d81d21',
        'results.json': 'cac43ca955ad8393265545bc123f6d5447fef1bd3294466b3447b16073e0af1f',
    },
    'modernbert_large': dict(mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']),
}

N_FOLDS = rescue.N_FOLDS  # 5
FIT_SEED = 109001
QUERY_SHUFFLE_SEED = 109002
BOOT_SEED = 109100
BOOTSTRAP_DRAWS = 2000

# Fast-layer ModernBERT-large hyperparameters
HIDDEN_SIZE = mv99.HIDDEN_SIZE  # 1024
MAX_LENGTH = 256
EPOCHS = 6
BATCH_SIZE = 16
ENCODER_LEARNING_RATE = 2e-5
HEAD_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.10
DROPOUT = 0.10
MAX_GRAD_NORM = 1.0
LATENCY_WARMUP_SENTENCES = 10
LATENCY_BUDGET_MS = 100.0
TIMING_SCOPE = 'gpu_forward_pass_with_h2d_copy_after_pretokenization_batch_size_1'

# Slow-layer cross-model judge specs (strictly cross-model: zero self-judging)
JUDGE_ARMS = ('qwen4_on_qwen38', 'qwen38_on_qwen4')
JUDGE_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen4_on_qwen38': {
        'judge_generator': 'qwen4',
        'target_generator': 'qwen38',
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'estimate': '90m',
        'max_tokens': 16384,
    },
    'qwen38_on_qwen4': {
        'judge_generator': 'qwen38',
        'target_generator': 'qwen4',
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'estimate': '120m',
        'max_tokens': 8192,
    },
}

TEMPERATURE = slow.TEMPERATURE  # 0.0
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = slow.HTTP_TIMEOUT  # 600.0

JUDGE_REASON_CODES = (
    'authentic_technical_prose',
    'mild_llm_smoothing',
    'generic_llm_phrasing',
    'hedged_or_formulaic_llm',
    'mixed_or_uncertain',
)

JUDGE_SYSTEM_PROMPT = (
    'You are a careful technical-prose register evaluator. Read the single isolated sentence '
    'and judge ONLY whether it reads like authentic domain-expert technical prose or generic '
    'default-LLM prose (smooth, generic, formulaic, or watered-down phrasing).\n'
    'Rules:\n'
    '1. Judge register and prose style ONLY from the isolated sentence; do not speculate about '
    'factual accuracy or external context.\n'
    '2. Score register_fit_score as an integer from 0 to 10, where 10 = unmistakably authentic '
    'domain-expert technical prose and 0 = unmistakably generic default-LLM prose.\n'
    '3. Set off_register_flag to true if the sentence reads like generic default-LLM prose, else false.\n'
    '4. Choose reason_code strictly from: "authentic_technical_prose", "mild_llm_smoothing", '
    '"generic_llm_phrasing", "hedged_or_formulaic_llm", "mixed_or_uncertain".\n'
    '5. Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"register_fit_score": <int 0..10>, "off_register_flag": <bool>, "reason_code": "<enum>"}'
)

JUDGE_USER_TEMPLATE = (
    'Evaluate the register of the following isolated sentence:\n\n'
    '<<<SENTENCE>>>\n{sentence}\n<<</SENTENCE>>>\n\n'
    'Return ONLY the JSON object with keys "register_fit_score", "off_register_flag", and "reason_code".'
)

JUDGE_JSON_SCHEMA = {
    'name': 'mv109_cross_model_register_judge',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'register_fit_score': {'type': 'integer', 'minimum': 0, 'maximum': 10},
            'off_register_flag': {'type': 'boolean'},
            'reason_code': {'type': 'string', 'enum': list(JUDGE_REASON_CODES)},
        },
        'required': ['register_fit_score', 'off_register_flag', 'reason_code'],
        'additionalProperties': False,
    },
}

# Evaluation constants & arms
PARITY_ATOL = 1e-12
LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
STD_ATOL = rescue.STD_ATOL
TIE_ATOL = 1e-12

EVAL_ARMS = (
    'mv106_bge_doc_centred_logreg_oof',
    'mv106_combined_all_oof',
    'mv109_modernbert_large_oof',
    'mv109_llm_cross_model_judge',
    'mv109_two_layer_modernbert_slow_oof',
    'mv109_two_layer_all_oof',
)

MV109_ARMS = (
    'mv109_modernbert_large_oof',
    'mv109_llm_cross_model_judge',
    'mv109_two_layer_modernbert_slow_oof',
    'mv109_two_layer_all_oof',
)

SAME_GEN_ARMS = (
    'mv106_bge_doc_centred_logreg_oof',
    'mv106_combined_all_oof',
    'mv109_modernbert_large_oof',
)

CROSS_PAIRED_DIFF_SPECS: tuple[tuple[str, str, str], ...] = (
    ('mv109_modernbert_large_oof_minus_mv106_bge_doc_centred_logreg_oof', 'mv109_modernbert_large_oof', 'mv106_bge_doc_centred_logreg_oof'),
    ('mv109_llm_cross_model_judge_minus_mv106_bge_doc_centred_logreg_oof', 'mv109_llm_cross_model_judge', 'mv106_bge_doc_centred_logreg_oof'),
    ('mv109_two_layer_modernbert_slow_oof_minus_mv106_bge_doc_centred_logreg_oof', 'mv109_two_layer_modernbert_slow_oof', 'mv106_bge_doc_centred_logreg_oof'),
    ('mv109_two_layer_all_oof_minus_mv106_bge_doc_centred_logreg_oof', 'mv109_two_layer_all_oof', 'mv106_bge_doc_centred_logreg_oof'),
    ('mv109_llm_cross_model_judge_minus_mv109_modernbert_large_oof', 'mv109_llm_cross_model_judge', 'mv109_modernbert_large_oof'),
    ('mv109_two_layer_modernbert_slow_oof_minus_mv109_modernbert_large_oof', 'mv109_two_layer_modernbert_slow_oof', 'mv109_modernbert_large_oof'),
    ('mv109_two_layer_modernbert_slow_oof_minus_mv109_llm_cross_model_judge', 'mv109_two_layer_modernbert_slow_oof', 'mv109_llm_cross_model_judge'),
    ('mv109_two_layer_all_oof_minus_mv109_modernbert_large_oof', 'mv109_two_layer_all_oof', 'mv109_modernbert_large_oof'),
    ('mv109_two_layer_all_oof_minus_mv109_llm_cross_model_judge', 'mv109_two_layer_all_oof', 'mv109_llm_cross_model_judge'),
    ('mv109_two_layer_all_oof_minus_mv109_two_layer_modernbert_slow_oof', 'mv109_two_layer_all_oof', 'mv109_two_layer_modernbert_slow_oof'),
)

SAME_PAIRED_DIFF_SPECS: tuple[tuple[str, str, str], ...] = (
    ('mv109_modernbert_large_oof_minus_mv106_bge_doc_centred_logreg_oof', 'mv109_modernbert_large_oof', 'mv106_bge_doc_centred_logreg_oof'),
    ('mv109_modernbert_large_oof_minus_mv106_combined_all_oof', 'mv109_modernbert_large_oof', 'mv106_combined_all_oof'),
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-06 register-fit rescue '
    '(MV-84-init ModernBERT-large 395M classifier + strictly cross-model local-LLM register judge '
    'with qwen4-35b-a3b-iq4 + qwen3.8-27b-hq, 100% offline I9, $0.00 USD, Round 218, D-023, D-034, '
    'D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9) on MV-106 exact '
    'frozen 459-pair content-controlled dual-generator benchmark across 24 non-MV-33 discovery docs '
    '/ 5 verbatim MV-84 folds (private test_half completely untouched). NOT a G-06 pass and NOT '
    'MV-46 final operator-edited scheme; carries zero expert/operator judgment; decides nothing for '
    'MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-109 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_and_llm_leases_with_d089_unloads': (
        'Step 2 fit must run under gq -c gpu.3090:1 with /work/embed-write-train/venv/bin/python '
        '(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO); Step 2 judge for '
        'qwen4_on_qwen38 and qwen38_on_qwen4 must run under gq -c llm=<model> using $GQ_MODEL '
        'and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'g06_rescue_bar_verdict': {
        'target': '4 MV-109 arms on pooled cross-generator 5-fold doc-held-out OOF ROC-AUC & |r_topic|',
        'rescues_g06_bar_cross_model': (
            'any mv109_* arm achieves pooled cross-generator roc_auc >= 0.80, ci_lo >= 0.75, '
            'AND abs_pearson_r_with_topic_cosine <= 0.25'
        ),
        'beats_mv106_below_g06_bar': (
            'else if any mv109_* arm has significant positive delta_roc_auc (ci_lo > 0.0) '
            'vs mv106_bge_doc_centred_logreg_oof'
        ),
        'no_gain_over_mv106': 'otherwise',
    },
    'g06_fast_vs_slow_verdict': {
        'target': 'mv109_modernbert_large_oof vs mv109_llm_cross_model_judge on pooled cross-generator ROC-AUC',
        'fast_modernbert_clears_or_matches_slow': (
            'mv109_modernbert_large_oof clears >= 0.80 cross-gen (ci_lo >= 0.75, |r_topic| <= 0.25) '
            'OR (delta(slow - fast) ci_lo <= 0.0 AND mv109_modernbert_large_oof beats MV-106 with ci_lo > 0.0)'
        ),
        'slow_llm_beats_fast_significantly': (
            'else if delta(slow - fast) (mv109_llm_cross_model_judge - mv109_modernbert_large_oof) has ci_lo > 0.0'
        ),
        'both_weak_below_bar': 'otherwise',
    },
    'g06_topic_confound_verdict': {
        'target': 'Best mv109_* pooled cross-generator arm by finite ROC-AUC',
        'content_controlled_register_signal': (
            'best mv109_* pooled cross-generator arm achieves roc_auc >= 0.65, ci_lo >= 0.60, '
            'AND abs_pearson_r_with_topic_cosine <= 0.25'
        ),
        'topic_confounded_or_null': 'otherwise',
    },
    'trained_latency_viability_verdict': {
        'target': 'Fold-0 ModernBERT-large single-sentence pure-inference latency (median_ms & p95_ms)',
        'under_100ms_per_sentence': '0.0 < median_ms < 100.0 AND 0.0 < p95_ms < 100.0',
        'over_100ms_per_sentence': 'otherwise',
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
        Path(mv106.__file__).name: mtm._sha256_file(mv106.__file__),
        Path(mv99.__file__).name: mtm._sha256_file(mv99.__file__),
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


def assert_cross_model_judge_separation(judge_arm: str) -> dict[str, str | int]:
    """Fail-closed check that judge_arm is valid and strictly cross-model (zero self-judging)."""
    if judge_arm not in JUDGE_ARM_SPECS:
        raise SystemExit(
            f'refused: unknown judge_arm {judge_arm!r}; expected strictly cross-model arm in {list(JUDGE_ARMS)}'
        )
    spec = JUDGE_ARM_SPECS[judge_arm]
    if spec['judge_generator'] == spec['target_generator']:
        raise SystemExit(f'refused: self-judging forbidden for judge_arm {judge_arm!r}')
    return spec


def build_d089_unload_command(
    judge_arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
) -> str:
    """Return card-agnostic, placement-safe D-089 conditional unload command with escaped ERE regex."""
    spec = assert_cross_model_judge_separation(judge_arm)
    plain_claim = str(spec['claim']).removeprefix('llm=')
    plain_claim_re = _escape_ere(plain_claim)
    note = f'embed-write MV-109 {judge_arm} unload'
    if model_id is None:
        summary_path = Path(out) / f'judge_summary_{judge_arm}.json'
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-109 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_rescue verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 45m -n "embed-write MV-109 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.d112_g06_register_fit_rescue fit '
            f'--out {out}{rec_flag}'
        ),
    }
    for jarm in JUDGE_ARMS:
        spec = JUDGE_ARM_SPECS[jarm]
        cmds[f'judge_{jarm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["estimate"]} '
            f'-n "embed-write MV-109 Step 2 judge {jarm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_rescue judge '
            f'--judge-arm {jarm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_{jarm}'] = build_d089_unload_command(jarm, out=out)
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-109 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_g06_register_fit_rescue evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv106_dir: Path = MV106_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 23 pinned upstream files strictly by raw-byte SHA-256 (0 JSON/JSONL/NPZ reads, 0 np.load, 0 weight loads)."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv106', Path(mv106_dir), MV106_PINNED_FILES),
        ('modernbert_large', Path(model_dir), MODERNBERT_LARGE_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)
    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv106_dir: Path = MV106_DIR,
    model_dir: Path = MODEL_DIR,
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
        mv106_dir=mv106_dir,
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
        'fast_layer_spec': {
            'backbone': 'ModernBERT-large (395M)',
            'mv84_fold_matched_init': True,
            'mv84_init_seed': MV84_INIT_SEED,
            'expected_mv84_encoder_keys': EXPECTED_MV84_ENCODER_KEYS_COUNT,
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
            'separate_generator_models': [
                'modernbert_large_trained_on_qwen4',
                'modernbert_large_trained_on_qwen38',
            ],
            'n_folds': N_FOLDS,
            'total_fold_fits': N_FOLDS * 2,
            'fit_seed': FIT_SEED,
            'latency_spec': {
                'checkpoint_fold': 0,
                'train_gen': 'qwen4',
                'batch_size': 1,
                'cuda_synchronize': True,
                'warmup_sentences': LATENCY_WARMUP_SENTENCES,
                'budget_ms': LATENCY_BUDGET_MS,
                'pure_inference_mode': True,
                'timing_scope': TIMING_SCOPE,
            },
        },
        'slow_layer_spec': {
            'strictly_cross_model_zero_self_judging': True,
            'judge_arms': JUDGE_ARM_SPECS,
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 2,
            'strip_think_before_json': True,
            'd089_unload_required': True,
            'query_shuffle_seed': QUERY_SHUFFLE_SEED,
            'score_formula': 'off_register_score = (10 - register_fit_score) / 10.0',
            'prompts': {
                'blinded_single_sentence_only': True,
                'system': JUDGE_SYSTEM_PROMPT,
                'user_template': JUDGE_USER_TEMPLATE,
                'json_schema': JUDGE_JSON_SCHEMA,
            },
        },
        'evaluation_spec': {
            'n_folds': N_FOLDS,
            'arms': list(EVAL_ARMS),
            'mv109_arms': list(MV109_ARMS),
            'same_gen_arms': list(SAME_GEN_ARMS),
            'parity_atol': PARITY_ATOL,
            'logistic_lambda': LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'two_layer_modernbert_slow_features': ['modernbert_logit', 'slow_score'],
            'two_layer_all_features': ['mv106_bge_doc_centred', 'modernbert_logit', 'slow_score'],
            'topic_cosine_control': 'abs_pearson_r_with_topic_cosine on corpus sentences (MV-106 verbatim)',
            'cross_paired_diffs': [spec[0] for spec in CROSS_PAIRED_DIFF_SPECS],
            'same_paired_diffs': [spec[0] for spec in SAME_PAIRED_DIFF_SPECS],
            'regimes': [
                'cross_qwen4_to_qwen38',
                'cross_qwen38_to_qwen4',
                'pooled_cross_generator',
                'same_qwen4',
                'same_qwen38',
                'pooled_same_generator',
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
    mv106_dir: Path = MV106_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-109 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ reads, 0 np.load, 0 weight loads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv109/freeze.json')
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
    req_groups = {'mv84', 'mv106', 'modernbert_large'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv106_dir=mv106_dir,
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


# --- Pure-Python Fold Alignment, MV-84 Encoder Key Check & Dataset Reconstruction (Step 2 ONLY) ------------------

def assert_mv84_fold_match(
    fold: int,
    train_docs: list[str] | set[str],
    val_docs: list[str] | set[str],
    mv84_fold_of_doc: dict[str, int],
    ckpt_meta: dict[str, Any] | None = None,
    *,
    fold_of_doc: dict[str, int] | None = None,
    expected_plan_sha256: str | None = None,
    expected_weights_sha256: str | None = None,
) -> None:
    """Fail-closed check that fold k train/val docs and MV-84 checkpoint metadata align (zero leakage)."""
    mv99.assert_mv84_fold_match(
        fold=fold,
        train_docs=train_docs,
        val_docs=val_docs,
        mv84_fold_of_doc=mv84_fold_of_doc,
        ckpt_meta=ckpt_meta,
        fold_of_doc=fold_of_doc,
        expected_plan_sha256=expected_plan_sha256,
        expected_weights_sha256=expected_weights_sha256,
    )


def extract_mv84_encoder_state_dict(
    state_dict: dict[str, Any],
    expected_encoder_keys: set[str] | list[str] | tuple[str, ...],
    *,
    expected_key_count: int | None = EXPECTED_MV84_ENCODER_KEYS_COUNT,
) -> tuple[dict[str, Any], list[str]]:
    """Extract encoder.* weights from an MV-84 checkpoint, ignoring ONLY heads.* and verifying exact key count."""
    enc_state, ignored = mv99.extract_mv84_encoder_state_dict(state_dict, expected_encoder_keys)
    if expected_key_count is not None and len(enc_state) != int(expected_key_count):
        raise SystemExit(
            f'refused: expected exact {expected_key_count}/{expected_key_count} MV-84 encoder keys, '
            f'got {len(enc_state)}'
        )
    return enc_state, ignored


def _load_mv106_both_valid_dataset(mv106_dir: Path) -> dict[str, Any]:
    """Reconstruct MV-106's exact n_both_valid content-controlled dual-generator pair set (Step 2 ONLY)."""
    mv106_dir = Path(mv106_dir)
    manifest = mtm._load_json(mv106_dir / 'pairs_manifest.json', 'mv106/pairs_manifest.json')
    items = manifest['items']

    with np.load(mv106_dir / 'rewrite_embeddings.npz', allow_pickle=False) as npz:
        orig_vecs_all = np.asarray(npz['orig_vecs'], dtype=np.float64)
        q4_vecs_all = np.asarray(npz['qwen4_vecs'], dtype=np.float64)
        q38_vecs_all = np.asarray(npz['qwen38_vecs'], dtype=np.float64)
        q4_mask = np.asarray(npz['qwen4_valid_mask'], dtype=bool)
        q38_mask = np.asarray(npz['qwen38_valid_mask'], dtype=bool)
        doc_mean_vecs = np.asarray(npz['doc_mean_bge_vecs'], dtype=np.float64)
        doc_ids_arr = [str(x) for x in npz['doc_ids'].tolist()]
        npz_item_ids = [str(x) for x in npz['item_ids'].tolist()]
        orig_rg04_all = np.asarray(npz['orig_rg04'], dtype=np.float64)
        q4_rg04_all = np.asarray(npz['qwen4_rg04'], dtype=np.float64)
        q38_rg04_all = np.asarray(npz['qwen38_rg04'], dtype=np.float64)

    manifest_ids = [str(it['item_id']) for it in items]
    if npz_item_ids != manifest_ids:
        raise SystemExit('refused: mv106/rewrite_embeddings.npz item_ids do not match pairs_manifest.json')

    both_mask = q4_mask & q38_mask
    sel_idx = np.where(both_mask)[0]
    if len(sel_idx) < 10:
        raise SystemExit(f'refused: too few n_both_valid pairs in mv106 ({len(sel_idx)})')

    j_q4 = mv106._load_latest_rewrite_journal(mv106_dir / 'rewrites_qwen4_35b.jsonl')
    j_q38 = mv106._load_latest_rewrite_journal(mv106_dir / 'rewrites_qwen38_27b.jsonl')

    sel_items = [items[i] for i in sel_idx]
    orig_texts: list[str] = []
    q4_texts: list[str] = []
    q38_texts: list[str] = []
    for it in sel_items:
        iid = str(it['item_id'])
        r4 = j_q4.get(iid)
        r38 = j_q38.get(iid)
        if not (r4 and r4.get('status') == 'ok' and r4.get('valid_content_preserved') and isinstance(r4.get('rewritten_sentence'), str)):
            raise SystemExit(f'refused: mv106 qwen4 rewrite missing/invalid for both-valid item {iid}')
        if not (r38 and r38.get('status') == 'ok' and r38.get('valid_content_preserved') and isinstance(r38.get('rewritten_sentence'), str)):
            raise SystemExit(f'refused: mv106 qwen38 rewrite missing/invalid for both-valid item {iid}')
        orig_texts.append(str(it['original_text']).strip())
        q4_texts.append(str(r4['rewritten_sentence']).strip())
        q38_texts.append(str(r38['rewritten_sentence']).strip())

    doc_to_mean = {d: doc_mean_vecs[i] for i, d in enumerate(doc_ids_arr)}
    item_docs = [str(it['doc_id']) for it in sel_items]
    roles = [str(it['mv84_role']) for it in sel_items]
    folds = np.asarray([int(it['fold']) for it in sel_items], dtype=np.int64)
    mu_per_item = np.asarray([doc_to_mean[d] for d in item_docs], dtype=np.float64)

    orig_vecs = orig_vecs_all[sel_idx]
    q4_vecs = q4_vecs_all[sel_idx]
    q38_vecs = q38_vecs_all[sel_idx]
    orig_unit = mv106._l2_normalize_rows(orig_vecs)
    mu_unit = mv106._l2_normalize_rows(mu_per_item)
    topic_cos = np.sum(orig_unit * mu_unit, axis=1)

    return {
        'manifest': manifest,
        'sel_items': sel_items,
        'item_ids': [str(it['item_id']) for it in sel_items],
        'item_docs': item_docs,
        'roles': roles,
        'folds': folds,
        'orig_texts': orig_texts,
        'q4_texts': q4_texts,
        'q38_texts': q38_texts,
        'orig_vecs': orig_vecs,
        'q4_vecs': q4_vecs,
        'q38_vecs': q38_vecs,
        'mu_per_item': mu_per_item,
        'orig_rg04': orig_rg04_all[sel_idx],
        'q4_rg04': q4_rg04_all[sel_idx],
        'q38_rg04': q38_rg04_all[sel_idx],
        'topic_cos': topic_cos,
    }


# --- Step 2 Fast Layer: MV-84-Init ModernBERT-large 5-Fold Classifier + Latency Benchmark ------------------------

def _load_mv84_init_modernbert_large(model_dir: Path, ckpt_path: Path):
    """Fail-closed offline loader initializing ModernBERT-large encoder from MV-84 fold-{f} checkpoint (170/170 keys)."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    encoder, info = AutoModel.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float32,
        use_kernels=False,
        output_loading_info=True,
    )
    if info.get('missing_keys') or info.get('mismatched_keys'):
        raise SystemExit(f'refused: local ModernBERT-large base config/weights incomplete: {info}')
    if getattr(encoder, 'use_kernels', False):
        raise SystemExit('refused: transformers attempted to use external kernels')
    if int(encoder.config.hidden_size) != HIDDEN_SIZE:
        raise SystemExit(
            f'refused: expected ModernBERT-large hidden_size={HIDDEN_SIZE}, got {encoder.config.hidden_size}'
        )

    raw_state = load_file(str(ckpt_path), device='cpu')
    enc_state, ignored_heads = extract_mv84_encoder_state_dict(
        raw_state,
        set(encoder.state_dict().keys()),
        expected_key_count=EXPECTED_MV84_ENCODER_KEYS_COUNT,
    )
    load_res = encoder.load_state_dict(enc_state, strict=True)
    if load_res.missing_keys or load_res.unexpected_keys:
        raise SystemExit(
            f'refused: mv84 encoder load_state_dict incomplete: '
            f'missing={load_res.missing_keys}, unexpected={load_res.unexpected_keys}'
        )
    n_keys = len(enc_state)
    del raw_state, enc_state
    return tokenizer, encoder, n_keys, ignored_heads


def _make_sentence_classifier(encoder: Any, dropout: float = DROPOUT):
    """Build single-sentence mean-pooled binary register classifier on top of ModernBERT-large."""
    import torch
    import torch.nn as nn

    class ModernBertSentenceClassifier(nn.Module):
        def __init__(self, enc: nn.Module, drop_p: float) -> None:
            super().__init__()
            self.encoder = enc
            self.drop = nn.Dropout(drop_p)
            self.head = nn.Linear(int(enc.config.hidden_size), 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, use_bf16: bool = False) -> torch.Tensor:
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

    return ModernBertSentenceClassifier(encoder, dropout)


def _cosine_warmup_lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv106_dir: Path = MV106_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Step 2 Fast Layer: 2x 5-fold doc-held-out MV-84-init ModernBERT-large register classifiers + latency benchmark."""
    out = Path(out)
    mv84_dir = Path(mv84_dir)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv106_dir=mv106_dir, model_dir=model_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    use_bf16 = device_str.startswith('cuda')
    precision = 'bfloat16_autocast' if use_bf16 else 'float32'
    t_start = time.perf_counter()

    ds = _load_mv106_both_valid_dataset(mv106_dir)
    n_items = len(ds['item_ids'])
    folds = ds['folds']
    item_docs = ds['item_docs']
    orig_texts = ds['orig_texts']
    rew_by_gen = {'qwen4': ds['q4_texts'], 'qwen38': ds['q38_texts']}

    mv84_table_folds = mv99._load_mv84_table_fold_of_doc(mv84_dir)
    fold_of_doc: dict[str, int] = {}
    for d, f in zip(item_docs, folds.tolist()):
        if d in fold_of_doc and fold_of_doc[d] != int(f):
            raise SystemExit(f'refused: inconsistent fold for doc {d}')
        fold_of_doc[d] = int(f)
    for d, f in fold_of_doc.items():
        if mv84_table_folds.get(d) != f:
            raise SystemExit(f'refused: mv106 fold mismatch vs mv84/table_compat.jsonl for doc {d}')
    mv84_plan_sha = ver['freeze']['upstream_sha256']['mv84']['plan.json']

    oof_logits: dict[str, dict[str, np.ndarray]] = {
        'qwen4': {
            'orig': np.full(n_items, np.nan, dtype=np.float64),
            'qwen4': np.full(n_items, np.nan, dtype=np.float64),
            'qwen38': np.full(n_items, np.nan, dtype=np.float64),
        },
        'qwen38': {
            'orig': np.full(n_items, np.nan, dtype=np.float64),
            'qwen38': np.full(n_items, np.nan, dtype=np.float64),
            'qwen4': np.full(n_items, np.nan, dtype=np.float64),
        },
    }
    fold_summaries: dict[str, dict[str, dict]] = {'qwen4': {}, 'qwen38': {}}
    latency_payload: dict | None = None

    def _predict_texts(model: Any, tokenizer: Any, texts: list[str]) -> np.ndarray:
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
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

    for gen_idx, train_gen in enumerate(('qwen4', 'qwen38')):
        tr_rew_texts = rew_by_gen[train_gen]
        for fold in range(N_FOLDS):
            fold_t0 = time.perf_counter()
            seed = FIT_SEED + gen_idx * 10 + fold
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if use_bf16:
                torch.cuda.manual_seed_all(seed)

            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            train_docs = sorted({item_docs[i] for i in tr_idx})
            val_docs = sorted({item_docs[i] for i in va_idx})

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

            tokenizer, encoder, n_enc_keys, ignored_heads = _load_mv84_init_modernbert_large(model_dir, ckpt_path)
            model = _make_sentence_classifier(encoder, dropout=DROPOUT).to(device)

            train_examples: list[tuple[str, float]] = []
            for i in tr_idx:
                train_examples.append((orig_texts[i], 0.0))
                train_examples.append((tr_rew_texts[i], 1.0))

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
                            f'non-finite training loss at train_gen={train_gen} fold={fold} step={step_done}: {loss.item()}'
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    scale = _cosine_warmup_lr_scale(step_done, total_updates, warmup_updates)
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

            model.eval()
            va_orig = [orig_texts[i] for i in va_idx]
            va_q4 = [rew_by_gen['qwen4'][i] for i in va_idx]
            va_q38 = [rew_by_gen['qwen38'][i] for i in va_idx]
            oof_logits[train_gen]['orig'][va_idx] = _predict_texts(model, tokenizer, va_orig)
            oof_logits[train_gen]['qwen4'][va_idx] = _predict_texts(model, tokenizer, va_q4)
            oof_logits[train_gen]['qwen38'][va_idx] = _predict_texts(model, tokenizer, va_q38)

            # Single-sentence pure-inference GPU latency benchmark on fold-0 eval sentences
            if train_gen == 'qwen4' and fold == 0:
                gc.collect()
                if use_bf16:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                bench_texts = va_orig + va_q4 + va_q38
                pretok = [
                    tokenizer(
                        [t],
                        padding=False,
                        truncation=True,
                        max_length=MAX_LENGTH,
                        return_tensors='pt',
                    )
                    for t in bench_texts
                ]
                with torch.no_grad():
                    for enc_w in pretok[:LATENCY_WARMUP_SENTENCES]:
                        _ = model(enc_w['input_ids'].to(device), enc_w['attention_mask'].to(device), use_bf16=use_bf16)
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    lat_ms: list[float] = []
                    for enc_l in pretok:
                        if use_bf16:
                            torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        _ = model(enc_l['input_ids'].to(device), enc_l['attention_mask'].to(device), use_bf16=use_bf16)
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
                    'train_gen': 'qwen4',
                    'device': device_str,
                    'card': torch.cuda.get_device_name(device) if use_bf16 else None,
                    'precision': precision,
                    'batch_size': 1,
                    'pure_inference_mode': True,
                    'timing_scope': TIMING_SCOPE,
                    'n_warmup': min(LATENCY_WARMUP_SENTENCES, len(pretok)),
                    'n_sentences': len(pretok),
                    'median_ms': float(np.median(lat_arr)),
                    'p95_ms': float(np.percentile(lat_arr, 95)),
                    'mean_ms': float(np.mean(lat_arr)),
                    'share_under_100ms': float(np.mean(lat_arr < LATENCY_BUDGET_MS)),
                    'peak_vram_mb': peak_vram_mb,
                }
                ood._atomic_json(out / 'latency.json', latency_payload)

            fold_summaries[train_gen][str(fold)] = {
                'seed': seed,
                'mv84_init_checkpoint': ckpt_rel,
                'mv84_encoder_keys_loaded': n_enc_keys,
                'mv84_ignored_head_keys': len(ignored_heads),
                'n_train_docs': len(train_docs),
                'n_val_docs': len(val_docs),
                'n_train_pairs': int(len(tr_idx)),
                'n_val_pairs': int(len(va_idx)),
                'epoch_losses': epoch_losses,
                'wall_seconds': time.perf_counter() - fold_t0,
            }

            del model, encoder
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    for gen in ('qwen4', 'qwen38'):
        for split_k, arr in oof_logits[gen].items():
            if not np.all(np.isfinite(arr)):
                raise SystemExit(f'refused: non-finite OOF logits in trained_on_{gen}/{split_k}')

    npz_path = out / 'modernbert_oof_predictions.npz'
    np.savez(
        npz_path,
        item_ids=np.asarray(ds['item_ids']),
        folds=folds,
        doc_ids=np.asarray(item_docs),
        trained_on_qwen4_orig_logits=oof_logits['qwen4']['orig'],
        trained_on_qwen4_qwen4_logits=oof_logits['qwen4']['qwen4'],
        trained_on_qwen4_qwen38_logits=oof_logits['qwen4']['qwen38'],
        trained_on_qwen4_orig_probs=g05._sigmoid(oof_logits['qwen4']['orig']),
        trained_on_qwen4_qwen4_probs=g05._sigmoid(oof_logits['qwen4']['qwen4']),
        trained_on_qwen4_qwen38_probs=g05._sigmoid(oof_logits['qwen4']['qwen38']),
        trained_on_qwen38_orig_logits=oof_logits['qwen38']['orig'],
        trained_on_qwen38_qwen38_logits=oof_logits['qwen38']['qwen38'],
        trained_on_qwen38_qwen4_logits=oof_logits['qwen38']['qwen4'],
        trained_on_qwen38_orig_probs=g05._sigmoid(oof_logits['qwen38']['orig']),
        trained_on_qwen38_qwen38_probs=g05._sigmoid(oof_logits['qwen38']['qwen38']),
        trained_on_qwen38_qwen4_probs=g05._sigmoid(oof_logits['qwen38']['qwen4']),
    )

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'oof_predictions_sha256': mtm._sha256_file(npz_path),
        'lease_id': slow._active_lease_id(),
        'device': device_str,
        'precision': precision,
        'zero_doc_leakage_verified': True,
        'mv84_fold_doc_match_verified': True,
        'n_docs': len(set(item_docs)),
        'n_pairs': n_items,
        'n_folds': N_FOLDS,
        'epochs': epochs,
        'batch_size': batch_size,
        'wall_seconds': time.perf_counter() - t_start,
        'fold_summaries': fold_summaries,
        'latency': latency_payload,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2 Slow Layer: Strictly Cross-Model Blinded Local-LLM Register Judge ------------------------------------

def format_judge_prompt(sentence: str) -> str:
    """Format strictly blinded single-sentence judge prompt (zero pair/label/doc-id/section-id/generator leakage)."""
    s = str(sentence).strip()
    if not s:
        raise SystemExit('refused: empty sentence for judge prompt')
    prompt = JUDGE_USER_TEMPLATE.format(sentence=s)
    slow._assert_prompt_within_cap(JUDGE_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def validate_judge_schema(obj: dict) -> dict | None:
    """Strictly validate judge JSON schema and compute off_register_score = (10 - register_fit_score) / 10.0."""
    if not isinstance(obj, dict):
        return None
    score = obj.get('register_fit_score')
    flag = obj.get('off_register_flag')
    code = obj.get('reason_code')
    if isinstance(score, bool) or not isinstance(score, int) or score < 0 or score > 10:
        return None
    if not isinstance(flag, bool):
        return None
    if not isinstance(code, str) or code not in JUDGE_REASON_CODES:
        return None
    return {
        'register_fit_score': int(score),
        'off_register_score': float((10 - int(score)) / 10.0),
        'off_register_flag': bool(flag),
        'reason_code': code,
    }


def _synthetic_judge_smoke_items() -> list[dict[str, str]]:
    """2-item synthetic smoke batch run before any real corpus prompt."""
    return [
        {
            'query_id': 'smoke_judge_1',
            'sentence': (
                'Differential scanning calorimetry confirmed a 14.5 K shift in the glass-transition '
                'onset across 12 annealed specimens at 25 MPa.'
            ),
        },
        {
            'query_id': 'smoke_judge_2',
            'sentence': (
                'In general, this helpful overview highlights that the updated process can offer '
                'meaningful improvements across a wide range of everyday situations.'
            ),
        },
    ]


def _load_latest_judge_journal(journal_path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if not journal_path.is_file():
        return latest
    for row in ood._read_jsonl(journal_path, journal_path.name):
        qid = row.get('query_id')
        if isinstance(qid, str):
            latest[qid] = row
    return latest


def build_cross_model_judge_queries(ds: dict[str, Any], judge_arm: str) -> list[dict[str, str]]:
    """Build deterministically shuffled 2 * n_both_valid blinded single-sentence items for judge_arm."""
    spec = assert_cross_model_judge_separation(judge_arm)
    target_gen = str(spec['target_generator'])
    rew_texts = ds['q4_texts'] if target_gen == 'qwen4' else ds['q38_texts']

    queries: list[dict[str, str]] = []
    for iid, orig_t, rew_t in zip(ds['item_ids'], ds['orig_texts'], rew_texts):
        queries.append({'query_id': f'{iid}__orig', 'item_id': iid, 'side': 'orig', 'sentence': orig_t})
        queries.append({'query_id': f'{iid}__rew', 'item_id': iid, 'side': 'rew', 'sentence': rew_t})

    rng = random.Random(QUERY_SHUFFLE_SEED)
    rng.shuffle(queries)
    return queries


def judge(
    judge_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv106_dir: Path = MV106_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2 Slow Layer: Strictly cross-model blinded single-sentence local-LLM register judge."""
    spec = assert_cross_model_judge_separation(judge_arm)
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv106_dir=mv106_dir, model_dir=model_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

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
                f'refused: GQ_MODEL {resolved_model!r} does not match judge_arm {judge_arm!r} '
                f'(expected one of {list(allowed_models)})'
            )
    else:
        resolved_model = model or env_model or str(spec['default_alias'])
    arm_max_tokens = int(spec['max_tokens'])

    ds = _load_mv106_both_valid_dataset(mv106_dir)
    queries = build_cross_model_judge_queries(ds, judge_arm)

    journal_path = out / f'judge_{judge_arm}.jsonl'
    existing = _load_latest_judge_journal(journal_path)
    done_ids = {qid for qid, row in existing.items() if row.get('status') == 'ok'}
    pending = [q for q in queries if q['query_id'] not in done_ids]
    skipped_resume = len(queries) - len(pending)

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
        'items_skipped_resume': skipped_resume,
    }
    smoke_ok = True
    client = slow._LocalVerifierClient(resolved_url, api_key)

    def _query_one(q: dict[str, str]) -> tuple[dict | None, dict]:
        usr_p = format_judge_prompt(q['sentence'])
        prompt_chars = slow._assert_prompt_within_cap(JUDGE_SYSTEM_PROMPT, usr_p, cap=PROMPT_MAX_CHARS)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                JUDGE_SYSTEM_PROMPT,
                usr_p,
                json_schema=JUDGE_JSON_SCHEMA,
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
            parsed = validate_judge_schema(obj) if obj is not None else None
            if parsed is not None:
                return parsed, {
                    'query_id': q['query_id'],
                    'item_id': q.get('item_id'),
                    'side': q.get('side'),
                    'judge_arm': judge_arm,
                    'status': 'ok',
                    **parsed,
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
            'query_id': q['query_id'],
            'item_id': q.get('item_id'),
            'side': q.get('side'),
            'judge_arm': judge_arm,
            'status': 'error',
            'register_fit_score': None,
            'off_register_score': None,
            'off_register_flag': None,
            'reason_code': None,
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

    # 2-item synthetic smoke gate before any real corpus prompt
    if pending:
        for s_item in _synthetic_judge_smoke_items():
            parsed, meta = _query_one(s_item)
            if parsed is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic smoke item {s_item["query_id"]} failed for {judge_arm} ({meta["error"]})'
                )

    with journal_path.open('a', encoding='utf-8') as jf:
        for q in pending:
            _, entry = _query_one(q)
            jf.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jf.flush()

    final_map = _load_latest_judge_journal(journal_path)
    n_total = len(queries)
    n_ok = 0
    n_failed = 0
    n_truncated = 0
    for q in queries:
        row = final_map.get(q['query_id'])
        if row is None or row.get('status') != 'ok':
            n_failed += 1
            if row and row.get('finish_reason') == 'length':
                n_truncated += 1
        else:
            n_ok += 1
            if row.get('finish_reason') == 'length':
                n_truncated += 1

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'judge_arm': judge_arm,
        'judge_generator': str(spec['judge_generator']),
        'target_generator': str(spec['target_generator']),
        'model': resolved_model,
        'max_tokens': arm_max_tokens,
        'lease_id': lease_id,
        'smoke_ok': smoke_ok,
        'n_total': n_total,
        'n_ok': n_ok,
        'n_failed': n_failed,
        'n_truncated': n_truncated,
        'queried_this_run': len(pending),
        **counters,
    }
    ood._atomic_json(out / f'judge_summary_{judge_arm}.json', summary)
    return summary


# --- Step 2 Evaluation: Parity Lock, Two-Layer OOF Fusion, Bootstrap & 4-Axis Verdicts ---------------------------

def _fit_two_layer_oof(
    orig_feats: np.ndarray,
    rew_feats: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly 5-fold doc-held-out OOF L2-logistic fusion (lambda=1.0, gtol=1e-12, standardized inside train fold)."""
    n = len(folds)
    oof_orig = np.full(n, np.nan, dtype=np.float64)
    oof_rew = np.full(n, np.nan, dtype=np.float64)
    for k in range(n_folds):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        if len(va_idx) == 0:
            continue
        X_tr = np.vstack([orig_feats[tr_idx], rew_feats[tr_idx]])
        y_tr = np.concatenate([np.zeros(len(tr_idx)), np.ones(len(tr_idx))])
        model, mu, sd = mv106._fit_std_logreg(X_tr, y_tr, lam=LOGISTIC_LAMBDA)
        oof_orig[va_idx] = mv106._predict_std_logreg(model, mu, sd, orig_feats[va_idx])
        oof_rew[va_idx] = mv106._predict_std_logreg(model, mu, sd, rew_feats[va_idx])
    if not (np.all(np.isfinite(oof_orig)) and np.all(np.isfinite(oof_rew))):
        raise SystemExit('refused: non-finite OOF predictions in two-layer logistic fusion')
    return oof_orig, oof_rew


def _evaluate_regime_arms(
    arm_scores: dict[str, dict[str, np.ndarray]],
    arms: tuple[str, ...],
    topic_cos: np.ndarray,
    boot_w: np.ndarray,
) -> tuple[dict, dict[str, dict[str, Any]]]:
    unit_w = np.ones(len(topic_cos), dtype=np.float64)
    metric_names = ('roc_auc', 'pr_auc', 'within_pair_accuracy', 'mean_score_gap', 'abs_pearson_r_with_topic_cosine')
    arms_out: dict[str, dict] = {}
    raw_draws: dict[str, dict[str, Any]] = {}
    for arm in arms:
        orig_sc = arm_scores[arm]['orig']
        rew_sc = arm_scores[arm]['rew']
        pt = mv106._metric_on_weights(orig_sc, rew_sc, topic_cos, unit_w)
        per_m: dict[str, list[float | None]] = {m: [] for m in metric_names}
        for b in range(boot_w.shape[0]):
            mb = mv106._metric_on_weights(orig_sc, rew_sc, topic_cos, boot_w[b])
            for m in metric_names:
                per_m[m].append(mb[m])
        arms_out[arm] = {
            m: mv106._summarize_boot(pt[m], [v for v in per_m[m] if v is not None])
            for m in metric_names
        }
        raw_draws[arm] = {'_point': pt, **per_m}
    return {'arms': arms_out}, raw_draws


def _evaluate_pooled_arms(
    raw1: dict[str, dict[str, Any]],
    raw2: dict[str, dict[str, Any]],
    arms: tuple[str, ...],
    diff_specs: tuple[tuple[str, str, str], ...],
) -> dict:
    metric_names = ('roc_auc', 'pr_auc', 'within_pair_accuracy', 'mean_score_gap', 'abs_pearson_r_with_topic_cosine')
    arms_out: dict[str, dict] = {}
    pooled_draws: dict[str, dict[str, list[float | None]]] = {}
    pooled_pts: dict[str, dict[str, float | None]] = {}

    for arm in arms:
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
            arms_out[arm][m] = mv106._summarize_boot(pt, [v for v in p_list if v is not None])

    paired_diffs: dict[str, dict] = {}
    for key, a_name, b_name in diff_specs:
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
            paired_diffs[key][out_k] = mv106._summarize_boot(pt_d, d_samps)

    return {'arms': arms_out, 'paired_diffs': paired_diffs}


def evaluate_verdicts(pooled_cross: dict, latency: dict | None) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdicts for MV-109 (strictly fail-closed on None/NaN/inf/bool)."""
    arms = pooled_cross.get('arms', {}) if isinstance(pooled_cross, dict) else {}
    diffs = pooled_cross.get('paired_diffs', {}) if isinstance(pooled_cross, dict) else {}

    def _arm_box(arm: str, metric: str, field: str) -> object:
        a = arms.get(arm)
        if not isinstance(a, dict):
            return None
        m = a.get(metric)
        if not isinstance(m, dict):
            return None
        return m.get(field)

    def _diff_ci_lo(key: str) -> object:
        d = diffs.get(key)
        if not isinstance(d, dict):
            return None
        m = d.get('delta_roc_auc')
        if not isinstance(m, dict):
            return None
        return m.get('ci_lo')

    def _clears_rescue_bar(arm: str) -> bool:
        roc_f = _arm_box(arm, 'roc_auc', 'figure')
        roc_lo = _arm_box(arm, 'roc_auc', 'ci_lo')
        r_top = _arm_box(arm, 'abs_pearson_r_with_topic_cosine', 'figure')
        return (
            _is_finite_num(roc_f) and _is_finite_num(roc_lo) and _is_finite_num(r_top)
            and float(roc_f) >= 0.80 and float(roc_lo) >= 0.75 and float(r_top) <= 0.25
        )

    def _beats_mv106(arm: str) -> bool:
        lo = _diff_ci_lo(f'{arm}_minus_mv106_bge_doc_centred_logreg_oof')
        return _is_finite_num(lo) and float(lo) > 0.0

    # 1. g06_rescue_bar_verdict
    if any(_clears_rescue_bar(a) for a in MV109_ARMS):
        v_rescue = 'rescues_g06_bar_cross_model'
    elif any(_beats_mv106(a) for a in MV109_ARMS):
        v_rescue = 'beats_mv106_below_g06_bar'
    else:
        v_rescue = 'no_gain_over_mv106'

    # 2. g06_fast_vs_slow_verdict
    sf_lo = _diff_ci_lo('mv109_llm_cross_model_judge_minus_mv109_modernbert_large_oof')
    fast_clears = _clears_rescue_bar('mv109_modernbert_large_oof')
    fast_matches_and_beats = _is_finite_num(sf_lo) and float(sf_lo) <= 0.0 and _beats_mv106('mv109_modernbert_large_oof')
    if fast_clears or fast_matches_and_beats:
        v_fast_slow = 'fast_modernbert_clears_or_matches_slow'
    elif _is_finite_num(sf_lo) and float(sf_lo) > 0.0:
        v_fast_slow = 'slow_llm_beats_fast_significantly'
    else:
        v_fast_slow = 'both_weak_below_bar'

    # 3. g06_topic_confound_verdict
    best_arm: str | None = None
    best_roc = -math.inf
    for a in MV109_ARMS:
        rf = _arm_box(a, 'roc_auc', 'figure')
        if _is_finite_num(rf) and float(rf) > best_roc:
            best_roc = float(rf)
            best_arm = a
    if best_arm is not None:
        b_roc = _arm_box(best_arm, 'roc_auc', 'figure')
        b_lo = _arm_box(best_arm, 'roc_auc', 'ci_lo')
        b_rt = _arm_box(best_arm, 'abs_pearson_r_with_topic_cosine', 'figure')
        if (
            _is_finite_num(b_roc) and _is_finite_num(b_lo) and _is_finite_num(b_rt)
            and float(b_roc) >= 0.65 and float(b_lo) >= 0.60 and float(b_rt) <= 0.25
        ):
            v_topic = 'content_controlled_register_signal'
        else:
            v_topic = 'topic_confounded_or_null'
    else:
        v_topic = 'topic_confounded_or_null'

    # 4. trained_latency_viability_verdict
    med = latency.get('median_ms') if isinstance(latency, dict) else None
    p95 = latency.get('p95_ms') if isinstance(latency, dict) else None
    if (
        _is_finite_num(med) and _is_finite_num(p95)
        and 0.0 < float(med) < LATENCY_BUDGET_MS
        and 0.0 < float(p95) < LATENCY_BUDGET_MS
    ):
        v_lat = 'under_100ms_per_sentence'
    else:
        v_lat = 'over_100ms_per_sentence'

    return {
        'g06_rescue_bar_verdict': v_rescue,
        'g06_fast_vs_slow_verdict': v_fast_slow,
        'g06_topic_confound_verdict': v_topic,
        'trained_latency_viability_verdict': v_lat,
    }


def _extract_judge_scores(journal_path: Path, item_ids: list[str], judge_arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Load strictly aligned (orig, rew) off_register_score arrays from a cross-model judge journal."""
    jmap = _load_latest_judge_journal(journal_path)
    orig_sc = np.zeros(len(item_ids), dtype=np.float64)
    rew_sc = np.zeros(len(item_ids), dtype=np.float64)
    for i, iid in enumerate(item_ids):
        for side, arr in (('orig', orig_sc), ('rew', rew_sc)):
            qid = f'{iid}__{side}'
            row = jmap.get(qid)
            if row is None or row.get('status') != 'ok':
                raise SystemExit(f'refused: missing/failed judge entry {qid} in {judge_arm}')
            val = row.get('off_register_score')
            if not _is_finite_num(val):
                raise SystemExit(f'refused: non-finite off_register_score for {qid} in {judge_arm}')
            arr[i] = float(val)
    return orig_sc, rew_sc


def _verify_mv106_parity(
    mv106_results: dict,
    n_both_valid: int,
    regimes_out: dict[str, dict],
) -> dict:
    """Verify exact <= 1e-12 parity against pinned mv106/results.json for denominator & baseline arms."""
    if int(mv106_results.get('n_both_valid', -1)) != int(n_both_valid):
        raise SystemExit(
            f'refused: n_both_valid parity mismatch ({n_both_valid} vs mv106 {mv106_results.get("n_both_valid")})'
        )
    metric_names = ('roc_auc', 'pr_auc', 'within_pair_accuracy', 'mean_score_gap', 'abs_pearson_r_with_topic_cosine')
    arm_pairs = (
        ('mv106_bge_doc_centred_logreg_oof', 'bge_doc_centred_logreg_oof'),
        ('mv106_combined_all_oof', 'combined_all_oof'),
    )
    regimes_to_check = (
        'pooled_cross_generator',
        'pooled_same_generator',
        'cross_qwen4_to_qwen38',
        'cross_qwen38_to_qwen4',
    )
    max_abs_diff = 0.0
    n_checked = 0
    for reg in regimes_to_check:
        for mv109_arm, mv106_arm in arm_pairs:
            for m in metric_names:
                got = regimes_out[reg]['arms'][mv109_arm][m]['figure']
                exp = mv106_results[reg]['arms'][mv106_arm][m]['figure']
                if not (_is_finite_num(got) and _is_finite_num(exp)):
                    raise SystemExit(f'refused: non-finite parity value for {reg}/{mv106_arm}/{m}')
                diff = abs(float(got) - float(exp))
                max_abs_diff = max(max_abs_diff, diff)
                n_checked += 1
                if diff > PARITY_ATOL:
                    raise SystemExit(
                        f'refused: MV-106 parity check failed on {reg}/{mv106_arm}/{m}: '
                        f'got={got}, expected={exp}, diff={diff:.3e} > {PARITY_ATOL:.1e}'
                    )
    return {'ok': True, 'n_checked': n_checked, 'max_abs_diff': max_abs_diff, 'atol': PARITY_ATOL}


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv106_dir: Path = MV106_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 Evaluation: MV-106 parity lock, 6-arm 5-fold OOF scoring, 2,000-draw doc bootstrap & 4-axis verdicts."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv106_dir=mv106_dir, model_dir=model_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    frz_sha = ver['freeze_sha256']

    ds = _load_mv106_both_valid_dataset(mv106_dir)
    mv106_results = mtm._load_json(Path(mv106_dir) / 'results.json', 'mv106/results.json')
    item_ids = ds['item_ids']
    item_docs = ds['item_docs']
    folds = ds['folds']
    topic_cos = ds['topic_cos']
    n_both = len(item_ids)

    # Recompute MV-106 baselines identically
    mv106_scores = mv106._score_all_arms_oof(
        ds['orig_vecs'], ds['q4_vecs'], ds['q38_vecs'], ds['mu_per_item'],
        ds['orig_rg04'], ds['q4_rg04'], ds['q38_rg04'],
        ds['roles'], folds, item_docs, n_folds=N_FOLDS,
    )

    # Load ModernBERT OOF predictions & latency
    fit_sum = mtm._load_json(out / 'fit_summary.json', 'mv109/fit_summary.json')
    if fit_sum.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    npz_path = out / 'modernbert_oof_predictions.npz'
    if mtm._sha256_file(npz_path) != fit_sum.get('oof_predictions_sha256'):
        raise SystemExit('refused: modernbert_oof_predictions.npz sha256 mismatch vs fit_summary.json')
    latency = mtm._load_json(out / 'latency.json', 'mv109/latency.json')
    if latency.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')

    with np.load(npz_path, allow_pickle=False) as npz:
        mb_ids = [str(x) for x in npz['item_ids'].tolist()]
        if mb_ids != item_ids:
            raise SystemExit('refused: modernbert_oof_predictions.npz item_ids do not match mv106 n_both_valid')
        q4_orig_l = np.asarray(npz['trained_on_qwen4_orig_logits'], dtype=np.float64)
        q4_q4_l = np.asarray(npz['trained_on_qwen4_qwen4_logits'], dtype=np.float64)
        q4_q38_l = np.asarray(npz['trained_on_qwen4_qwen38_logits'], dtype=np.float64)
        q4_orig_p = np.asarray(npz['trained_on_qwen4_orig_probs'], dtype=np.float64)
        q4_q4_p = np.asarray(npz['trained_on_qwen4_qwen4_probs'], dtype=np.float64)
        q4_q38_p = np.asarray(npz['trained_on_qwen4_qwen38_probs'], dtype=np.float64)

        q38_orig_l = np.asarray(npz['trained_on_qwen38_orig_logits'], dtype=np.float64)
        q38_q38_l = np.asarray(npz['trained_on_qwen38_qwen38_logits'], dtype=np.float64)
        q38_q4_l = np.asarray(npz['trained_on_qwen38_qwen4_logits'], dtype=np.float64)
        q38_orig_p = np.asarray(npz['trained_on_qwen38_orig_probs'], dtype=np.float64)
        q38_q38_p = np.asarray(npz['trained_on_qwen38_qwen38_probs'], dtype=np.float64)
        q38_q4_p = np.asarray(npz['trained_on_qwen38_qwen4_probs'], dtype=np.float64)

    # Load cross-model slow LLM judge summaries & scores
    judge_summaries = {}
    for jarm in JUDGE_ARMS:
        js = mtm._load_json(out / f'judge_summary_{jarm}.json', f'mv109/judge_summary_{jarm}.json')
        if js.get('freeze_sha256') != frz_sha:
            raise SystemExit(f'refused: judge_summary_{jarm}.json freeze_sha256 mismatch')
        if int(js.get('n_failed', 1)) != 0:
            raise SystemExit(f'refused: judge_summary_{jarm}.json has n_failed={js.get("n_failed")}')
        judge_summaries[jarm] = js

    slow_c438_orig, slow_c438_rew = _extract_judge_scores(out / 'judge_qwen4_on_qwen38.jsonl', item_ids, 'qwen4_on_qwen38')
    slow_c384_orig, slow_c384_rew = _extract_judge_scores(out / 'judge_qwen38_on_qwen4.jsonl', item_ids, 'qwen38_on_qwen4')

    # Strictly 5-fold doc-held-out OOF two-layer fusions per cross-generator direction
    bge_c438_orig = mv106_scores['cross_qwen4_to_qwen38']['bge_doc_centred_logreg_oof']['orig']
    bge_c438_rew = mv106_scores['cross_qwen4_to_qwen38']['bge_doc_centred_logreg_oof']['rew']
    tl_ms_c438_o, tl_ms_c438_r = _fit_two_layer_oof(
        np.column_stack([q4_orig_l, slow_c438_orig]),
        np.column_stack([q4_q38_l, slow_c438_rew]),
        folds,
    )
    tl_all_c438_o, tl_all_c438_r = _fit_two_layer_oof(
        np.column_stack([bge_c438_orig, q4_orig_l, slow_c438_orig]),
        np.column_stack([bge_c438_rew, q4_q38_l, slow_c438_rew]),
        folds,
    )

    bge_c384_orig = mv106_scores['cross_qwen38_to_qwen4']['bge_doc_centred_logreg_oof']['orig']
    bge_c384_rew = mv106_scores['cross_qwen38_to_qwen4']['bge_doc_centred_logreg_oof']['rew']
    tl_ms_c384_o, tl_ms_c384_r = _fit_two_layer_oof(
        np.column_stack([q38_orig_l, slow_c384_orig]),
        np.column_stack([q38_q4_l, slow_c384_rew]),
        folds,
    )
    tl_all_c384_o, tl_all_c384_r = _fit_two_layer_oof(
        np.column_stack([bge_c384_orig, q38_orig_l, slow_c384_orig]),
        np.column_stack([bge_c384_rew, q38_q4_l, slow_c384_rew]),
        folds,
    )

    cross_4_38_scores = {
        'mv106_bge_doc_centred_logreg_oof': mv106_scores['cross_qwen4_to_qwen38']['bge_doc_centred_logreg_oof'],
        'mv106_combined_all_oof': mv106_scores['cross_qwen4_to_qwen38']['combined_all_oof'],
        'mv109_modernbert_large_oof': {'orig': q4_orig_p, 'rew': q4_q38_p},
        'mv109_llm_cross_model_judge': {'orig': slow_c438_orig, 'rew': slow_c438_rew},
        'mv109_two_layer_modernbert_slow_oof': {'orig': tl_ms_c438_o, 'rew': tl_ms_c438_r},
        'mv109_two_layer_all_oof': {'orig': tl_all_c438_o, 'rew': tl_all_c438_r},
    }
    cross_38_4_scores = {
        'mv106_bge_doc_centred_logreg_oof': mv106_scores['cross_qwen38_to_qwen4']['bge_doc_centred_logreg_oof'],
        'mv106_combined_all_oof': mv106_scores['cross_qwen38_to_qwen4']['combined_all_oof'],
        'mv109_modernbert_large_oof': {'orig': q38_orig_p, 'rew': q38_q4_p},
        'mv109_llm_cross_model_judge': {'orig': slow_c384_orig, 'rew': slow_c384_rew},
        'mv109_two_layer_modernbert_slow_oof': {'orig': tl_ms_c384_o, 'rew': tl_ms_c384_r},
        'mv109_two_layer_all_oof': {'orig': tl_all_c384_o, 'rew': tl_all_c384_r},
    }
    same_q4_scores = {
        'mv106_bge_doc_centred_logreg_oof': mv106_scores['same_qwen4']['bge_doc_centred_logreg_oof'],
        'mv106_combined_all_oof': mv106_scores['same_qwen4']['combined_all_oof'],
        'mv109_modernbert_large_oof': {'orig': q4_orig_p, 'rew': q4_q4_p},
    }
    same_q38_scores = {
        'mv106_bge_doc_centred_logreg_oof': mv106_scores['same_qwen38']['bge_doc_centred_logreg_oof'],
        'mv106_combined_all_oof': mv106_scores['same_qwen38']['combined_all_oof'],
        'mv109_modernbert_large_oof': {'orig': q38_orig_p, 'rew': q38_q38_p},
    }

    active_docs = sorted(set(item_docs))
    boot_w = mv106._build_doc_boot_weights(item_docs, active_docs, bootstrap_draws, BOOT_SEED)

    cross_4_38, raw_c438 = _evaluate_regime_arms(cross_4_38_scores, EVAL_ARMS, topic_cos, boot_w)
    cross_38_4, raw_c384 = _evaluate_regime_arms(cross_38_4_scores, EVAL_ARMS, topic_cos, boot_w)
    pooled_cross = _evaluate_pooled_arms(raw_c438, raw_c384, EVAL_ARMS, CROSS_PAIRED_DIFF_SPECS)

    same_q4, raw_sq4 = _evaluate_regime_arms(same_q4_scores, SAME_GEN_ARMS, topic_cos, boot_w)
    same_q38, raw_sq38 = _evaluate_regime_arms(same_q38_scores, SAME_GEN_ARMS, topic_cos, boot_w)
    pooled_same = _evaluate_pooled_arms(raw_sq4, raw_sq38, SAME_GEN_ARMS, SAME_PAIRED_DIFF_SPECS)

    parity_checks = _verify_mv106_parity(
        mv106_results,
        n_both,
        {
            'pooled_cross_generator': pooled_cross,
            'pooled_same_generator': pooled_same,
            'cross_qwen4_to_qwen38': cross_4_38,
            'cross_qwen38_to_qwen4': cross_38_4,
        },
    )

    verdicts = evaluate_verdicts(pooled_cross, latency)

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
        'n_docs': len(active_docs),
        'n_both_valid': n_both,
        'parity_checks': parity_checks,
        'latency': latency,
        'judge_telemetry': judge_summaries,
        'cross_qwen4_to_qwen38': cross_4_38,
        'cross_qwen38_to_qwen4': cross_38_4,
        'pooled_cross_generator': pooled_cross,
        'same_qwen4': same_q4,
        'same_qwen38': same_q38,
        'pooled_same_generator': pooled_same,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-109: D-112 G-06 Register-Fit Rescue (MV-84-Init ModernBERT-large + Cross-Model Local-LLM Judge)',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv106-dir', type=Path, default=MV106_DIR)
        p.add_argument('--model-dir', type=Path, default=MODEL_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'fit', 'judge', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'fit':
            sp.add_argument('--epochs', type=int, default=EPOCHS)
            sp.add_argument('--batch-size', type=int, default=BATCH_SIZE)
        elif name == 'judge':
            sp.add_argument('--judge-arm', required=True, choices=list(JUDGE_ARMS))
            sp.add_argument('--base-url', default=None)
            sp.add_argument('--model', default=None)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv106_dir=args.mv106_dir,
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
        res = fit(**common, epochs=args.epochs, batch_size=args.batch_size)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_pairs': res['n_pairs'],
            'n_docs': res['n_docs'],
            'latency': res['latency'],
        }))
    elif args.cmd == 'judge':
        res = judge(args.judge_arm, **common, base_url=args.base_url, model=args.model)
        print(json.dumps({
            'ok': res['n_failed'] == 0,
            'row': ROW,
            'judge_arm': res['judge_arm'],
            'model': res['model'],
            'n_total': res['n_total'],
            'n_ok': res['n_ok'],
            'n_failed': res['n_failed'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_both_valid': res['n_both_valid'],
            'parity_max_abs_diff': res['parity_checks']['max_abs_diff'],
            'verdicts': res['verdicts'],
        }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
