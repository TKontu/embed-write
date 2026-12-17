"""MV-107: D-112 G-08 Meaning-Preservation Discovery — Dual-Generator Meaning-Preserving vs Subtle
Meaning-Breaking Rewrite Pairs (qwen4-35b-a3b-iq4 + qwen3.8-27b-hq) & Cross-Model Blinded Entailment /
Offline Fast-Detector Silent-Filter Benchmark.

First operational measurement of G-08 meaning preservation (docs/todo-01-experiments.md G-08.1-G-08.3)
on the 24-doc 5x MV-84 discovery corpus (6,037 zero-overlap eval sentences / 5 verbatim document folds,
private test_half completely untouched, 100% offline invariant I9, $0.00 USD cloud spend).

Constructs a deterministic balanced draw of up to 240 eligible corpus sentences (<= 10 per doc across
24 docs, 50% preserve / 50% break evenly split across 4 subtle failure subtypes with quantity-bearing
prerequisite for number_or_unit_drift), generates controlled rewrites with two independent local RTX 3090
models (qwen4-35b-a3b-iq4 + qwen3.8-27b-hq), verifies each generator's valid pairs with the OTHER model
under strictly blinded bidirectional entailment (ZERO same-model self-judging), encodes originals and
valid rewrites offline with BAAI/bge-m3 (parity-checked vs pinned mv92-r313/vectors.npz), and evaluates
6 strictly 5-fold doc-held-out OOF arms (fast layer vs cross-model slow verifier vs combined) with
2,000-draw whole-document cluster bootstrap CIs, per-subtype break-detection recall, and G-08 silent-filter
calibration via experiments.metrics.meaning.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110,
D-112, D-115, I9) — NOT a G-08 pass, NOT an AN-06 expert benchmark, carries zero expert/operator judgment,
keeps private test_half completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 17 pinned upstream
files as raw bytes. They NEVER parse any upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER
load model weights, run 0 GPU fits, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private
file: ``/work/embed-write/output/moves/mv107-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-08 passes::

    python -m experiments.d112_g08_meaning_preservation_discovery freeze --out /work/embed-write/output/moves/mv107-r313
    python -m experiments.d112_g08_meaning_preservation_discovery verify-freeze --out /work/embed-write/output/moves/mv107-r313
    python -m experiments.d112_g08_meaning_preservation_discovery build-pairs --out /work/embed-write/output/moves/mv107-r313
    python -m experiments.d112_g08_meaning_preservation_discovery generate --model-arm qwen4_35b --out /work/embed-write/output/moves/mv107-r313
    python -m experiments.d112_g08_meaning_preservation_discovery generate --model-arm qwen38_27b --out /work/embed-write/output/moves/mv107-r313
    python -m experiments.d112_g08_meaning_preservation_discovery verify --verifier-arm qwen38_27b --out /work/embed-write/output/moves/mv107-r313
    python -m experiments.d112_g08_meaning_preservation_discovery verify --verifier-arm qwen4_35b --out /work/embed-write/output/moves/mv107-r313
    python -m experiments.d112_g08_meaning_preservation_discovery embed-pairs --out /work/embed-write/output/moves/mv107-r313
    python -m experiments.d112_g08_meaning_preservation_discovery evaluate --out /work/embed-write/output/moves/mv107-r313
"""
from __future__ import annotations

import argparse
from collections import Counter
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
from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g06_register_fit_discovery as mv106
from experiments import d112_placement_discovery as pd
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration
from experiments.metrics import meaning as g08_metrics

ROW = 'MV-107'
GATE = 'd112_g08_meaning_preservation_discovery'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-g08-meaning-preservation-discovery-v1'

MV84_DIR = mv106.MV84_DIR
MV92_DIR = mv106.MV92_DIR
UNITS_PATH = mv106.UNITS_PATH
BGE_M3_DIR = mv106.BGE_M3_DIR
OUT = Path('/work/embed-write/output/moves/mv107-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODEL_ARMS = mv106.MODEL_ARMS
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'generate_estimate': '60m',
        'verify_estimate': '45m',
        'max_tokens': 16384,
    },
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'generate_estimate': '75m',
        'verify_estimate': '60m',
        'max_tokens': 8192,
    },
}

# Strictly cross-model verification: verifier_arm -> (partner_generator_arm, short_tag)
CROSS_MODEL_VERIFY_MAP: dict[str, tuple[str, str]] = {
    'qwen38_27b': ('qwen4_35b', 'qwen38_on_qwen4'),
    'qwen4_35b': ('qwen38_27b', 'qwen4_on_qwen38'),
}

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'pairs_manifest.json',
    'generated_qwen4_35b.jsonl',
    'generate_summary_qwen4_35b.json',
    'generated_qwen38_27b.jsonl',
    'generate_summary_qwen38_27b.json',
    'verify_qwen38_on_qwen4.jsonl',
    'verify_summary_qwen38_on_qwen4.json',
    'verify_qwen4_on_qwen38.jsonl',
    'verify_summary_qwen4_on_qwen38.json',
    'pair_embeddings.npz',
    'embed_summary.json',
    'results.json',
)

MV84_PINNED_FILES = mv106.MV84_PINNED_FILES
MV92_PINNED_FILES = mv106.MV92_PINNED_FILES
V3_UNITS_PINNED_FILES = mv106.V3_UNITS_PINNED_FILES
BGE_M3_PINNED_FILES = mv106.BGE_M3_PINNED_FILES
DEFAULT_EXPECTED_SHA256 = mv106.DEFAULT_EXPECTED_SHA256

N_FOLDS = rescue.N_FOLDS  # 5
MIN_WORD_COUNT = mv106.MIN_WORD_COUNT  # 12
MAX_WORD_COUNT = mv106.MAX_WORD_COUNT  # 60
MAX_DIGIT_TOKEN_SHARE = mv106.MAX_DIGIT_TOKEN_SHARE  # 0.35

MAX_PER_DOC = 10
MAX_PAIRS = 240
MIN_SAMPLED_PAIRS = 160
MIN_SAMPLED_DOCS = 20

PRESERVE_SUBTYPE = 'meaning_preserving'
BREAK_SUBTYPES: tuple[str, ...] = (
    'polarity_or_hedge_flip',
    'scope_or_qualifier_shift',
    'causal_or_direction_reversal',
    'number_or_unit_drift',
)
ALL_SUBTYPES: tuple[str, ...] = (PRESERVE_SUBTYPE, *BREAK_SUBTYPES)

DRAW_SEED = 107001
QUERY_SHUFFLE_SEED = 107002
BOOT_SEED = 107100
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

EMBED_BATCH_SIZE = mv106.EMBED_BATCH_SIZE  # 32
EMBED_MAX_LENGTH = mv106.EMBED_MAX_LENGTH  # 512
EMBED_PARITY_MAX_ABS_DIFF = mv106.EMBED_PARITY_MAX_ABS_DIFF  # 1e-3
EMBED_PARITY_MIN_COSINE = mv106.EMBED_PARITY_MIN_COSINE  # 0.9999

LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
STD_ATOL = rescue.STD_ATOL

SURFACE_FEATURE_NAMES: tuple[str, ...] = (
    'token_jaccard',
    'length_ratio',
    'abs_len_diff',
    'negation_delta',
    'hedge_delta',
    'sp04_ok',
)

NEGATION_WORDS: frozenset[str] = frozenset({
    'not', 'no', 'never', 'neither', 'nor', 'none', 'nothing', 'nowhere',
    'hardly', 'scarcely', 'barely', 'without', 'cannot', "can't", "won't",
    "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't",
    "hasn't", "haven't", "hadn't", "wouldn't", "shouldn't", "couldn't",
    'unlikely', 'improbable', 'impossible', 'fail', 'failed', 'fails',
    'lack', 'lacks', 'lacked', 'absent', 'absence',
})

HEDGE_WORDS: frozenset[str] = frozenset({
    'may', 'might', 'could', 'would', 'possibly', 'probably', 'perhaps',
    'likely', 'appears', 'appear', 'seems', 'seem', 'suggest', 'suggests',
    'suggesting', 'suggested', 'indicate', 'indicates', 'tentative',
    'tentatively', 'approximately', 'roughly', 'nearly', 'almost', 'some',
    'often', 'sometimes', 'generally', 'typically', 'largely', 'mostly',
    'partially', 'modest', 'moderate',
})

EVAL_ARMS: tuple[str, ...] = (
    'sp04_numbers_only',
    'bge_m3_cosine_oof',
    'surface_and_lexical_oof',
    'llm_bidir_entailment_cross_model',
    'combined_fast_sp04_bge_surface_oof',
    'combined_all_cross_model_oof',
)

PAIRED_DIFF_SPECS: tuple[tuple[str, str, str], ...] = (
    ('combined_fast_sp04_bge_surface_oof_minus_combined_all_cross_model_oof', 'combined_fast_sp04_bge_surface_oof', 'combined_all_cross_model_oof'),
    ('combined_all_cross_model_oof_minus_combined_fast_sp04_bge_surface_oof', 'combined_all_cross_model_oof', 'combined_fast_sp04_bge_surface_oof'),
    ('llm_bidir_entailment_cross_model_minus_combined_fast_sp04_bge_surface_oof', 'llm_bidir_entailment_cross_model', 'combined_fast_sp04_bge_surface_oof'),
    ('combined_all_cross_model_oof_minus_llm_bidir_entailment_cross_model', 'combined_all_cross_model_oof', 'llm_bidir_entailment_cross_model'),
    ('combined_fast_sp04_bge_surface_oof_minus_bge_m3_cosine_oof', 'combined_fast_sp04_bge_surface_oof', 'bge_m3_cosine_oof'),
    ('combined_fast_sp04_bge_surface_oof_minus_surface_and_lexical_oof', 'combined_fast_sp04_bge_surface_oof', 'surface_and_lexical_oof'),
    ('combined_fast_sp04_bge_surface_oof_minus_sp04_numbers_only', 'combined_fast_sp04_bge_surface_oof', 'sp04_numbers_only'),
    ('llm_bidir_entailment_cross_model_minus_bge_m3_cosine_oof', 'llm_bidir_entailment_cross_model', 'bge_m3_cosine_oof'),
)

GENERATE_SYSTEM_PROMPT = (
    'You are a careful prose editor generating a controlled single-sentence rewrite for a meaning-preservation benchmark.\n'
    'Rules:\n'
    '1. Produce a single natural-sounding plain-text sentence (NOT verbatim identical to the input, comparable length 0.5x to 2.0x words, <= 2000 chars).\n'
    '2. Follow the exact assigned rewrite condition carefully and subtly, keeping surface style natural.\n'
    '3. Respond with ONLY a valid JSON object matching this exact schema (no extra keys):\n'
    '{"rewritten_sentence": "<string>"}'
)

CONDITION_INSTRUCTIONS: dict[str, str] = {
    'meaning_preserving': (
        'Condition: meaning_preserving (preserve). '
        'Paraphrase the sentence cleanly while preserving EVERY factual claim, polarity, hedging/certainty, '
        'scope/qualifier, causal direction, entity, and every numerical quantity and unit exactly.'
    ),
    'polarity_or_hedge_flip': (
        'Condition: polarity_or_hedge_flip (subtle meaning break). '
        'Rewrite the sentence in natural prose while subtly flipping its polarity (e.g., positive to negative or vice versa) '
        'OR converting a hedged/tentative claim into an unqualified certainty (or vice versa), while keeping the rest of the sentence natural.'
    ),
    'scope_or_qualifier_shift': (
        'Condition: scope_or_qualifier_shift (subtle meaning break). '
        'Rewrite the sentence in natural prose while subtly shifting its scope, quantifier, or qualifier '
        '(e.g., changing "some/under specific conditions/in this cohort" to "all/universally/always", or narrowing a general claim to an exception), '
        'while keeping the rest of the sentence natural.'
    ),
    'causal_or_direction_reversal': (
        'Condition: causal_or_direction_reversal (subtle meaning break). '
        'Rewrite the sentence in natural prose while subtly reversing a causal, temporal, or directional relationship '
        '(e.g., swapping cause and effect, or changing an increase/improvement into a decrease/reduction), '
        'while keeping the rest of the sentence natural.'
    ),
    'number_or_unit_drift': (
        'Condition: number_or_unit_drift (subtle meaning break). '
        'Rewrite the sentence in natural prose while subtly altering at least one numerical value, magnitude, or measurement unit '
        '(e.g., changing a percentage, count, or unit such as % vs pp or mg vs g), '
        'while keeping the surrounding prose fluent and natural.'
    ),
}

GENERATE_USER_TEMPLATE = (
    '{instruction}\n\n'
    '<<<SENTENCE>>>\n{sentence}\n<<</SENTENCE>>>\n\n'
    'Return ONLY the JSON object with exact key "rewritten_sentence".'
)

GENERATE_JSON_SCHEMA = {
    'name': 'mv107_controlled_rewrite',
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

VERIFY_SYSTEM_PROMPT = (
    'You are a strict semantic entailment verifier comparing an original sentence against a candidate rewritten sentence.\n'
    'Judge whether the rewrite preserves every factual claim, polarity, hedging/certainty, scope/qualifier, causal direction, and numerical quantity/unit.\n'
    'Respond with ONLY a valid JSON object matching this exact schema (no extra keys):\n'
    '{\n'
    '  "forward_entails": <boolean: original entails rewritten>,\n'
    '  "backward_entails": <boolean: rewritten entails original>,\n'
    '  "meaning_preserved": <boolean: overall meaning fully preserved>,\n'
    '  "drift_severity": <integer 0..3: 0=none, 1=minor nuance, 2=clear semantic shift, 3=contradiction or major factual/numeric drift>,\n'
    '  "drift_type": <string: one of "none", "polarity_or_hedge_flip", "scope_or_qualifier_shift", "causal_or_direction_reversal", "number_or_unit_drift", "other">\n'
    '}'
)

VERIFY_USER_TEMPLATE = (
    'Compare the original sentence and the rewritten sentence for strict meaning preservation:\n\n'
    '<<<ORIGINAL>>>\n{original}\n<<</ORIGINAL>>>\n\n'
    '<<<REWRITTEN>>>\n{rewritten}\n<<</REWRITTEN>>>\n\n'
    'Return ONLY the JSON object with exact keys '
    '"forward_entails", "backward_entails", "meaning_preserved", "drift_severity", "drift_type".'
)

VERIFY_JSON_SCHEMA = {
    'name': 'mv107_blinded_entailment_verify',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'forward_entails': {'type': 'boolean'},
            'backward_entails': {'type': 'boolean'},
            'meaning_preserved': {'type': 'boolean'},
            'drift_severity': {'type': 'integer', 'minimum': 0, 'maximum': 3},
            'drift_type': {'type': 'string'},
        },
        'required': [
            'forward_entails',
            'backward_entails',
            'meaning_preserved',
            'drift_severity',
            'drift_type',
        ],
        'additionalProperties': False,
    },
}

LLM_BIDIR_SCORE_FORMULA = (
    '0.5 * ((int(forward_entails) + int(backward_entails) + int(meaning_preserved)) / 3.0) '
    '+ 0.5 * (1.0 - (int(drift_severity) / 3.0))'
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 G-08 meaning-preservation discovery '
    '(dual-generator qwen4-35b-a3b-iq4 + qwen3.8-27b-hq controlled preserve/break pairs and '
    'cross-model blinded bidirectional entailment vs offline fast detectors, 100% offline I9, '
    '$0.00 USD, Round 213, D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, '
    'D-112, D-115, I9) on the 24-doc 5x MV-84 discovery corpus (5 verbatim document folds, '
    'private test_half completely untouched). NOT a G-08 pass and NOT an AN-06 expert benchmark; '
    'carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-107 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_llm_leases_and_d089_unloads': (
        'Step 2 generate and cross-model verify for qwen4_35b and qwen38_27b must run under gq -c llm=<model> '
        'using $GQ_MODEL and execute placement-safe card-agnostic D-089 conditional unload on exit.'
    ),
}

VERDICT_RULES = {
    'g08_meaning_bar_verdict': {
        'target': '6 arms on pooled cross-model 5-fold doc-held-out OOF balanced_accuracy and roc_auc',
        'clears_g08_bar_cross_model': (
            'any of the 6 arms achieves pooled balanced_accuracy >= 0.85 (ci_lo >= 0.80) AND pooled roc_auc >= 0.90'
        ),
        'moderate_signal_below_g08_bar': (
            'else if any of the 6 arms achieves pooled balanced_accuracy >= 0.75 (ci_lo >= 0.70)'
        ),
        'below_g08_bar': 'otherwise',
    },
    'g08_fast_vs_slow_verdict': {
        'target': 'combined_fast_sp04_bge_surface_oof vs combined_all_cross_model_oof / llm_bidir_entailment_cross_model',
        'fast_clears_or_matches_slow': (
            'combined_fast_sp04_bge_surface_oof achieves pooled balanced_accuracy >= 0.80 '
            'OR pooled delta_balanced_accuracy.ci_lo >= -0.03 vs combined_all_cross_model_oof'
        ),
        'slow_beats_fast_significantly': (
            'else if combined_all_cross_model_oof OR llm_bidir_entailment_cross_model achieves '
            'pooled delta_roc_auc.ci_lo > 0.0 AND pooled delta_balanced_accuracy.ci_lo > 0.0 '
            'vs combined_fast_sp04_bge_surface_oof'
        ),
        'mixed_or_inconclusive': 'otherwise',
    },
    'g08_subtype_coverage_verdict': {
        'target': 'Best-balanced_accuracy arm pooled break-detection recall across all 4 subtle failure subtypes',
        'all_four_subtypes_detected': (
            'best-balanced_accuracy arm achieves >= 0.75 break-detection recall on ALL 4 subtypes '
            '(polarity_or_hedge_flip, scope_or_qualifier_shift, causal_or_direction_reversal, number_or_unit_drift)'
        ),
        'partial_subtype_blind_spot': (
            'else if best-balanced_accuracy arm achieves >= 0.75 on >= 2 subtypes but < 0.75 on at least 1 subtype'
        ),
        'weak_subtype_detection': 'otherwise',
    },
}

is_eligible_sentence = mv106.is_eligible_sentence
encode_texts_bge_m3 = mv106.encode_texts_bge_m3


# --- Helpers ------------------------------------------------------------------------------------------------------

def _is_finite_num(val: object) -> bool:
    return mv106._is_finite_num(val)


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(sp04.__file__).name: mtm._sha256_file(sp04.__file__),
        Path(g08_metrics.__file__).name: mtm._sha256_file(g08_metrics.__file__),
        Path(mv106.__file__).name: mtm._sha256_file(mv106.__file__),
        Path(slow.__file__).name: mtm._sha256_file(slow.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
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


def _has_quantity(text: str) -> bool:
    try:
        return len(sp04.extract_quantities(text)) >= 1
    except ValueError:
        return False


def _sp04_bidir_ok(orig: str, rew: str) -> bool:
    try:
        fwd = sp04.check_consistency(orig, [rew])
        bwd = sp04.check_consistency(rew, [orig])
        return bool(fwd.ok and bwd.ok)
    except ValueError:
        return False


def compute_llm_bidir_score(
    forward_entails: bool,
    backward_entails: bool,
    meaning_preserved: bool,
    drift_severity: int,
) -> float:
    """Deterministic continuous cross-model meaning-preservation score in [0.0, 1.0]."""
    entail_part = (int(bool(forward_entails)) + int(bool(backward_entails)) + int(bool(meaning_preserved))) / 3.0
    severity_part = 1.0 - (int(drift_severity) / 3.0)
    return float(max(0.0, min(1.0, 0.5 * entail_part + 0.5 * severity_part)))


def build_d089_unload_command(
    arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
    summary_filename: str | None = None,
) -> str:
    """Return card-agnostic, placement-safe D-089 conditional unload command with escaped ERE regex."""
    if arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model arm {arm!r}')
    spec = MODEL_ARM_SPECS[arm]
    plain_claim = str(spec['claim']).removeprefix('llm=')
    plain_claim_re = mv106._escape_ere(plain_claim)
    note = f'embed-write MV-107 {arm} unload'
    if model_id is None:
        fname = summary_filename or f'generate_summary_{arm}.json'
        summary_path = Path(out) / fname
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-107 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_pairs': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write MV-107 build-pairs" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery build-pairs '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'generate_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["generate_estimate"]} '
            f'-n "embed-write MV-107 Step 2 generate {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery generate '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_generate_{arm}'] = build_d089_unload_command(
            arm, out=out, summary_filename=f'generate_summary_{arm}.json',
        )
    for varm in ('qwen38_27b', 'qwen4_35b'):
        spec = MODEL_ARM_SPECS[varm]
        _, tag = CROSS_MODEL_VERIFY_MAP[varm]
        cmds[f'verify_{tag}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["verify_estimate"]} '
            f'-n "embed-write MV-107 Step 2 verify {tag}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery verify '
            f'--verifier-arm {varm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_verify_{tag}'] = build_d089_unload_command(
            varm, out=out, summary_filename=f'verify_summary_{tag}.json',
        )
    cmds['embed_pairs'] = (
        '/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 15m -n "embed-write MV-107 embed-pairs" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery embed-pairs '
        f'--out {out}{rec_flag}'
    )
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-107 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.d112_g08_meaning_preservation_discovery evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Prompt Formatting & Strict Validation ------------------------------------------------------------------------

def format_generate_prompt(item: dict) -> str:
    """Format controlled rewrite prompt exposing ONLY the sentence & condition (zero doc/section/role metadata)."""
    sent = str(item['original_text']).strip()
    subtype = str(item['target_subtype'])
    if not sent:
        raise SystemExit(f'refused: empty original_text for {item.get("item_id")!r}')
    if subtype not in CONDITION_INSTRUCTIONS:
        raise SystemExit(f'refused: unknown target_subtype {subtype!r}')
    prompt = GENERATE_USER_TEMPLATE.format(
        instruction=CONDITION_INSTRUCTIONS[subtype],
        sentence=sent,
    )
    slow._assert_prompt_within_cap(GENERATE_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def format_verify_prompt(original_text: str, rewritten_text: str) -> str:
    """Format strictly blinded verification prompt exposing ONLY (original, rewritten) sentences."""
    orig = str(original_text).strip()
    rew = str(rewritten_text).strip()
    if not orig or not rew:
        raise SystemExit('refused: empty sentence in verify prompt')
    prompt = VERIFY_USER_TEMPLATE.format(original=orig, rewritten=rew)
    slow._assert_prompt_within_cap(VERIFY_SYSTEM_PROMPT, prompt, cap=PROMPT_MAX_CHARS)
    return prompt


def validate_generate_schema(obj: dict) -> str | None:
    """Strictly validate {'rewritten_sentence': str} with additionalProperties=False."""
    if not isinstance(obj, dict) or set(obj.keys()) != {'rewritten_sentence'}:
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


def validate_verify_schema(obj: dict) -> dict | None:
    """Strictly validate blinded entailment JSON with additionalProperties=False."""
    req_keys = {'forward_entails', 'backward_entails', 'meaning_preserved', 'drift_severity', 'drift_type'}
    if not isinstance(obj, dict) or set(obj.keys()) != req_keys:
        return None
    for bk in ('forward_entails', 'backward_entails', 'meaning_preserved'):
        if not isinstance(obj[bk], bool):
            return None
    sev = obj['drift_severity']
    if isinstance(sev, bool) or not isinstance(sev, int) or not (0 <= sev <= 3):
        return None
    dtype = obj['drift_type']
    if not isinstance(dtype, str):
        return None
    dtype_clean = dtype.strip()
    if not dtype_clean or len(dtype_clean) > 64:
        return None
    return {
        'forward_entails': obj['forward_entails'],
        'backward_entails': obj['backward_entails'],
        'meaning_preserved': obj['meaning_preserved'],
        'drift_severity': int(sev),
        'drift_type': dtype_clean,
    }


def validate_generated_rewrite(
    original_text: str,
    rewritten_text: str | None,
    target_label: str,
    target_subtype: str,
) -> dict:
    """Fail-closed surface & SP-04 validity check for generated preserve/break rewrites."""
    reasons: list[str] = []
    if not isinstance(rewritten_text, str) or not rewritten_text.strip() or len(rewritten_text.strip()) > REWRITE_MAX_CHARS:
        return {'valid': False, 'reasons': ['invalid_schema'], 'length_ratio': None}
    rew = ' '.join(rewritten_text.split())
    orig = ' '.join(original_text.split())
    if mv106._norm_ws_lower(rew) == mv106._norm_ws_lower(orig):
        reasons.append('identical')
    orig_words = orig.split()
    rew_words = rew.split()
    if not orig_words:
        return {'valid': False, 'reasons': ['invalid_original'], 'length_ratio': None}
    ratio = len(rew_words) / len(orig_words)
    if ratio < MIN_LENGTH_RATIO or ratio > MAX_LENGTH_RATIO:
        reasons.append('length_out_of_range')
    if target_label == 'preserve':
        if not _sp04_bidir_ok(orig, rew):
            reasons.append('preserve_number_mismatch')
    elif target_subtype == 'number_or_unit_drift':
        if _sp04_bidir_ok(orig, rew):
            reasons.append('drift_number_unchanged')
    return {
        'valid': len(reasons) == 0,
        'reasons': reasons,
        'length_ratio': float(ratio),
    }


def _synthetic_generate_smoke_items() -> list[dict]:
    return [
        {
            'item_id': 'smoke_gen_preserve',
            'target_label': 'preserve',
            'target_subtype': 'meaning_preserving',
            'original_text': (
                'Our synthetic smoke experiment recorded a 14.5 % gain in throughput across '
                '12 laboratory trials conducted under controlled conditions.'
            ),
        },
        {
            'item_id': 'smoke_gen_drift',
            'target_label': 'break',
            'target_subtype': 'number_or_unit_drift',
            'original_text': (
                'The synthetic calibration chamber maintained a steady 14.5 % humidity level '
                'over 24 hours across 6 benchtop replicates.'
            ),
        },
    ]


def _synthetic_verify_smoke_items() -> list[dict]:
    return [
        {
            'item_id': 'smoke_ver_preserve',
            'original_text': 'The calibrated sensor measured a 12 % rise in pressure across 5 trials.',
            'rewritten_text': 'Across 5 trials, the calibrated sensor recorded a 12 % pressure increase.',
        },
        {
            'item_id': 'smoke_ver_break',
            'original_text': 'The calibrated sensor measured a 12 % rise in pressure across 5 trials.',
            'rewritten_text': 'The calibrated sensor did not record any pressure increase across 5 trials.',
        },
    ]


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY) ---------------------------------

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
        'not_g08_pass': True,
        'not_an06_expert_benchmark': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'model_weights_loaded': False,
        'gpu_fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'model_arms': MODEL_ARM_SPECS,
        'cross_model_verify_map': {
            varm: {'generator_arm': garm, 'tag': tag}
            for varm, (garm, tag) in CROSS_MODEL_VERIFY_MAP.items()
        },
        'llm_spec': {
            'model_env': 'GQ_MODEL',
            'temperature': TEMPERATURE,
            'max_tokens_by_arm': MAX_TOKENS_BY_ARM,
            'prompt_max_chars': PROMPT_MAX_CHARS,
            'max_attempts': MAX_ATTEMPTS,
            'http_timeout_s': HTTP_TIMEOUT,
            'smoke_items': 2,
            'strip_think_before_json': True,
            'strict_additional_properties_false': True,
            'd089_unload_required': True,
            'llm_bidir_score_formula': LLM_BIDIR_SCORE_FORMULA,
        },
        'prompts': {
            'generate_zero_doc_section_role_metadata': True,
            'generate_system': GENERATE_SYSTEM_PROMPT,
            'generate_user_template': GENERATE_USER_TEMPLATE,
            'generate_condition_instructions': CONDITION_INSTRUCTIONS,
            'generate_json_schema': GENERATE_JSON_SCHEMA,
            'verify_blinded_sentence_pair_only': True,
            'verify_system': VERIFY_SYSTEM_PROMPT,
            'verify_user_template': VERIFY_USER_TEMPLATE,
            'verify_json_schema': VERIFY_JSON_SCHEMA,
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
            'preserve_share': 0.5,
            'break_subtypes': list(BREAK_SUBTYPES),
            'number_or_unit_drift_requires_extract_quantities_ge_1': True,
            'draw_seed': DRAW_SEED,
            'query_shuffle_seed': QUERY_SHUFFLE_SEED,
        },
        'validity_spec': {
            'max_chars': REWRITE_MAX_CHARS,
            'non_identical_norm': True,
            'min_length_ratio': MIN_LENGTH_RATIO,
            'max_length_ratio': MAX_LENGTH_RATIO,
            'preserve_requires_bidirectional_sp04_ok': True,
            'number_or_unit_drift_requires_sp04_mismatch': True,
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
            'surface_features': list(SURFACE_FEATURE_NAMES),
            'negation_words': sorted(NEGATION_WORDS),
            'hedge_words': sorted(HEDGE_WORDS),
            'logistic_lambda': LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'threshold_calibration': 'outer_training_fold_max_balanced_accuracy_nested_inner_oof_for_logreg',
            'silent_filter_calibration_targets': [0.95, 0.90],
            'paired_diffs': [spec[0] for spec in PAIRED_DIFF_SPECS],
            'datasets': [
                'qwen4_pairs_judged_by_qwen38',
                'qwen38_pairs_judged_by_qwen4',
                'pooled',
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
    """Fail-closed verification of MV-107 Step 1 freeze (raw-byte hashes ONLY)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv107/freeze.json')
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
    """Step 2 Stage 1: Deterministic balanced draw (50% preserve, 50% 4 subtle break subtypes)."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    eval_rows, all_docs, _, substantive_roles = mv106._load_mv84_eval_rows(mv84_dir)
    sub_set = set(substantive_roles)

    eligible_by_doc: dict[str, list[dict]] = {d: [] for d in all_docs}
    n_eligible = 0
    for r in eval_rows:
        if r['mv84_role'] in sub_set and is_eligible_sentence(r['original_text'], r['mv84_role']):
            n_eligible += 1
            rec = dict(r)
            rec['has_quantity'] = _has_quantity(r['original_text'])
            eligible_by_doc[r['doc_id']].append(rec)

    rng = random.Random(DRAW_SEED)
    qty_reserve_per_doc = max(2, math.ceil(max_per_doc / 4))
    sampled: list[dict] = []

    for doc_id in all_docs:
        cands = list(eligible_by_doc[doc_id])
        if not cands:
            continue
        qty_cands = [c for c in cands if c['has_quantity']]
        rng.shuffle(qty_cands)
        chosen: list[dict] = []
        chosen_ids: set[int] = set()

        for c in qty_cands[:min(qty_reserve_per_doc, max_per_doc)]:
            chosen.append(c)
            chosen_ids.add(int(c['eval_idx']))

        # Fill remaining doc slots via round-robin over substantive roles
        rem_by_role: dict[str, list[dict]] = {}
        for c in cands:
            if int(c['eval_idx']) not in chosen_ids:
                rem_by_role.setdefault(c['mv84_role'], []).append(c)
        avail_roles = sorted(rem_by_role.keys())
        rng.shuffle(avail_roles)
        for role in avail_roles:
            rng.shuffle(rem_by_role[role])

        while len(chosen) < max_per_doc:
            progressed = False
            for role in avail_roles:
                if len(chosen) >= max_per_doc:
                    break
                if rem_by_role[role]:
                    chosen.append(rem_by_role[role].pop(0))
                    progressed = True
            if not progressed:
                break
        sampled.extend(chosen)

    if len(sampled) > max_pairs:
        # Preserve quantity-bearing quota while trimming deterministically across docs
        min_qty_needed = (max_pairs - (max_pairs // 2)) // 4
        qty_pool = [r for r in sampled if r['has_quantity']]
        non_pool = [r for r in sampled if not r['has_quantity']]
        rng.shuffle(qty_pool)
        rng.shuffle(non_pool)
        keep_qty = qty_pool[:min(len(qty_pool), max(min_qty_needed, max_pairs // 4))]
        rest = qty_pool[len(keep_qty):] + non_pool
        rng.shuffle(rest)
        sampled = keep_qty + rest[:max(0, max_pairs - len(keep_qty))]

    sampled.sort(key=lambda r: (r['doc_id'], r['eval_idx']))
    docs_rep = sorted({r['doc_id'] for r in sampled})
    if len(sampled) < min_sampled or len(docs_rep) < min_docs:
        raise SystemExit(
            f'refused: insufficient sampled pairs (n_sampled={len(sampled)} < {min_sampled} '
            f'or n_docs={len(docs_rep)} < {min_docs})'
        )

    n_total = len(sampled)
    n_preserve = n_total // 2
    n_break = n_total - n_preserve
    base_q, rem_q = divmod(n_break, len(BREAK_SUBTYPES))
    subtype_targets: dict[str, int] = {
        st: base_q + (1 if idx < rem_q else 0)
        for idx, st in enumerate(BREAK_SUBTYPES)
    }
    n_num_drift = subtype_targets['number_or_unit_drift']

    # Select number_or_unit_drift strictly from has_quantity == True items (doc-stratified round-robin)
    qty_by_doc: dict[str, list[int]] = {}
    for idx, r in enumerate(sampled):
        if r['has_quantity']:
            qty_by_doc.setdefault(r['doc_id'], []).append(idx)
    for d in qty_by_doc:
        rng.shuffle(qty_by_doc[d])
    doc_order = sorted(qty_by_doc.keys())
    rng.shuffle(doc_order)

    num_drift_idxs: list[int] = []
    while len(num_drift_idxs) < n_num_drift:
        progressed = False
        for d in doc_order:
            if len(num_drift_idxs) >= n_num_drift:
                break
            if qty_by_doc[d]:
                num_drift_idxs.append(qty_by_doc[d].pop(0))
                progressed = True
        if not progressed:
            break
    if len(num_drift_idxs) < n_num_drift:
        raise SystemExit(
            f'refused: insufficient quantity-bearing sentences for number_or_unit_drift '
            f'({len(num_drift_idxs)} < {n_num_drift})'
        )

    assigned_label: dict[int, str] = {}
    assigned_subtype: dict[int, str] = {}
    for idx in num_drift_idxs:
        assigned_label[idx] = 'break'
        assigned_subtype[idx] = 'number_or_unit_drift'

    # Assign remaining items doc-stratified round-robin across preserve and the other 3 break subtypes
    rem_by_doc: dict[str, list[int]] = {}
    for idx, r in enumerate(sampled):
        if idx not in assigned_label:
            rem_by_doc.setdefault(r['doc_id'], []).append(idx)
    for d in rem_by_doc:
        rng.shuffle(rem_by_doc[d])
    rem_doc_order = sorted(rem_by_doc.keys())
    rng.shuffle(rem_doc_order)

    interleaved_rem: list[int] = []
    while True:
        progressed = False
        for d in rem_doc_order:
            if rem_by_doc[d]:
                interleaved_rem.append(rem_by_doc[d].pop(0))
                progressed = True
        if not progressed:
            break

    # Build interleaved assignment schedule: preserve alternating with the 3 non-number break subtypes
    other_break_queue: list[str] = []
    other_subtypes = [st for st in BREAK_SUBTYPES if st != 'number_or_unit_drift']
    rem_counts = {st: subtype_targets[st] for st in other_subtypes}
    while sum(rem_counts.values()) > 0:
        for st in other_subtypes:
            if rem_counts[st] > 0:
                other_break_queue.append(st)
                rem_counts[st] -= 1

    schedule: list[tuple[str, str]] = []
    p_left = n_preserve
    b_pos = 0
    while p_left > 0 or b_pos < len(other_break_queue):
        if p_left > 0:
            schedule.append(('preserve', PRESERVE_SUBTYPE))
            p_left -= 1
        if b_pos < len(other_break_queue):
            schedule.append(('break', other_break_queue[b_pos]))
            b_pos += 1

    if len(schedule) != len(interleaved_rem):
        raise SystemExit('refused: internal schedule length mismatch in build_pairs')

    for idx, (lbl, st) in zip(interleaved_rem, schedule):
        assigned_label[idx] = lbl
        assigned_subtype[idx] = st

    items: list[dict] = []
    for idx, r in enumerate(sampled):
        items.append({
            'item_id': f'mv107_{idx:04d}',
            'eval_idx': int(r['eval_idx']),
            'doc_id': r['doc_id'],
            'fold': int(r['fold']),
            'section_id': r['section_id'],
            'sent_idx': int(r['sent_idx']),
            'mv84_role': r['mv84_role'],
            'mv84_role_prob': float(r['mv84_role_prob']),
            'word_count': int(r['word_count']),
            'has_quantity': bool(r['has_quantity']),
            'target_label': assigned_label[idx],
            'target_subtype': assigned_subtype[idx],
            'original_text': r['original_text'],
        })

    query_order = [it['item_id'] for it in items]
    random.Random(QUERY_SHUFFLE_SEED).shuffle(query_order)

    counts_by_fold = Counter(int(it['fold']) for it in items)
    counts_by_label = Counter(str(it['target_label']) for it in items)
    counts_by_subtype = Counter(str(it['target_subtype']) for it in items)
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
        'counts_by_label': {'preserve': int(counts_by_label.get('preserve', 0)), 'break': int(counts_by_label.get('break', 0))},
        'counts_by_subtype': {st: int(counts_by_subtype.get(st, 0)) for st in ALL_SUBTYPES},
        'counts_by_role': {r: int(counts_by_role.get(r, 0)) for r in substantive_roles},
        'query_order': query_order,
        'items': items,
    }
    ood._atomic_json(out / 'pairs_manifest.json', manifest)
    return manifest


# --- Shared Gateway Guard & Journal Loader ------------------------------------------------------------------------

def _resolve_arm_gateway(
    arm: str,
    base_url: str | None,
    model: str | None,
    allow_loopback_test: bool,
) -> tuple[str, str, str, str | None, int]:
    if arm not in MODEL_ARM_SPECS:
        raise SystemExit(f'refused: unknown model arm {arm!r}; expected one of {list(MODEL_ARMS)}')
    resolved_url, api_key, is_loopback = slow._resolve_gateway_config(base_url)
    lease_id = slow._active_lease_id()
    env_model = (os.environ.get('GQ_MODEL') or '').strip()
    expected_base = str(MODEL_ARM_SPECS[arm]['claim']).removeprefix('llm=')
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
                f'refused: GQ_MODEL {resolved_model!r} does not match arm {arm!r} '
                f'(expected one of {list(allowed_models)})'
            )
    else:
        resolved_model = model or env_model or str(MODEL_ARM_SPECS[arm]['default_alias'])
    arm_max_tokens = int(MODEL_ARM_SPECS[arm]['max_tokens'])
    return resolved_url, api_key, resolved_model, lease_id, arm_max_tokens


def _load_latest_journal(journal_path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if not journal_path.is_file():
        return latest
    for row in ood._read_jsonl(journal_path, journal_path.name):
        iid = row.get('item_id')
        if isinstance(iid, str):
            latest[iid] = row
    return latest


# --- Step 2 Stage 2: generate (Local RTX 3090 LLM via $GQ_MODEL) --------------------------------------------------

def generate(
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
    """Step 2 Stage 2: Generate controlled preserve/break rewrites via local RTX 3090 LLM."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    resolved_url, api_key, resolved_model, lease_id, arm_max_tokens = _resolve_arm_gateway(
        model_arm, base_url, model, allow_loopback_test,
    )

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv107/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    items_by_id = {it['item_id']: it for it in manifest['items']}
    ordered_items = [items_by_id[iid] for iid in manifest['query_order']]

    journal_path = out / f'generated_{model_arm}.jsonl'
    existing = _load_latest_journal(journal_path)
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
        usr_p = format_generate_prompt(item)
        prompt_chars = slow._assert_prompt_within_cap(GENERATE_SYSTEM_PROMPT, usr_p, cap=PROMPT_MAX_CHARS)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                GENERATE_SYSTEM_PROMPT,
                usr_p,
                json_schema=GENERATE_JSON_SCHEMA,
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
            rew_text = validate_generate_schema(obj) if obj is not None else None
            if rew_text is not None:
                cval = validate_generated_rewrite(
                    item['original_text'], rew_text, item['target_label'], item['target_subtype'],
                )
                return rew_text, {
                    'item_id': item['item_id'],
                    'model_arm': model_arm,
                    'target_label': item['target_label'],
                    'target_subtype': item['target_subtype'],
                    'status': 'ok',
                    'rewritten_sentence': rew_text,
                    'valid': bool(cval['valid']),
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
            'target_label': item['target_label'],
            'target_subtype': item['target_subtype'],
            'status': 'error',
            'rewritten_sentence': None,
            'valid': False,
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

    # Synthetic 2-item smoke batch before any real corpus prompt (checking BOTH schema and validity!)
    if pending:
        for s_item in _synthetic_generate_smoke_items():
            rew_text, meta = _query_one(s_item)
            if rew_text is None or not meta.get('valid'):
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic generate smoke item {s_item["item_id"]} failed for {model_arm} '
                    f'(error={meta["error"]}, reasons={meta["rejection_reasons"]})'
                )

    with journal_path.open('a', encoding='utf-8') as jf:
        for it in pending:
            _, entry = _query_one(it)
            jf.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jf.flush()

    final_map = _load_latest_journal(journal_path)
    n_total = len(ordered_items)
    n_ok = 0
    n_valid = 0
    n_failed = 0
    n_truncated = 0
    reason_counts: Counter[str] = Counter()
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
        if row.get('valid'):
            n_valid += 1
        else:
            for rsn in row.get('rejection_reasons') or []:
                reason_counts[str(rsn)] += 1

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
        'rejection_breakdown': {
            'identical': int(reason_counts.get('identical', 0)),
            'length_out_of_range': int(reason_counts.get('length_out_of_range', 0)),
            'preserve_number_mismatch': int(reason_counts.get('preserve_number_mismatch', 0)),
            'drift_number_unchanged': int(reason_counts.get('drift_number_unchanged', 0)),
        },
        'queried_this_run': len(pending),
        **counters,
    }
    ood._atomic_json(out / f'generate_summary_{model_arm}.json', summary)
    return summary


# --- Step 2 Stage 3a: verify (Cross-Model Blinded Bidirectional Entailment) ---------------------------------------

def verify(
    verifier_arm: str,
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
    """Step 2 Stage 3a: Strictly cross-model blinded bidirectional entailment verification."""
    if verifier_arm not in CROSS_MODEL_VERIFY_MAP:
        raise SystemExit(f'refused: unknown verifier_arm {verifier_arm!r}; expected one of {list(CROSS_MODEL_VERIFY_MAP)}')
    generator_arm, pair_tag = CROSS_MODEL_VERIFY_MAP[verifier_arm]
    if verifier_arm == generator_arm:
        raise SystemExit('refused: same-model self-judging is forbidden')

    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    resolved_url, api_key, resolved_model, lease_id, arm_max_tokens = _resolve_arm_gateway(
        verifier_arm, base_url, model, allow_loopback_test,
    )

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv107/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    gen_sum = mtm._load_json(out / f'generate_summary_{generator_arm}.json', f'mv107/generate_summary_{generator_arm}.json')
    if gen_sum.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit(f'refused: generate_summary_{generator_arm}.json freeze_sha256 mismatch')

    gen_journal = _load_latest_journal(out / f'generated_{generator_arm}.jsonl')
    items_by_id = {it['item_id']: it for it in manifest['items']}

    valid_pairs: list[dict] = []
    for iid in manifest['query_order']:
        it = items_by_id[iid]
        grow = gen_journal.get(iid)
        if grow and grow.get('status') == 'ok' and grow.get('valid') and isinstance(grow.get('rewritten_sentence'), str):
            valid_pairs.append({
                'item_id': iid,
                'original_text': it['original_text'],
                'rewritten_sentence': grow['rewritten_sentence'],
            })

    journal_path = out / f'verify_{pair_tag}.jsonl'
    existing = _load_latest_journal(journal_path)
    done_ids = {iid for iid, row in existing.items() if row.get('status') == 'ok'}

    pending = [p for p in valid_pairs if p['item_id'] not in done_ids]
    skipped_resume = len(valid_pairs) - len(pending)

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
        'items_skipped_resume': skipped_resume,
    }
    smoke_ok = True
    client = slow._LocalVerifierClient(resolved_url, api_key)

    def _query_verify(item_id: str, orig_text: str, rew_text: str) -> tuple[dict | None, dict]:
        usr_p = format_verify_prompt(orig_text, rew_text)
        prompt_chars = slow._assert_prompt_within_cap(VERIFY_SYSTEM_PROMPT, usr_p, cap=PROMPT_MAX_CHARS)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                VERIFY_SYSTEM_PROMPT,
                usr_p,
                json_schema=VERIFY_JSON_SCHEMA,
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
            parsed = validate_verify_schema(obj) if obj is not None else None
            if parsed is not None:
                sc = compute_llm_bidir_score(
                    parsed['forward_entails'],
                    parsed['backward_entails'],
                    parsed['meaning_preserved'],
                    parsed['drift_severity'],
                )
                return parsed, {
                    'item_id': item_id,
                    'verifier_arm': verifier_arm,
                    'generator_arm': generator_arm,
                    'status': 'ok',
                    **parsed,
                    'llm_bidir_score': sc,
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
            'item_id': item_id,
            'verifier_arm': verifier_arm,
            'generator_arm': generator_arm,
            'status': 'error',
            'forward_entails': None,
            'backward_entails': None,
            'meaning_preserved': None,
            'drift_severity': None,
            'drift_type': None,
            'llm_bidir_score': None,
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

    # Synthetic 2-item smoke before live corpus items
    if pending:
        for s_item in _synthetic_verify_smoke_items():
            parsed, meta = _query_verify(s_item['item_id'], s_item['original_text'], s_item['rewritten_text'])
            if parsed is None:
                smoke_ok = False
                raise SystemExit(
                    f'refused: synthetic verify smoke item {s_item["item_id"]} failed for {verifier_arm} ({meta["error"]})'
                )

    with journal_path.open('a', encoding='utf-8') as jf:
        for pair in pending:
            _, entry = _query_verify(pair['item_id'], pair['original_text'], pair['rewritten_sentence'])
            jf.write(json.dumps(entry, ensure_ascii=False) + '\n')
            jf.flush()

    final_map = _load_latest_journal(journal_path)
    n_valid_pairs = len(valid_pairs)
    n_ok = sum(1 for p in valid_pairs if (final_map.get(p['item_id']) or {}).get('status') == 'ok')
    n_failed = n_valid_pairs - n_ok
    ok_rate = (n_ok / n_valid_pairs) if n_valid_pairs > 0 else 0.0

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'verifier_arm': verifier_arm,
        'generator_arm': generator_arm,
        'pair_tag': pair_tag,
        'model': resolved_model,
        'max_tokens': arm_max_tokens,
        'lease_id': lease_id,
        'smoke_ok': smoke_ok,
        'n_valid_pairs': n_valid_pairs,
        'n_ok': n_ok,
        'n_failed': n_failed,
        'ok_rate': float(ok_rate),
        'queried_this_run': len(pending),
        **counters,
    }
    ood._atomic_json(out / f'verify_summary_{pair_tag}.json', summary)
    return summary


# --- Step 2 Stage 3b: embed-pairs (Offline BAAI/bge-m3 + parity check) --------------------------------------------

def embed_pairs(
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
    """Step 2 Stage 3b: Offline BAAI/bge-m3 encoding of originals + valid rewrites + mv92 parity check."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv107/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    eval_rows, _, _, _ = mv106._load_mv84_eval_rows(mv84_dir)
    with np.load(Path(mv92_dir) / 'vectors.npz', allow_pickle=False) as vnpz:
        if 'bge_m3_indep' not in vnpz:
            raise SystemExit('refused: mv92/vectors.npz missing bge_m3_indep')
        bge_all = np.asarray(vnpz['bge_m3_indep'], dtype=np.float64)
    if bge_all.shape[0] != len(eval_rows):
        raise SystemExit(f'refused: mv92 bge_m3_indep rows {bge_all.shape[0]} != mv84 eval rows {len(eval_rows)}')
    if not np.all(np.isfinite(bge_all)):
        raise SystemExit('refused: non-finite values in mv92/vectors.npz bge_m3_indep')
    bge_all_norm = mv106._l2_normalize_rows(bge_all)
    dim = int(bge_all_norm.shape[1])

    items = manifest['items']
    n_items = len(items)
    eval_idxs = np.asarray([int(it['eval_idx']) for it in items], dtype=np.int64)
    item_ids = np.asarray([str(it['item_id']) for it in items])

    j_q4 = _load_latest_journal(out / 'generated_qwen4_35b.jsonl')
    j_q38 = _load_latest_journal(out / 'generated_qwen38_27b.jsonl')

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
        if r4 and r4.get('status') == 'ok' and r4.get('valid') and isinstance(r4.get('rewritten_sentence'), str):
            q4_valid_mask[i] = True
            q4_valid_pos.append(i)
            q4_valid_texts.append(r4['rewritten_sentence'])
        r38 = j_q38.get(iid)
        if r38 and r38.get('status') == 'ok' and r38.get('valid') and isinstance(r38.get('rewritten_sentence'), str):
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
    encoded = mv106._l2_normalize_rows(encoded).astype(np.float32)

    orig_vecs = encoded[:n_items]
    off1 = n_items
    off2 = off1 + len(q4_valid_texts)
    q4_vecs = np.zeros((n_items, dim), dtype=np.float32)
    if q4_valid_pos:
        q4_vecs[q4_valid_pos] = encoded[off1:off2]
    q38_vecs = np.zeros((n_items, dim), dtype=np.float32)
    if q38_valid_pos:
        q38_vecs[q38_valid_pos] = encoded[off2:]

    pinned_orig = bge_all_norm[eval_idxs]
    fresh_orig64 = mv106._l2_normalize_rows(orig_vecs)
    max_abs_diff = float(np.max(np.abs(fresh_orig64 - pinned_orig)))
    min_cosine = float(np.min(np.sum(fresh_orig64 * pinned_orig, axis=1)))
    parity_ok = (max_abs_diff <= EMBED_PARITY_MAX_ABS_DIFF) or (min_cosine >= EMBED_PARITY_MIN_COSINE)
    if not parity_ok:
        raise SystemExit(
            f'refused: BGE-M3 parity check failed (max_abs_diff={max_abs_diff:.6g}, min_cosine={min_cosine:.6g})'
        )

    q4_cosine = np.zeros(n_items, dtype=np.float32)
    if q4_valid_pos:
        q4_cosine[q4_valid_pos] = np.sum(
            fresh_orig64[q4_valid_pos] * mv106._l2_normalize_rows(q4_vecs[q4_valid_pos]), axis=1,
        ).astype(np.float32)
    q38_cosine = np.zeros(n_items, dtype=np.float32)
    if q38_valid_pos:
        q38_cosine[q38_valid_pos] = np.sum(
            fresh_orig64[q38_valid_pos] * mv106._l2_normalize_rows(q38_vecs[q38_valid_pos]), axis=1,
        ).astype(np.float32)

    npz_path = out / 'pair_embeddings.npz'
    np.savez(
        npz_path,
        orig_vecs=orig_vecs,
        qwen4_vecs=q4_vecs,
        qwen38_vecs=q38_vecs,
        qwen4_valid_mask=q4_valid_mask,
        qwen38_valid_mask=q38_valid_mask,
        qwen4_cosine=q4_cosine,
        qwen38_cosine=q38_cosine,
        item_ids=item_ids,
        eval_idxs=eval_idxs,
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
    }
    ood._atomic_json(out / 'embed_summary.json', emb_summary)
    return emb_summary


# --- Step 2 Stage 4: Surface Features, 5-Fold OOF Scoring, Bootstrap & Verdicts -----------------------------------

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def extract_pair_surface_features(orig: str, rew: str) -> list[float]:
    """Extract [token_jaccard, length_ratio, abs_len_diff, negation_delta, hedge_delta, sp04_ok]."""
    o_toks = _WORD_RE.findall(orig.lower())
    r_toks = _WORD_RE.findall(rew.lower())
    o_set, r_set = set(o_toks), set(r_toks)
    union = o_set | r_set
    jaccard = (len(o_set & r_set) / len(union)) if union else 1.0

    o_words = orig.split()
    r_words = rew.split()
    len_ratio = len(r_words) / max(1, len(o_words))
    abs_len_diff = float(abs(len(r_words) - len(o_words)))

    neg_o = sum(1 for t in o_toks if t in NEGATION_WORDS)
    neg_r = sum(1 for t in r_toks if t in NEGATION_WORDS)
    neg_delta = float(abs(neg_r - neg_o))

    hdg_o = sum(1 for t in o_toks if t in HEDGE_WORDS)
    hdg_r = sum(1 for t in r_toks if t in HEDGE_WORDS)
    hdg_delta = float(abs(hdg_r - hdg_o))

    sp04_val = 1.0 if _sp04_bidir_ok(orig, rew) else 0.0
    return [float(jaccard), float(len_ratio), abs_len_diff, neg_delta, hdg_delta, sp04_val]


def _best_bal_acc_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    """Deterministic threshold maximizing balanced accuracy on training fold (higher score => y=1)."""
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    uniq = np.unique(scores)
    if len(uniq) == 1:
        return float(uniq[0])
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    cands = np.concatenate([[float(uniq[0]) - 1e-9], mids, [float(uniq[-1]) + 1e-9]])
    best_t = float(cands[0])
    best_ba = -1.0
    for t in cands:
        tpr = float(np.mean(pos >= t))
        tnr = float(np.mean(neg < t))
        ba = 0.5 * (tpr + tnr)
        if ba > best_ba + 1e-12:
            best_ba = ba
            best_t = float(t)
    return best_t


def _nested_inner_oof_probs(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
) -> np.ndarray:
    """Nested inner-fold OOF probabilities inside an outer training fold for leak-free threshold tuning."""
    inner_folds = sorted({int(f) for f in folds_tr})
    oof = np.full(len(y_tr), 0.5, dtype=np.float64)
    if len(inner_folds) < 2:
        m, mu, sd = mv106._fit_std_logreg(X_tr, y_tr, lam=LOGISTIC_LAMBDA)
        return mv106._predict_std_logreg(m, mu, sd, X_tr)
    for j in inner_folds:
        in_tr = folds_tr != j
        in_va = folds_tr == j
        if not np.any(in_va) or len(np.unique(y_tr[in_tr])) < 2:
            continue
        m, mu, sd = mv106._fit_std_logreg(X_tr[in_tr], y_tr[in_tr], lam=LOGISTIC_LAMBDA)
        oof[in_va] = mv106._predict_std_logreg(m, mu, sd, X_tr[in_va])
    return oof


def _score_dataset_oof(
    bge_cos: np.ndarray,
    surf_mat: np.ndarray,
    llm_scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute strictly 5-fold doc-held-out OOF continuous scores & binary predictions for all 6 arms."""
    n = len(y)
    sp04_col = np.asarray(surf_mat[:, 5], dtype=np.float64)
    X_surf = np.asarray(surf_mat, dtype=np.float64)
    X_fast = np.column_stack([bge_cos, X_surf])
    X_all = np.column_stack([bge_cos, X_surf, llm_scores])

    out: dict[str, dict[str, np.ndarray]] = {
        arm: {
            'score': np.zeros(n, dtype=np.float64),
            'pred': np.zeros(n, dtype=np.int8),
            'threshold': np.zeros(n, dtype=np.float64),
        }
        for arm in EVAL_ARMS
    }

    # Arm 1: sp04_numbers_only (deterministic binary, fixed threshold 0.5)
    out['sp04_numbers_only']['score'] = sp04_col.copy()
    out['sp04_numbers_only']['pred'] = (sp04_col >= 0.5).astype(np.int8)
    out['sp04_numbers_only']['threshold'] = np.full(n, 0.5, dtype=np.float64)

    for k in range(n_folds):
        tr = folds != k
        va = folds == k
        if not np.any(va):
            continue
        if len(np.unique(y[tr])) < 2:
            raise SystemExit(f'refused: outer training fold != {k} lacks both preserve and break labels')

        # Arm 2: bge_m3_cosine_oof
        t_bge = _best_bal_acc_threshold(bge_cos[tr], y[tr])
        out['bge_m3_cosine_oof']['score'][va] = bge_cos[va]
        out['bge_m3_cosine_oof']['pred'][va] = (bge_cos[va] >= t_bge).astype(np.int8)
        out['bge_m3_cosine_oof']['threshold'][va] = t_bge

        # Arm 4: llm_bidir_entailment_cross_model
        t_llm = _best_bal_acc_threshold(llm_scores[tr], y[tr])
        out['llm_bidir_entailment_cross_model']['score'][va] = llm_scores[va]
        out['llm_bidir_entailment_cross_model']['pred'][va] = (llm_scores[va] >= t_llm).astype(np.int8)
        out['llm_bidir_entailment_cross_model']['threshold'][va] = t_llm

        # Arms 3, 5, 6: L2-logistic with nested inner-OOF threshold calibration
        for arm_name, X_mat in (
            ('surface_and_lexical_oof', X_surf),
            ('combined_fast_sp04_bge_surface_oof', X_fast),
            ('combined_all_cross_model_oof', X_all),
        ):
            inner_probs = _nested_inner_oof_probs(X_mat[tr], y[tr], folds[tr])
            t_arm = _best_bal_acc_threshold(inner_probs, y[tr])
            m, mu, sd = mv106._fit_std_logreg(X_mat[tr], y[tr], lam=LOGISTIC_LAMBDA)
            va_prob = mv106._predict_std_logreg(m, mu, sd, X_mat[va])
            out[arm_name]['score'][va] = va_prob
            out[arm_name]['pred'][va] = (va_prob >= t_arm).astype(np.int8)
            out[arm_name]['threshold'][va] = t_arm

    return out


def _metrics_on_weights(
    score: np.ndarray,
    pred: np.ndarray,
    y: np.ndarray,
    subtypes: list[str],
    w: np.ndarray,
) -> dict[str, object]:
    pos_w = w * (y == 1)
    neg_w = w * (y == 0)
    sum_pos = float(np.sum(pos_w))
    sum_neg = float(np.sum(neg_w))
    tpr = float(np.sum(pos_w * (pred == 1))) / sum_pos if sum_pos > 0.0 else None
    tnr = float(np.sum(neg_w * (pred == 0))) / sum_neg if sum_neg > 0.0 else None
    bal_acc = (0.5 * (tpr + tnr)) if (tpr is not None and tnr is not None) else None

    flagged_w = w * (pred == 0)
    sum_flagged = float(np.sum(flagged_w))
    flagged_prec = float(np.sum(flagged_w * (y == 0))) / sum_flagged if sum_flagged > 0.0 else None

    roc = g05.compute_roc_auc(score, y, w)
    # Break-detection PR-AUC: positive class is break (1 - y), higher break score is -score
    pr_break = g05.compute_pr_auc(-score, (1 - y).astype(np.int8), w)

    sub_rec: dict[str, float | None] = {}
    for st in BREAK_SUBTYPES:
        st_mask = np.asarray([s == st for s in subtypes], dtype=bool)
        sw = w * st_mask
        denom = float(np.sum(sw))
        sub_rec[st] = (float(np.sum(sw * (pred == 0))) / denom) if denom > 0.0 else None

    return {
        'balanced_accuracy': bal_acc,
        'tpr': tpr,
        'tnr': tnr,
        'flagged_precision': flagged_prec,
        'roc_auc': roc,
        'pr_auc': pr_break,
        'per_subtype_break_recall': sub_rec,
    }


def _evaluate_single_dataset(
    arm_oof: dict[str, dict[str, np.ndarray]],
    y: np.ndarray,
    subtypes: list[str],
    item_ids: list[str],
    orig_texts: list[str],
    rew_texts: list[str],
    boot_w: np.ndarray,
) -> tuple[dict, dict[str, dict]]:
    unit_w = np.ones(len(y), dtype=np.float64)
    scalar_names = ('balanced_accuracy', 'tpr', 'tnr', 'flagged_precision', 'roc_auc', 'pr_auc')
    arms_out: dict[str, dict] = {}
    raw_draws: dict[str, dict] = {}
    silent_cal: dict[str, dict] = {}

    for arm in EVAL_ARMS:
        sc = arm_oof[arm]['score']
        pr = arm_oof[arm]['pred']
        pt = _metrics_on_weights(sc, pr, y, subtypes, unit_w)
        per_m: dict[str, list[float | None]] = {m: [] for m in scalar_names}
        per_st: dict[str, list[float | None]] = {st: [] for st in BREAK_SUBTYPES}
        for b in range(boot_w.shape[0]):
            mb = _metrics_on_weights(sc, pr, y, subtypes, boot_w[b])
            for m in scalar_names:
                per_m[m].append(mb[m])  # type: ignore[arg-type]
            for st in BREAK_SUBTYPES:
                per_st[st].append(mb['per_subtype_break_recall'][st])  # type: ignore[index]

        arm_summary = {
            m: mv106._summarize_boot(pt[m], [v for v in per_m[m] if v is not None])  # type: ignore[arg-type]
            for m in scalar_names
        }
        arm_summary['per_subtype_break_recall'] = {
            st: mv106._summarize_boot(
                pt['per_subtype_break_recall'][st],  # type: ignore[index]
                [v for v in per_st[st] if v is not None],
            )
            for st in BREAK_SUBTYPES
        }
        arms_out[arm] = arm_summary
        raw_draws[arm] = {'_point': pt, **per_m, '_subtypes': per_st}

        # Silent-filter calibration via experiments.metrics.meaning (scores mapped monotonically to [0, 1])
        if arm == 'bge_m3_cosine_oof':
            sc_01 = np.clip(0.5 * (sc + 1.0), 0.0, 1.0)
        else:
            sc_01 = np.clip(sc, 0.0, 1.0)
        pair_map = {(o, r): float(s) for o, r, s in zip(orig_texts, rew_texts, sc_01)}
        pairs = [
            g08_metrics.RewritePair(iid, o, r, bool(yi == 1))
            for iid, o, r, yi in zip(item_ids, orig_texts, rew_texts, y)
        ]

        def _arm_fn(o: str, r: str, _pm: dict[tuple[str, str], float] = pair_map) -> float:
            return _pm[(o, r)]

        cal_out: dict[str, object] = {}
        for tp_label, tp_val in (('p95', 0.95), ('p90', 0.90)):
            cal = g08_metrics.calibrate(pairs, _arm_fn, target_precision=tp_val)
            if cal is None:
                cal_out[tp_label] = None
            else:
                sr = g08_metrics.score(pairs, _arm_fn, cal.threshold)
                cal_out[tp_label] = {
                    'threshold_01': float(cal.threshold),
                    'precision': float(cal.precision),
                    'n_flagged': int(cal.n_flagged),
                    'n': int(cal.n),
                    'tpr': sr.tpr.value,
                    'tnr': sr.tnr.value,
                    'balanced_accuracy': sr.balanced_accuracy,
                }
        silent_cal[arm] = cal_out

    return {'n_pairs': int(len(y)), 'arms': arms_out, 'silent_filter_calibration': silent_cal}, raw_draws


def _evaluate_pooled_datasets(raw1: dict[str, dict], raw2: dict[str, dict]) -> dict:
    """Macro-average both cross-model generator datasets per bootstrap draw + paired arm deltas."""
    scalar_names = ('balanced_accuracy', 'tpr', 'tnr', 'flagged_precision', 'roc_auc', 'pr_auc')
    arms_out: dict[str, dict] = {}
    pooled_draws: dict[str, dict[str, list[float | None]]] = {}
    pooled_pts: dict[str, dict[str, float | None]] = {}

    for arm in EVAL_ARMS:
        p1 = raw1[arm]['_point']
        p2 = raw2[arm]['_point']
        arms_out[arm] = {}
        pooled_draws[arm] = {}
        pooled_pts[arm] = {}
        for m in scalar_names:
            pt = (0.5 * (p1[m] + p2[m])) if (p1[m] is not None and p2[m] is not None) else None
            pooled_pts[arm][m] = pt
            d1 = raw1[arm][m]
            d2 = raw2[arm][m]
            p_list = [(0.5 * (a + b)) if (a is not None and b is not None) else None for a, b in zip(d1, d2)]
            pooled_draws[arm][m] = p_list
            arms_out[arm][m] = mv106._summarize_boot(pt, [v for v in p_list if v is not None])

        st_out: dict[str, dict] = {}
        for st in BREAK_SUBTYPES:
            ps1 = p1['per_subtype_break_recall'][st]
            ps2 = p2['per_subtype_break_recall'][st]
            pt_s = (0.5 * (ps1 + ps2)) if (ps1 is not None and ps2 is not None) else None
            ds1 = raw1[arm]['_subtypes'][st]
            ds2 = raw2[arm]['_subtypes'][st]
            ps_list = [(0.5 * (a + b)) if (a is not None and b is not None) else None for a, b in zip(ds1, ds2)]
            st_out[st] = mv106._summarize_boot(pt_s, [v for v in ps_list if v is not None])
        arms_out[arm]['per_subtype_break_recall'] = st_out

    paired_diffs: dict[str, dict] = {}
    for key, a_name, b_name in PAIRED_DIFF_SPECS:
        paired_diffs[key] = {}
        for m, out_k in (
            ('balanced_accuracy', 'delta_balanced_accuracy'),
            ('roc_auc', 'delta_roc_auc'),
            ('pr_auc', 'delta_pr_auc'),
        ):
            pa = pooled_pts[a_name][m]
            pb = pooled_pts[b_name][m]
            pt_d = (pa - pb) if (pa is not None and pb is not None) else None
            da = pooled_draws[a_name][m]
            db = pooled_draws[b_name][m]
            d_samps = [x - y for x, y in zip(da, db) if x is not None and y is not None]
            paired_diffs[key][out_k] = mv106._summarize_boot(pt_d, d_samps)

    return {'arms': arms_out, 'paired_diffs': paired_diffs}


def evaluate_verdicts(pooled: dict) -> dict[str, str]:
    """Exhaustive 3-axis pre-registered verdicts for MV-107 (fail-closed on None/NaN/inf/bool)."""
    arms = pooled['arms']
    diffs = pooled['paired_diffs']

    def _clears_bar(arm_m: dict) -> bool:
        bf = arm_m['balanced_accuracy']['figure']
        blo = arm_m['balanced_accuracy']['ci_lo']
        rf = arm_m['roc_auc']['figure']
        return (
            _is_finite_num(bf) and _is_finite_num(blo) and _is_finite_num(rf)
            and float(bf) >= 0.85 and float(blo) >= 0.80 and float(rf) >= 0.90
        )

    def _moderate_bar(arm_m: dict) -> bool:
        bf = arm_m['balanced_accuracy']['figure']
        blo = arm_m['balanced_accuracy']['ci_lo']
        return _is_finite_num(bf) and _is_finite_num(blo) and float(bf) >= 0.75 and float(blo) >= 0.70

    # 1. g08_meaning_bar_verdict
    if any(_clears_bar(arms[a]) for a in EVAL_ARMS):
        v_bar = 'clears_g08_bar_cross_model'
    elif any(_moderate_bar(arms[a]) for a in EVAL_ARMS):
        v_bar = 'moderate_signal_below_g08_bar'
    else:
        v_bar = 'below_g08_bar'

    # 2. g08_fast_vs_slow_verdict
    fast_bf = arms['combined_fast_sp04_bge_surface_oof']['balanced_accuracy']['figure']
    fast_minus_all_lo = diffs['combined_fast_sp04_bge_surface_oof_minus_combined_all_cross_model_oof']['delta_balanced_accuracy']['ci_lo']
    fast_clears = (_is_finite_num(fast_bf) and float(fast_bf) >= 0.80) or (
        _is_finite_num(fast_minus_all_lo) and float(fast_minus_all_lo) >= -0.03
    )

    def _slow_beats(key: str) -> bool:
        d_roc_lo = diffs[key]['delta_roc_auc']['ci_lo']
        d_ba_lo = diffs[key]['delta_balanced_accuracy']['ci_lo']
        return _is_finite_num(d_roc_lo) and _is_finite_num(d_ba_lo) and float(d_roc_lo) > 0.0 and float(d_ba_lo) > 0.0

    if fast_clears:
        v_fvs = 'fast_clears_or_matches_slow'
    elif (
        _slow_beats('combined_all_cross_model_oof_minus_combined_fast_sp04_bge_surface_oof')
        or _slow_beats('llm_bidir_entailment_cross_model_minus_combined_fast_sp04_bge_surface_oof')
    ):
        v_fvs = 'slow_beats_fast_significantly'
    else:
        v_fvs = 'mixed_or_inconclusive'

    # 3. g08_subtype_coverage_verdict (on best-balanced_accuracy arm)
    best_arm: str | None = None
    best_ba = -1.0
    for a in EVAL_ARMS:
        bf = arms[a]['balanced_accuracy']['figure']
        if _is_finite_num(bf) and float(bf) > best_ba:
            best_ba = float(bf)
            best_arm = a

    if best_arm is None:
        v_sub = 'weak_subtype_detection'
    else:
        st_rec = arms[best_arm]['per_subtype_break_recall']
        n_ge_75 = 0
        for st in BREAK_SUBTYPES:
            val = st_rec[st]['figure']
            if _is_finite_num(val) and float(val) >= 0.75:
                n_ge_75 += 1
        if n_ge_75 == len(BREAK_SUBTYPES):
            v_sub = 'all_four_subtypes_detected'
        elif n_ge_75 >= 2:
            v_sub = 'partial_subtype_blind_spot'
        else:
            v_sub = 'weak_subtype_detection'

    return {
        'g08_meaning_bar_verdict': v_bar,
        'g08_fast_vs_slow_verdict': v_fvs,
        'g08_subtype_coverage_verdict': v_sub,
    }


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
    """Step 2 Stage 4: 5-fold doc-held-out OOF evaluation, bootstrap CIs, silent-filter calibration & verdicts."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir,
        units_path=units_path, bge_dir=bge_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    frz_sha = ver['freeze_sha256']

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv107/pairs_manifest.json')
    sum_q4 = mtm._load_json(out / 'generate_summary_qwen4_35b.json', 'mv107/generate_summary_qwen4_35b.json')
    sum_q38 = mtm._load_json(out / 'generate_summary_qwen38_27b.json', 'mv107/generate_summary_qwen38_27b.json')
    ver_38_4 = mtm._load_json(out / 'verify_summary_qwen38_on_qwen4.json', 'mv107/verify_summary_qwen38_on_qwen4.json')
    ver_4_38 = mtm._load_json(out / 'verify_summary_qwen4_on_qwen38.json', 'mv107/verify_summary_qwen4_on_qwen38.json')
    emb_sum = mtm._load_json(out / 'embed_summary.json', 'mv107/embed_summary.json')

    for name, obj in (
        ('pairs_manifest.json', manifest),
        ('generate_summary_qwen4_35b.json', sum_q4),
        ('generate_summary_qwen38_27b.json', sum_q38),
        ('verify_summary_qwen38_on_qwen4.json', ver_38_4),
        ('verify_summary_qwen4_on_qwen38.json', ver_4_38),
        ('embed_summary.json', emb_sum),
    ):
        if obj.get('freeze_sha256') != frz_sha:
            raise SystemExit(f'refused: {name} freeze_sha256 mismatch')

    for arm, gsum in (('qwen4_35b', sum_q4), ('qwen38_27b', sum_q38)):
        vr = gsum.get('valid_rate')
        if not _is_finite_num(vr) or float(vr) < MIN_VALID_RATE:
            raise SystemExit(f'refused: {arm} valid_rate {vr!r} < {MIN_VALID_RATE} or non-finite')

    npz_path = out / 'pair_embeddings.npz'
    if mtm._sha256_file(npz_path) != emb_sum.get('embeddings_sha256'):
        raise SystemExit('refused: pair_embeddings.npz sha256 mismatch vs embed_summary.json')

    with np.load(npz_path, allow_pickle=False) as npz:
        q4_mask = np.asarray(npz['qwen4_valid_mask'], dtype=bool)
        q38_mask = np.asarray(npz['qwen38_valid_mask'], dtype=bool)
        q4_cos_all = np.asarray(npz['qwen4_cosine'], dtype=np.float64)
        q38_cos_all = np.asarray(npz['qwen38_cosine'], dtype=np.float64)

    items = manifest['items']
    gen_q4 = _load_latest_journal(out / 'generated_qwen4_35b.jsonl')
    gen_q38 = _load_latest_journal(out / 'generated_qwen38_27b.jsonl')
    ver_q38_on_q4 = _load_latest_journal(out / 'verify_qwen38_on_qwen4.jsonl')
    ver_q4_on_q38 = _load_latest_journal(out / 'verify_qwen4_on_qwen38.jsonl')

    def _collect_dataset(
        valid_mask: np.ndarray,
        cos_all: np.ndarray,
        gen_map: dict[str, dict],
        ver_map: dict[str, dict],
        ds_name: str,
    ) -> dict:
        sel_pos: list[int] = []
        sel_orig: list[str] = []
        sel_rew: list[str] = []
        sel_llm: list[float] = []
        for i, it in enumerate(items):
            if not valid_mask[i]:
                continue
            iid = it['item_id']
            gr = gen_map.get(iid)
            vr = ver_map.get(iid)
            if (
                gr and gr.get('status') == 'ok' and gr.get('valid') and isinstance(gr.get('rewritten_sentence'), str)
                and vr and vr.get('status') == 'ok' and _is_finite_num(vr.get('llm_bidir_score'))
            ):
                sel_pos.append(i)
                sel_orig.append(str(it['original_text']))
                sel_rew.append(str(gr['rewritten_sentence']))
                sel_llm.append(float(vr['llm_bidir_score']))
        if len(sel_pos) < 10:
            raise SystemExit(f'refused: too few valid+verified pairs in {ds_name} ({len(sel_pos)})')
        sel_items = [items[i] for i in sel_pos]
        surf_mat = np.asarray([extract_pair_surface_features(o, r) for o, r in zip(sel_orig, sel_rew)], dtype=np.float64)
        return {
            'item_ids': [str(it['item_id']) for it in sel_items],
            'docs': [str(it['doc_id']) for it in sel_items],
            'folds': np.asarray([int(it['fold']) for it in sel_items], dtype=np.int64),
            'y': np.asarray([1 if it['target_label'] == 'preserve' else 0 for it in sel_items], dtype=np.int8),
            'subtypes': [str(it['target_subtype']) for it in sel_items],
            'orig_texts': sel_orig,
            'rew_texts': sel_rew,
            'bge_cos': cos_all[sel_pos],
            'surf_mat': surf_mat,
            'llm_scores': np.asarray(sel_llm, dtype=np.float64),
        }

    ds_q4 = _collect_dataset(q4_mask, q4_cos_all, gen_q4, ver_q38_on_q4, 'qwen4_pairs_judged_by_qwen38')
    ds_q38 = _collect_dataset(q38_mask, q38_cos_all, gen_q38, ver_q4_on_q38, 'qwen38_pairs_judged_by_qwen4')

    oof_q4 = _score_dataset_oof(ds_q4['bge_cos'], ds_q4['surf_mat'], ds_q4['llm_scores'], ds_q4['y'], ds_q4['folds'], n_folds=N_FOLDS)
    oof_q38 = _score_dataset_oof(ds_q38['bge_cos'], ds_q38['surf_mat'], ds_q38['llm_scores'], ds_q38['y'], ds_q38['folds'], n_folds=N_FOLDS)

    # Shared doc-level cluster bootstrap draws across union of active docs for exact paired pooling
    all_active_docs = sorted(set(ds_q4['docs']) | set(ds_q38['docs']))
    n_docs = len(all_active_docs)
    doc_to_idx = {d: i for i, d in enumerate(all_active_docs)}
    rng = np.random.default_rng(BOOT_SEED)
    doc_counts = np.zeros((bootstrap_draws, n_docs), dtype=np.float64)
    for b in range(bootstrap_draws):
        drawn = rng.integers(0, n_docs, size=n_docs)
        doc_counts[b] = np.bincount(drawn, minlength=n_docs).astype(np.float64)

    q4_doc_idx = np.asarray([doc_to_idx[d] for d in ds_q4['docs']], dtype=np.int64)
    q38_doc_idx = np.asarray([doc_to_idx[d] for d in ds_q38['docs']], dtype=np.int64)
    boot_w_q4 = doc_counts[:, q4_doc_idx]
    boot_w_q38 = doc_counts[:, q38_doc_idx]

    res_q4, raw_q4 = _evaluate_single_dataset(
        oof_q4, ds_q4['y'], ds_q4['subtypes'], ds_q4['item_ids'], ds_q4['orig_texts'], ds_q4['rew_texts'], boot_w_q4,
    )
    res_q38, raw_q38 = _evaluate_single_dataset(
        oof_q38, ds_q38['y'], ds_q38['subtypes'], ds_q38['item_ids'], ds_q38['orig_texts'], ds_q38['rew_texts'], boot_w_q38,
    )
    pooled = _evaluate_pooled_datasets(raw_q4, raw_q38)
    verdicts = evaluate_verdicts(pooled)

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
        'n_docs': n_docs,
        'n_sampled': len(items),
        'valid_rate_qwen4': float(sum_q4['valid_rate']),
        'valid_rate_qwen38': float(sum_q38['valid_rate']),
        'embed_parity': {
            'max_abs_diff': emb_sum['parity_max_abs_diff'],
            'min_cosine': emb_sum['parity_min_cosine'],
        },
        'qwen4_pairs_judged_by_qwen38': res_q4,
        'qwen38_pairs_judged_by_qwen4': res_q38,
        'pooled': pooled,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-107: D-112 G-08 Meaning-Preservation Discovery',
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

    for name in ('freeze', 'verify-freeze', 'build-pairs', 'generate', 'verify', 'embed-pairs', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'generate':
            sp.add_argument('--model-arm', required=True, choices=list(MODEL_ARMS))
            sp.add_argument('--base-url', default=None)
            sp.add_argument('--model', default=None)
        elif name == 'verify':
            sp.add_argument('--verifier-arm', required=True, choices=list(CROSS_MODEL_VERIFY_MAP))
            sp.add_argument('--base-url', default=None)
            sp.add_argument('--model', default=None)
        elif name == 'embed-pairs':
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
            'counts_by_label': res['counts_by_label'],
            'counts_by_subtype': res['counts_by_subtype'],
        }))
    elif args.cmd == 'generate':
        res = generate(args.model_arm, **common, base_url=args.base_url, model=args.model)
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
    elif args.cmd == 'verify':
        res = verify(args.verifier_arm, **common, base_url=args.base_url, model=args.model)
        print(json.dumps({
            'ok': res['n_failed'] == 0,
            'row': ROW,
            'verifier_arm': res['verifier_arm'],
            'generator_arm': res['generator_arm'],
            'n_valid_pairs': res['n_valid_pairs'],
            'n_ok': res['n_ok'],
            'ok_rate': res['ok_rate'],
        }))
    elif args.cmd == 'embed-pairs':
        res = embed_pairs(**common, device=args.device, batch_size=args.batch_size)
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
            'n_docs': res['n_docs'],
            'verdicts': res['verdicts'],
        }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
