"""MV-117: D-112 RD-01/RD-02 Cross-Section Redundancy vs Intentional Recap Discovery.

Empirically measures the sole remaining unmeasured Stage-1 analysis signal in
``docs/architecture.md`` §5.6 on MV-84/MV-92's exact frozen 24 non-MV-33 discovery
documents (5 verbatim MV-84 folds; private ``test_half`` completely untouched;
100% offline invariant I9; ``$0.00`` USD cloud spend):

  1. **Unperturbed RD-01 Volume & RD-02 ``section_rule`` Audit (``build-pairs``, pure CPU):**
     Sweeps ``analysis.redundancy.redundant_pairs`` cross-section BGE-M3 cosine thresholds
     (``0.75``, ``0.80``, ``0.85``, ``0.90``) across all 24 discovery docs, records unperturbed
     candidate volume/doc and ``analysis.redundancy_recap.is_recap_section_pair`` hit rates on
     both raw ``section_type``/heading and deterministic heading->section_type normalization, and
     builds a balanced deterministic benchmark manifest across all 24 docs:
       - Class A (``planted_repetition``, label=1): up to 10 distinct non-recap body sentences
         per doc paired with a distinct target non-recap body section in the same doc;
       - Class B (``intentional_recap``, label=0): natural high-cosine cross-section pairs where
         one section is a recap section (summary/abstract/conclusion/recommendations);
       - Class C (``topical_overlap``, label=0): natural non-recap body-to-body high-cosine
         topical-overlap hard negatives.
  2. **Dual-Generator Cross-Model Paraphrase & Slow RD-02 Verification (``generate`` + ``verify``,
     both RTX 3090s via ``$GQ_MODEL`` + card-agnostic D-089 conditional unload, ``$0.00`` USD):**
     ``qwen4-35b-a3b-iq4`` and ``qwen3.8-27b-hq`` each generate semantic-preserving paraphrases
     for Class A, then each model blindly classifies the OTHER generator's Class A pairs + all
     Class B & C pairs into ``{repetition, intentional_recap, topical_overlap}`` with continuous
     ``repetition_score`` in ``[0, 1]`` (strictly cross-model: zero self-judging;
     ``temperature = 0.0``, ``<think>`` stripping, 2-item smoke checks, resumable JSONL journals).
  3. **Fast Bidirectional NLI / FactCG / BGE-M3 Scoring (``score-fast``, ``gpu.3090:1``,
     ``bfloat16``/``float16``, ``local_files_only=True``, ``$0.00`` USD):**
     Verifies fail-closed synthetic polarity controls for both ``FactCG-DeBERTa-v3-Large``
     (``grounded_label_idx = 1``) and ``DeBERTa-v3-large-mnli-fever-anli-ling-wanli``
     (``entail=0``, ``contra=2``), scores ``(s1, s2)`` and ``(s2, s1)`` bidirectionally plus
     BGE-M3 cosine, MV-84 OOF role-cosine, and ``section_rule``, and benchmarks RTX 3090
     single-pair pure-inference latency (``median_ms``, ``p95_ms``, ``peak_vram_mb``).
  4. **5-Fold Doc-Held-Out Evaluation (``evaluate``, ``BOOT_SEED = 117100``, 2,000-draw whole-doc
     cluster bootstrap over 24 docs, OOF L2-logistic ``lambda = 1.0``, ``gtol = 1e-12``):**
     Evaluates fast-only (``bge_cosine``, ``factcg_bidir_min``, ``deberta_nli_bidir_min``,
     ``fast_rd_oof``), slow cross-model (``slow_rd02_qwen4``, ``slow_rd02_qwen38``,
     ``slow_rd02_2m``), and ``two_layer_rd_oof`` on ``repetition_roc_auc``, ``repetition_pr_auc``,
     ``balanced_accuracy``, ``recap_specificity``, ``topical_overlap_specificity``, and
     unperturbed ``rd01_ff_per_doc``, emitting exhaustive fail-closed 4-axis verdicts.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108,
D-110, D-112, D-115, I9) — NOT a G-04 pass, NOT MV-46's final operator-edited scheme, carries
zero expert/operator judgment, keeps private ``test_half`` completely untouched, and decides
nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 20 pinned
upstream files as raw bytes (resolving HF snapshot symlinks via ``os.path.realpath``). They NEVER
parse any upstream JSON/JSONL/NPZ file, NEVER call ``numpy.load``, NEVER load model weights, run
0 GPU jobs, and send 0 LLM requests (``$0.00`` USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv117-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-04 passes::

    python -m experiments.d112_rd02_redundancy_vs_recap_discovery freeze --out /work/embed-write/output/moves/mv117-r313
    python -m experiments.d112_rd02_redundancy_vs_recap_discovery verify-freeze --out /work/embed-write/output/moves/mv117-r313
    python -m experiments.d112_rd02_redundancy_vs_recap_discovery build-pairs --out /work/embed-write/output/moves/mv117-r313
    python -m experiments.d112_rd02_redundancy_vs_recap_discovery generate --model-arm qwen4_35b --out /work/embed-write/output/moves/mv117-r313
    python -m experiments.d112_rd02_redundancy_vs_recap_discovery generate --model-arm qwen38_27b --out /work/embed-write/output/moves/mv117-r313
    python -m experiments.d112_rd02_redundancy_vs_recap_discovery verify --model-arm qwen4_35b --out /work/embed-write/output/moves/mv117-r313
    python -m experiments.d112_rd02_redundancy_vs_recap_discovery verify --model-arm qwen38_27b --out /work/embed-write/output/moves/mv117-r313
    python -m experiments.d112_rd02_redundancy_vs_recap_discovery score-fast --out /work/embed-write/output/moves/mv117-r313
    python -m experiments.d112_rd02_redundancy_vs_recap_discovery evaluate --out /work/embed-write/output/moves/mv117-r313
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

from analysis import redundancy as rd01
from analysis import redundancy_recap as rd02
from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g03_embedding_discovery as mv92
from experiments import d112_g06_register_fit_discovery as mv106
from experiments import d112_g07_fast_unsupported_ablation as mv114
from experiments import d112_g07_support_retrieval_and_cross_para as mv104
from experiments import d112_g07_zeroshot_nli_ablation_rescue as mv116
from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from experiments import d112_g08_meaning_preservation_discovery as mv107
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration
from service.vectors import Level, LevelVector

ROW = 'MV-117'
GATE = 'd112_rd02_redundancy_vs_recap_discovery'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-rd02-redundancy-vs-recap-discovery-v1'

MV84_DIR = mv114.MV84_DIR
MV92_DIR = mv92.OUT
BGE_M3_DIR = mv92.BGE_M3_DIR
FACTCG_MODEL_DIR = mv115.FACTCG_MODEL_DIR
FACTCG_MODEL_ID = mv115.FACTCG_MODEL_ID
NLI_MODEL_DIR = mv115.NLI_MODEL_DIR
NLI_MODEL_ID = mv115.NLI_MODEL_ID
TRAIN_PYTHON = mv114.TRAIN_PYTHON

OUT = Path('/work/embed-write/output/moves/mv117-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'rd01_sweep.json',
    'pairs_manifest.json',
    'generated_qwen4_35b.jsonl',
    'generate_summary_qwen4_35b.json',
    'generated_qwen38_27b.jsonl',
    'generate_summary_qwen38_27b.json',
    'verify_qwen4_35b.jsonl',
    'verify_summary_qwen4_35b.json',
    'verify_qwen38_27b.jsonl',
    'verify_summary_qwen38_27b.json',
    'fast_scores.npz',
    'score_fast_summary.json',
    'latency_benchmark.json',
    'results.json',
)

MV84_PINNED_FILES = (
    'plan.json',
    'predictions.npz',
    'sections_compat.jsonl',
    'table_compat.jsonl',
)
MV92_PINNED_FILES = ('vectors.npz',)
BGE_M3_PINNED_FILES = mv92.BGE_M3_FILES
HF_SNAPSHOT_PINNED_FILES = mv115.HF_SNAPSHOT_PINNED_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {k: mv114.DEFAULT_EXPECTED_SHA256['mv84'][k] for k in MV84_PINNED_FILES},
    'mv92': {'vectors.npz': mv104.DEFAULT_EXPECTED_SHA256['mv92']['vectors.npz']},
    'bge_m3': dict(mv92.BGE_M3_SHA256),
    'factcg': dict(mv115.DEFAULT_EXPECTED_SHA256['factcg']),
    'deberta_nli': dict(mv115.DEFAULT_EXPECTED_SHA256['deberta_nli']),
}

MODEL_ARMS = ('qwen4_35b', 'qwen38_27b')
MODEL_ARM_SPECS: dict[str, dict[str, str | int]] = {
    'qwen4_35b': {
        'claim': 'llm=qwen4-35b-a3b-iq4',
        'default_alias': 'c0.qwen4-35b-a3b-iq4',
        'generate_estimate': '45m',
        'verify_estimate': '90m',
        'max_tokens': 16384,
    },
    'qwen38_27b': {
        'claim': 'llm=qwen3.8-27b-hq',
        'default_alias': 'c0.qwen3.8-27b-hq',
        'generate_estimate': '60m',
        'verify_estimate': '120m',
        'max_tokens': 8192,
    },
}

# Strictly cross-model verification: verifier_arm -> partner_generator_arm (ZERO self-judging)
CROSS_MODEL_PARTNER: dict[str, str] = {
    'qwen4_35b': 'qwen38_27b',
    'qwen38_27b': 'qwen4_35b',
}

# Pair construction & RD-01 sweep constants
RD01_THRESHOLDS: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90)
RD01_PRIMARY_THRESHOLD = 0.85
MAX_CLASS_A_PER_DOC = 10
MAX_CLASS_B_PER_DOC = 10
MAX_CLASS_C_PER_DOC = 10
MIN_WORD_COUNT = 10
MAX_WORD_COUNT = 65
MAX_DIGIT_TOKEN_SHARE = 0.35
CLASS_C_MIN_COSINE = 0.60
CLASS_C_PREFERRED_LO = 0.75
CLASS_C_PREFERRED_HI = 0.92
CLASS_C_MAX_COSINE = 0.95

DRAW_SEED = 117001
QUERY_SHUFFLE_SEED = 117002
BOOT_SEED = 117100
BOOTSTRAP_DRAWS = 2000
N_FOLDS = rescue.N_FOLDS  # 5

# LLM gateway & retry constants
TEMPERATURE = slow.TEMPERATURE  # 0.0
PROMPT_MAX_CHARS = slow.PROMPT_MAX_CHARS  # 32000
MAX_ATTEMPTS = slow.MAX_ATTEMPTS  # 3
HTTP_TIMEOUT = max(600.0, float(slow.HTTP_TIMEOUT))

# Zero-shot fast cross-encoder & polarity constants
MAX_LENGTH = 512
SCORE_BATCH_SIZE = 32
FACTCG_GROUNDED_LABEL_IDX = mv115.FACTCG_GROUNDED_LABEL_IDX  # 1
FACTCG_UNGROUNDED_LABEL_IDX = mv115.FACTCG_UNGROUNDED_LABEL_IDX  # 0
NLI_ENTAIL_LABEL_IDX = mv115.NLI_ENTAIL_LABEL_IDX  # 0
NLI_NEUTRAL_LABEL_IDX = mv115.NLI_NEUTRAL_LABEL_IDX  # 1
NLI_CONTRA_LABEL_IDX = mv115.NLI_CONTRA_LABEL_IDX  # 2
POLARITY_ENTAILED_PAIR = mv115.POLARITY_ENTAILED_PAIR
POLARITY_CONTRADICTED_PAIR = mv115.POLARITY_CONTRADICTED_PAIR

# Latency benchmark constants (RTX 3090 single-pair bidirectional forward pass)
LATENCY_WARMUP_PAIRS = 5
LATENCY_BENCH_PAIRS = 50
LATENCY_BUDGET_MS = 100.0
TIMING_SCOPE = 'gpu_single_pair_bidirectional_forward_pass_with_h2d_copy_after_pretokenization'

# Evaluation & verdict constants
LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
STD_ATOL = rescue.STD_ATOL

RD02_MIN_ROC_AUC = 0.85
RD02_MIN_ROC_AUC_CI_LO = 0.80
RD02_MIN_RECAP_SPEC = 0.80
RD02_MIN_TOPICAL_SPEC = 0.80
RD02_PARTIAL_ROC_AUC = 0.70
RD02_PARTIAL_ROC_AUC_CI_LO = 0.60
FAST_VS_SLOW_DELTA_CI_LO_BAR = -0.05
RD01_ACTIONABLE_FF_PER_DOC_BAR = 5.0

VERIFY_LABELS = ('repetition', 'intentional_recap', 'topical_overlap')
FAST_ARMS = ('bge_cosine', 'factcg_bidir_min', 'deberta_nli_bidir_min', 'fast_rd_oof')
SLOW_ARMS = ('slow_rd02_qwen4', 'slow_rd02_qwen38', 'slow_rd02_2m')
TWO_LAYER_ARMS = ('two_layer_rd_oof',)
ALL_EVAL_ARMS = FAST_ARMS + SLOW_ARMS + TWO_LAYER_ARMS

FAST_FEATURE_KEYS = (
    'bge_cosine',
    'factcg_bidir_min',
    'deberta_nli_bidir_min',
    'mv84_role_cosine',
    'section_rule',
)

GENERATE_SYSTEM_PROMPT = (
    'You are an academic writing assistant generating a semantic-preserving paraphrase of a single '
    'sentence so that it restates the exact same claim or point in different wording. Keep all facts, '
    'numbers, entities, and polarity intact. Do not add new claims and do not omit the core claim. '
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"paraphrase": "<single paraphrased sentence>"}'
)

GENERATE_USER_TEMPLATE = (
    'Source section heading: {source_heading}\n'
    'Target section heading (where the restated sentence would appear): {target_heading}\n\n'
    'Original sentence:\n{source_text}\n\n'
    'Return ONLY the JSON object with key "paraphrase".'
)

GENERATE_JSON_SCHEMA = {
    'name': 'mv117_paraphrase_generation',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'paraphrase': {'type': 'string', 'minLength': 1},
        },
        'required': ['paraphrase'],
        'additionalProperties': False,
    },
}

VERIFY_SYSTEM_PROMPT = (
    'You are an academic writing editor evaluating whether two sentences from different sections of '
    'the same document constitute unintentional cross-section repetition, an intentional recap, or '
    'merely topical overlap.\n'
    'Classify the pair into exactly one of three labels:\n'
    '- "repetition": the second sentence unintentionally restates the same substantive point or claim '
    'as the first sentence in another body section without adding new evidence or synthesis.\n'
    '- "intentional_recap": one sentence intentionally summarizes, previews, concludes, or synthesizes '
    'the other (for example, in an abstract, executive summary, summary, conclusion, or recommendations section).\n'
    '- "topical_overlap": both sentences discuss a related topic, method, or domain, but make distinct '
    'points rather than restating the same claim.\n'
    'Also provide a continuous "repetition_score" in [0.0, 1.0] representing the probability that the '
    'pair is unintentional cross-section repetition (1.0 = definite unintentional repetition; 0.0 = '
    'definitely intentional recap or topical overlap).\n'
    'Respond with ONLY a valid JSON object matching this exact schema:\n'
    '{"label": "repetition" | "intentional_recap" | "topical_overlap", '
    '"repetition_score": <number in [0.0, 1.0]>, "rationale": "<brief reason>"}'
)

VERIFY_USER_TEMPLATE = (
    'First sentence (section heading: {first_heading}; section type: {first_section_type}):\n'
    '{first_text}\n\n'
    'Second sentence (section heading: {second_heading}; section type: {second_section_type}):\n'
    '{second_text}\n\n'
    'Return ONLY the JSON object with keys "label", "repetition_score", and "rationale".'
)

VERIFY_JSON_SCHEMA = {
    'name': 'mv117_rd02_redundancy_verdict',
    'strict': True,
    'schema': {
        'type': 'object',
        'properties': {
            'label': {'type': 'string', 'enum': list(VERIFY_LABELS)},
            'repetition_score': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
            'rationale': {'type': 'string', 'minLength': 1},
        },
        'required': ['label', 'repetition_score', 'rationale'],
        'additionalProperties': False,
    },
}

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 RD-01/RD-02 cross-section redundancy vs intentional recap '
    'discovery (100% offline I9, $0.00 USD cloud spend, D-023, D-034, D-039, D-069, D-074, D-081, '
    'D-089, D-102, D-108, D-110, D-112, D-115, I9) on MV-84/MV-92 exact frozen 24 non-MV-33 discovery '
    'documents / 5 verbatim MV-84 folds (private test_half completely untouched). NOT a G-04 pass and '
    'NOT MV-46 final operator-edited scheme; carries zero expert/operator judgment; decides nothing '
    'for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-117 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_leases_and_d089_unloads': (
        'Step 2 build-pairs runs on CPU under gq -c cpu:2 (thread cap 2); generate and verify for '
        'qwen4_35b and qwen38_27b run on RTX 3090s under gq -c llm=<model> using $GQ_MODEL with '
        'placement-safe card-agnostic D-089 conditional unload on exit; score-fast runs under '
        'gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python (HF_HUB_OFFLINE=1 '
        'TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO, thread cap 4); evaluate runs under gq -c cpu:4.'
    ),
}

VERDICT_RULES = {
    'rd02_repetition_bar_verdict': {
        'target': 'cross-model slow arms (slow_rd02_qwen4, slow_rd02_qwen38, slow_rd02_2m) and two_layer_rd_oof',
        'clears_rd02_bar_cross_model': (
            'any cross-model slow or two-layer arm achieves repetition_roc_auc >= 0.85 AND '
            'repetition_roc_auc.ci_lo >= 0.80 AND recap_specificity >= 0.80 AND '
            'topical_overlap_specificity >= 0.80'
        ),
        'partial_signal_below_bar': (
            'else if any cross-model slow or two-layer arm achieves repetition_roc_auc >= 0.70 '
            'AND repetition_roc_auc.ci_lo > 0.60'
        ),
        'rd02_weak_or_null': 'otherwise',
    },
    'rd02_fast_vs_slow_verdict': {
        'target': 'fast_rd_oof vs best slow arm (slow_rd02_qwen4, slow_rd02_qwen38, slow_rd02_2m)',
        'fast_matches_or_beats_slow': (
            'fast_rd_oof paired delta_roc_auc.ci_lo >= -0.05 vs the best slow arm'
        ),
        'slow_beats_fast_significantly': 'otherwise',
    },
    'rd01_unperturbed_volume_verdict': {
        'target': 'unperturbed non-recap candidate pairs/doc at BGE-M3 cos >= 0.85 after normalized section_rule',
        'actionable_volume_after_section_rule': '0.0 <= rd01_ff_per_doc_at_085 <= 5.0',
        'high_volume_needs_slow_filter': 'otherwise',
    },
    'fast_rd_latency_viability_verdict': {
        'target': 'RTX 3090 single-pair bidirectional pure-inference median_ms for both FactCG and DeBERTa-NLI',
        'under_100ms_per_pair': (
            'both factcg.median_ms and deberta_nli.median_ms are strictly finite > 0.0 (non-bool) '
            'AND min(factcg.median_ms, deberta_nli.median_ms) <= 100.0'
        ),
        'above_100ms_per_pair': 'otherwise',
    },
}

check_factcg_polarity_logits = mv115.check_factcg_polarity_logits
check_nli_polarity_logits = mv115.check_nli_polarity_logits
_extract_mv84_role_classes = mv116._extract_mv84_role_classes
_is_finite_num = mv114._is_finite_num

_LEADING_NUM_RE = re.compile(
    r'^(?:(?:section|chapter|part)\s+)?(?:\d+(?:\.\d+)*|[ivxlcdm]+|[a-z])(?:[.)\-:]|\s+)\s*',
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r'[^a-z0-9]+')
_WS_RE = re.compile(r'\s+')


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(rd01.__file__).name: mtm._sha256_file(rd01.__file__),
        Path(rd02.__file__).name: mtm._sha256_file(rd02.__file__),
        Path(mv116.__file__).name: mtm._sha256_file(mv116.__file__),
        Path(mv115.__file__).name: mtm._sha256_file(mv115.__file__),
        Path(mv114.__file__).name: mtm._sha256_file(mv114.__file__),
        Path(mv107.__file__).name: mtm._sha256_file(mv107.__file__),
        Path(mv106.__file__).name: mtm._sha256_file(mv106.__file__),
        Path(mv104.__file__).name: mtm._sha256_file(mv104.__file__),
        Path(mv92.__file__).name: mtm._sha256_file(mv92.__file__),
        Path(slow.__file__).name: mtm._sha256_file(slow.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(preregistration.__file__).name: mtm._sha256_file(preregistration.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'draw': DRAW_SEED,
        'query_shuffle': QUERY_SHUFFLE_SEED,
        'boot': BOOT_SEED,
    }


def normalize_heading_to_section_type(
    heading: str | None,
    section_id: str | None = None,
    raw_section_type: str | None = None,
) -> str:
    """Deterministically map a section heading / raw section_type to canonical RD-02 section types or 'body'."""
    for candidate in (raw_section_type, heading, section_id):
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        raw_clean = candidate.strip()
        try:
            rd02_norm = rd02._normalize_section_type(raw_clean)
            if rd02_norm in rd02.DEFAULT_RECAP_SECTION_TYPES:
                return rd02_norm
        except ValueError:
            pass

        stripped = _LEADING_NUM_RE.sub('', raw_clean).strip().lower()
        tokens = [t for t in _NON_ALNUM_RE.split(stripped) if t]
        joined = ' '.join(tokens)
        if not joined:
            continue
        if 'executive summary' in joined:
            return 'executive_summary'
        if 'abstract' in tokens:
            return 'abstract'
        if 'recommendations' in tokens or 'recommendation' in tokens:
            return 'recommendations'
        if 'conclusions' in tokens or 'concluding' in tokens:
            return 'conclusions'
        if 'conclusion' in tokens:
            return 'conclusion'
        if 'summary' in tokens or 'takeaways' in tokens or 'synthesis' in tokens:
            return 'summary'
    return 'body'


def _word_stats(text: str) -> tuple[int, float]:
    toks = [t for t in text.split() if t]
    if not toks:
        return 0, 1.0
    digit_toks = sum(1 for t in toks if any(ch.isdigit() for ch in t))
    return len(toks), digit_toks / len(toks)


def _norm_text(text: str) -> str:
    return _WS_RE.sub(' ', text.strip().lower())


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
    note = f'embed-write {ROW} {arm} unload'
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
    cmds: dict[str, str] = {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-117 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_pairs': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-117 build-pairs" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} build-pairs '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'generate_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["generate_estimate"]} '
            f'-n "embed-write MV-117 Step 2 generate {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} generate '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_generate_{arm}'] = build_d089_unload_command(
            arm, out=out, summary_filename=f'generate_summary_{arm}.json',
        )
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'verify_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["verify_estimate"]} '
            f'-n "embed-write MV-117 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_verify_{arm}'] = build_d089_unload_command(
            arm, out=out, summary_filename=f'verify_summary_{arm}.json',
        )
    cmds['score_fast'] = (
        '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 20m -n "embed-write MV-117 Step 2 score-fast" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
        f'{TRAIN_PYTHON} -m experiments.{GATE} score-fast '
        f'--out {out}{rec_flag}'
    )
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-117 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 20 pinned upstream files strictly by raw-byte SHA-256 via realpath (0 JSON/NPZ/weight loads)."""
    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', Path(mv84_dir), MV84_PINNED_FILES),
        ('mv92', Path(mv92_dir), MV92_PINNED_FILES),
        ('bge_m3', Path(bge_dir), BGE_M3_PINNED_FILES),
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
    mv92_dir: Path = MV92_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: hashes 20 upstream files as raw bytes ONLY and writes strictly freeze.json."""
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
        bge_dir=bge_dir,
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
        'not_g04_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'model_weights_loaded': False,
        'gpu_runs': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'pair_build_spec': {
            'rd01_thresholds': list(RD01_THRESHOLDS),
            'rd01_primary_threshold': RD01_PRIMARY_THRESHOLD,
            'max_class_a_per_doc': MAX_CLASS_A_PER_DOC,
            'max_class_b_per_doc': MAX_CLASS_B_PER_DOC,
            'max_class_c_per_doc': MAX_CLASS_C_PER_DOC,
            'min_word_count': MIN_WORD_COUNT,
            'max_word_count': MAX_WORD_COUNT,
            'max_digit_token_share': MAX_DIGIT_TOKEN_SHARE,
            'recap_section_types': sorted(rd02.DEFAULT_RECAP_SECTION_TYPES),
            'heading_normalization': 'deterministic_strip_numbering_and_recap_keyword_map_plus_raw_audit',
        },
        'llm_spec': {
            'model_arms': list(MODEL_ARMS),
            'cross_model_partner': dict(CROSS_MODEL_PARTNER),
            'zero_self_judging': True,
            'temperature': TEMPERATURE,
            'http_timeout_s': HTTP_TIMEOUT,
            'max_attempts': MAX_ATTEMPTS,
            'verify_labels': list(VERIFY_LABELS),
        },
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
            'bidirectional_order': ['(s1, s2)', '(s2, s1)'],
            'max_length': MAX_LENGTH,
            'batch_size': SCORE_BATCH_SIZE,
            'precision_cuda': 'bfloat16_or_float16_autocast',
            'mv84_role_cosine_class_a_proxy': 'cosine(role_oof(source_sentence), mean_role_oof(target_section))',
            'fast_features': list(FAST_FEATURE_KEYS),
            'latency_spec': {
                'models': ['factcg', 'deberta_nli'],
                'scope': 'single_pair_bidirectional_batch_of_2',
                'warmup_pairs': LATENCY_WARMUP_PAIRS,
                'n_bench_pairs': LATENCY_BENCH_PAIRS,
                'cuda_synchronize': True,
                'budget_ms': LATENCY_BUDGET_MS,
                'timing_scope': TIMING_SCOPE,
            },
        },
        'evaluation_spec': {
            'n_folds': N_FOLDS,
            'fast_arms': list(FAST_ARMS),
            'slow_arms': list(SLOW_ARMS),
            'two_layer_arms': list(TWO_LAYER_ARMS),
            'all_eval_arms': list(ALL_EVAL_ARMS),
            'logistic_lambda': LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'metrics': [
                'repetition_roc_auc',
                'repetition_pr_auc',
                'balanced_accuracy',
                'recap_specificity',
                'topical_overlap_specificity',
                'rd01_ff_per_doc',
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
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-117 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ/weight reads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv117/freeze.json')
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
    if (frz.get('llm_spec') or {}).get('zero_self_judging') is not True:
        raise SystemExit('refused: Step 1 freeze.json must record zero_self_judging=true')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv84', 'mv92', 'bge_m3', 'factcg', 'deberta_nli'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv92_dir=mv92_dir,
        bge_dir=bge_dir,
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


# --- Step 2 Stage 1: Corpus Alignment & build-pairs (Pure CPU) ----------------------------------------------------

def _load_mv84_mv92_corpus(mv84_dir: Path, mv92_dir: Path) -> dict[str, Any]:
    """Align mv84/{plan,sections_compat,table_compat,predictions.npz} and mv92/vectors.npz 1-to-1."""
    mv84_dir = Path(mv84_dir)
    mv92_dir = Path(mv92_dir)

    plan = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    role_classes = _extract_mv84_role_classes(plan)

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
                raise SystemExit(f'refused: inconsistent fold in mv84/table_compat.jsonl for doc {doc}')
            fold_of_doc[doc] = fold
            used_secs.add((doc, sec))
            table_rows.append(row)

    sec_meta_by_key: dict[tuple[str, str, int], tuple[int, int, int, str]] = {}
    sec_info_by_key: dict[tuple[str, str], dict[str, str]] = {}
    global_idx = 0
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc, sec = str(obj['doc']), str(obj['section'])
            if (doc, sec) not in used_secs:
                continue
            heading = str(obj.get('heading') or '').strip()
            raw_st = str(obj.get('section_type') or heading or sec or 'body').strip() or 'body'
            norm_st = normalize_heading_to_section_type(heading, sec, obj.get('section_type'))
            sec_info_by_key[(doc, sec)] = {
                'heading': heading or sec,
                'raw_section_type': raw_st,
                'norm_section_type': norm_st,
            }
            local_sent = 0
            for p_idx, para in enumerate(obj['paragraphs']):
                for in_p_idx, text in enumerate(para['frame']):
                    sec_meta_by_key[(doc, sec, local_sent)] = (global_idx, int(p_idx), int(in_p_idx), str(text))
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

    with np.load(mv92_dir / 'vectors.npz', allow_pickle=False) as vnpz:
        if 'bge_m3_indep' not in vnpz:
            raise SystemExit('refused: mv92/vectors.npz missing bge_m3_indep')
        bge_mat = np.asarray(vnpz['bge_m3_indep'], dtype=np.float64)

    if len(table_rows) != bge_mat.shape[0]:
        raise SystemExit(
            f'refused: eval row count mismatch table={len(table_rows)} vs bge={bge_mat.shape[0]}'
        )
    if not np.all(np.isfinite(bge_mat)):
        raise SystemExit('refused: non-finite values in mv92/vectors.npz bge_m3_indep')

    eval_rows: list[dict[str, Any]] = []
    doc_sent_counter: dict[str, int] = {}
    for eval_idx, row in enumerate(table_rows):
        doc, sec, sent = str(row['doc']), str(row['section']), int(row['sentence'])
        key = (doc, sec, sent)
        if key not in sec_meta_by_key:
            raise SystemExit(f'refused: mv84 table_compat row {key} missing from sections_compat.jsonl')
        g_idx, p_idx, in_p_idx, text = sec_meta_by_key[key]
        s_info = sec_info_by_key[(doc, sec)]
        d_idx = doc_sent_counter.get(doc, 0)
        doc_sent_counter[doc] = d_idx + 1
        eval_rows.append({
            'eval_idx': eval_idx,
            'global_idx': g_idx,
            'doc': doc,
            'section': sec,
            'heading': s_info['heading'],
            'raw_section_type': s_info['raw_section_type'],
            'norm_section_type': s_info['norm_section_type'],
            'sent_idx': sent,
            'doc_sent_idx': d_idx,
            'para_idx': p_idx,
            'in_para_idx': in_p_idx,
            'fold': int(row['fold']),
            'text': text,
            'role_probs': mean_role[g_idx],
            'bge_vec': bge_mat[eval_idx],
        })

    return {
        'all_docs': sorted(fold_of_doc),
        'fold_of_doc': fold_of_doc,
        'role_classes': role_classes,
        'eval_rows': eval_rows,
        'sec_info_by_key': sec_info_by_key,
    }


def _vec_cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    val = float(np.dot(a, b) / (na * nb))
    return max(-1.0, min(1.0, val))


def build_pairs(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 2 Stage 1 (pure CPU): sweep RD-01 thresholds & section_rule, build balanced Class A/B/C manifest."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv92_dir=mv92_dir,
        bge_dir=bge_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    corpus = _load_mv84_mv92_corpus(mv84_dir, mv92_dir)
    all_docs: list[str] = corpus['all_docs']
    fold_of_doc: dict[str, int] = corpus['fold_of_doc']
    eval_rows: list[dict[str, Any]] = corpus['eval_rows']

    rows_by_doc: dict[str, list[dict[str, Any]]] = {d: [] for d in all_docs}
    row_by_node_id: dict[str, dict[str, Any]] = {}
    sec_role_means: dict[tuple[str, str], np.ndarray] = {}
    sec_role_acc: dict[tuple[str, str], list[np.ndarray]] = {}

    for r in eval_rows:
        rows_by_doc[r['doc']].append(r)
        node_id = f"{r['doc']}::{r['eval_idx']}"
        r['node_id'] = node_id
        row_by_node_id[node_id] = r
        sec_role_acc.setdefault((r['doc'], r['section']), []).append(r['role_probs'])

    for sec_key, vecs in sec_role_acc.items():
        sec_role_means[sec_key] = np.mean(np.vstack(vecs), axis=0)

    # 1. RD-01 threshold sweep & section_rule hit-rate audit across all docs
    min_thr = min(RD01_THRESHOLDS)
    sweep_stats: dict[str, dict[str, Any]] = {
        f'{t:.2f}': {
            'threshold': float(t),
            'total_pairs': 0,
            'raw_recap_hits': 0,
            'raw_non_recap_pairs': 0,
            'norm_recap_hits': 0,
            'norm_non_recap_pairs': 0,
            'per_doc_total': [],
            'per_doc_raw_non_recap': [],
            'per_doc_norm_non_recap': [],
        }
        for t in RD01_THRESHOLDS
    }

    rng = random.Random(DRAW_SEED)
    items: list[dict[str, Any]] = []
    item_seq = 0

    for doc in all_docs:
        doc_rows = rows_by_doc[doc]
        fold = int(fold_of_doc[doc])

        # Build analysis.redundancy.Unit list for exact RD-01 sweep
        units = [
            rd01.Unit(
                node_id=r['node_id'],
                section_id=r['section'],
                index=int(r['doc_sent_idx']),
                vector=LevelVector(level=Level.SENTENCE, values=tuple(float(x) for x in r['bge_vec'])),
            )
            for r in doc_rows
        ]
        pairs_min = rd01.redundant_pairs(units, threshold=min_thr)

        for t in RD01_THRESHOLDS:
            tk = f'{t:.2f}'
            st = sweep_stats[tk]
            t_pairs = [p for p in pairs_min if p.score >= t]
            raw_hits = 0
            norm_hits = 0
            for p in t_pairs:
                r1 = row_by_node_id[p.first]
                r2 = row_by_node_id[p.second]
                if rd02.is_recap_section_pair(r1['raw_section_type'], r2['raw_section_type']):
                    raw_hits += 1
                if rd02.is_recap_section_pair(r1['norm_section_type'], r2['norm_section_type']):
                    norm_hits += 1
            n_tot = len(t_pairs)
            st['total_pairs'] += n_tot
            st['raw_recap_hits'] += raw_hits
            st['raw_non_recap_pairs'] += (n_tot - raw_hits)
            st['norm_recap_hits'] += norm_hits
            st['norm_non_recap_pairs'] += (n_tot - norm_hits)
            st['per_doc_total'].append(n_tot)
            st['per_doc_raw_non_recap'].append(n_tot - raw_hits)
            st['per_doc_norm_non_recap'].append(n_tot - norm_hits)

        # Partition sections in this doc into non-recap body vs recap sections (normalized)
        sec_list_ordered: list[str] = []
        seen_s: set[str] = set()
        for r in doc_rows:
            if r['section'] not in seen_s:
                seen_s.add(r['section'])
                sec_list_ordered.append(r['section'])
        body_sections = [
            s for s in sec_list_ordered
            if not rd02.is_recap_section_pair(corpus['sec_info_by_key'][(doc, s)]['norm_section_type'], 'body')
        ]

        # Class A: planted body-to-body paraphrased repetition (up to MAX_CLASS_A_PER_DOC per doc)
        used_class_a_eval_idxs: set[int] = set()
        if len(body_sections) >= 2:
            eligible_a = [
                r for r in doc_rows
                if r['section'] in body_sections
                and MIN_WORD_COUNT <= _word_stats(r['text'])[0] <= MAX_WORD_COUNT
                and _word_stats(r['text'])[1] <= MAX_DIGIT_TOKEN_SHARE
            ]
            if len(eligible_a) < MAX_CLASS_A_PER_DOC:
                # Relax length filter deterministically if doc has few strict-length body sentences
                seen_e = {r['eval_idx'] for r in eligible_a}
                for r in doc_rows:
                    if r['section'] in body_sections and r['eval_idx'] not in seen_e and _word_stats(r['text'])[0] >= 6:
                        eligible_a.append(r)
            rng.shuffle(eligible_a)
            chosen_a = eligible_a[:MAX_CLASS_A_PER_DOC]
            for idx_a, r in enumerate(chosen_a):
                alt_secs = [s for s in body_sections if s != r['section']]
                target_sec = alt_secs[idx_a % len(alt_secs)]
                t_info = corpus['sec_info_by_key'][(doc, target_sec)]
                role_cos = _vec_cosine(r['role_probs'], sec_role_means[(doc, target_sec)])
                used_class_a_eval_idxs.add(int(r['eval_idx']))
                item_seq += 1
                items.append({
                    'item_id': f'mv117_A_{item_seq:04d}',
                    'true_class': 'planted_repetition',
                    'label': 1,
                    'doc': doc,
                    'fold': fold,
                    'first_eval_idx': int(r['eval_idx']),
                    'second_eval_idx': None,
                    'first_section': r['section'],
                    'first_heading': r['heading'],
                    'first_section_type_raw': r['raw_section_type'],
                    'first_section_type_norm': r['norm_section_type'],
                    'second_section': target_sec,
                    'second_heading': t_info['heading'],
                    'second_section_type_raw': t_info['raw_section_type'],
                    'second_section_type_norm': t_info['norm_section_type'],
                    'first_text': r['text'],
                    'second_text': None,
                    'bge_cosine': None,
                    'mv84_role_cosine': role_cos,
                    'section_rule_raw': bool(
                        rd02.is_recap_section_pair(r['raw_section_type'], t_info['raw_section_type'])
                    ),
                    'section_rule_norm': bool(
                        rd02.is_recap_section_pair(r['norm_section_type'], t_info['norm_section_type'])
                    ),
                })

        # Compute all cross-section pairs at lower floor (0.50) if needed to populate Class B & C
        all_cross_pairs = rd01.redundant_pairs(units, threshold=0.50)

        # Class B: natural intentional recaps (one side is a recap section)
        recap_candidates = []
        for p in all_cross_pairs:
            r1 = row_by_node_id[p.first]
            r2 = row_by_node_id[p.second]
            if rd02.is_recap_section_pair(r1['norm_section_type'], r2['norm_section_type']):
                recap_candidates.append((p, r1, r2))
        used_b_nodes: set[str] = set()
        chosen_b: list[tuple[Any, dict[str, Any], dict[str, Any]]] = []
        # Prefer disjoint sentences first, then allow overlap if fewer than MAX_CLASS_B_PER_DOC
        for allow_reuse in (False, True):
            for p, r1, r2 in recap_candidates:
                if len(chosen_b) >= MAX_CLASS_B_PER_DOC:
                    break
                if any(x[0] == p for x in chosen_b):
                    continue
                if not allow_reuse and (p.first in used_b_nodes or p.second in used_b_nodes):
                    continue
                chosen_b.append((p, r1, r2))
                used_b_nodes.add(p.first)
                used_b_nodes.add(p.second)

        for p, r1, r2 in chosen_b:
            role_cos = _vec_cosine(r1['role_probs'], r2['role_probs'])
            item_seq += 1
            items.append({
                'item_id': f'mv117_B_{item_seq:04d}',
                'true_class': 'intentional_recap',
                'label': 0,
                'doc': doc,
                'fold': fold,
                'first_eval_idx': int(r1['eval_idx']),
                'second_eval_idx': int(r2['eval_idx']),
                'first_section': r1['section'],
                'first_heading': r1['heading'],
                'first_section_type_raw': r1['raw_section_type'],
                'first_section_type_norm': r1['norm_section_type'],
                'second_section': r2['section'],
                'second_heading': r2['heading'],
                'second_section_type_raw': r2['raw_section_type'],
                'second_section_type_norm': r2['norm_section_type'],
                'first_text': r1['text'],
                'second_text': r2['text'],
                'bge_cosine': float(p.score),
                'mv84_role_cosine': role_cos,
                'section_rule_raw': bool(
                    rd02.is_recap_section_pair(r1['raw_section_type'], r2['raw_section_type'])
                ),
                'section_rule_norm': bool(
                    rd02.is_recap_section_pair(r1['norm_section_type'], r2['norm_section_type'])
                ),
            })

        # Class C: natural non-recap body-to-body high-cosine topical-overlap hard negatives
        body_candidates_pref = []
        body_candidates_fallback = []
        for p in all_cross_pairs:
            r1 = row_by_node_id[p.first]
            r2 = row_by_node_id[p.second]
            if rd02.is_recap_section_pair(r1['norm_section_type'], r2['norm_section_type']):
                continue
            if p.score >= CLASS_C_MAX_COSINE:
                continue
            if CLASS_C_PREFERRED_LO <= p.score < CLASS_C_PREFERRED_HI:
                body_candidates_pref.append((p, r1, r2))
            elif p.score >= CLASS_C_MIN_COSINE:
                body_candidates_fallback.append((p, r1, r2))

        used_c_nodes: set[str] = set()
        chosen_c: list[tuple[Any, dict[str, Any], dict[str, Any]]] = []
        for pool in (body_candidates_pref, body_candidates_fallback):
            for allow_reuse in (False, True):
                for p, r1, r2 in pool:
                    if len(chosen_c) >= MAX_CLASS_C_PER_DOC:
                        break
                    if any(x[0] == p for x in chosen_c):
                        continue
                    if not allow_reuse and (p.first in used_c_nodes or p.second in used_c_nodes):
                        continue
                    chosen_c.append((p, r1, r2))
                    used_c_nodes.add(p.first)
                    used_c_nodes.add(p.second)

        for p, r1, r2 in chosen_c:
            role_cos = _vec_cosine(r1['role_probs'], r2['role_probs'])
            item_seq += 1
            items.append({
                'item_id': f'mv117_C_{item_seq:04d}',
                'true_class': 'topical_overlap',
                'label': 0,
                'doc': doc,
                'fold': fold,
                'first_eval_idx': int(r1['eval_idx']),
                'second_eval_idx': int(r2['eval_idx']),
                'first_section': r1['section'],
                'first_heading': r1['heading'],
                'first_section_type_raw': r1['raw_section_type'],
                'first_section_type_norm': r1['norm_section_type'],
                'second_section': r2['section'],
                'second_heading': r2['heading'],
                'second_section_type_raw': r2['raw_section_type'],
                'second_section_type_norm': r2['norm_section_type'],
                'first_text': r1['text'],
                'second_text': r2['text'],
                'bge_cosine': float(p.score),
                'mv84_role_cosine': role_cos,
                'section_rule_raw': bool(
                    rd02.is_recap_section_pair(r1['raw_section_type'], r2['raw_section_type'])
                ),
                'section_rule_norm': bool(
                    rd02.is_recap_section_pair(r1['norm_section_type'], r2['norm_section_type'])
                ),
            })

    # Finalize RD-01 sweep summary
    n_docs = len(all_docs)
    thresholds_out: dict[str, dict[str, Any]] = {}
    for tk, st in sweep_stats.items():
        tot = int(st['total_pairs'])
        raw_hits = int(st['raw_recap_hits'])
        norm_hits = int(st['norm_recap_hits'])
        per_doc_tot = np.asarray(st['per_doc_total'], dtype=np.float64)
        per_doc_raw_nr = np.asarray(st['per_doc_raw_non_recap'], dtype=np.float64)
        per_doc_norm_nr = np.asarray(st['per_doc_norm_non_recap'], dtype=np.float64)
        thresholds_out[tk] = {
            'threshold': st['threshold'],
            'n_docs': n_docs,
            'total_pairs': tot,
            'pairs_per_doc_mean': float(np.mean(per_doc_tot)) if n_docs else 0.0,
            'pairs_per_doc_median': float(np.median(per_doc_tot)) if n_docs else 0.0,
            'pairs_per_doc_max': int(np.max(per_doc_tot)) if n_docs else 0,
            'raw_recap_hits': raw_hits,
            'raw_recap_hit_rate': float(raw_hits / tot) if tot > 0 else 0.0,
            'raw_non_recap_pairs': int(st['raw_non_recap_pairs']),
            'raw_non_recap_per_doc_mean': float(np.mean(per_doc_raw_nr)) if n_docs else 0.0,
            'norm_recap_hits': norm_hits,
            'norm_recap_hit_rate': float(norm_hits / tot) if tot > 0 else 0.0,
            'norm_non_recap_pairs': int(st['norm_non_recap_pairs']),
            'norm_non_recap_per_doc_mean': float(np.mean(per_doc_norm_nr)) if n_docs else 0.0,
            'norm_non_recap_per_doc_median': float(np.median(per_doc_norm_nr)) if n_docs else 0.0,
            'norm_non_recap_per_doc_max': int(np.max(per_doc_norm_nr)) if n_docs else 0,
        }

    rd01_sweep = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'n_docs': n_docs,
        'primary_threshold': f'{RD01_PRIMARY_THRESHOLD:.2f}',
        'rd01_ff_per_doc_at_085': thresholds_out[f'{RD01_PRIMARY_THRESHOLD:.2f}']['norm_non_recap_per_doc_mean'],
        'thresholds': thresholds_out,
    }
    ood._atomic_json(out / 'rd01_sweep.json', rd01_sweep)

    # Deterministic shuffled query order for LLM calls
    q_rng = random.Random(QUERY_SHUFFLE_SEED)
    query_order = [it['item_id'] for it in items]
    q_rng.shuffle(query_order)

    class_counts = {
        'planted_repetition': sum(1 for it in items if it['true_class'] == 'planted_repetition'),
        'intentional_recap': sum(1 for it in items if it['true_class'] == 'intentional_recap'),
        'topical_overlap': sum(1 for it in items if it['true_class'] == 'topical_overlap'),
    }

    manifest = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'all_docs': all_docs,
        'fold_of_doc': fold_of_doc,
        'class_counts': class_counts,
        'n_items': len(items),
        'query_order': query_order,
        'items': items,
    }
    ood._atomic_json(out / 'pairs_manifest.json', manifest)

    return {
        'ok': True,
        'n_docs': n_docs,
        'n_items': len(items),
        'class_counts': class_counts,
        'rd01_sweep': rd01_sweep,
    }


# --- Step 2 Stages 2 & 3: Local LLM generate & strictly cross-model verify ---------------------------------------

def validate_generate_schema(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    val = obj.get('paraphrase')
    if not isinstance(val, str) or not val.strip():
        return None
    return val.strip()


def validate_paraphrase(source_text: str, paraphrase: str) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(paraphrase, str) or not paraphrase.strip():
        reasons.append('empty_paraphrase')
        return {'valid': False, 'reasons': reasons, 'length_ratio': 0.0}
    if _norm_text(source_text) == _norm_text(paraphrase):
        reasons.append('identical_to_source')
    src_w = max(1, len(source_text.split()))
    par_w = len(paraphrase.split())
    ratio = par_w / src_w
    if par_w < 5:
        reasons.append('too_few_words')
    if ratio < 0.40 or ratio > 2.20:
        reasons.append('length_ratio_out_of_bounds')
    return {
        'valid': len(reasons) == 0,
        'reasons': reasons,
        'length_ratio': float(ratio),
    }


def validate_verify_schema(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    label = obj.get('label')
    score = obj.get('repetition_score')
    rationale = obj.get('rationale')
    if not isinstance(label, str) or label not in VERIFY_LABELS:
        return None
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    score_f = float(score)
    if not math.isfinite(score_f) or not (0.0 <= score_f <= 1.0):
        return None
    if not isinstance(rationale, str) or not rationale.strip():
        return None
    return {
        'label': label,
        'repetition_score': score_f,
        'rationale': rationale.strip(),
    }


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


def _synthetic_generate_smoke_items() -> list[dict[str, str]]:
    return [
        {
            'item_id': 'smoke_gen_1',
            'first_heading': '2. Methods',
            'second_heading': '4. Discussion',
            'first_text': 'The benchmark evaluates thermal stability across twenty laboratory specimens under uniform load.',
        },
        {
            'item_id': 'smoke_gen_2',
            'first_heading': '3. Results',
            'second_heading': '4. Discussion',
            'first_text': 'Observed variance declined by fifteen percent after applying the calibrated baseline filter.',
        },
    ]


def _synthetic_verify_smoke_items() -> list[dict[str, str]]:
    return [
        {
            'item_id': 'smoke_ver_1',
            'first_heading': '2. Methods',
            'first_section_type_norm': 'body',
            'first_text': 'We calibrated the sensor array across twelve laboratory trials to minimize thermal drift.',
            'second_heading': '4. Discussion',
            'second_section_type_norm': 'body',
            'second_text': 'Across twelve lab experiments, the sensor array was calibrated to reduce thermal drift.',
        },
        {
            'item_id': 'smoke_ver_2',
            'first_heading': '3. Results',
            'first_section_type_norm': 'body',
            'first_text': 'Thermal stability improved substantially under the calibrated laboratory procedure.',
            'second_heading': '5. Conclusion',
            'second_section_type_norm': 'conclusion',
            'second_text': 'In conclusion, the calibrated procedure delivered substantial gains in thermal stability.',
        },
    ]


def generate(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2 Stage 2: Generate semantic-preserving paraphrases for Class A via local RTX 3090 LLM."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir, bge_dir=bge_dir,
        factcg_dir=factcg_dir, nli_dir=nli_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    resolved_url, api_key, resolved_model, lease_id, arm_max_tokens = _resolve_arm_gateway(
        model_arm, base_url, model, allow_loopback_test,
    )

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv117/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    items_by_id = {it['item_id']: it for it in manifest['items']}
    ordered_a = [
        items_by_id[iid]
        for iid in manifest['query_order']
        if items_by_id[iid]['true_class'] == 'planted_repetition'
    ]
    if not ordered_a:
        raise SystemExit('refused: pairs_manifest.json contains no Class A planted_repetition items')

    journal_path = out / f'generated_{model_arm}.jsonl'
    existing = _load_latest_journal(journal_path)
    done_ids = {iid for iid, row in existing.items() if row.get('status') == 'ok'}
    pending = [it for it in ordered_a if it['item_id'] not in done_ids]

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
        'items_skipped_resume': len(ordered_a) - len(pending),
    }
    client = slow._LocalVerifierClient(resolved_url, api_key)

    def _query_one(it: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        usr_p = GENERATE_USER_TEMPLATE.format(
            source_heading=it['first_heading'],
            target_heading=it['second_heading'],
            source_text=it['first_text'],
        )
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
            par = validate_generate_schema(obj)
            if par is not None:
                pval = validate_paraphrase(it['first_text'], par)
                return par, {
                    'item_id': it['item_id'],
                    'model_arm': model_arm,
                    'status': 'ok',
                    'paraphrase': par,
                    'valid': bool(pval['valid']),
                    'rejection_reasons': list(pval['reasons']),
                    'length_ratio': pval['length_ratio'],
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
            last_err = 'invalid_generate_schema'
            if attempt < MAX_ATTEMPTS and backoff_base > 0:
                time.sleep(backoff_base * (2 ** (attempt - 1)))

        return None, {
            'item_id': it['item_id'],
            'model_arm': model_arm,
            'status': 'error',
            'paraphrase': None,
            'valid': False,
            'rejection_reasons': [last_err or 'unknown_error'],
            'length_ratio': 0.0,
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

    # 2-item synthetic smoke check before any real corpus prompt
    smoke_ok = True
    for sm in _synthetic_generate_smoke_items():
        par, _rec = _query_one(sm)
        if par is None:
            smoke_ok = False
            raise SystemExit(f'refused: generate smoke check failed for arm {model_arm} on {sm["item_id"]}')

    t0 = time.perf_counter()
    with journal_path.open('a', encoding='utf-8') as jfh:
        for it in pending:
            _par, rec = _query_one(it)
            jfh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
            jfh.flush()

    final_rows = _load_latest_journal(journal_path)
    n_ok = sum(1 for it in ordered_a if final_rows.get(it['item_id'], {}).get('status') == 'ok')
    n_valid = sum(1 for it in ordered_a if final_rows.get(it['item_id'], {}).get('valid') is True)
    summary = {
        'row': ROW,
        'gate': GATE,
        'stage': 'generate',
        'model_arm': model_arm,
        'model': resolved_model,
        'lease_id': lease_id,
        'freeze_sha256': ver['freeze_sha256'],
        'smoke_ok': smoke_ok,
        'n_total_class_a': len(ordered_a),
        'n_ok': n_ok,
        'n_valid': n_valid,
        'wall_seconds': time.perf_counter() - t0,
        'counters': counters,
        'journal_sha256': mtm._sha256_file(journal_path) if journal_path.is_file() else None,
    }
    ood._atomic_json(out / f'generate_summary_{model_arm}.json', summary)
    return summary


def verify(
    model_arm: str,
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    base_url: str | None = None,
    model: str | None = None,
    allow_loopback_test: bool = False,
    backoff_base: float = 1.0,
) -> dict:
    """Step 2 Stage 3: Strictly cross-model slow RD-02 verification (zero self-judging)."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir, bge_dir=bge_dir,
        factcg_dir=factcg_dir, nli_dir=nli_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    resolved_url, api_key, resolved_model, lease_id, arm_max_tokens = _resolve_arm_gateway(
        model_arm, base_url, model, allow_loopback_test,
    )

    partner_gen_arm = CROSS_MODEL_PARTNER[model_arm]
    if partner_gen_arm == model_arm:
        raise SystemExit('refused: self-judging detected (partner_gen_arm == model_arm)')

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv117/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    partner_journal = out / f'generated_{partner_gen_arm}.jsonl'
    if not partner_journal.is_file():
        raise SystemExit(
            f'refused: partner generator journal {partner_journal.name} missing '
            f'(strict cross-model verify requires {partner_gen_arm} paraphrases for {model_arm})'
        )
    partner_gen_rows = _load_latest_journal(partner_journal)

    # Assemble strictly cross-model verification items (partner's valid Class A + all Class B & C)
    items_by_id = {it['item_id']: it for it in manifest['items']}
    verify_items: list[dict[str, Any]] = []
    for iid in manifest['query_order']:
        it = items_by_id[iid]
        if it['true_class'] == 'planted_repetition':
            g_row = partner_gen_rows.get(iid)
            if not g_row or g_row.get('status') != 'ok' or not g_row.get('valid'):
                continue
            if g_row.get('model_arm') != partner_gen_arm:
                raise SystemExit(
                    f'refused: generator arm mismatch in {partner_journal.name} for {iid}: '
                    f'{g_row.get("model_arm")!r} != {partner_gen_arm!r}'
                )
            verify_items.append({
                **it,
                'second_text': str(g_row['paraphrase']),
                'generator_arm': partner_gen_arm,
            })
        else:
            verify_items.append({
                **it,
                'generator_arm': None,
            })

    if not verify_items:
        raise SystemExit('refused: no items available for cross-model verify')

    journal_path = out / f'verify_{model_arm}.jsonl'
    existing = _load_latest_journal(journal_path)
    done_ids = {iid for iid, row in existing.items() if row.get('status') == 'ok'}
    pending = [it for it in verify_items if it['item_id'] not in done_ids]

    counters = {
        'requests_sent': 0,
        'http_errors': 0,
        'schema_fallbacks': 0,
        'parse_repairs': 0,
        'items_skipped_resume': len(verify_items) - len(pending),
    }
    client = slow._LocalVerifierClient(resolved_url, api_key)

    def _query_one(it: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        usr_p = VERIFY_USER_TEMPLATE.format(
            first_heading=it['first_heading'],
            first_section_type=it['first_section_type_norm'],
            first_text=it['first_text'],
            second_heading=it['second_heading'],
            second_section_type=it['second_section_type_norm'],
            second_text=it['second_text'],
        )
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
            parsed = validate_verify_schema(obj)
            if parsed is not None:
                return parsed, {
                    'item_id': it['item_id'],
                    'verifier_arm': model_arm,
                    'generator_arm': it.get('generator_arm'),
                    'true_class': it.get('true_class'),
                    'status': 'ok',
                    'label': parsed['label'],
                    'repetition_score': parsed['repetition_score'],
                    'rationale': parsed['rationale'],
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
            last_err = 'invalid_verify_schema'
            if attempt < MAX_ATTEMPTS and backoff_base > 0:
                time.sleep(backoff_base * (2 ** (attempt - 1)))

        return None, {
            'item_id': it['item_id'],
            'verifier_arm': model_arm,
            'generator_arm': it.get('generator_arm'),
            'true_class': it.get('true_class'),
            'status': 'error',
            'label': None,
            'repetition_score': None,
            'rationale': None,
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

    # 2-item synthetic smoke check before any real corpus prompt
    smoke_ok = True
    for sm in _synthetic_verify_smoke_items():
        parsed, _rec = _query_one(sm)
        if parsed is None:
            smoke_ok = False
            raise SystemExit(f'refused: verify smoke check failed for arm {model_arm} on {sm["item_id"]}')

    t0 = time.perf_counter()
    with journal_path.open('a', encoding='utf-8') as jfh:
        for it in pending:
            _parsed, rec = _query_one(it)
            jfh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
            jfh.flush()

    final_rows = _load_latest_journal(journal_path)
    n_ok = sum(1 for it in verify_items if final_rows.get(it['item_id'], {}).get('status') == 'ok')
    summary = {
        'row': ROW,
        'gate': GATE,
        'stage': 'verify',
        'model_arm': model_arm,
        'partner_generator_arm': partner_gen_arm,
        'zero_self_judging': True,
        'model': resolved_model,
        'lease_id': lease_id,
        'freeze_sha256': ver['freeze_sha256'],
        'smoke_ok': smoke_ok,
        'n_total_items': len(verify_items),
        'n_ok': n_ok,
        'wall_seconds': time.perf_counter() - t0,
        'counters': counters,
        'journal_sha256': mtm._sha256_file(journal_path) if journal_path.is_file() else None,
    }
    ood._atomic_json(out / f'verify_summary_{model_arm}.json', summary)
    return summary


# --- Step 2 Stage 4: Fast Bidirectional FactCG / DeBERTa-NLI / BGE-M3 Scoring & Latency Benchmark ----------------

def _score_bidir_and_benchmark_model(
    model_dir: Path,
    model_key: str,
    pair_texts: list[tuple[str, str]],
    *,
    batch_size: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
    polarity_kind: str,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Load local offline HF cross-encoder, verify polarity, score (s1,s2)+(s2,s1), and benchmark latency."""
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
            out_t = model(
                input_ids=enc['input_ids'].to(device),
                attention_mask=enc['attention_mask'].to(device),
            )
            logits = out_t.logits.float().detach().cpu().numpy().astype(np.float64)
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

    # 2. Bidirectional scoring: [fwd_0, bwd_0, fwd_1, bwd_1, ...]
    all_premises: list[str] = []
    all_hypotheses: list[str] = []
    for s1, s2 in pair_texts:
        all_premises.append(str(s1))
        all_hypotheses.append(str(s2))
        all_premises.append(str(s2))
        all_hypotheses.append(str(s1))

    chunks: list[np.ndarray] = []
    for start in range(0, len(all_premises), batch_size):
        end = start + batch_size
        chunks.append(_run_batch(all_premises[start:end], all_hypotheses[start:end]))
    all_logits = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, n_classes), dtype=np.float64)
    if not np.all(np.isfinite(all_logits)):
        raise SystemExit(f'refused: non-finite logits produced by {model_key}')

    # 3. Single-pair bidirectional pure-inference latency benchmark (batch size 2: [(s1, s2), (s2, s1)])
    if not pair_texts:
        raise SystemExit(f'refused: no pairs available for {model_key} latency benchmark')

    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    bench_pairs = [pair_texts[i % len(pair_texts)] for i in range(LATENCY_BENCH_PAIRS)]
    pretok_batches = [
        tokenizer(
            [str(s1), str(s2)],
            [str(s2), str(s1)],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt',
        )
        for s1, s2 in bench_pairs
    ]
    ctx = torch.autocast('cuda', dtype=amp_dtype) if use_amp else torch.autocast('cpu', enabled=False)
    with torch.no_grad():
        for enc_w in pretok_batches[:LATENCY_WARMUP_PAIRS]:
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
        'n_warmup': min(LATENCY_WARMUP_PAIRS, len(pretok_batches)),
        'n_bench': len(pretok_batches),
        'median_ms': float(np.median(lat_arr)),
        'p95_ms': float(np.percentile(lat_arr, 95)),
        'mean_ms': float(np.mean(lat_arr)),
        'pct_under_100ms': float(np.mean(lat_arr <= LATENCY_BUDGET_MS) * 100.0),
        'peak_vram_mb': peak_vram_mb,
    }

    del model, tokenizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return all_logits, polarity_info, lat_info


def _encode_bge_m3_texts(
    bge_dir: Path,
    texts: list[str],
    *,
    batch_size: int,
    device: Any,
    use_amp: bool,
    amp_dtype: Any,
) -> np.ndarray:
    """Encode newly generated Class A paraphrases offline with pinned BAAI/bge-m3 (CLS-pooled L2-normalized)."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float64)
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(bge_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(bge_dir), local_files_only=True).to(device)
    model.eval()
    ctx = torch.autocast('cuda', dtype=amp_dtype) if use_amp else torch.autocast('cpu', enabled=False)
    chunks: list[np.ndarray] = []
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
            with ctx:
                out_t = model(
                    input_ids=enc['input_ids'].to(device),
                    attention_mask=enc['attention_mask'].to(device),
                )
                cls = out_t.last_hidden_state[:, 0].float()
                cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
                chunks.append(cls.detach().cpu().numpy().astype(np.float64))
    del model, tokenizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    vecs = np.concatenate(chunks, axis=0)
    if not np.all(np.isfinite(vecs)):
        raise SystemExit('refused: non-finite BGE-M3 embeddings')
    return vecs


def score_fast(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    batch_size: int = SCORE_BATCH_SIZE,
) -> dict:
    """Step 2 Stage 4: Score all Class A (both generators), Class B & C pairs with FactCG, DeBERTa-NLI & BGE-M3."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir, bge_dir=bge_dir,
        factcg_dir=factcg_dir, nli_dir=nli_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv117/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    gen_rows_by_arm: dict[str, dict[str, dict]] = {}
    for arm in MODEL_ARMS:
        jp = out / f'generated_{arm}.jsonl'
        if not jp.is_file():
            raise SystemExit(f'refused: missing generator journal {jp.name} before score-fast')
        gen_rows_by_arm[arm] = _load_latest_journal(jp)

    with np.load(Path(mv92_dir) / 'vectors.npz', allow_pickle=False) as vnpz:
        if 'bge_m3_indep' not in vnpz:
            raise SystemExit('refused: mv92/vectors.npz missing bge_m3_indep')
        bge_mat = np.asarray(vnpz['bge_m3_indep'], dtype=np.float64)

    # Build canonical flat list of pair records to score:
    #   key = f"{item_id}::{gen_arm}" for Class A (once per generator arm with valid paraphrase)
    #   key = f"{item_id}::natural" for Class B and Class C
    pair_keys: list[str] = []
    pair_texts: list[tuple[str, str]] = []
    pair_meta: list[dict[str, Any]] = []
    class_a_paraphrase_idxs: list[int] = []
    class_a_paraphrase_texts: list[str] = []

    for it in manifest['items']:
        if it['true_class'] == 'planted_repetition':
            for arm in MODEL_ARMS:
                g_row = gen_rows_by_arm[arm].get(it['item_id'])
                if not g_row or g_row.get('status') != 'ok' or not g_row.get('valid'):
                    continue
                idx = len(pair_keys)
                par_text = str(g_row['paraphrase'])
                pair_keys.append(f"{it['item_id']}::{arm}")
                pair_texts.append((str(it['first_text']), par_text))
                pair_meta.append({
                    'item_id': it['item_id'],
                    'generator_arm': arm,
                    'true_class': it['true_class'],
                    'first_eval_idx': int(it['first_eval_idx']),
                    'bge_cosine': None,
                    'mv84_role_cosine': float(it['mv84_role_cosine']),
                    'section_rule': 1.0 if it['section_rule_norm'] else 0.0,
                })
                class_a_paraphrase_idxs.append(idx)
                class_a_paraphrase_texts.append(par_text)
        else:
            pair_keys.append(f"{it['item_id']}::natural")
            pair_texts.append((str(it['first_text']), str(it['second_text'])))
            pair_meta.append({
                'item_id': it['item_id'],
                'generator_arm': 'natural',
                'true_class': it['true_class'],
                'first_eval_idx': int(it['first_eval_idx']),
                'bge_cosine': float(it['bge_cosine']),
                'mv84_role_cosine': float(it['mv84_role_cosine']),
                'section_rule': 1.0 if it['section_rule_norm'] else 0.0,
            })

    if not pair_keys:
        raise SystemExit('refused: no pairs available to score in score-fast')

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

    # 1. FactCG bidirectional scoring + latency benchmark
    fcg_logits, fcg_pol, fcg_lat = _score_bidir_and_benchmark_model(
        Path(factcg_dir),
        'factcg',
        pair_texts,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        polarity_kind='factcg',
    )
    fcg_margin = fcg_logits[:, FACTCG_GROUNDED_LABEL_IDX] - fcg_logits[:, FACTCG_UNGROUNDED_LABEL_IDX]
    fcg_fwd = fcg_margin[0::2]
    fcg_bwd = fcg_margin[1::2]
    fcg_bidir_min = np.minimum(fcg_fwd, fcg_bwd)
    fcg_bidir_mean = 0.5 * (fcg_fwd + fcg_bwd)

    # 2. DeBERTa-NLI bidirectional scoring + latency benchmark
    nli_logits, nli_pol, nli_lat = _score_bidir_and_benchmark_model(
        Path(nli_dir),
        'deberta_nli',
        pair_texts,
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        polarity_kind='deberta_nli',
    )
    nli_diff = nli_logits[:, NLI_ENTAIL_LABEL_IDX] - nli_logits[:, NLI_CONTRA_LABEL_IDX]
    nli_diff_fwd = nli_diff[0::2]
    nli_diff_bwd = nli_diff[1::2]
    nli_bidir_min = np.minimum(nli_diff_fwd, nli_diff_bwd)
    nli_bidir_mean = 0.5 * (nli_diff_fwd + nli_diff_bwd)

    # 3. BGE-M3 cosine for newly generated Class A paraphrases against pinned mv92 source vectors
    bge_cos_arr = np.zeros(len(pair_keys), dtype=np.float64)
    for idx, pm in enumerate(pair_meta):
        if pm['bge_cosine'] is not None:
            bge_cos_arr[idx] = float(pm['bge_cosine'])

    if class_a_paraphrase_texts:
        par_vecs = _encode_bge_m3_texts(
            Path(bge_dir),
            class_a_paraphrase_texts,
            batch_size=batch_size,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        for j, p_idx in enumerate(class_a_paraphrase_idxs):
            src_vec = bge_mat[int(pair_meta[p_idx]['first_eval_idx'])]
            bge_cos_arr[p_idx] = _vec_cosine(src_vec, par_vecs[j])

    role_cos_arr = np.asarray([pm['mv84_role_cosine'] for pm in pair_meta], dtype=np.float64)
    sec_rule_arr = np.asarray([pm['section_rule'] for pm in pair_meta], dtype=np.float64)

    npz_path = out / 'fast_scores.npz'
    tmp_npz = out / 'fast_scores.tmp.npz'
    np.savez(
        tmp_npz,
        freeze_sha256=np.asarray(ver['freeze_sha256']),
        pair_keys=np.asarray(pair_keys, dtype=str),
        bge_cosine=bge_cos_arr,
        factcg_fwd=fcg_fwd,
        factcg_bwd=fcg_bwd,
        factcg_bidir_min=fcg_bidir_min,
        factcg_bidir_mean=fcg_bidir_mean,
        deberta_nli_fwd=nli_diff_fwd,
        deberta_nli_bwd=nli_diff_bwd,
        deberta_nli_bidir_min=nli_bidir_min,
        deberta_nli_bidir_mean=nli_bidir_mean,
        mv84_role_cosine=role_cos_arr,
        section_rule=sec_rule_arr,
    )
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
        'n_warmup': LATENCY_WARMUP_PAIRS,
        'n_bench': LATENCY_BENCH_PAIRS,
        'factcg': fcg_lat,
        'deberta_nli': nli_lat,
        'min_median_ms': float(min(fcg_lat['median_ms'], nli_lat['median_ms'])),
    }
    ood._atomic_json(out / 'latency_benchmark.json', latency_payload)

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'fast_scores_sha256': npz_sha,
        'lease_id': slow._active_lease_id(),
        'device': device_str,
        'precision': precision,
        'n_scored_pairs': len(pair_keys),
        'n_class_a_paraphrases': len(class_a_paraphrase_texts),
        'factcg_grounded_label_idx': FACTCG_GROUNDED_LABEL_IDX,
        'factcg_polarity_check': fcg_pol,
        'deberta_nli_polarity_check': nli_pol,
        'wall_seconds': time.perf_counter() - t0,
        'latency_benchmark': latency_payload,
    }
    ood._atomic_json(out / 'score_fast_summary.json', summary)
    return summary


# --- Step 2 Stage 5: 5-Fold Doc-Held-Out Evaluation & Exhaustive 4-Axis Verdicts ----------------------------------

def _make_doc_bootstrap_weights(
    item_docs: list[str],
    all_docs: list[str],
    n_draws: int,
    seed: int,
) -> np.ndarray:
    doc_to_idx = {d: i for i, d in enumerate(all_docs)}
    item_doc_idx = np.asarray([doc_to_idx[d] for d in item_docs], dtype=np.int64)
    rng = np.random.default_rng(seed)
    n_docs = len(all_docs)
    draws = rng.integers(0, n_docs, size=(n_draws, n_docs))
    w = np.zeros((n_draws, len(item_docs)), dtype=np.float64)
    for b in range(n_draws):
        counts = np.bincount(draws[b], minlength=n_docs).astype(np.float64)
        w[b] = counts[item_doc_idx]
    return w


def _ci_summary(point: float | None, draws: list[float | None]) -> dict[str, Any]:
    valid = [float(x) for x in draws if x is not None and math.isfinite(float(x))]
    if point is None or not math.isfinite(float(point)) or not valid:
        return {
            'point': float(point) if (point is not None and math.isfinite(float(point))) else None,
            'ci_lo': None,
            'ci_hi': None,
            'n_valid_draws': len(valid),
        }
    arr = np.asarray(valid, dtype=np.float64)
    return {
        'point': float(point),
        'ci_lo': float(np.percentile(arr, 2.5)),
        'ci_hi': float(np.percentile(arr, 97.5)),
        'n_valid_draws': len(valid),
    }


def _rd02_metrics_on_weights(
    score: np.ndarray,
    pred: np.ndarray,
    y: np.ndarray,
    true_classes: list[str],
    w: np.ndarray,
) -> dict[str, float | None]:
    pos_w = w * (y == 1)
    neg_w = w * (y == 0)
    sum_pos = float(np.sum(pos_w))
    sum_neg = float(np.sum(neg_w))
    tpr = float(np.sum(pos_w * (pred == 1))) / sum_pos if sum_pos > 0.0 else None
    tnr = float(np.sum(neg_w * (pred == 0))) / sum_neg if sum_neg > 0.0 else None
    bal_acc = (0.5 * (tpr + tnr)) if (tpr is not None and tnr is not None) else None

    recap_mask = np.asarray([c == 'intentional_recap' for c in true_classes], dtype=bool)
    top_mask = np.asarray([c == 'topical_overlap' for c in true_classes], dtype=bool)
    rw = w * recap_mask
    tw = w * top_mask
    recap_spec = float(np.sum(rw * (pred == 0))) / float(np.sum(rw)) if float(np.sum(rw)) > 0.0 else None
    top_spec = float(np.sum(tw * (pred == 0))) / float(np.sum(tw)) if float(np.sum(tw)) > 0.0 else None

    roc = g05.compute_roc_auc(score, y, w)
    pr = g05.compute_pr_auc(score, y, w)
    return {
        'repetition_roc_auc': roc,
        'repetition_pr_auc': pr,
        'balanced_accuracy': bal_acc,
        'recap_specificity': recap_spec,
        'topical_overlap_specificity': top_spec,
    }


def _oof_logreg_and_preds(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    oof_score = np.zeros(n, dtype=np.float64)
    oof_pred = np.zeros(n, dtype=np.int8)
    for k in range(n_folds):
        tr = folds != k
        va = folds == k
        if not np.any(va):
            continue
        if len(np.unique(y[tr])) < 2:
            raise SystemExit(f'refused: outer training fold != {k} lacks both positive and negative labels')
        inner_probs = mv107._nested_inner_oof_probs(X[tr], y[tr], folds[tr])
        thr = mv107._best_bal_acc_threshold(inner_probs, y[tr])
        m, mu, sd = mv106._fit_std_logreg(X[tr], y[tr], lam=LOGISTIC_LAMBDA)
        va_prob = mv106._predict_std_logreg(m, mu, sd, X[va])
        oof_score[va] = va_prob
        oof_pred[va] = (va_prob >= thr).astype(np.int8)
    return oof_score, oof_pred


def _oof_scalar_preds(
    scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
) -> np.ndarray:
    oof_pred = np.zeros(len(y), dtype=np.int8)
    for k in range(n_folds):
        tr = folds != k
        va = folds == k
        if not np.any(va):
            continue
        thr = mv107._best_bal_acc_threshold(scores[tr], y[tr])
        oof_pred[va] = (scores[va] >= thr).astype(np.int8)
    return oof_pred


def _eval_arm_with_bootstrap(
    score: np.ndarray,
    pred: np.ndarray,
    y: np.ndarray,
    true_classes: list[str],
    boot_w: np.ndarray,
) -> tuple[dict[str, Any], list[float | None]]:
    unit_w = np.ones(len(y), dtype=np.float64)
    pt = _rd02_metrics_on_weights(score, pred, y, true_classes, unit_w)
    m_names = (
        'repetition_roc_auc',
        'repetition_pr_auc',
        'balanced_accuracy',
        'recap_specificity',
        'topical_overlap_specificity',
    )
    per_m: dict[str, list[float | None]] = {m: [] for m in m_names}
    for b in range(boot_w.shape[0]):
        mb = _rd02_metrics_on_weights(score, pred, y, true_classes, boot_w[b])
        for m in m_names:
            per_m[m].append(mb[m])
    summary = {m: _ci_summary(pt[m], per_m[m]) for m in m_names}
    return summary, per_m['repetition_roc_auc']


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def evaluate_verdicts(
    *,
    arms: dict[str, Any],
    paired_deltas: dict[str, Any],
    rd01_ff_per_doc_at_085: Any,
    latency: dict[str, Any] | None,
) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdict function (strictly fail-closed on None/NaN/inf/bool)."""
    # 1. rd02_repetition_bar_verdict
    cross_arms = ('slow_rd02_qwen4', 'slow_rd02_qwen38', 'slow_rd02_2m', 'two_layer_rd_oof')
    clears_bar = False
    partial_bar = False
    if isinstance(arms, dict):
        for arm_name in cross_arms:
            a = arms.get(arm_name)
            if not isinstance(a, dict):
                continue
            roc_d = a.get('repetition_roc_auc')
            rec_d = a.get('recap_specificity')
            top_d = a.get('topical_overlap_specificity')
            roc_pt = _safe_float(roc_d.get('point')) if isinstance(roc_d, dict) else None
            roc_lo = _safe_float(roc_d.get('ci_lo')) if isinstance(roc_d, dict) else None
            rec_pt = _safe_float(rec_d.get('point')) if isinstance(rec_d, dict) else None
            top_pt = _safe_float(top_d.get('point')) if isinstance(top_d, dict) else None
            if (
                roc_pt is not None and roc_lo is not None
                and rec_pt is not None and top_pt is not None
                and roc_pt >= RD02_MIN_ROC_AUC
                and roc_lo >= RD02_MIN_ROC_AUC_CI_LO
                and rec_pt >= RD02_MIN_RECAP_SPEC
                and top_pt >= RD02_MIN_TOPICAL_SPEC
            ):
                clears_bar = True
            if (
                roc_pt is not None and roc_lo is not None
                and roc_pt >= RD02_PARTIAL_ROC_AUC
                and roc_lo > RD02_PARTIAL_ROC_AUC_CI_LO
            ):
                partial_bar = True
    if clears_bar:
        v_bar = 'clears_rd02_bar_cross_model'
    elif partial_bar:
        v_bar = 'partial_signal_below_bar'
    else:
        v_bar = 'rd02_weak_or_null'

    # 2. rd02_fast_vs_slow_verdict (fast_rd_oof vs best slow arm)
    best_slow_arm: str | None = None
    best_slow_roc: float = -1.0
    if isinstance(arms, dict):
        for s_arm in SLOW_ARMS:
            a = arms.get(s_arm)
            if not isinstance(a, dict):
                continue
            roc_d = a.get('repetition_roc_auc')
            roc_pt = _safe_float(roc_d.get('point')) if isinstance(roc_d, dict) else None
            if roc_pt is not None and roc_pt > best_slow_roc:
                best_slow_roc = roc_pt
                best_slow_arm = s_arm

    v_fast_vs_slow = 'slow_beats_fast_significantly'
    if best_slow_arm is not None and isinstance(paired_deltas, dict):
        delta_entry = paired_deltas.get(f'fast_rd_oof_vs_{best_slow_arm}')
        if isinstance(delta_entry, dict):
            d_roc = delta_entry.get('delta_roc_auc')
            d_lo = _safe_float(d_roc.get('ci_lo')) if isinstance(d_roc, dict) else None
            if d_lo is not None and d_lo >= FAST_VS_SLOW_DELTA_CI_LO_BAR:
                v_fast_vs_slow = 'fast_matches_or_beats_slow'

    # 3. rd01_unperturbed_volume_verdict
    ff_085 = _safe_float(rd01_ff_per_doc_at_085)
    if ff_085 is not None and 0.0 <= ff_085 <= RD01_ACTIONABLE_FF_PER_DOC_BAR:
        v_vol = 'actionable_volume_after_section_rule'
    else:
        v_vol = 'high_volume_needs_slow_filter'

    # 4. fast_rd_latency_viability_verdict
    v_lat = 'above_100ms_per_pair'
    if isinstance(latency, dict):
        fcg_d = latency.get('factcg')
        nli_d = latency.get('deberta_nli')
        fcg_ms = _safe_float(fcg_d.get('median_ms')) if isinstance(fcg_d, dict) else None
        nli_ms = _safe_float(nli_d.get('median_ms')) if isinstance(nli_d, dict) else None
        if (
            fcg_ms is not None and nli_ms is not None
            and fcg_ms > 0.0 and nli_ms > 0.0
            and min(fcg_ms, nli_ms) <= LATENCY_BUDGET_MS
        ):
            v_lat = 'under_100ms_per_pair'

    return {
        'rd02_repetition_bar_verdict': v_bar,
        'rd02_fast_vs_slow_verdict': v_fast_vs_slow,
        'rd01_unperturbed_volume_verdict': v_vol,
        'fast_rd_latency_viability_verdict': v_lat,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv92_dir: Path = MV92_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 Stage 5: 5-fold doc-held-out evaluation across all fast, slow cross-model, and two-layer arms."""
    out = Path(out)
    ver = verify_freeze(
        out=out, mv84_dir=mv84_dir, mv92_dir=mv92_dir, bge_dir=bge_dir,
        factcg_dir=factcg_dir, nli_dir=nli_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'mv117/pairs_manifest.json')
    rd01_sweep = mtm._load_json(out / 'rd01_sweep.json', 'mv117/rd01_sweep.json')
    latency_info = mtm._load_json(out / 'latency_benchmark.json', 'mv117/latency_benchmark.json')
    for tag, obj in (('pairs_manifest', manifest), ('rd01_sweep', rd01_sweep), ('latency_benchmark', latency_info)):
        if obj.get('freeze_sha256') != ver['freeze_sha256']:
            raise SystemExit(f'refused: {tag}.json freeze_sha256 mismatch')

    ver_q4 = _load_latest_journal(out / 'verify_qwen4_35b.jsonl')
    ver_q38 = _load_latest_journal(out / 'verify_qwen38_27b.jsonl')

    with np.load(out / 'fast_scores.npz', allow_pickle=False) as fnpz:
        if str(fnpz['freeze_sha256']) != ver['freeze_sha256']:
            raise SystemExit('refused: fast_scores.npz freeze_sha256 mismatch')
        f_keys = [str(k) for k in fnpz['pair_keys']]
        fast_by_key = {
            k: {
                'bge_cosine': float(fnpz['bge_cosine'][i]),
                'factcg_bidir_min': float(fnpz['factcg_bidir_min'][i]),
                'deberta_nli_bidir_min': float(fnpz['deberta_nli_bidir_min'][i]),
                'mv84_role_cosine': float(fnpz['mv84_role_cosine'][i]),
                'section_rule': float(fnpz['section_rule'][i]),
            }
            for i, k in enumerate(f_keys)
        }

    all_docs: list[str] = list(manifest['all_docs'])

    # Build strictly cross-model dataset rows:
    # - For qwen4_35b verifier: Class A from qwen38_27b + Class B & C
    # - For qwen38_27b verifier: Class A from qwen4_35b + Class B & C
    # - Pooled cross-model dataset: both cross-model Class A sets + Class B & C (with mean slow score for 2m)
    def _build_arm_rows(verifier_arm: str, ver_journal: dict[str, dict]) -> list[dict[str, Any]]:
        partner_gen = CROSS_MODEL_PARTNER[verifier_arm]
        rows: list[dict[str, Any]] = []
        for it in manifest['items']:
            iid = it['item_id']
            vrow = ver_journal.get(iid)
            if not vrow or vrow.get('status') != 'ok':
                continue
            if it['true_class'] == 'planted_repetition':
                if vrow.get('generator_arm') != partner_gen:
                    raise SystemExit(
                        f'refused: self-judging or generator mismatch for {iid} in {verifier_arm}'
                    )
                fkey = f'{iid}::{partner_gen}'
            else:
                fkey = f'{iid}::natural'
            if fkey not in fast_by_key:
                raise SystemExit(f'refused: missing fast_scores.npz entry for {fkey}')
            rows.append({
                'row_key': f'{verifier_arm}::{fkey}',
                'item_id': iid,
                'doc': it['doc'],
                'fold': int(it['fold']),
                'true_class': it['true_class'],
                'label': int(it['label']),
                'slow_score': float(vrow['repetition_score']),
                'slow_pred': 1 if vrow['label'] == 'repetition' else 0,
                **fast_by_key[fkey],
            })
        return rows

    rows_q4 = _build_arm_rows('qwen4_35b', ver_q4)
    rows_q38 = _build_arm_rows('qwen38_27b', ver_q38)

    # Pooled cross-model rows: each Class A item appears once per cross-model verifier (zero self-judging);
    # Class B & C items appear once with averaged 2-model slow score.
    pooled_rows: list[dict[str, Any]] = []
    q4_by_id = {r['item_id']: r for r in rows_q4}
    q38_by_id = {r['item_id']: r for r in rows_q38}
    for r in rows_q4:
        if r['true_class'] == 'planted_repetition':
            pooled_rows.append(dict(r))
    for r in rows_q38:
        if r['true_class'] == 'planted_repetition':
            pooled_rows.append(dict(r))
    for it in manifest['items']:
        if it['true_class'] == 'planted_repetition':
            continue
        iid = it['item_id']
        r4 = q4_by_id.get(iid)
        r38 = q38_by_id.get(iid)
        if r4 is None or r38 is None:
            continue
        avg_score = 0.5 * (r4['slow_score'] + r38['slow_score'])
        pooled_rows.append({
            **r4,
            'row_key': f'pooled::{iid}::natural',
            'slow_score': avg_score,
            'slow_pred': 1 if avg_score >= 0.5 else 0,
        })

    if not rows_q4 or not rows_q38 or not pooled_rows:
        raise SystemExit('refused: insufficient cross-model verified rows for evaluation')

    def _to_arrays(rows: list[dict[str, Any]]) -> dict[str, Any]:
        y = np.asarray([r['label'] for r in rows], dtype=np.int8)
        folds = np.asarray([r['fold'] for r in rows], dtype=np.int64)
        docs = [r['doc'] for r in rows]
        classes = [r['true_class'] for r in rows]
        X_fast = np.column_stack([
            np.asarray([r[fk] for r in rows], dtype=np.float64)
            for fk in FAST_FEATURE_KEYS
        ])
        slow_s = np.asarray([r['slow_score'] for r in rows], dtype=np.float64)
        slow_p = np.asarray([r['slow_pred'] for r in rows], dtype=np.int8)
        X_two = np.column_stack([X_fast, slow_s])
        return {
            'y': y,
            'folds': folds,
            'docs': docs,
            'classes': classes,
            'X_fast': X_fast,
            'X_two': X_two,
            'slow_s': slow_s,
            'slow_p': slow_p,
        }

    arr_pool = _to_arrays(pooled_rows)
    arr_q4 = _to_arrays(rows_q4)
    arr_q38 = _to_arrays(rows_q38)

    boot_pool = _make_doc_bootstrap_weights(arr_pool['docs'], all_docs, bootstrap_draws, BOOT_SEED)
    boot_q4 = _make_doc_bootstrap_weights(arr_q4['docs'], all_docs, bootstrap_draws, BOOT_SEED)
    boot_q38 = _make_doc_bootstrap_weights(arr_q38['docs'], all_docs, bootstrap_draws, BOOT_SEED)

    arms_out: dict[str, Any] = {}
    roc_draws: dict[str, list[float | None]] = {}

    # Fast-only arms on pooled cross-model dataset
    for col_idx, arm_name in (
        (0, 'bge_cosine'),
        (1, 'factcg_bidir_min'),
        (2, 'deberta_nli_bidir_min'),
    ):
        sc = arr_pool['X_fast'][:, col_idx]
        pr = _oof_scalar_preds(sc, arr_pool['y'], arr_pool['folds'])
        arms_out[arm_name], roc_draws[arm_name] = _eval_arm_with_bootstrap(
            sc, pr, arr_pool['y'], arr_pool['classes'], boot_pool,
        )

    fast_oof_sc, fast_oof_pr = _oof_logreg_and_preds(arr_pool['X_fast'], arr_pool['y'], arr_pool['folds'])
    arms_out['fast_rd_oof'], roc_draws['fast_rd_oof'] = _eval_arm_with_bootstrap(
        fast_oof_sc, fast_oof_pr, arr_pool['y'], arr_pool['classes'], boot_pool,
    )

    # Slow cross-model arms
    arms_out['slow_rd02_qwen4'], roc_draws['slow_rd02_qwen4'] = _eval_arm_with_bootstrap(
        arr_q4['slow_s'], arr_q4['slow_p'], arr_q4['y'], arr_q4['classes'], boot_q4,
    )
    arms_out['slow_rd02_qwen38'], roc_draws['slow_rd02_qwen38'] = _eval_arm_with_bootstrap(
        arr_q38['slow_s'], arr_q38['slow_p'], arr_q38['y'], arr_q38['classes'], boot_q38,
    )
    arms_out['slow_rd02_2m'], roc_draws['slow_rd02_2m'] = _eval_arm_with_bootstrap(
        arr_pool['slow_s'], arr_pool['slow_p'], arr_pool['y'], arr_pool['classes'], boot_pool,
    )

    # Two-layer OOF arm on pooled cross-model dataset
    two_oof_sc, two_oof_pr = _oof_logreg_and_preds(arr_pool['X_two'], arr_pool['y'], arr_pool['folds'])
    arms_out['two_layer_rd_oof'], roc_draws['two_layer_rd_oof'] = _eval_arm_with_bootstrap(
        two_oof_sc, two_oof_pr, arr_pool['y'], arr_pool['classes'], boot_pool,
    )

    # Paired bootstrap delta_roc_auc: fast_rd_oof vs each slow arm (using same BOOT_SEED doc resamples)
    paired_deltas: dict[str, Any] = {}
    for s_arm in SLOW_ARMS:
        pt_f = arms_out['fast_rd_oof']['repetition_roc_auc']['point']
        pt_s = arms_out[s_arm]['repetition_roc_auc']['point']
        pt_diff = (pt_f - pt_s) if (pt_f is not None and pt_s is not None) else None
        d_list = [
            (a - b) if (a is not None and b is not None) else None
            for a, b in zip(roc_draws['fast_rd_oof'], roc_draws[s_arm])
        ]
        paired_deltas[f'fast_rd_oof_vs_{s_arm}'] = {
            'delta_roc_auc': _ci_summary(pt_diff, d_list),
        }

    rd01_ff_085 = rd01_sweep.get('rd01_ff_per_doc_at_085')
    verdicts = evaluate_verdicts(
        arms=arms_out,
        paired_deltas=paired_deltas,
        rd01_ff_per_doc_at_085=rd01_ff_085,
        latency=latency_info,
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g04_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': ver['freeze_sha256'],
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'n_docs': len(all_docs),
        'n_eval_rows': {
            'qwen4_judging_qwen38': len(rows_q4),
            'qwen38_judging_qwen4': len(rows_q38),
            'pooled_cross_model': len(pooled_rows),
        },
        'rd01_ff_per_doc': {
            'at_085_norm_non_recap': rd01_ff_085,
            'sweep': rd01_sweep['thresholds'],
        },
        'latency_benchmark': latency_info,
        'arms': arms_out,
        'paired_deltas': paired_deltas,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='MV-117 D-112 RD-01/RD-02 Redundancy vs Intentional Recap Discovery')
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv92-dir', type=Path, default=MV92_DIR)
        p.add_argument('--bge-dir', type=Path, default=BGE_M3_DIR)
        p.add_argument('--factcg-dir', type=Path, default=FACTCG_MODEL_DIR)
        p.add_argument('--nli-dir', type=Path, default=NLI_MODEL_DIR)
        p.add_argument('--record', type=Path, default=RECORD)

    p_frz = sub.add_parser('freeze')
    _add_common(p_frz)

    p_vf = sub.add_parser('verify-freeze')
    _add_common(p_vf)
    p_vf.add_argument('--allow-step2-outputs', action='store_true')

    p_bp = sub.add_parser('build-pairs')
    _add_common(p_bp)

    p_gen = sub.add_parser('generate')
    _add_common(p_gen)
    p_gen.add_argument('--model-arm', choices=MODEL_ARMS, required=True)
    p_gen.add_argument('--base-url', type=str, default=None)
    p_gen.add_argument('--model', type=str, default=None)
    p_gen.add_argument('--allow-loopback-test', action='store_true')

    p_ver = sub.add_parser('verify')
    _add_common(p_ver)
    p_ver.add_argument('--model-arm', choices=MODEL_ARMS, required=True)
    p_ver.add_argument('--base-url', type=str, default=None)
    p_ver.add_argument('--model', type=str, default=None)
    p_ver.add_argument('--allow-loopback-test', action='store_true')

    p_sf = sub.add_parser('score-fast')
    _add_common(p_sf)
    p_sf.add_argument('--batch-size', type=int, default=SCORE_BATCH_SIZE)

    p_ev = sub.add_parser('evaluate')
    _add_common(p_ev)
    p_ev.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    common = {
        'out': args.out,
        'mv84_dir': args.mv84_dir,
        'mv92_dir': args.mv92_dir,
        'bge_dir': args.bge_dir,
        'factcg_dir': args.factcg_dir,
        'nli_dir': args.nli_dir,
        'record_path': args.record,
    }

    if args.cmd == 'freeze':
        res = freeze(**common)
        print(json.dumps({'ok': True, 'row': res['row'], 'gate': res['gate'], 'out': str(args.out)}, indent=2))
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(**common, allow_step2_outputs=args.allow_step2_outputs)
        out_print = {k: v for k, v in res.items() if k != 'freeze'}
        print(json.dumps(out_print, indent=2))
    elif args.cmd == 'build-pairs':
        res = build_pairs(**common)
        print(json.dumps(res, indent=2))
    elif args.cmd == 'generate':
        res = generate(
            model_arm=args.model_arm,
            **common,
            base_url=args.base_url,
            model=args.model,
            allow_loopback_test=args.allow_loopback_test,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == 'verify':
        res = verify(
            model_arm=args.model_arm,
            **common,
            base_url=args.base_url,
            model=args.model,
            allow_loopback_test=args.allow_loopback_test,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == 'score-fast':
        res = score_fast(**common, batch_size=args.batch_size)
        print(json.dumps(res, indent=2))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'verdicts': res['verdicts']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
