"""OOD-04 (D-118): Cross-Domain Public OOD Zero-Shot Generalization of Audited MV-117
RD-01/RD-02 Redundancy vs Intentional Recap across 40 Public OOD-01 Documents.

Tests whether audited MV-117's fast bidirectional NLI (DeBERTa-v3-large-mnli-fever-anli-ling-wanli
+ FactCG-DeBERTa-v3-Large + BGE-M3 + section_rule) and strictly cross-model slow verifier
(qwen4-35b-a3b-iq4 + qwen3.8-27b-hq, zero self-judging) generalize zero-shot from the 24 private
discovery documents to 40 unseen open-license / public-domain OOD-01 documents (30 stem_arxiv +
10 gutenberg_prose, 433 sections, $0.00 USD local RTX 3090s, 100% offline local models per I9,
private corpus and locked test_half completely untouched).

Strict D-034 Step 1 blindness & privacy invariant:
  ``freeze`` and ``verify-freeze`` ONLY hash all 18 pinned upstream files as raw bytes
  (2 public OOD-01 files + 6 BGE-M3 + 5 FactCG + 5 DeBERTa-NLI HF snapshot files resolved via
  ``os.path.realpath``). They NEVER parse ``manifest.json`` or ``sections.jsonl``, NEVER reference
  or open any private corpus path, NEVER call ``numpy.load``, NEVER load model weights, run 0 GPU
  jobs, and send 0 LLM requests ($0.00 USD). Step 1 writes strictly 1 private file:
  ``/work/embed-write/output/public-ood-rd04/freeze.json``.

Strictly LLM-built/provisional (D-023, D-034, D-069, D-074, D-081, D-089, D-102, D-108, D-110,
D-116, D-118, I9) — NOT a G-04 pass, carries zero expert/operator judgment, keeps private
``test_half`` completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Caller: its own command line, unwired in product code by design until G-04 passes::

    python -m experiments.d118_ood04_redundancy_generalization freeze --out /work/embed-write/output/public-ood-rd04
    python -m experiments.d118_ood04_redundancy_generalization verify-freeze --out /work/embed-write/output/public-ood-rd04
    python -m experiments.d118_ood04_redundancy_generalization build-pairs --out /work/embed-write/output/public-ood-rd04
    python -m experiments.d118_ood04_redundancy_generalization generate --model-arm qwen4_35b --out /work/embed-write/output/public-ood-rd04
    python -m experiments.d118_ood04_redundancy_generalization generate --model-arm qwen38_27b --out /work/embed-write/output/public-ood-rd04
    python -m experiments.d118_ood04_redundancy_generalization verify --model-arm qwen4_35b --out /work/embed-write/output/public-ood-rd04
    python -m experiments.d118_ood04_redundancy_generalization verify --model-arm qwen38_27b --out /work/embed-write/output/public-ood-rd04
    python -m experiments.d118_ood04_redundancy_generalization score-fast --out /work/embed-write/output/public-ood-rd04
    python -m experiments.d118_ood04_redundancy_generalization evaluate --out /work/embed-write/output/public-ood-rd04
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from analysis import redundancy as rd01
from analysis import redundancy_recap as rd02
from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_g03_embedding_discovery as mv92
from experiments import d112_g06_register_fit_discovery as mv106
from experiments import d112_g07_zeroshot_nli_support_rescue as mv115
from experiments import d112_g08_meaning_preservation_discovery as mv107
from experiments import d112_rd02_redundancy_vs_recap_discovery as mv117
from experiments import d112_two_layer_slow_verifier as slow
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration
from service import vectors as service_vectors
from service.vectors import Level, LevelVector

ROW = 'OOD-04'
GATE = 'd118_ood04_redundancy_generalization'
DECISION = 'D-118'
VERSION = 'd118-ood04-redundancy-generalization-v1'

OOD_DIR = ood.DEFAULT_OUT  # /work/embed-write/output/public-ood-eval
BGE_M3_DIR = mv92.BGE_M3_DIR
FACTCG_MODEL_DIR = mv115.FACTCG_MODEL_DIR
FACTCG_MODEL_ID = mv115.FACTCG_MODEL_ID
NLI_MODEL_DIR = mv115.NLI_MODEL_DIR
NLI_MODEL_ID = mv115.NLI_MODEL_ID
TRAIN_PYTHON = mv117.TRAIN_PYTHON

OUT = Path('/work/embed-write/output/public-ood-rd04')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

DEFAULT_PRIVATE_ROOTS = ood.DEFAULT_PRIVATE_ROOTS
EXPECTED_N_DOCS = 40
SUPER_DOMAINS: tuple[str, ...] = ('stem_arxiv', 'gutenberg_prose')
ALLOWED_LICENSES: frozenset[str] = frozenset({
    'CC BY 4.0',
    'CC BY-SA 4.0',
    'Public Domain',
    'Public Domain (Project Gutenberg)',
})

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = (
    'ood_bge_vectors.npz',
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

OOD01_PINNED_FILES: tuple[str, ...] = ('manifest.json', 'sections.jsonl')
BGE_M3_PINNED_FILES = mv92.BGE_M3_FILES
HF_SNAPSHOT_PINNED_FILES = mv115.HF_SNAPSHOT_PINNED_FILES

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'ood01': {
        'manifest.json': '8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61',
        'sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    },
    'bge_m3': dict(mv92.BGE_M3_SHA256),
    'factcg': dict(mv115.DEFAULT_EXPECTED_SHA256['factcg']),
    'deberta_nli': dict(mv115.DEFAULT_EXPECTED_SHA256['deberta_nli']),
}

MODEL_ARMS = mv117.MODEL_ARMS
MODEL_ARM_SPECS = mv117.MODEL_ARM_SPECS
CROSS_MODEL_PARTNER = mv117.CROSS_MODEL_PARTNER

# Pair construction & RD-01 sweep constants
RD01_THRESHOLDS = mv117.RD01_THRESHOLDS  # (0.75, 0.80, 0.85, 0.90)
RD01_PRIMARY_THRESHOLD = mv117.RD01_PRIMARY_THRESHOLD  # 0.85
MAX_CLASS_A_PER_DOC = 6
MAX_CLASS_B_PER_DOC = 6
MAX_CLASS_C_PER_DOC = 6
MIN_WORD_COUNT = mv117.MIN_WORD_COUNT
MAX_WORD_COUNT = mv117.MAX_WORD_COUNT
MAX_DIGIT_TOKEN_SHARE = mv117.MAX_DIGIT_TOKEN_SHARE
CLASS_C_MIN_COSINE = mv117.CLASS_C_MIN_COSINE
CLASS_C_PREFERRED_LO = mv117.CLASS_C_PREFERRED_LO
CLASS_C_PREFERRED_HI = mv117.CLASS_C_PREFERRED_HI
CLASS_C_MAX_COSINE = mv117.CLASS_C_MAX_COSINE

PAIR_SEED = 404001
QUERY_SHUFFLE_SEED = 404002
BOOT_SEED = 404100
BOOTSTRAP_DRAWS = 2000
N_FOLDS = rescue.N_FOLDS  # 5

TEMPERATURE = mv117.TEMPERATURE
PROMPT_MAX_CHARS = mv117.PROMPT_MAX_CHARS
MAX_ATTEMPTS = mv117.MAX_ATTEMPTS
HTTP_TIMEOUT = mv117.HTTP_TIMEOUT

MAX_LENGTH = mv117.MAX_LENGTH
SCORE_BATCH_SIZE = mv117.SCORE_BATCH_SIZE
FACTCG_GROUNDED_LABEL_IDX = mv117.FACTCG_GROUNDED_LABEL_IDX
FACTCG_UNGROUNDED_LABEL_IDX = mv117.FACTCG_UNGROUNDED_LABEL_IDX
NLI_ENTAIL_LABEL_IDX = mv117.NLI_ENTAIL_LABEL_IDX
NLI_NEUTRAL_LABEL_IDX = mv117.NLI_NEUTRAL_LABEL_IDX
NLI_CONTRA_LABEL_IDX = mv117.NLI_CONTRA_LABEL_IDX
POLARITY_ENTAILED_PAIR = mv117.POLARITY_ENTAILED_PAIR
POLARITY_CONTRADICTED_PAIR = mv117.POLARITY_CONTRADICTED_PAIR

LATENCY_WARMUP_PAIRS = mv117.LATENCY_WARMUP_PAIRS
LATENCY_BENCH_PAIRS = mv117.LATENCY_BENCH_PAIRS
LATENCY_BUDGET_MS = mv117.LATENCY_BUDGET_MS
TIMING_SCOPE = mv117.TIMING_SCOPE

LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL  # 1e-12
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER

RD02_MIN_ROC_AUC = 0.85
RD02_MIN_ROC_AUC_CI_LO = 0.80
RD02_MIN_RECAP_SPEC = 0.80
RD02_MIN_TOPICAL_SPEC = 0.80
RD02_PARTIAL_ROC_AUC = 0.70
RD02_PARTIAL_ROC_AUC_CI_LO = 0.60
FAST_VS_SLOW_DELTA_CI_LO_BAR = -0.05
STRATUM_MIN_ROC_AUC = 0.80
STRATUM_MAX_ABS_GAP = 0.10
RD01_ACTIONABLE_FF_PER_DOC_BAR = 5.0

VERIFY_LABELS = mv117.VERIFY_LABELS
FAST_FEATURE_KEYS: tuple[str, ...] = (
    'bge_cosine',
    'factcg_bidir_min',
    'deberta_nli_bidir_min',
    'section_rule',
)
FAST_ARMS: tuple[str, ...] = (
    'bge_cosine',
    'factcg_bidir_min',
    'deberta_nli_bidir_min',
    'fast_rd_ood_oof',
)
SLOW_ARMS: tuple[str, ...] = ('slow_rd02_qwen4', 'slow_rd02_qwen38', 'slow_rd02_2m')
TWO_LAYER_ARMS: tuple[str, ...] = ('two_layer_rd_ood_oof',)
ALL_EVAL_ARMS: tuple[str, ...] = FAST_ARMS + SLOW_ARMS + TWO_LAYER_ARMS

GENERALIZATION_PRIMARY_ARMS: tuple[str, ...] = (
    'deberta_nli_bidir_min',
    'fast_rd_ood_oof',
    'slow_rd02_2m',
    'two_layer_rd_ood_oof',
)
FAST_COMPARISON_ARMS: tuple[str, ...] = (
    'deberta_nli_bidir_min',
    'fast_rd_ood_oof',
)

DISCLAIMER = (
    'Strictly LLM-built/provisional cross-domain public OOD zero-shot generalization of audited '
    'MV-117 RD-01/RD-02 redundancy vs intentional recap across 40 open-license/public-domain '
    'OOD-01 documents (30 stem_arxiv + 10 gutenberg_prose; 100% offline local models per I9, '
    '$0.00 USD cloud spend, D-023, D-034, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-116, '
    'D-118, I9). Zero private corpus reads; locked private test_half is completely untouched. '
    'NOT a G-04 pass, carries zero expert/operator judgment, and decides nothing for MV-33, '
    'MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'OOD-04 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_leases_and_d089_unloads': (
        'Step 2 build-pairs runs under gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python '
        '(local offline BAAI/bge-m3 embedding + CPU pair mining, thread cap 4); generate and verify for '
        'qwen4_35b and qwen38_27b run on RTX 3090s under gq -c llm=<model> using $GQ_MODEL with '
        'placement-safe card-agnostic D-089 conditional unload on exit; score-fast runs under '
        'gq -c "gpu.3090:1 cpu:4" with /work/embed-write-train/venv/bin/python (HF_HUB_OFFLINE=1 '
        'TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO, thread cap 4); evaluate runs under gq -c cpu:4.'
    ),
}

VERDICT_RULES = {
    'ood_rd02_generalization_verdict': {
        'target': 'deberta_nli_bidir_min, fast_rd_ood_oof, slow_rd02_2m, two_layer_rd_ood_oof across all 40 OOD docs',
        'strong_ood_rd02_generalization': (
            'any of {deberta_nli_bidir_min, fast_rd_ood_oof, slow_rd02_2m, two_layer_rd_ood_oof} '
            'clears repetition_roc_auc >= 0.85 AND ci_lo >= 0.80 AND recap_specificity >= 0.80 AND '
            'topical_overlap_specificity >= 0.80'
        ),
        'partial_ood_rd02_signal': (
            'else if any of those arms clears repetition_roc_auc >= 0.70 AND ci_lo > 0.60'
        ),
        'ood_rd02_fails_to_generalize': 'otherwise',
    },
    'ood_fast_vs_slow_verdict': {
        'target': 'best fast arm in {deberta_nli_bidir_min, fast_rd_ood_oof} vs best cross-model slow arm',
        'fast_matches_or_beats_slow_ood': (
            'paired delta_roc_auc.ci_lo >= -0.05 for best fast arm vs best slow arm'
        ),
        'slow_beats_fast_ood': 'otherwise',
    },
    'ood_stem_vs_prose_gap_verdict': {
        'target': 'primary best arm stratified on stem_arxiv (30 docs) vs gutenberg_prose (10 docs)',
        'holds_across_stem_and_prose': (
            'both stem_arxiv and gutenberg_prose repetition_roc_auc >= 0.80 AND abs(stem_auc - prose_auc) <= 0.10'
        ),
        'stem_prose_gap_detected': 'otherwise',
    },
    'ood_rd01_volume_verdict': {
        'target': 'unperturbed non-recap pairs/doc overall at BGE-M3 cos >= 0.85 after normalized section_rule',
        'actionable_ood_volume': '0.0 <= rd01_ff_per_doc_at_085 <= 5.0',
        'high_ood_volume_needs_slow_filter': 'otherwise',
    },
}

# Reused helpers exposed at module level for clean monkeypatching in offline unit tests
normalize_heading_to_section_type = mv117.normalize_heading_to_section_type
_encode_bge_m3_texts = mv117._encode_bge_m3_texts
_score_bidir_and_benchmark_model = mv117._score_bidir_and_benchmark_model
_safe_float = mv117._safe_float


# --- Helpers & Provenance Guards ----------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    mods = (
        Path(__file__),
        Path(rd01.__file__),
        Path(rd02.__file__),
        Path(mv117.__file__),
        Path(mv115.__file__),
        Path(mv107.__file__),
        Path(mv106.__file__),
        Path(mv92.__file__),
        Path(slow.__file__),
        Path(rescue.__file__),
        Path(g05.__file__),
        Path(ood.__file__),
        Path(mtm.__file__),
        Path(preregistration.__file__),
        Path(service_vectors.__file__),
    )
    return {p.name: mtm._sha256_file(p) for p in mods}


def _seeds_dict() -> dict[str, int]:
    return {
        'pair': PAIR_SEED,
        'query_shuffle': QUERY_SHUFFLE_SEED,
        'boot': BOOT_SEED,
    }


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _assert_no_private_path_overlap(
    paths: tuple[Path, ...],
    forbidden_roots: tuple[Path, ...] = DEFAULT_PRIVATE_ROOTS,
) -> None:
    resolved_forbidden = tuple(Path(r).resolve() for r in forbidden_roots)
    for raw_p in paths:
        rp = Path(raw_p).resolve()
        for froot in resolved_forbidden:
            if rp == froot or _is_within(rp, froot) or _is_within(froot, rp):
                raise SystemExit(
                    f'refused (I9): path {rp} overlaps forbidden private root {froot}'
                )


def _assert_public_ood_inputs(
    ood_dir: Path = OOD_DIR,
    *,
    expected_n_docs: int = EXPECTED_N_DOCS,
    forbidden_roots: tuple[Path, ...] = DEFAULT_PRIVATE_ROOTS,
) -> dict[str, Any]:
    """Fail-closed I9 public-only provenance guard (Step 2 only; never called during Step 1 freeze)."""
    ood_resolved = Path(ood_dir).resolve()
    _assert_no_private_path_overlap((ood_resolved,), forbidden_roots=forbidden_roots)

    manifest_path = (ood_resolved / 'manifest.json').resolve()
    sections_path = (ood_resolved / 'sections.jsonl').resolve()
    if not _is_within(manifest_path, ood_resolved):
        raise SystemExit(f'refused (I9): manifest.json resolves outside {ood_resolved}: {manifest_path}')
    if not _is_within(sections_path, ood_resolved):
        raise SystemExit(f'refused (I9): sections.jsonl resolves outside {ood_resolved}: {sections_path}')
    _assert_no_private_path_overlap((manifest_path, sections_path), forbidden_roots=forbidden_roots)

    if not manifest_path.is_file():
        raise SystemExit(f'refused (I9): missing manifest.json at {manifest_path}')
    if not sections_path.is_file():
        raise SystemExit(f'refused (I9): missing sections.jsonl at {sections_path}')

    manifest = mtm._load_json(manifest_path, 'public-ood-eval/manifest.json')
    docs = manifest.get('documents')
    if not isinstance(docs, list) or len(docs) != expected_n_docs:
        n_found = len(docs) if isinstance(docs, list) else None
        raise SystemExit(
            f'refused (I9): manifest.json must declare exactly {expected_n_docs} public documents, found {n_found}'
        )

    expected_sec_sha = manifest.get('sections_sha256')
    actual_sec_sha = mtm._sha256_file(sections_path)
    if not isinstance(expected_sec_sha, str) or expected_sec_sha != actual_sec_sha:
        raise SystemExit(
            f'refused (I9): manifest.json sections_sha256 mismatch '
            f'(expected {expected_sec_sha!r}, got {actual_sec_sha!r})'
        )

    seen_ids: set[str] = set()
    for idx, doc in enumerate(docs):
        if not isinstance(doc, dict):
            raise SystemExit(f'refused (I9): manifest.json documents[{idx}] is not a dict')
        doc_id = doc.get('doc_id')
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise SystemExit(f'refused (I9): manifest.json documents[{idx}] missing doc_id')
        if doc_id in seen_ids:
            raise SystemExit(f'refused (I9): duplicate doc_id {doc_id!r} in manifest.json')
        seen_ids.add(doc_id)

        lic = doc.get('license')
        if not isinstance(lic, str) or lic not in ALLOWED_LICENSES:
            raise SystemExit(
                f'refused (I9): document {doc_id!r} has disallowed license {lic!r}; '
                f'allowed={sorted(ALLOWED_LICENSES)}'
            )
        sd = doc.get('super_domain')
        if sd not in SUPER_DOMAINS:
            raise SystemExit(f'refused (I9): document {doc_id!r} has invalid super_domain {sd!r}')
        dom = doc.get('domain')
        if not isinstance(dom, str) or not dom.strip():
            raise SystemExit(f'refused (I9): document {doc_id!r} missing domain')

    return manifest


def build_d089_unload_command(
    arm: str,
    *,
    model_id: str | None = None,
    out: Path = OUT,
    summary_filename: str | None = None,
) -> str:
    """Return card-agnostic, placement-safe D-089 conditional unload command for OOD-04."""
    cmd = mv117.build_d089_unload_command(
        arm,
        model_id=model_id,
        out=out,
        summary_filename=summary_filename,
    )
    return cmd.replace(f'embed-write {mv117.ROW} ', f'embed-write {ROW} ')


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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-04 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'build_pairs': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 15m -n "embed-write OOD-04 Step 2 build-pairs" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            f'{TRAIN_PYTHON} -m experiments.{GATE} build-pairs '
            f'--out {out}{rec_flag}'
        ),
    }
    for arm in MODEL_ARMS:
        spec = MODEL_ARM_SPECS[arm]
        cmds[f'generate_{arm}'] = (
            f'/work/gpuqueue/bin/gq run -c {spec["claim"]} -e {spec["generate_estimate"]} '
            f'-n "embed-write OOD-04 Step 2 generate {arm}" -- '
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
            f'-n "embed-write OOD-04 Step 2 verify {arm}" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify '
            f'--model-arm {arm} --out {out}{rec_flag}'
        )
        cmds[f'd089_unload_verify_{arm}'] = build_d089_unload_command(
            arm, out=out, summary_filename=f'verify_summary_{arm}.json',
        )
    cmds['score_fast'] = (
        '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 20m -n "embed-write OOD-04 Step 2 score-fast" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
        f'{TRAIN_PYTHON} -m experiments.{GATE} score-fast '
        f'--out {out}{rec_flag}'
    )
    cmds['evaluate'] = (
        '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write OOD-04 evaluate" -- '
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
        f'/work/embed-write/.venv/bin/python -m experiments.{GATE} evaluate '
        f'--out {out}{rec_flag}'
    )
    return cmds


# --- Step 1: verify_inputs, freeze & verify_freeze (STRICT RAW-BYTE HASHING ONLY, ZERO JSON/NPZ/WEIGHT LOADS) -----

def verify_inputs(
    ood_dir: Path = OOD_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    forbidden_roots: tuple[Path, ...] = DEFAULT_PRIVATE_ROOTS,
) -> dict[str, Any]:
    """Verify all 18 pinned upstream files strictly by raw-byte SHA-256 via realpath (0 JSON/NPZ/weight loads)."""
    ood_resolved = Path(ood_dir).resolve()
    _assert_no_private_path_overlap((ood_resolved,), forbidden_roots=forbidden_roots)
    for fname in OOD01_PINNED_FILES:
        fp = (ood_resolved / fname).resolve()
        if not _is_within(fp, ood_resolved):
            raise SystemExit(f'refused (I9): {fname} resolves outside {ood_resolved}: {fp}')
        _assert_no_private_path_overlap((fp,), forbidden_roots=forbidden_roots)

    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('ood01', ood_resolved, OOD01_PINNED_FILES),
        ('bge_m3', Path(bge_dir), BGE_M3_PINNED_FILES),
        ('factcg', Path(factcg_dir), HF_SNAPSHOT_PINNED_FILES),
        ('deberta_nli', Path(nli_dir), HF_SNAPSHOT_PINNED_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = mv115._verify_file_hashes_realpath(
            base_dir, filenames, exp_group, group_name,
        )
    return {'upstream_sha256': upstream_sha256}


def freeze(
    ood_dir: Path = OOD_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict[str, Any]:
    """Step 1 D-034 blind freeze: hashes 18 upstream files as raw bytes ONLY and writes strictly freeze.json."""
    out = Path(out)
    ood._assert_disjoint_output_dir(out)
    for fname in STEP2_ONLY_FILES:
        if (out / fname).exists():
            raise SystemExit(f'refused: Step 2 output already exists at {out / fname}')
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    verified = verify_inputs(
        ood_dir=ood_dir,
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
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g04_pass': True,
        'private_corpus_untouched': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'upstream_json_parsed': False,
        'np_load_called': False,
        'model_weights_loaded': False,
        'gpu_runs': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'provenance_spec': {
            'ood_dir': str(Path(ood_dir)),
            'expected_n_docs': EXPECTED_N_DOCS,
            'super_domains': list(SUPER_DOMAINS),
            'allowed_licenses': sorted(ALLOWED_LICENSES),
            'zero_private_corpus_reads': True,
            'offline_only_i9': True,
        },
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
            'n_folds': N_FOLDS,
            'fold_stratification': 'domain_and_super_domain_doc_level_zero_leakage',
            'bge_m3_local_files_only': True,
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
            'fast_features': list(FAST_FEATURE_KEYS),
            'zero_mv84_role_features': True,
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
            'strata': list(SUPER_DOMAINS),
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
    ood_dir: Path = OOD_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict[str, Any]:
    """Fail-closed verification of OOD-04 Step 1 freeze (raw-byte hashes ONLY, 0 JSON/NPZ/weight reads)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'ood04/freeze.json')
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
    req_groups = {'ood01', 'bge_m3', 'factcg', 'deberta_nli'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        ood_dir=ood_dir,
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


# --- Step 2 Stage 1: Offline BGE-M3 Embedding, RD-01 Sweep & Balanced Pair Mining ---------------------------------

def _assign_stratified_doc_folds(
    docs_meta: list[dict[str, Any]],
    *,
    n_folds: int = N_FOLDS,
    seed: int = PAIR_SEED,
) -> dict[str, int]:
    """Deterministically assign doc-level folds stratified by (super_domain, domain) with zero doc leakage."""
    by_dom: dict[tuple[str, str], list[str]] = {}
    for d in docs_meta:
        key = (str(d['super_domain']), str(d['domain']))
        by_dom.setdefault(key, []).append(str(d['doc_id']))
    rng = random.Random(seed)
    ordered_docs: list[str] = []
    for key in sorted(by_dom):
        dlist = sorted(by_dom[key])
        rng.shuffle(dlist)
        ordered_docs.extend(dlist)
    return {doc_id: idx % n_folds for idx, doc_id in enumerate(ordered_docs)}


def _finalize_sweep_group(sweep_stats: dict[str, dict[str, Any]], n_docs: int) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for tk, st in sweep_stats.items():
        tot = int(st['total_pairs'])
        raw_hits = int(st['raw_recap_hits'])
        norm_hits = int(st['norm_recap_hits'])
        per_doc_tot = np.asarray(st['per_doc_total'], dtype=np.float64)
        per_doc_raw_nr = np.asarray(st['per_doc_raw_non_recap'], dtype=np.float64)
        per_doc_norm_nr = np.asarray(st['per_doc_norm_non_recap'], dtype=np.float64)
        out[tk] = {
            'threshold': float(st['threshold']),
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
    return out


def _empty_sweep_bucket() -> dict[str, dict[str, Any]]:
    return {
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


def _select_torch_device() -> tuple[Any, str, bool, Any, str]:
    try:
        import torch
    except ImportError:
        return None, 'cpu', False, None, 'float32'
    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    use_amp = device_str.startswith('cuda')
    if use_amp and torch.cuda.is_bf16_supported():
        return device, device_str, True, torch.bfloat16, 'bfloat16_autocast'
    if use_amp:
        return device, device_str, True, torch.float16, 'float16_autocast'
    return device, device_str, False, torch.float32, 'float32'


def build_pairs(
    out: Path = OUT,
    ood_dir: Path = OOD_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    expected_n_docs: int = EXPECTED_N_DOCS,
    batch_size: int = SCORE_BATCH_SIZE,
) -> dict[str, Any]:
    """Step 2 Stage 1: embed OOD-01 sentences with offline BAAI/bge-m3, sweep RD-01, and build Class A/B/C manifest."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        ood_dir=ood_dir,
        bge_dir=bge_dir,
        factcg_dir=factcg_dir,
        nli_dir=nli_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    manifest_pub = _assert_public_ood_inputs(ood_dir, expected_n_docs=expected_n_docs)
    docs_meta: list[dict[str, Any]] = manifest_pub['documents']
    doc_info_by_id = {str(d['doc_id']): d for d in docs_meta}
    all_docs = sorted(doc_info_by_id)
    fold_of_doc = _assign_stratified_doc_folds(docs_meta, n_folds=N_FOLDS, seed=PAIR_SEED)

    sec_rows = ood._read_jsonl(Path(ood_dir) / 'sections.jsonl', 'public-ood-eval/sections.jsonl')
    sent_rows: list[dict[str, Any]] = []
    sec_info_by_key: dict[tuple[str, str], dict[str, str]] = {}
    doc_sent_counter: dict[str, int] = {}

    for obj in sec_rows:
        doc = str(obj['doc'])
        if doc not in doc_info_by_id:
            raise SystemExit(f'refused (I9): sections.jsonl doc {doc!r} not in manifest.json')
        sec = str(obj['section'])
        heading = str(obj.get('heading') or '').strip()
        raw_st = str(obj.get('section_type') or heading or sec or 'body').strip() or 'body'
        norm_st = normalize_heading_to_section_type(heading, sec, obj.get('section_type'))
        sec_info_by_key[(doc, sec)] = {
            'heading': heading or sec,
            'raw_section_type': raw_st,
            'norm_section_type': norm_st,
        }
        dmeta = doc_info_by_id[doc]
        for p_idx, para in enumerate(obj.get('paragraphs') or []):
            for in_p_idx, text in enumerate(para.get('frame') or []):
                d_idx = doc_sent_counter.get(doc, 0)
                doc_sent_counter[doc] = d_idx + 1
                g_idx = len(sent_rows)
                sent_id = f'{doc}::{sec}::p{p_idx}::s{in_p_idx}'
                sent_rows.append({
                    'global_idx': g_idx,
                    'sent_id': sent_id,
                    'doc': doc,
                    'domain': str(dmeta['domain']),
                    'super_domain': str(dmeta['super_domain']),
                    'fold': int(fold_of_doc[doc]),
                    'section': sec,
                    'heading': heading or sec,
                    'raw_section_type': raw_st,
                    'norm_section_type': norm_st,
                    'doc_sent_idx': d_idx,
                    'text': str(text),
                })

    if not sent_rows:
        raise SystemExit('refused: sections.jsonl produced zero sentences')

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    device, _dev_str, use_amp, amp_dtype, _prec = _select_torch_device()
    bge_vecs = _encode_bge_m3_texts(
        Path(bge_dir),
        [r['text'] for r in sent_rows],
        batch_size=batch_size,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    bge_vecs_f32 = np.asarray(bge_vecs, dtype=np.float32)
    if bge_vecs_f32.ndim != 2 or bge_vecs_f32.shape[0] != len(sent_rows):
        raise SystemExit(
            f'refused: BGE-M3 embedding shape {bge_vecs_f32.shape} != ({len(sent_rows)}, D)'
        )
    if not np.all(np.isfinite(bge_vecs_f32)):
        raise SystemExit('refused: non-finite BGE-M3 embeddings')

    # Save ood_bge_vectors.npz atomically with embedded sent_ids/doc_ids metadata
    vec_npz_path = out / 'ood_bge_vectors.npz'
    tmp_vec_npz = out / 'ood_bge_vectors.tmp.npz'
    np.savez(
        tmp_vec_npz,
        freeze_sha256=np.asarray(ver['freeze_sha256']),
        sent_ids=np.asarray([r['sent_id'] for r in sent_rows], dtype=str),
        doc_ids=np.asarray([r['doc'] for r in sent_rows], dtype=str),
        vectors=bge_vecs_f32,
    )
    os.replace(tmp_vec_npz, vec_npz_path)

    rows_by_doc: dict[str, list[dict[str, Any]]] = {d: [] for d in all_docs}
    row_by_node_id: dict[str, dict[str, Any]] = {}
    for r in sent_rows:
        r['bge_vec'] = bge_vecs_f32[r['global_idx']]
        node_id = r['sent_id']
        r['node_id'] = node_id
        rows_by_doc[r['doc']].append(r)
        row_by_node_id[node_id] = r

    min_thr = min(RD01_THRESHOLDS)
    sweep_overall = _empty_sweep_bucket()
    sweep_strata: dict[str, dict[str, dict[str, Any]]] = {
        sd: _empty_sweep_bucket() for sd in SUPER_DOMAINS
    }
    docs_per_stratum: dict[str, int] = {sd: 0 for sd in SUPER_DOMAINS}

    rng = random.Random(PAIR_SEED)
    items: list[dict[str, Any]] = []
    item_seq = 0

    for doc in all_docs:
        doc_rows = rows_by_doc[doc]
        if not doc_rows:
            continue
        fold = int(fold_of_doc[doc])
        dmeta = doc_info_by_id[doc]
        domain = str(dmeta['domain'])
        super_domain = str(dmeta['super_domain'])
        docs_per_stratum[super_domain] += 1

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
            for bucket in (sweep_overall[tk], sweep_strata[super_domain][tk]):
                bucket['total_pairs'] += n_tot
                bucket['raw_recap_hits'] += raw_hits
                bucket['raw_non_recap_pairs'] += (n_tot - raw_hits)
                bucket['norm_recap_hits'] += norm_hits
                bucket['norm_non_recap_pairs'] += (n_tot - norm_hits)
                bucket['per_doc_total'].append(n_tot)
                bucket['per_doc_raw_non_recap'].append(n_tot - raw_hits)
                bucket['per_doc_norm_non_recap'].append(n_tot - norm_hits)

        sec_list_ordered: list[str] = []
        seen_s: set[str] = set()
        for r in doc_rows:
            if r['section'] not in seen_s:
                seen_s.add(r['section'])
                sec_list_ordered.append(r['section'])
        body_sections = [
            s for s in sec_list_ordered
            if not rd02.is_recap_section_pair(sec_info_by_key[(doc, s)]['norm_section_type'], 'body')
        ]

        # Class A: planted_repetition (label=1), up to MAX_CLASS_A_PER_DOC per doc
        if len(body_sections) >= 2:
            eligible_a = [
                r for r in doc_rows
                if r['section'] in body_sections
                and MIN_WORD_COUNT <= mv117._word_stats(r['text'])[0] <= MAX_WORD_COUNT
                and mv117._word_stats(r['text'])[1] <= MAX_DIGIT_TOKEN_SHARE
            ]
            if len(eligible_a) < MAX_CLASS_A_PER_DOC:
                seen_e = {r['global_idx'] for r in eligible_a}
                for r in doc_rows:
                    if (
                        r['section'] in body_sections
                        and r['global_idx'] not in seen_e
                        and mv117._word_stats(r['text'])[0] >= 6
                    ):
                        eligible_a.append(r)
            rng.shuffle(eligible_a)
            chosen_a = eligible_a[:MAX_CLASS_A_PER_DOC]
            for idx_a, r in enumerate(chosen_a):
                alt_secs = [s for s in body_sections if s != r['section']]
                target_sec = alt_secs[idx_a % len(alt_secs)]
                t_info = sec_info_by_key[(doc, target_sec)]
                item_seq += 1
                items.append({
                    'item_id': f'ood04_A_{item_seq:04d}',
                    'true_class': 'planted_repetition',
                    'label': 1,
                    'doc': doc,
                    'domain': domain,
                    'super_domain': super_domain,
                    'fold': fold,
                    'first_sent_idx': int(r['global_idx']),
                    'second_sent_idx': None,
                    'first_sent_id': r['sent_id'],
                    'second_sent_id': None,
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
                    'section_rule_raw': bool(
                        rd02.is_recap_section_pair(r['raw_section_type'], t_info['raw_section_type'])
                    ),
                    'section_rule_norm': bool(
                        rd02.is_recap_section_pair(r['norm_section_type'], t_info['norm_section_type'])
                    ),
                })

        all_cross_pairs = rd01.redundant_pairs(units, threshold=0.50)

        # Class B: intentional_recap (label=0), up to MAX_CLASS_B_PER_DOC per doc
        recap_candidates = []
        for p in all_cross_pairs:
            r1 = row_by_node_id[p.first]
            r2 = row_by_node_id[p.second]
            if rd02.is_recap_section_pair(r1['norm_section_type'], r2['norm_section_type']):
                recap_candidates.append((p, r1, r2))
        used_b_nodes: set[str] = set()
        chosen_b: list[tuple[Any, dict[str, Any], dict[str, Any]]] = []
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
            item_seq += 1
            items.append({
                'item_id': f'ood04_B_{item_seq:04d}',
                'true_class': 'intentional_recap',
                'label': 0,
                'doc': doc,
                'domain': domain,
                'super_domain': super_domain,
                'fold': fold,
                'first_sent_idx': int(r1['global_idx']),
                'second_sent_idx': int(r2['global_idx']),
                'first_sent_id': r1['sent_id'],
                'second_sent_id': r2['sent_id'],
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
                'section_rule_raw': bool(
                    rd02.is_recap_section_pair(r1['raw_section_type'], r2['raw_section_type'])
                ),
                'section_rule_norm': bool(
                    rd02.is_recap_section_pair(r1['norm_section_type'], r2['norm_section_type'])
                ),
            })

        # Class C: topical_overlap (label=0), up to MAX_CLASS_C_PER_DOC per doc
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
            item_seq += 1
            items.append({
                'item_id': f'ood04_C_{item_seq:04d}',
                'true_class': 'topical_overlap',
                'label': 0,
                'doc': doc,
                'domain': domain,
                'super_domain': super_domain,
                'fold': fold,
                'first_sent_idx': int(r1['global_idx']),
                'second_sent_idx': int(r2['global_idx']),
                'first_sent_id': r1['sent_id'],
                'second_sent_id': r2['sent_id'],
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
                'section_rule_raw': bool(
                    rd02.is_recap_section_pair(r1['raw_section_type'], r2['raw_section_type'])
                ),
                'section_rule_norm': bool(
                    rd02.is_recap_section_pair(r1['norm_section_type'], r2['norm_section_type'])
                ),
            })

    n_docs = len(all_docs)
    thresholds_overall = _finalize_sweep_group(sweep_overall, n_docs)
    strata_sweep = {
        sd: {
            'n_docs': docs_per_stratum[sd],
            'rd01_ff_per_doc_at_085': _finalize_sweep_group(
                sweep_strata[sd], docs_per_stratum[sd],
            )[f'{RD01_PRIMARY_THRESHOLD:.2f}']['norm_non_recap_per_doc_mean'],
            'thresholds': _finalize_sweep_group(sweep_strata[sd], docs_per_stratum[sd]),
        }
        for sd in SUPER_DOMAINS
    }

    rd01_sweep = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'n_docs': n_docs,
        'primary_threshold': f'{RD01_PRIMARY_THRESHOLD:.2f}',
        'rd01_ff_per_doc_at_085': thresholds_overall[f'{RD01_PRIMARY_THRESHOLD:.2f}']['norm_non_recap_per_doc_mean'],
        'thresholds': thresholds_overall,
        'strata': strata_sweep,
    }
    ood._atomic_json(out / 'rd01_sweep.json', rd01_sweep)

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
        'super_domain_of_doc': {d: str(doc_info_by_id[d]['super_domain']) for d in all_docs},
        'domain_of_doc': {d: str(doc_info_by_id[d]['domain']) for d in all_docs},
        'fold_of_doc': fold_of_doc,
        'n_sentences': len(sent_rows),
        'ood_bge_vectors_sha256': mtm._sha256_file(vec_npz_path),
        'class_counts': class_counts,
        'n_items': len(items),
        'query_order': query_order,
        'items': items,
    }
    ood._atomic_json(out / 'pairs_manifest.json', manifest)

    return {
        'ok': True,
        'n_docs': n_docs,
        'n_sentences': len(sent_rows),
        'n_items': len(items),
        'class_counts': class_counts,
        'rd01_sweep': rd01_sweep,
    }


# --- Step 2 Stages 2 & 3: Local LLM generate & strictly cross-model verify ---------------------------------------

def generate(
    model_arm: str,
    out: Path = OUT,
    ood_dir: Path = OOD_DIR,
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
) -> dict[str, Any]:
    """Step 2 Stage 2: Generate semantic-preserving paraphrases for Class A via local RTX 3090 LLM."""
    out = Path(out)
    ver = verify_freeze(
        out=out, ood_dir=ood_dir, bge_dir=bge_dir,
        factcg_dir=factcg_dir, nli_dir=nli_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    resolved_url, api_key, resolved_model, lease_id, arm_max_tokens = mv117._resolve_arm_gateway(
        model_arm, base_url, model, allow_loopback_test,
    )

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'ood04/pairs_manifest.json')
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
    existing = mv117._load_latest_journal(journal_path)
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
        usr_p = mv117.GENERATE_USER_TEMPLATE.format(
            source_heading=it['first_heading'],
            target_heading=it['second_heading'],
            source_text=it['first_text'],
        )
        prompt_chars = slow._assert_prompt_within_cap(mv117.GENERATE_SYSTEM_PROMPT, usr_p, cap=PROMPT_MAX_CHARS)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                mv117.GENERATE_SYSTEM_PROMPT,
                usr_p,
                json_schema=mv117.GENERATE_JSON_SCHEMA,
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
            par = mv117.validate_generate_schema(obj)
            if par is not None:
                pval = mv117.validate_paraphrase(it['first_text'], par)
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

    smoke_ok = True
    for sm in mv117._synthetic_generate_smoke_items():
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

    final_rows = mv117._load_latest_journal(journal_path)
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
    ood_dir: Path = OOD_DIR,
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
) -> dict[str, Any]:
    """Step 2 Stage 3: Strictly cross-model slow RD-02 verification (zero self-judging)."""
    out = Path(out)
    ver = verify_freeze(
        out=out, ood_dir=ood_dir, bge_dir=bge_dir,
        factcg_dir=factcg_dir, nli_dir=nli_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    resolved_url, api_key, resolved_model, lease_id, arm_max_tokens = mv117._resolve_arm_gateway(
        model_arm, base_url, model, allow_loopback_test,
    )

    partner_gen_arm = CROSS_MODEL_PARTNER[model_arm]
    if partner_gen_arm == model_arm:
        raise SystemExit('refused: self-judging detected (partner_gen_arm == model_arm)')

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'ood04/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    partner_journal = out / f'generated_{partner_gen_arm}.jsonl'
    if not partner_journal.is_file():
        raise SystemExit(
            f'refused: partner generator journal {partner_journal.name} missing '
            f'(strict cross-model verify requires {partner_gen_arm} paraphrases for {model_arm})'
        )
    partner_gen_rows = mv117._load_latest_journal(partner_journal)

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
    existing = mv117._load_latest_journal(journal_path)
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
        usr_p = mv117.VERIFY_USER_TEMPLATE.format(
            first_heading=it['first_heading'],
            first_section_type=it['first_section_type_norm'],
            first_text=it['first_text'],
            second_heading=it['second_heading'],
            second_section_type=it['second_section_type_norm'],
            second_text=it['second_text'],
        )
        prompt_chars = slow._assert_prompt_within_cap(mv117.VERIFY_SYSTEM_PROMPT, usr_p, cap=PROMPT_MAX_CHARS)
        last_err: str | None = None
        last_finish: str | None = None
        last_latency = 0.0
        used_fallback = False
        repaired_any = False

        for attempt in range(1, MAX_ATTEMPTS + 1):
            counters['requests_sent'] += 1
            resp, err, fb = client.chat_json(
                resolved_model,
                mv117.VERIFY_SYSTEM_PROMPT,
                usr_p,
                json_schema=mv117.VERIFY_JSON_SCHEMA,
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
            parsed = mv117.validate_verify_schema(obj)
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

    smoke_ok = True
    for sm in mv117._synthetic_verify_smoke_items():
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

    final_rows = mv117._load_latest_journal(journal_path)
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


# --- Step 2 Stage 4: Zero-Shot Fast Bidirectional NLI / FactCG / BGE-M3 Scoring -----------------------------------

def score_fast(
    out: Path = OUT,
    ood_dir: Path = OOD_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    batch_size: int = SCORE_BATCH_SIZE,
) -> dict[str, Any]:
    """Step 2 Stage 4: Score all pairs with zero-shot FactCG, DeBERTa-NLI, BGE-M3 & section_rule (zero MV-84)."""
    out = Path(out)
    ver = verify_freeze(
        out=out, ood_dir=ood_dir, bge_dir=bge_dir,
        factcg_dir=factcg_dir, nli_dir=nli_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'ood04/pairs_manifest.json')
    if manifest.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: pairs_manifest.json freeze_sha256 mismatch')

    gen_rows_by_arm: dict[str, dict[str, dict]] = {}
    for arm in MODEL_ARMS:
        jp = out / f'generated_{arm}.jsonl'
        if not jp.is_file():
            raise SystemExit(f'refused: missing generator journal {jp.name} before score-fast')
        gen_rows_by_arm[arm] = mv117._load_latest_journal(jp)

    with np.load(out / 'ood_bge_vectors.npz', allow_pickle=False) as vnpz:
        if str(vnpz['freeze_sha256']) != ver['freeze_sha256']:
            raise SystemExit('refused: ood_bge_vectors.npz freeze_sha256 mismatch')
        bge_mat = np.asarray(vnpz['vectors'], dtype=np.float64)
        bge_sent_ids = [str(s) for s in vnpz['sent_ids']]
        bge_doc_ids = [str(d) for d in vnpz['doc_ids']]

    pair_keys: list[str] = []
    pair_ids: list[str] = []
    doc_ids: list[str] = []
    pair_texts: list[tuple[str, str]] = []
    pair_meta: list[dict[str, Any]] = []
    class_a_paraphrase_idxs: list[int] = []
    class_a_paraphrase_texts: list[str] = []

    for it in manifest['items']:
        f_idx = int(it['first_sent_idx'])
        if bge_sent_ids[f_idx] != it['first_sent_id'] or bge_doc_ids[f_idx] != it['doc']:
            raise SystemExit(
                f'refused: ood_bge_vectors.npz metadata mismatch for {it["item_id"]}'
            )
        if it['true_class'] == 'planted_repetition':
            for arm in MODEL_ARMS:
                g_row = gen_rows_by_arm[arm].get(it['item_id'])
                if not g_row or g_row.get('status') != 'ok' or not g_row.get('valid'):
                    continue
                idx = len(pair_keys)
                par_text = str(g_row['paraphrase'])
                pair_keys.append(f"{it['item_id']}::{arm}")
                pair_ids.append(str(it['item_id']))
                doc_ids.append(str(it['doc']))
                pair_texts.append((str(it['first_text']), par_text))
                pair_meta.append({
                    'item_id': it['item_id'],
                    'doc': it['doc'],
                    'generator_arm': arm,
                    'first_sent_idx': f_idx,
                    'bge_cosine': None,
                    'section_rule': 1.0 if it['section_rule_norm'] else 0.0,
                })
                class_a_paraphrase_idxs.append(idx)
                class_a_paraphrase_texts.append(par_text)
        else:
            pair_keys.append(f"{it['item_id']}::natural")
            pair_ids.append(str(it['item_id']))
            doc_ids.append(str(it['doc']))
            pair_texts.append((str(it['first_text']), str(it['second_text'])))
            pair_meta.append({
                'item_id': it['item_id'],
                'doc': it['doc'],
                'generator_arm': 'natural',
                'first_sent_idx': f_idx,
                'bge_cosine': float(it['bge_cosine']),
                'section_rule': 1.0 if it['section_rule_norm'] else 0.0,
            })

    if not pair_keys:
        raise SystemExit('refused: no pairs available to score in score-fast')

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    device, device_str, use_amp, amp_dtype, precision = _select_torch_device()
    card_name = None
    if device is not None and device_str == 'cuda':
        import torch
        card_name = torch.cuda.get_device_name(device)

    t0 = time.perf_counter()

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
            src_vec = bge_mat[int(pair_meta[p_idx]['first_sent_idx'])]
            bge_cos_arr[p_idx] = mv117._vec_cosine(src_vec, par_vecs[j])

    sec_rule_arr = np.asarray([pm['section_rule'] for pm in pair_meta], dtype=np.float64)

    npz_path = out / 'fast_scores.npz'
    tmp_npz = out / 'fast_scores.tmp.npz'
    np.savez(
        tmp_npz,
        freeze_sha256=np.asarray(ver['freeze_sha256']),
        pair_keys=np.asarray(pair_keys, dtype=str),
        pair_ids=np.asarray(pair_ids, dtype=str),
        doc_ids=np.asarray(doc_ids, dtype=str),
        bge_cosine=bge_cos_arr,
        factcg_fwd=fcg_fwd,
        factcg_bwd=fcg_bwd,
        factcg_bidir_min=fcg_bidir_min,
        factcg_bidir_mean=fcg_bidir_mean,
        deberta_nli_fwd=nli_diff_fwd,
        deberta_nli_bwd=nli_diff_bwd,
        deberta_nli_bidir_min=nli_bidir_min,
        deberta_nli_bidir_mean=nli_bidir_mean,
        section_rule=sec_rule_arr,
    )
    os.replace(tmp_npz, npz_path)
    npz_sha = mtm._sha256_file(npz_path)

    latency_payload = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'device': device_str,
        'card': card_name,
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

def evaluate_verdicts(
    *,
    arms: dict[str, Any],
    strata: dict[str, Any],
    paired_deltas: dict[str, Any],
    rd01_ff_per_doc_at_085: Any,
) -> dict[str, str]:
    """Exhaustive 4-axis pre-registered verdict function (strictly fail-closed on None/NaN/inf/bool)."""
    # 1. ood_rd02_generalization_verdict
    clears_strong = False
    clears_partial = False
    primary_best_arm: str | None = None
    primary_best_roc: float = -1.0

    if isinstance(arms, dict):
        for arm_name in GENERALIZATION_PRIMARY_ARMS:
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
            if roc_pt is not None and roc_pt > primary_best_roc:
                primary_best_roc = roc_pt
                primary_best_arm = arm_name
            if (
                roc_pt is not None and roc_lo is not None
                and rec_pt is not None and top_pt is not None
                and roc_pt >= RD02_MIN_ROC_AUC
                and roc_lo >= RD02_MIN_ROC_AUC_CI_LO
                and rec_pt >= RD02_MIN_RECAP_SPEC
                and top_pt >= RD02_MIN_TOPICAL_SPEC
            ):
                clears_strong = True
            if (
                roc_pt is not None and roc_lo is not None
                and roc_pt >= RD02_PARTIAL_ROC_AUC
                and roc_lo > RD02_PARTIAL_ROC_AUC_CI_LO
            ):
                clears_partial = True

    if clears_strong:
        v_gen = 'strong_ood_rd02_generalization'
    elif clears_partial:
        v_gen = 'partial_ood_rd02_signal'
    else:
        v_gen = 'ood_rd02_fails_to_generalize'

    # 2. ood_fast_vs_slow_verdict (best fast arm in {deberta_nli_bidir_min, fast_rd_ood_oof} vs best slow arm)
    best_fast_arm: str | None = None
    best_fast_roc: float = -1.0
    best_slow_arm: str | None = None
    best_slow_roc: float = -1.0
    if isinstance(arms, dict):
        for f_arm in FAST_COMPARISON_ARMS:
            a = arms.get(f_arm)
            roc_d = a.get('repetition_roc_auc') if isinstance(a, dict) else None
            roc_pt = _safe_float(roc_d.get('point')) if isinstance(roc_d, dict) else None
            if roc_pt is not None and roc_pt > best_fast_roc:
                best_fast_roc = roc_pt
                best_fast_arm = f_arm
        for s_arm in SLOW_ARMS:
            a = arms.get(s_arm)
            roc_d = a.get('repetition_roc_auc') if isinstance(a, dict) else None
            roc_pt = _safe_float(roc_d.get('point')) if isinstance(roc_d, dict) else None
            if roc_pt is not None and roc_pt > best_slow_roc:
                best_slow_roc = roc_pt
                best_slow_arm = s_arm

    v_fast_vs_slow = 'slow_beats_fast_ood'
    if best_fast_arm is not None and best_slow_arm is not None and isinstance(paired_deltas, dict):
        d_entry = paired_deltas.get(f'{best_fast_arm}_vs_{best_slow_arm}')
        if isinstance(d_entry, dict):
            d_roc = d_entry.get('delta_roc_auc')
            d_lo = _safe_float(d_roc.get('ci_lo')) if isinstance(d_roc, dict) else None
            if d_lo is not None and d_lo >= FAST_VS_SLOW_DELTA_CI_LO_BAR:
                v_fast_vs_slow = 'fast_matches_or_beats_slow_ood'

    # 3. ood_stem_vs_prose_gap_verdict (on primary best arm)
    v_gap = 'stem_prose_gap_detected'
    if primary_best_arm is not None and isinstance(strata, dict):
        stem_arms = strata.get('stem_arxiv')
        prose_arms = strata.get('gutenberg_prose')
        if isinstance(stem_arms, dict) and isinstance(prose_arms, dict):
            s_entry = stem_arms.get(primary_best_arm)
            p_entry = prose_arms.get(primary_best_arm)
            s_roc_d = s_entry.get('repetition_roc_auc') if isinstance(s_entry, dict) else None
            p_roc_d = p_entry.get('repetition_roc_auc') if isinstance(p_entry, dict) else None
            s_auc = _safe_float(s_roc_d.get('point')) if isinstance(s_roc_d, dict) else None
            p_auc = _safe_float(p_roc_d.get('point')) if isinstance(p_roc_d, dict) else None
            if (
                s_auc is not None and p_auc is not None
                and s_auc >= STRATUM_MIN_ROC_AUC
                and p_auc >= STRATUM_MIN_ROC_AUC
                and abs(s_auc - p_auc) <= STRATUM_MAX_ABS_GAP
            ):
                v_gap = 'holds_across_stem_and_prose'

    # 4. ood_rd01_volume_verdict
    ff_085 = _safe_float(rd01_ff_per_doc_at_085)
    if ff_085 is not None and 0.0 <= ff_085 <= RD01_ACTIONABLE_FF_PER_DOC_BAR:
        v_vol = 'actionable_ood_volume'
    else:
        v_vol = 'high_ood_volume_needs_slow_filter'

    return {
        'ood_rd02_generalization_verdict': v_gen,
        'ood_fast_vs_slow_verdict': v_fast_vs_slow,
        'ood_stem_vs_prose_gap_verdict': v_gap,
        'ood_rd01_volume_verdict': v_vol,
    }


def evaluate(
    out: Path = OUT,
    ood_dir: Path = OOD_DIR,
    bge_dir: Path = BGE_M3_DIR,
    factcg_dir: Path = FACTCG_MODEL_DIR,
    nli_dir: Path = NLI_MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict[str, Any]:
    """Step 2 Stage 5: 5-fold doc-held-out evaluation overall and stratified by stem_arxiv vs gutenberg_prose."""
    out = Path(out)
    ver = verify_freeze(
        out=out, ood_dir=ood_dir, bge_dir=bge_dir,
        factcg_dir=factcg_dir, nli_dir=nli_dir,
        record_path=record_path, expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    manifest = mtm._load_json(out / 'pairs_manifest.json', 'ood04/pairs_manifest.json')
    rd01_sweep = mtm._load_json(out / 'rd01_sweep.json', 'ood04/rd01_sweep.json')
    latency_info = mtm._load_json(out / 'latency_benchmark.json', 'ood04/latency_benchmark.json')
    for tag, obj in (('pairs_manifest', manifest), ('rd01_sweep', rd01_sweep), ('latency_benchmark', latency_info)):
        if obj.get('freeze_sha256') != ver['freeze_sha256']:
            raise SystemExit(f'refused: {tag}.json freeze_sha256 mismatch')

    ver_q4 = mv117._load_latest_journal(out / 'verify_qwen4_35b.jsonl')
    ver_q38 = mv117._load_latest_journal(out / 'verify_qwen38_27b.jsonl')

    items_by_id = {it['item_id']: it for it in manifest['items']}
    with np.load(out / 'fast_scores.npz', allow_pickle=False) as fnpz:
        if str(fnpz['freeze_sha256']) != ver['freeze_sha256']:
            raise SystemExit('refused: fast_scores.npz freeze_sha256 mismatch')
        f_keys = [str(k) for k in fnpz['pair_keys']]
        f_pair_ids = [str(x) for x in fnpz['pair_ids']]
        f_doc_ids = [str(x) for x in fnpz['doc_ids']]
        if not (len(f_keys) == len(f_pair_ids) == len(f_doc_ids)):
            raise SystemExit('refused: fast_scores.npz metadata length mismatch')
        fast_by_key: dict[str, dict[str, float]] = {}
        for i, k in enumerate(f_keys):
            pid = f_pair_ids[i]
            did = f_doc_ids[i]
            it_m = items_by_id.get(pid)
            if it_m is None or it_m['doc'] != did:
                raise SystemExit(
                    f'refused: fast_scores.npz metadata mismatch at index {i} '
                    f'(pair_id={pid!r}, doc_id={did!r})'
                )
            fast_by_key[k] = {
                'bge_cosine': float(fnpz['bge_cosine'][i]),
                'factcg_bidir_min': float(fnpz['factcg_bidir_min'][i]),
                'deberta_nli_bidir_min': float(fnpz['deberta_nli_bidir_min'][i]),
                'section_rule': float(fnpz['section_rule'][i]),
            }

    all_docs: list[str] = list(manifest['all_docs'])
    sd_of_doc: dict[str, str] = dict(manifest['super_domain_of_doc'])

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
                'super_domain': it['super_domain'],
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
        sdoms = [r['super_domain'] for r in rows]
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
            'super_domains': sdoms,
            'classes': classes,
            'X_fast': X_fast,
            'X_two': X_two,
            'slow_s': slow_s,
            'slow_p': slow_p,
        }

    arr_pool = _to_arrays(pooled_rows)
    arr_q4 = _to_arrays(rows_q4)
    arr_q38 = _to_arrays(rows_q38)

    # Precompute OOF scores & predictions once on full 5-fold doc-held-out dataset
    pool_arm_sp: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for col_idx, arm_name in (
        (0, 'bge_cosine'),
        (1, 'factcg_bidir_min'),
        (2, 'deberta_nli_bidir_min'),
    ):
        sc = arr_pool['X_fast'][:, col_idx]
        pr = mv117._oof_scalar_preds(sc, arr_pool['y'], arr_pool['folds'])
        pool_arm_sp[arm_name] = (sc, pr)

    pool_arm_sp['fast_rd_ood_oof'] = mv117._oof_logreg_and_preds(
        arr_pool['X_fast'], arr_pool['y'], arr_pool['folds'],
    )
    pool_arm_sp['slow_rd02_2m'] = (arr_pool['slow_s'], arr_pool['slow_p'])
    pool_arm_sp['two_layer_rd_ood_oof'] = mv117._oof_logreg_and_preds(
        arr_pool['X_two'], arr_pool['y'], arr_pool['folds'],
    )

    def _eval_subset(
        target_docs: list[str],
        *,
        stratum_filter: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, list[float | None]]]:
        def _mask(arr: dict[str, Any]) -> np.ndarray:
            if stratum_filter is None:
                return np.ones(len(arr['y']), dtype=bool)
            return np.asarray([s == stratum_filter for s in arr['super_domains']], dtype=bool)

        m_pool = _mask(arr_pool)
        m_q4 = _mask(arr_q4)
        m_q38 = _mask(arr_q38)

        boot_p = mv117._make_doc_bootstrap_weights(
            [d for d, keep in zip(arr_pool['docs'], m_pool) if keep],
            target_docs, bootstrap_draws, BOOT_SEED,
        )
        boot_4 = mv117._make_doc_bootstrap_weights(
            [d for d, keep in zip(arr_q4['docs'], m_q4) if keep],
            target_docs, bootstrap_draws, BOOT_SEED,
        )
        boot_38 = mv117._make_doc_bootstrap_weights(
            [d for d, keep in zip(arr_q38['docs'], m_q38) if keep],
            target_docs, bootstrap_draws, BOOT_SEED,
        )

        cls_pool = [c for c, keep in zip(arr_pool['classes'], m_pool) if keep]
        cls_q4 = [c for c, keep in zip(arr_q4['classes'], m_q4) if keep]
        cls_q38 = [c for c, keep in zip(arr_q38['classes'], m_q38) if keep]

        arms_res: dict[str, Any] = {}
        r_draws: dict[str, list[float | None]] = {}

        for arm_name in (
            'bge_cosine',
            'factcg_bidir_min',
            'deberta_nli_bidir_min',
            'fast_rd_ood_oof',
        ):
            sc, pr = pool_arm_sp[arm_name]
            arms_res[arm_name], r_draws[arm_name] = mv117._eval_arm_with_bootstrap(
                sc[m_pool], pr[m_pool], arr_pool['y'][m_pool], cls_pool, boot_p,
            )

        arms_res['slow_rd02_qwen4'], r_draws['slow_rd02_qwen4'] = mv117._eval_arm_with_bootstrap(
            arr_q4['slow_s'][m_q4], arr_q4['slow_p'][m_q4], arr_q4['y'][m_q4], cls_q4, boot_4,
        )
        arms_res['slow_rd02_qwen38'], r_draws['slow_rd02_qwen38'] = mv117._eval_arm_with_bootstrap(
            arr_q38['slow_s'][m_q38], arr_q38['slow_p'][m_q38], arr_q38['y'][m_q38], cls_q38, boot_38,
        )
        sc_2m, pr_2m = pool_arm_sp['slow_rd02_2m']
        arms_res['slow_rd02_2m'], r_draws['slow_rd02_2m'] = mv117._eval_arm_with_bootstrap(
            sc_2m[m_pool], pr_2m[m_pool], arr_pool['y'][m_pool], cls_pool, boot_p,
        )
        sc_two, pr_two = pool_arm_sp['two_layer_rd_ood_oof']
        arms_res['two_layer_rd_ood_oof'], r_draws['two_layer_rd_ood_oof'] = mv117._eval_arm_with_bootstrap(
            sc_two[m_pool], pr_two[m_pool], arr_pool['y'][m_pool], cls_pool, boot_p,
        )
        return arms_res, r_draws

    arms_overall, roc_draws_overall = _eval_subset(all_docs, stratum_filter=None)

    strata_out: dict[str, Any] = {}
    for sd in SUPER_DOMAINS:
        sd_docs = [d for d in all_docs if sd_of_doc.get(d) == sd]
        sd_arms, _ = _eval_subset(sd_docs, stratum_filter=sd)
        strata_out[sd] = sd_arms

    # Paired bootstrap delta_roc_auc for both fast comparison arms vs each slow arm
    paired_deltas: dict[str, Any] = {}
    for f_arm in FAST_COMPARISON_ARMS:
        for s_arm in SLOW_ARMS:
            pt_f = arms_overall[f_arm]['repetition_roc_auc']['point']
            pt_s = arms_overall[s_arm]['repetition_roc_auc']['point']
            pt_diff = (pt_f - pt_s) if (pt_f is not None and pt_s is not None) else None
            d_list = [
                (a - b) if (a is not None and b is not None) else None
                for a, b in zip(roc_draws_overall[f_arm], roc_draws_overall[s_arm])
            ]
            paired_deltas[f'{f_arm}_vs_{s_arm}'] = {
                'delta_roc_auc': mv117._ci_summary(pt_diff, d_list),
            }

    rd01_ff_085 = rd01_sweep.get('rd01_ff_per_doc_at_085')
    verdicts = evaluate_verdicts(
        arms=arms_overall,
        strata=strata_out,
        paired_deltas=paired_deltas,
        rd01_ff_per_doc_at_085=rd01_ff_085,
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g04_pass': True,
        'private_corpus_untouched': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': ver['freeze_sha256'],
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'n_docs': len(all_docs),
        'n_docs_by_stratum': {
            sd: sum(1 for d in all_docs if sd_of_doc.get(d) == sd) for sd in SUPER_DOMAINS
        },
        'n_eval_rows': {
            'qwen4_judging_qwen38': len(rows_q4),
            'qwen38_judging_qwen4': len(rows_q38),
            'pooled_cross_model': len(pooled_rows),
        },
        'rd01_ff_per_doc': {
            'at_085_norm_non_recap': rd01_ff_085,
            'sweep': rd01_sweep['thresholds'],
            'strata': rd01_sweep.get('strata', {}),
        },
        'latency_benchmark': latency_info,
        'arms': arms_overall,
        'strata': strata_out,
        'paired_deltas': paired_deltas,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='OOD-04 (D-118) Cross-Domain Public OOD Zero-Shot Generalization of MV-117 RD-01/RD-02',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--ood-dir', type=Path, default=OOD_DIR)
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
    p_bp.add_argument('--batch-size', type=int, default=SCORE_BATCH_SIZE)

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
        'ood_dir': args.ood_dir,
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
        res = build_pairs(**common, batch_size=args.batch_size)
        print(json.dumps(res, indent=2))
    elif args.cmd == 'generate':
        res = generate(
            args.model_arm,
            **common,
            base_url=args.base_url,
            model=args.model,
            allow_loopback_test=args.allow_loopback_test,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == 'verify':
        res = verify(
            args.model_arm,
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
        print(json.dumps(res, indent=2))
    else:
        raise SystemExit(f'unknown command: {args.cmd}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
