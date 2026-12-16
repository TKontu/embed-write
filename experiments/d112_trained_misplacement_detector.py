"""MV-97: D-112 Self-Supervised Trained Cross-Paragraph Misplacement Detector (ModernBERT-base 149M).

Tests whether a fast-layer ``ModernBERT-base`` (149M) cross-paragraph coherence/misplacement detector —
trained strictly on synthetic planted cross-paragraph swaps generated ONLY from ``fold != k`` training
documents (zero human labels, zero document leakage, 100% offline I9, $0.00 USD) — and its strictly
OOF 2-feature L2-logistic combination with ``bge_centred_loo`` (``hybrid_trained_bge_oof``) operationally
rescue G-05 placement (``precision_at_r50 >= 0.70``, ``recall_at_r50 >= 0.50``,
``unperturbed_ff_per_doc_at_r50 <= 1.0``, ``recall_at_1ff``) on MV-91/MV-93/MV-94's exact 5,208-item
denominator (246 planted positives + 4,962 unperturbed negatives across 246 multi-paragraph sections /
24 docs / 5 verbatim folds; ``fast_bge_centred_loo`` parity-checked ``<= 1e-12`` vs mv91/mv94, plus
paired delta vs MV-94's ``slow_gemma_score``, private ``test_half`` completely untouched).

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115,
I9) — NOT a G-05 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment,
and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 17 pinned
upstream artifacts as raw bytes. They NEVER parse any upstream JSON/JSONL, NEVER call ``numpy.load``,
NEVER load model weights, NEVER read real corpus text, labels, predictions, vectors, or metrics, and
run 0 GPU fits ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv97-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_trained_misplacement_detector freeze --out /work/embed-write/output/moves/mv97-r313
    python -m experiments.d112_trained_misplacement_detector verify-freeze --out /work/embed-write/output/moves/mv97-r313
    python -m experiments.d112_trained_misplacement_detector fit --out /work/embed-write/output/moves/mv97-r313
    python -m experiments.d112_trained_misplacement_detector evaluate --out /work/embed-write/output/moves/mv97-r313
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_placement_discovery as pd
from experiments import d112_two_layer_slow_verifier as tv
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-97'
GATE = 'd112_trained_misplacement_detector'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-trained-misplacement-detector-v1'

MV84_DIR = rescue.MV84_DIR
MV91_RESULTS_PATH = rescue.MV91_RESULTS_PATH
MV94_DIR = tv.OUT
UNITS_PATH = rescue.UNITS_PATH
VECTORS_DIR = rescue.VECTORS_DIR
MODEL_DIR = Path('/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8')
TRAIN_PYTHON = Path('/work/embed-write-train/venv/bin/python')
OUT = Path('/work/embed-write/output/moves/mv97-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = ('oof_predictions.npz', 'fit_summary.json', 'latency.json', 'results.json')

MV84_FILES = (
    'freeze.json',
    'plan.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
    'slice_map.json',
)
MV91_FILES = ('results.json',)
MV94_FILES = (
    'funnel_manifest.json',
    'part_a_journal.jsonl',
    'results.json',
)
V3_UNITS_FILES = ('units-sentence.jsonl',)
V3_VECTORS_FILES = ('vectors-sentence.npy', 'vectors-sentence.json')
MODERNBERT_FILES = (
    'config.json',
    'model.safetensors',
    'special_tokens_map.json',
    'tokenizer.json',
    'tokenizer_config.json',
)

DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': {
        'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
        'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
        'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
        'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
        'slice_map.json': '534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3',
    },
    'mv91': {
        'results.json': 'cd19afd4859fbd49650d76fbd0f33dfb45f7b05b1bbda1b6e98cfc48cd6a3b02',
    },
    'mv94': {
        'funnel_manifest.json': '94953bc0336696171cd32b240e5ac043a473278147b631063b4ed23d5af413a9',
        'part_a_journal.jsonl': 'f454cce26e0e5457687e1654c84a449186c7522ece038f9047987cadd14eb205',
        'results.json': '065673e9f44a640e3c2185a37ac01aaf6119bede39d1c015c16f878abf2d185c',
    },
    'v3_units': {
        'units-sentence.jsonl': '67bd4ab68d2532bbf0ba43cee13457fc74c76cb06b9cd1a15234d91c7737cdef',
    },
    'v3_vectors': {
        'vectors-sentence.npy': '5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d',
        'vectors-sentence.json': '40ab7e3f577043a7b23ceff0f5717d9f399d8a0b796cda9a92caae4fb3695d14',
    },
    'modernbert_base': {
        'config.json': '1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f',
        'model.safetensors': '340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9',
        'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
        'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
        'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
    },
}

N_FOLDS = rescue.N_FOLDS
PART_A_PERTURB_SEED = rescue.PART_A_PERTURB_SEED  # 91001 verbatim MV-91/MV-94
PART_A_INSERT_SEED = rescue.PART_A_INSERT_SEED    # 93001 verbatim MV-93/MV-94
TRAIN_SEED = 97000
BOOT_SEED = 97100
BOOTSTRAP_DRAWS = 2000

# Model & training hyperparameters (K=1 seed per fold: TRAIN_SEED + fold)
MAX_LENGTH = 2048
EPOCHS = 4
MOVES_PER_SECTION_PER_EPOCH = 2
INCLUDE_UNPERTURBED_VIEW = True
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.10
DROPOUT = 0.10
SECTIONS_PER_UPDATE = 8
MAX_GRAD_NORM = 1.0
POS_WEIGHT_MAX = 20.0
LATENCY_WARMUP_SECTIONS = 10
LATENCY_BUDGET_MS = 100.0

HYBRID_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
PARITY_ATOL = rescue.PARITY_ATOL
STD_ATOL = rescue.STD_ATOL
SLOW_TIEBREAK_EPS = tv.SLOW_TIEBREAK_EPS

G05_MIN_PRECISION = rescue.G05_MIN_PRECISION
G05_MIN_RECALL = rescue.G05_MIN_RECALL
G05_MAX_FF_PER_DOC = rescue.G05_MAX_FF_PER_DOC

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 self-supervised trained cross-paragraph misplacement detector '
    '(ModernBERT-base 149M, 5-fold doc-held-out CV, Round 187, D-023, D-034, D-039, D-069, D-081, D-102, '
    'D-108, D-110, D-112, D-115, I9) on MV-91/MV-93/MV-94 exact 5,208-item denominator (246 planted '
    'positives + 4,962 unperturbed negatives across 246 multi-paragraph sections / 24 docs / 5 verbatim '
    'folds). NOT a G-05 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator '
    'judgment; keeps private test_half completely untouched; decides nothing for MV-33, MV-43, MV-44, '
    'or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-97 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_lease_and_offline_env': (
        'Step 2 fit must run under gq -c "gpu.3090:12GB cpu:4" with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        'USE_HUB_KERNELS=NO and matching thread caps (D-069, D-081, I9).'
    ),
}

VERDICT_RULES = {
    'trained_placement_g05_verdict': {
        'target': 'arms {trained_modernbert_base, hybrid_trained_bge_oof} vs fast_bge_centred_loo & slow_gemma_score on exact 5,208-item denominator',
        'rescues_placement_to_g05_bar': (
            'trained_modernbert_base OR hybrid_trained_bge_oof achieves precision_at_r50 >= 0.70 '
            'AND recall_at_r50 >= 0.50 AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'beats_bge_and_gemma_below_g05_bar': (
            'neither clears G-05 bar, AND at least one of {trained_modernbert_base, hybrid_trained_bge_oof} '
            'beats BOTH fast_bge_centred_loo and slow_gemma_score on BOTH delta_pr_auc (ci_lo > 0.0) '
            'AND delta_recall_at_1ff (ci_lo > 0.0)'
        ),
        'beats_bge_only_below_g05_bar': (
            'not above, AND at least one of {trained_modernbert_base, hybrid_trained_bge_oof} beats '
            'fast_bge_centred_loo on BOTH delta_pr_auc (ci_lo > 0.0) AND delta_recall_at_1ff (ci_lo > 0.0)'
        ),
        'fails_to_beat_bge': 'otherwise',
    },
    'hybrid_bge_gain_verdict': {
        'target': 'strictly OOF 2-feature L2-logistic hybrid_trained_bge_oof vs components {fast_bge_centred_loo, trained_modernbert_base}',
        'hybrid_beats_both_components': (
            'hybrid_trained_bge_oof beats BOTH fast_bge_centred_loo (delta_pr_auc ci_lo > 0.0) '
            'AND trained_modernbert_base (delta_pr_auc ci_lo > 0.0)'
        ),
        'trained_alone_sufficient': (
            'not above, AND trained_modernbert_base beats fast_bge_centred_loo (delta_pr_auc ci_lo > 0.0)'
        ),
        'bge_dominates_or_mixed': 'otherwise',
    },
    'trained_latency_viability_verdict': {
        'target': 'LY-01 live fold-0 CUDA section inference latency (batch_size=1, torch.cuda.synchronize(), 10 warmup + 246 sections)',
        'fail_closed': 'raises ValueError if median_ms_per_section is None, bool, non-numeric, non-finite (NaN/inf), or <= 0.0',
        'under_100ms_per_section': 'finite median_ms_per_section <= 100.0',
        'above_100ms_per_section': 'finite median_ms_per_section > 100.0',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(tv.__file__).name: mtm._sha256_file(tv.__file__),
        Path(rescue.__file__).name: mtm._sha256_file(rescue.__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_perturb': PART_A_PERTURB_SEED,
        'part_a_insert': PART_A_INSERT_SEED,
        'train_base': TRAIN_SEED,
        'train_fold_0': TRAIN_SEED + 0,
        'train_fold_1': TRAIN_SEED + 1,
        'train_fold_2': TRAIN_SEED + 2,
        'train_fold_3': TRAIN_SEED + 3,
        'train_fold_4': TRAIN_SEED + 4,
        'boot': BOOT_SEED,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-97 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_trained_misplacement_detector verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:12GB cpu:4" -e 30m -n "embed-write MV-97 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 '
            f'{TRAIN_PYTHON} -m experiments.d112_trained_misplacement_detector fit '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-97 Step 2 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_trained_misplacement_detector evaluate '
            f'--out {out}{rec_flag}'
        ),
    }


def _active_lease_id() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


def _is_finite_positive_number(val: object) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    f = float(val)
    return math.isfinite(f) and f > 0.0


# --- Step 1: verify_inputs, freeze & verify_freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Hash all 17 pinned upstream files as raw bytes ONLY. ZERO JSON/JSONL parsing, ZERO np.load, ZERO weights."""
    mv84_dir = Path(mv84_dir)
    mv91_results_path = Path(mv91_results_path)
    mv94_dir = Path(mv94_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)
    model_dir = Path(model_dir)

    if not model_dir.is_dir():
        raise SystemExit(f'refused: local ModernBERT-base directory missing: {model_dir}')

    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', mv84_dir, MV84_FILES),
        ('mv91', mv91_results_path.parent, (mv91_results_path.name,)),
        ('mv94', mv94_dir, MV94_FILES),
        ('v3_units', units_path.parent, (units_path.name,)),
        ('v3_vectors', vectors_dir, V3_VECTORS_FILES),
        ('modernbert_base', model_dir, MODERNBERT_FILES),
    ]
    upstream_sha256: dict[str, dict[str, str]] = {}
    for group_name, base_dir, filenames in groups:
        exp_group = exp.get(group_name) if expected_sha256 is not None else None
        upstream_sha256[group_name] = pd._verify_file_hashes(base_dir, filenames, exp_group, group_name)

    return {'upstream_sha256': upstream_sha256}


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 blind freeze: raw-byte hashes only; writes strictly freeze.json (+ optional preregistration)."""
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
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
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
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'gpu_fits_run': 0,
        'model_weights_loaded': False,
        'np_load_called': False,
        'upstream_contents_read': False,
        'mv91_results_parsed': False,
        'mv94_results_parsed': False,
        'cloud_spend_usd': 0.0,
        'model_spec': {
            'architecture': 'ModernBERT-base',
            'params_m': 149,
            'hidden_size': 768,
            'head': 'linear_binary_misplacement_head_768_to_1',
            'pooling': 'mean_pool_per_sentence_span',
            'section_format': 'explicit_paragraph_markers_[P1]_[P2]_...',
            'max_length': MAX_LENGTH,
            'offline_env': {
                'HF_HUB_OFFLINE': '1',
                'TRANSFORMERS_OFFLINE': '1',
                'USE_HUB_KERNELS': 'NO',
            },
            'local_model_dir': str(model_dir),
            'precision_cuda': 'bfloat16_autocast',
        },
        'training_spec': {
            'cv_folds': N_FOLDS,
            'k_seeds_per_fold': 1,
            'zero_doc_leakage_enforced': True,
            'self_supervised_only': True,
            'zero_human_labels': True,
            'epochs': EPOCHS,
            'moves_per_section_per_epoch': MOVES_PER_SECTION_PER_EPOCH,
            'include_unperturbed_view': INCLUDE_UNPERTURBED_VIEW,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_share': WARMUP_SHARE,
            'dropout': DROPOUT,
            'sections_per_update': SECTIONS_PER_UPDATE,
            'max_grad_norm': MAX_GRAD_NORM,
            'loss': 'BCEWithLogitsLoss_pos_weight_clamped',
            'pos_weight_max': POS_WEIGHT_MAX,
        },
        'evaluation_spec': {
            'denominator': 'exact_mv91_mv94_5208_items',
            'expected_n_total': 5208,
            'expected_n_pos': 246,
            'expected_n_neg': 4962,
            'expected_n_sections': 246,
            'expected_n_docs': 24,
            'arms': [
                'fast_bge_centred_loo',
                'slow_gemma_score',
                'trained_modernbert_base',
                'hybrid_trained_bge_oof',
            ],
            'hybrid_features': ['bge_centred_loo', 'trained_modernbert_base'],
            'hybrid_logistic_lambda': HYBRID_LOGISTIC_LAMBDA,
            'logistic_gtol': LOGISTIC_GTOL,
            'logistic_max_iter': LOGISTIC_MAX_ITER,
            'parity_atol': PARITY_ATOL,
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'g05_bars': {
                'min_precision': G05_MIN_PRECISION,
                'min_recall': G05_MIN_RECALL,
                'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
            },
        },
        'latency_spec': {
            'benchmark_id': 'LY-01',
            'checkpoint_fold': 0,
            'batch_size': 1,
            'cuda_synchronize': True,
            'warmup_sections': LATENCY_WARMUP_SECTIONS,
            'budget_median_ms': LATENCY_BUDGET_MS,
            'timing_scope': 'gpu_forward_pass_after_pretokenization_and_h2d_copy',
        },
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
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-97 Step 1 freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv97/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in (
        'step2_run',
        'model_weights_loaded',
        'np_load_called',
        'upstream_contents_read',
        'mv91_results_parsed',
        'mv94_results_parsed',
    ):
        if frz.get(flag) is not False:
            raise SystemExit(f'refused: Step 1 freeze.json must record {flag}=false')
    if frz.get('gpu_fits_run') != 0 or frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json must record gpu_fits_run=0 and cloud_spend_usd=0.0')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv84', 'mv91', 'mv94', 'v3_units', 'v3_vectors', 'modernbert_base'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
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
        'gpu_fits_run': 0,
        'model_weights_loaded': False,
        'np_load_called': False,
        'upstream_contents_read': False,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'freeze': frz,
    }


# --- Pure-Python / NumPy Section Formatting, Span Pooling & Synthetic Swap Generator ------------------------------

def assert_zero_doc_leakage(train_docs: list[str] | set[str], val_docs: list[str] | set[str]) -> None:
    """Fail-closed assertion that training and validation document sets are non-empty and strictly disjoint."""
    tr = set(train_docs)
    va = set(val_docs)
    if not tr:
        raise SystemExit('refused: empty training document set')
    if not va:
        raise SystemExit('refused: empty validation document set')
    overlap = tr & va
    if overlap:
        raise SystemExit(f'refused: document leakage detected across {len(overlap)} shared docs')


def format_section_with_spans(paragraphs: list[list[str]]) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Format multi-paragraph section with explicit [P1]..[Pm] markers and exact (p_i, s_i, start, end) char spans."""
    parts: list[str] = []
    spans: list[tuple[int, int, int, int]] = []
    cursor = 0
    for p_i, sents in enumerate(paragraphs):
        if p_i > 0:
            parts.append(' ')
            cursor += 1
        marker = f'[P{p_i + 1}]'
        parts.append(marker)
        cursor += len(marker)
        for s_i, sent in enumerate(sents):
            parts.append(' ')
            cursor += 1
            start = cursor
            parts.append(sent)
            cursor += len(sent)
            spans.append((p_i, s_i, start, cursor))
    return ''.join(parts), spans


def map_char_spans_to_token_spans(
    char_spans: list[tuple[int, int, int, int]],
    offset_mapping: list[tuple[int, int]],
) -> tuple[list[tuple[int, int]], list[bool], int]:
    """Map sentence character spans to half-open token spans [t0, t1), returning (spans, valid_mask, n_truncated)."""
    valid_tokens: list[tuple[int, int, int]] = [
        (idx, int(a), int(b))
        for idx, (a, b) in enumerate(offset_mapping)
        if int(b) > int(a)
    ]
    last_tok = valid_tokens[-1][0] if valid_tokens else max(0, len(offset_mapping) - 1)
    tok_spans: list[tuple[int, int]] = []
    valid_mask: list[bool] = []
    n_truncated = 0
    for _, _, c_start, c_end in char_spans:
        matched = (
            [idx for idx, a, b in valid_tokens if b > c_start and a < c_end]
            if c_end > c_start
            else []
        )
        if matched:
            tok_spans.append((matched[0], matched[-1] + 1))
            valid_mask.append(True)
        else:
            n_truncated += 1
            tok_spans.append((last_tok, last_tok + 1))
            valid_mask.append(False)
    return tok_spans, valid_mask, n_truncated


def pool_sentence_spans_numpy(hidden_states: np.ndarray, token_spans: list[tuple[int, int]]) -> np.ndarray:
    """Mean-pool hidden states (T, D) over half-open sentence token spans into (N_sents, D)."""
    h = np.asarray(hidden_states, dtype=np.float64)
    if not token_spans:
        return np.zeros((0, h.shape[-1]), dtype=np.float64)
    return np.stack([h[t0:t1].mean(axis=0) for t0, t1 in token_spans], axis=0)


def generate_synthetic_training_examples(
    sections: list[dict],
    *,
    held_out_fold: int,
    epoch: int,
    seed: int,
    moves_per_section: int = MOVES_PER_SECTION_PER_EPOCH,
    include_unperturbed: bool = INCLUDE_UNPERTURBED_VIEW,
) -> list[dict]:
    """Generate deterministic self-supervised cross-paragraph swap examples strictly from fold != held_out_fold."""
    train_secs = [s for s in sections if int(s['fold']) != int(held_out_fold)]
    val_secs = [s for s in sections if int(s['fold']) == int(held_out_fold)]
    assert_zero_doc_leakage([s['doc'] for s in train_secs], [s['doc'] for s in val_secs])

    rng = random.Random(int(seed) * 1009 + int(epoch) * 37 + 13)
    examples: list[dict] = []

    for sec in train_secs:
        orig_paras: list[list[str]] = [list(p) for p in sec['paragraphs']]
        elig_para_ids: list[int] = sorted(int(p) for p in sec['eligible_para_ids'])
        if len(elig_para_ids) < g05.MIN_ELIGIBLE_PARAS:
            continue

        all_slots: list[tuple[int, int]] = [
            (p_id, s_idx)
            for p_id in elig_para_ids
            for s_idx in range(len(orig_paras[p_id]))
        ]
        if not all_slots:
            continue

        if include_unperturbed:
            n_total = sum(len(p) for p in orig_paras)
            examples.append({
                'doc': sec['doc'],
                'section': sec['section'],
                'fold': int(sec['fold']),
                'is_perturbed': False,
                'src_para': None,
                'dst_para': None,
                'paragraphs': [list(p) for p in orig_paras],
                'labels': [0] * n_total,
            })

        for _ in range(moves_per_section):
            p_home, s_home = all_slots[rng.randrange(len(all_slots))]
            other_dests = [p_id for p_id in elig_para_ids if p_id != p_home]
            p_dest = other_dests[rng.randrange(len(other_dests))]
            pert_paras = [list(p) for p in orig_paras]
            moved_text = pert_paras[p_home].pop(s_home)
            ins_pos = rng.randrange(len(pert_paras[p_dest]) + 1)
            pert_paras[p_dest].insert(ins_pos, moved_text)

            labels: list[int] = []
            for p_i, sents in enumerate(pert_paras):
                for s_i in range(len(sents)):
                    labels.append(1 if (p_i == p_dest and s_i == ins_pos) else 0)

            examples.append({
                'doc': sec['doc'],
                'section': sec['section'],
                'fold': int(sec['fold']),
                'is_perturbed': True,
                'src_para': int(p_home),
                'dst_para': int(p_dest),
                'paragraphs': pert_paras,
                'labels': labels,
            })

    rng.shuffle(examples)
    return examples


# --- Step 2a: PyTorch ModernBERT-base 5-Fold OOF Training + LY-01 Latency Benchmark -------------------------------

def _build_eligible_sections_and_eval_items(
    mv84_dir: Path,
    units_path: Path,
    vectors_dir: Path,
) -> tuple[list[dict], list[dict], list[str], dict[str, int]]:
    """Load MV-84 records & section texts (Step 2 ONLY) and construct exact MV-91/MV-94 5,208-item denominator."""
    plan = mtm._load_json(Path(mv84_dir) / 'plan.json', 'mv84/plan.json')
    role_classes = pd._extract_role_classes(plan, 'mv84')
    mark_names = pd._extract_mark_names(plan, 'mv84')

    records, all_docs, fold_of_doc = rescue._load_mv84_aligned_records_with_p_role_max(
        mv84_dir, units_path, vectors_dir, role_classes, mark_names,
    )
    sec_texts = tv._load_section_texts(mv84_dir)
    eval_items = tv._build_part_a_records(
        records, sec_texts, fold_of_doc=fold_of_doc,
        perturb_seed=PART_A_PERTURB_SEED, insert_seed=PART_A_INSERT_SEED,
    )

    by_sec_para: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for rec in records:
        by_sec_para.setdefault((rec['doc'], rec['section']), {}).setdefault(int(rec['para_idx']), []).append(rec)

    eligible_sections: list[dict] = []
    for sec_key in sorted(by_sec_para):
        doc, sec = sec_key
        elig_para_ids = sorted(
            p_id for p_id, recs in by_sec_para[sec_key].items()
            if len(recs) >= g05.MIN_PARA_SENTS
        )
        if len(elig_para_ids) >= g05.MIN_ELIGIBLE_PARAS:
            eligible_sections.append({
                'doc': doc,
                'section': sec,
                'fold': int(fold_of_doc[doc]),
                'paragraphs': [list(p) for p in sec_texts[sec_key]],
                'eligible_para_ids': elig_para_ids,
            })

    return eligible_sections, eval_items, all_docs, fold_of_doc


def _tokenize_section_for_torch(tokenizer, paragraphs: list[list[str]], *, max_length: int = MAX_LENGTH):
    text, char_spans = format_section_with_spans(paragraphs)
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    tok_spans, valid_mask, n_trunc = map_char_spans_to_token_spans(char_spans, enc['offset_mapping'])
    span_keys = [(p_i, s_i) for (p_i, s_i, _, _) in char_spans]
    return enc['input_ids'], enc['attention_mask'], tok_spans, valid_mask, span_keys, n_trunc


def _load_local_modernbert(model_dir: Path):
    """Fail-closed offline loader for local ModernBERT-base weights and tokenizer."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch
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
        raise SystemExit(f'refused: local ModernBERT weights incomplete: {info}')
    if getattr(encoder, 'use_kernels', False):
        raise SystemExit('refused: transformers attempted to use external kernels')
    return tokenizer, encoder


def _make_misplacement_detector(encoder, dropout: float = DROPOUT):
    import torch

    class ModernBERTMisplacementDetector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.drop = torch.nn.Dropout(dropout)
            self.head = torch.nn.Linear(int(encoder.config.hidden_size), 1)

        def forward(self, input_ids, attention_mask, token_spans: list[tuple[int, int]], *, use_bf16: bool):
            cast = (
                torch.autocast(input_ids.device.type, dtype=torch.bfloat16)
                if use_bf16 else contextlib.nullcontext()
            )
            with cast:
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                states = out.last_hidden_state[0]
            pooled = torch.stack([states[t0:t1].float().mean(dim=0) for t0, t1 in token_spans], dim=0)
            return self.head(self.drop(pooled)).squeeze(-1)

    return ModernBERTMisplacementDetector()


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
    moves_per_section: int = MOVES_PER_SECTION_PER_EPOCH,
) -> dict:
    """Step 2a: 5-fold doc-held-out self-supervised ModernBERT-base training + OOF inference + LY-01 latency."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch

    device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_str)
    use_bf16 = device_str.startswith('cuda')
    precision = 'bfloat16_autocast' if use_bf16 else 'float32'
    t_start = time.perf_counter()

    eligible_sections, eval_items, all_docs, fold_of_doc = _build_eligible_sections_and_eval_items(
        mv84_dir, units_path, vectors_dir,
    )

    # Index eval items by (doc, section) for fast 2-pass-per-section held-out scoring
    neg_by_sec: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    pos_by_sec: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    for idx, item in enumerate(eval_items):
        key = (item['doc'], item['section'])
        if int(item['y']) == 0:
            neg_by_sec.setdefault(key, []).append((idx, item))
        else:
            pos_by_sec.setdefault(key, []).append((idx, item))

    oof_logits = np.full(len(eval_items), np.nan, dtype=np.float64)
    fold_summaries: dict[str, dict] = {}
    total_train_trunc_sections = 0
    total_train_trunc_sentences = 0
    total_eval_trunc_sections = 0
    total_eval_trunc_sentences = 0
    latency_payload: dict | None = None

    for fold in range(N_FOLDS):
        fold_t0 = time.perf_counter()
        seed = TRAIN_SEED + fold
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if use_bf16:
            torch.cuda.manual_seed_all(seed)

        tokenizer, encoder = _load_local_modernbert(model_dir)
        model = _make_misplacement_detector(encoder, dropout=DROPOUT).to(device)

        train_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) != fold})
        val_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) == fold})
        assert_zero_doc_leakage(train_docs, val_docs)

        # Pre-generate all epochs' deterministic training examples so total steps & pos_weight are exact
        epoch_examples = [
            generate_synthetic_training_examples(
                eligible_sections,
                held_out_fold=fold,
                epoch=ep,
                seed=seed,
                moves_per_section=moves_per_section,
                include_unperturbed=INCLUDE_UNPERTURBED_VIEW,
            )
            for ep in range(epochs)
        ]
        n_pos_tr = sum(sum(ex['labels']) for ep_ex in epoch_examples for ex in ep_ex)
        n_tot_tr = sum(len(ex['labels']) for ep_ex in epoch_examples for ex in ep_ex)
        n_neg_tr = max(1, n_tot_tr - n_pos_tr)
        raw_pw = n_neg_tr / max(1, n_pos_tr)
        pos_weight_val = float(min(max(raw_pw, 1.0), POS_WEIGHT_MAX))
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device),
        )

        opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        total_updates = max(1, sum(math.ceil(len(ep_ex) / SECTIONS_PER_UPDATE) for ep_ex in epoch_examples))
        warmup_updates = math.ceil(total_updates * WARMUP_SHARE)

        def _lr_scale(step_i: int) -> float:
            if warmup_updates > 0 and step_i < warmup_updates:
                return (step_i + 1) / warmup_updates
            return max(0.0, (total_updates - step_i) / max(1, total_updates - warmup_updates))

        step_done = 0
        epoch_losses: list[float] = []
        fold_train_trunc_secs = 0
        fold_train_trunc_sents = 0
        fold_eval_trunc_secs = 0
        fold_eval_trunc_sents = 0

        for ep_ex in epoch_examples:
            model.train()
            ep_loss_vals: list[float] = []
            for start in range(0, len(ep_ex), SECTIONS_PER_UPDATE):
                batch = ep_ex[start:start + SECTIONS_PER_UPDATE]
                opt.zero_grad(set_to_none=True)
                had_valid = False
                for ex in batch:
                    in_ids, attn, tok_spans, valid_mask, _, n_tr = _tokenize_section_for_torch(
                        tokenizer, ex['paragraphs'], max_length=MAX_LENGTH,
                    )
                    if n_tr > 0:
                        fold_train_trunc_secs += 1
                        fold_train_trunc_sents += n_tr
                    if not any(valid_mask):
                        continue
                    ids_t = torch.tensor([in_ids], dtype=torch.long, device=device)
                    mask_t = torch.tensor([attn], dtype=torch.long, device=device)
                    y_t = torch.tensor(ex['labels'], dtype=torch.float32, device=device)
                    valid_t = torch.tensor(valid_mask, dtype=torch.bool, device=device)
                    logits = model(ids_t, mask_t, tok_spans, use_bf16=use_bf16)
                    loss = loss_fn(logits[valid_t], y_t[valid_t]) / float(len(batch))
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f'non-finite training loss at fold={fold} step={step_done}: {loss.item()}'
                        )
                    loss.backward()
                    had_valid = True
                    ep_loss_vals.append(float(loss.item()) * float(len(batch)))
                if had_valid:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                    scale = _lr_scale(step_done)
                    for pg in opt.param_groups:
                        pg['lr'] = LEARNING_RATE * scale
                    opt.step()
                step_done += 1
            epoch_losses.append(float(np.mean(ep_loss_vals)) if ep_loss_vals else 0.0)

        # Free optimizer states before eval / LY-01 so peak_vram_mb measures inference-only VRAM
        del opt
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        # Held-out fold k inference on exact MV-91/MV-94 items
        model.eval()
        val_sections = [s for s in eligible_sections if int(s['fold']) == fold]
        with torch.no_grad():
            for sec in val_sections:
                sec_key = (sec['doc'], sec['section'])
                # 1. Unperturbed section forward pass -> all y=0 items in this section
                in_ids, attn, tok_spans, _, span_keys, n_tr = _tokenize_section_for_torch(
                    tokenizer, sec['paragraphs'], max_length=MAX_LENGTH,
                )
                if n_tr > 0:
                    fold_eval_trunc_secs += 1
                    fold_eval_trunc_sents += n_tr
                ids_t = torch.tensor([in_ids], dtype=torch.long, device=device)
                mask_t = torch.tensor([attn], dtype=torch.long, device=device)
                logits_u = model(ids_t, mask_t, tok_spans, use_bf16=use_bf16).detach().cpu().numpy()
                u_map = {k: float(v) for k, v in zip(span_keys, logits_u)}
                for item_idx, item in neg_by_sec.get(sec_key, []):
                    oof_logits[item_idx] = u_map[(int(item['target_para_idx']), int(item['target_sent_idx']))]

                # 2. Perturbed section forward pass -> planted y=1 item in this section
                for item_idx, item in pos_by_sec.get(sec_key, []):
                    in_ids_p, attn_p, tok_spans_p, _, span_keys_p, n_tr_p = _tokenize_section_for_torch(
                        tokenizer, item['paragraphs'], max_length=MAX_LENGTH,
                    )
                    if n_tr_p > 0:
                        fold_eval_trunc_secs += 1
                        fold_eval_trunc_sents += n_tr_p
                    ids_p = torch.tensor([in_ids_p], dtype=torch.long, device=device)
                    mask_p = torch.tensor([attn_p], dtype=torch.long, device=device)
                    logits_p = model(ids_p, mask_p, tok_spans_p, use_bf16=use_bf16).detach().cpu().numpy()
                    p_map = {k: float(v) for k, v in zip(span_keys_p, logits_p)}
                    oof_logits[item_idx] = p_map[(int(item['target_para_idx']), int(item['target_sent_idx']))]

            # Live LY-01 latency benchmark using fold-0 checkpoint across all eligible multi-paragraph sections
            if fold == 0:
                if use_bf16:
                    torch.cuda.reset_peak_memory_stats(device)
                pretok = [
                    _tokenize_section_for_torch(tokenizer, sec['paragraphs'], max_length=MAX_LENGTH)
                    for sec in eligible_sections
                ]
                for in_ids_w, attn_w, tok_spans_w, _, _, _ in pretok[:LATENCY_WARMUP_SECTIONS]:
                    ids_w = torch.tensor([in_ids_w], dtype=torch.long, device=device)
                    mask_w = torch.tensor([attn_w], dtype=torch.long, device=device)
                    _ = model(ids_w, mask_w, tok_spans_w, use_bf16=use_bf16)
                if use_bf16:
                    torch.cuda.synchronize(device)

                lat_ms: list[float] = []
                for in_ids_l, attn_l, tok_spans_l, _, _, _ in pretok:
                    ids_l = torch.tensor([in_ids_l], dtype=torch.long, device=device)
                    mask_l = torch.tensor([attn_l], dtype=torch.long, device=device)
                    if use_bf16:
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    _ = model(ids_l, mask_l, tok_spans_l, use_bf16=use_bf16)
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
                    'benchmark_id': 'LY-01',
                    'freeze_sha256': ver['freeze_sha256'],
                    'checkpoint_fold': 0,
                    'device': device_str,
                    'card': torch.cuda.get_device_name(device) if use_bf16 else None,
                    'precision': precision,
                    'batch_size': 1,
                    'timing_scope': 'gpu_forward_pass_after_pretokenization_and_h2d_copy',
                    'n_warmup': min(LATENCY_WARMUP_SECTIONS, len(pretok)),
                    'n_sections': len(pretok),
                    'median_ms_per_section': float(np.median(lat_arr)),
                    'p95_ms_per_section': float(np.percentile(lat_arr, 95)),
                    'mean_ms_per_section': float(np.mean(lat_arr)),
                    'share_sections_under_100ms': float(np.mean(lat_arr <= LATENCY_BUDGET_MS)),
                    'peak_vram_mb': peak_vram_mb,
                }
                ood._atomic_json(out / 'latency.json', latency_payload)

        total_train_trunc_sections += fold_train_trunc_secs
        total_train_trunc_sentences += fold_train_trunc_sents
        total_eval_trunc_sections += fold_eval_trunc_secs
        total_eval_trunc_sentences += fold_eval_trunc_sents
        fold_summaries[str(fold)] = {
            'seed': seed,
            'n_train_docs': len(train_docs),
            'n_val_docs': len(val_docs),
            'n_val_sections': len(val_sections),
            'pos_weight': pos_weight_val,
            'epoch_losses': epoch_losses,
            'n_train_truncated_sections': fold_train_trunc_secs,
            'n_train_truncated_sentences': fold_train_trunc_sents,
            'n_eval_truncated_sections': fold_eval_trunc_secs,
            'n_eval_truncated_sentences': fold_eval_trunc_sents,
            'wall_seconds': time.perf_counter() - fold_t0,
        }

        del model, encoder
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if not np.all(np.isfinite(oof_logits)):
        n_bad = int(np.sum(~np.isfinite(oof_logits)))
        raise SystemExit(f'refused: {n_bad} eval items missing finite OOF logits after 5-fold fit')

    oof_probs = g05._sigmoid(oof_logits)
    np.savez(
        out / 'oof_predictions.npz',
        item_ids=np.asarray([it['item_id'] for it in eval_items]),
        logits=oof_logits,
        probs=oof_probs,
        y=np.asarray([it['y'] for it in eval_items], dtype=np.int8),
        folds=np.asarray([it['fold'] for it in eval_items], dtype=np.int64),
        bge_centred_loo=np.asarray([it['bge_centred_loo'] for it in eval_items], dtype=np.float64),
        doc_ids=np.asarray([it['doc'] for it in eval_items]),
    )

    summary = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': ver['freeze_sha256'],
        'lease_id': _active_lease_id(),
        'device': device_str,
        'precision': precision,
        'zero_doc_leakage_verified': True,
        'n_docs': len(all_docs),
        'n_sections': len(eligible_sections),
        'n_items': len(eval_items),
        'n_pos': int(sum(it['y'] for it in eval_items)),
        'n_neg': int(sum(1 - it['y'] for it in eval_items)),
        'n_folds': N_FOLDS,
        'epochs': epochs,
        'moves_per_section_per_epoch': moves_per_section,
        'n_truncated_sections': total_train_trunc_sections + total_eval_trunc_sections,
        'n_truncated_sentences': total_train_trunc_sentences + total_eval_trunc_sentences,
        'n_train_truncated_sections': total_train_trunc_sections,
        'n_train_truncated_sentences': total_train_trunc_sentences,
        'n_eval_truncated_sections': total_eval_trunc_sections,
        'n_eval_truncated_sentences': total_eval_trunc_sentences,
        'wall_seconds': time.perf_counter() - t_start,
        'folds': fold_summaries,
        'latency_median_ms': latency_payload['median_ms_per_section'] if latency_payload else None,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2b: Offline Evaluation, Parity, OOF 2-Feature Logistic, Bootstrap & 3-Axis Verdicts --------------------

def _fit_hybrid_oof(
    bge_scores: np.ndarray,
    trained_scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    lam: float = HYBRID_LOGISTIC_LAMBDA,
) -> tuple[np.ndarray, dict[str, dict]]:
    """Strictly OOF 2-feature Newton-IRLS L2 logistic [bge_centred_loo, trained_modernbert_base], gtol=1e-12."""
    X = np.column_stack([
        np.asarray(bge_scores, dtype=np.float64),
        np.asarray(trained_scores, dtype=np.float64),
    ])
    yv = np.asarray(y, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    oof_probs = np.zeros(len(X), dtype=np.float64)
    fold_info: dict[str, dict] = {}
    lam_vec = np.full(2, float(lam), dtype=np.float64)

    for k in range(n_folds):
        tr = f_arr != k
        va = f_arr == k
        X_tr = X[tr]
        y_tr = yv[tr]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0, ddof=0)
        sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
        X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
        model = g05.fit_logistic_l2(
            X_tr_s, y_tr, lam=lam_vec, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto',
        )
        if not model['converged'] or float(model['grad_norm']) > LOGISTIC_GTOL:
            raise SystemExit(
                f'refused: hybrid_trained_bge_oof fit_logistic_l2 did not converge on fold {k} '
                f'(grad_norm={model["grad_norm"]})'
            )
        if np.any(va):
            X_va_s = (X[va] - mu[None, :]) / sd[None, :]
            oof_probs[va] = g05._sigmoid(g05.predict_logistic_l2(model, X_va_s))
        fold_info[str(k)] = {
            'converged': bool(model['converged']),
            'grad_norm': float(model['grad_norm']),
            'intercept': float(model['b']),
            'weights': [float(w) for w in model['w']],
            'mu': [float(m) for m in mu],
            'sigma': [float(s) for s in sd],
        }
    return oof_probs, fold_info


def _verify_parity(
    fast_metrics: dict,
    slow_metrics: dict,
    mv91_results_path: Path,
    mv94_results_path: Path,
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    """Assert <= 1e-12 parity on fast_bge_centred_loo (vs mv91 & mv94) and slow_gemma_score (vs mv94)."""
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
    mv94_ref = mtm._load_json(Path(mv94_results_path), 'mv94/results.json')
    checks = [
        ('mv91.bge_centred_loo', fast_metrics, mv91_ref['part_a_placement']['task_a1_1to1']['arms']['bge_centred_loo']),
        ('mv94.fast_bge_centred_loo', fast_metrics, mv94_ref['part_a_placement']['arms']['fast_bge_centred_loo']),
        ('mv94.slow_gemma_score', slow_metrics, mv94_ref['part_a_placement']['arms']['slow_gemma_score']),
    ]
    max_diff = 0.0
    checked = 0
    for label, cur_m, ref_m in checks:
        for mk in metric_keys:
            a_val = cur_m[mk]['figure']
            b_val = ref_m[mk]['figure']
            if a_val is None and b_val is None:
                checked += 1
                continue
            if not g05._is_finite_num(a_val) or not g05._is_finite_num(b_val):
                raise SystemExit(f'refused: {label} parity non-finite mismatch on {mk}: {a_val!r} vs {b_val!r}')
            d = abs(float(a_val) - float(b_val))
            max_diff = max(max_diff, d)
            checked += 1
            if d > atol:
                raise SystemExit(f'refused: {label} parity failed on {mk}: {a_val} vs {b_val} (diff={d} > {atol})')
    return {'ok': True, 'checked_fields': checked, 'max_abs_diff': max_diff, 'atol': atol}


def evaluate_verdicts(arms: dict, paired_diffs: dict, latency: dict) -> dict:
    """Exhaustive 3-axis pre-registered verdicts for MV-97 (fail-closed on None/NaN latency)."""
    # 1. trained_placement_g05_verdict
    clears_g05 = False
    for arm_name in ('trained_modernbert_base', 'hybrid_trained_bge_oof'):
        m = arms[arm_name]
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

    def _beats_both_metrics(diff_key: str) -> bool:
        d = paired_diffs[diff_key]
        pr_lo = d['delta_pr_auc']['ci_lo']
        r1_lo = d['delta_recall_at_1ff']['ci_lo']
        return (
            g05._is_finite_num(pr_lo)
            and g05._is_finite_num(r1_lo)
            and float(pr_lo) > 0.0
            and float(r1_lo) > 0.0
        )

    tr_beats_bge = _beats_both_metrics('trained_modernbert_base_minus_fast_bge_centred_loo')
    hy_beats_bge = _beats_both_metrics('hybrid_trained_bge_oof_minus_fast_bge_centred_loo')
    tr_beats_gemma = _beats_both_metrics('trained_modernbert_base_minus_slow_gemma_score')
    hy_beats_gemma = _beats_both_metrics('hybrid_trained_bge_oof_minus_slow_gemma_score')

    if clears_g05:
        v_place = 'rescues_placement_to_g05_bar'
    elif (tr_beats_bge and tr_beats_gemma) or (hy_beats_bge and hy_beats_gemma):
        v_place = 'beats_bge_and_gemma_below_g05_bar'
    elif tr_beats_bge or hy_beats_bge:
        v_place = 'beats_bge_only_below_g05_bar'
    else:
        v_place = 'fails_to_beat_bge'

    # 2. hybrid_bge_gain_verdict
    hy_vs_bge_pr_lo = paired_diffs['hybrid_trained_bge_oof_minus_fast_bge_centred_loo']['delta_pr_auc']['ci_lo']
    hy_vs_tr_pr_lo = paired_diffs['hybrid_trained_bge_oof_minus_trained_modernbert_base']['delta_pr_auc']['ci_lo']
    tr_vs_bge_pr_lo = paired_diffs['trained_modernbert_base_minus_fast_bge_centred_loo']['delta_pr_auc']['ci_lo']

    hy_beats_both = (
        g05._is_finite_num(hy_vs_bge_pr_lo)
        and g05._is_finite_num(hy_vs_tr_pr_lo)
        and float(hy_vs_bge_pr_lo) > 0.0
        and float(hy_vs_tr_pr_lo) > 0.0
    )
    tr_beats_bge_pr = g05._is_finite_num(tr_vs_bge_pr_lo) and float(tr_vs_bge_pr_lo) > 0.0
    if hy_beats_both:
        v_hybrid = 'hybrid_beats_both_components'
    elif tr_beats_bge_pr:
        v_hybrid = 'trained_alone_sufficient'
    else:
        v_hybrid = 'bge_dominates_or_mixed'

    # 3. trained_latency_viability_verdict (STRICTLY FAIL-CLOSED on None / NaN / inf / non-positive / bool)
    med_ms = latency.get('median_ms_per_section') if isinstance(latency, dict) else None
    if not _is_finite_positive_number(med_ms):
        raise ValueError(f'refused: invalid or missing median_ms_per_section in latency.json: {med_ms!r}')
    v_lat = 'under_100ms_per_section' if float(med_ms) <= LATENCY_BUDGET_MS else 'above_100ms_per_section'

    return {
        'trained_placement_g05_verdict': v_place,
        'hybrid_bge_gain_verdict': v_hybrid,
        'trained_latency_viability_verdict': v_lat,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv94_dir: Path = MV94_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2b: Offline evaluation on exact MV-91/MV-94 5,208-item denominator with parity, OOF hybrid & CIs."""
    out = Path(out)
    mv94_dir = Path(mv94_dir)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv94_dir=mv94_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    fit_summary = mtm._load_json(out / 'fit_summary.json', 'mv97/fit_summary.json')
    if fit_summary.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    if fit_summary.get('zero_doc_leakage_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify zero_doc_leakage')

    latency = mtm._load_json(out / 'latency.json', 'mv97/latency.json')
    if latency.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')

    manifest = mtm._load_json(mv94_dir / 'funnel_manifest.json', 'mv94/funnel_manifest.json')
    pa_rows = ood._read_jsonl(mv94_dir / 'part_a_journal.jsonl', 'mv94/part_a_journal.jsonl')
    pa_by_id = {
        r['item_id']: r['parsed']
        for r in pa_rows
        if r.get('status') == 'ok' and isinstance(r.get('parsed'), dict)
    }

    all_docs: list[str] = list(manifest['all_docs'])
    fold_of_doc: dict[str, int] = {k: int(v) for k, v in manifest['fold_of_doc'].items()}
    pa_meta: list[dict] = manifest['part_a']['all_items_meta']

    with np.load(out / 'oof_predictions.npz', allow_pickle=False) as npz:
        pred_ids = [str(x) for x in npz['item_ids'].tolist()]
        pred_logits = np.asarray(npz['logits'], dtype=np.float64)
        pred_y = np.asarray(npz['y'], dtype=np.int8)
        pred_folds = np.asarray(npz['folds'], dtype=np.int64)
        pred_bge = np.asarray(npz['bge_centred_loo'], dtype=np.float64)

    meta_ids = [str(m['item_id']) for m in pa_meta]
    if pred_ids != meta_ids:
        raise SystemExit('refused: oof_predictions.npz item_ids do not match mv94 funnel_manifest 1-to-1')

    bge = np.asarray([m['bge_centred_loo'] for m in pa_meta], dtype=np.float64)
    y_a = np.asarray([m['y'] for m in pa_meta], dtype=np.int8)
    folds_a = np.asarray([m['fold'] for m in pa_meta], dtype=np.int64)
    docs_a = [m['doc'] for m in pa_meta]

    if not np.array_equal(pred_y, y_a) or not np.array_equal(pred_folds, folds_a):
        raise SystemExit('refused: oof_predictions.npz y/folds mismatch against mv94 funnel_manifest')
    if float(np.max(np.abs(pred_bge - bge))) > PARITY_ATOL:
        raise SystemExit('refused: oof_predictions.npz bge_centred_loo mismatch against mv94 funnel_manifest')
    if not np.all(np.isfinite(pred_logits)):
        raise SystemExit('refused: non-finite trained logits in oof_predictions.npz')

    slow_raw = np.zeros(len(pa_meta), dtype=np.float64)
    for i, m in enumerate(pa_meta):
        if m['in_funnel']:
            if m['item_id'] not in pa_by_id:
                raise SystemExit(f'refused: missing mv94 part_a_journal entry for {m["item_id"]}')
            slow_raw[i] = float(pa_by_id[m['item_id']]['score']) / 5.0
    slow_tiebroken = slow_raw + SLOW_TIEBREAK_EPS * g05._sigmoid(bge)

    hybrid_oof, hybrid_folds = _fit_hybrid_oof(bge, pred_logits, y_a, folds_a, n_folds=N_FOLDS)

    arm_scores = {
        'fast_bge_centred_loo': bge,
        'slow_gemma_score': slow_tiebroken,
        'trained_modernbert_base': pred_logits,
        'hybrid_trained_bge_oof': hybrid_oof,
    }
    arms = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for name, sc in arm_scores.items()
    }

    parity = (
        _verify_parity(
            arms['fast_bge_centred_loo'],
            arms['slow_gemma_score'],
            mv91_results_path,
            mv94_dir / 'results.json',
        )
        if check_parity
        else {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}
    )

    paired_specs = [
        ('trained_modernbert_base_minus_fast_bge_centred_loo', pred_logits, bge),
        ('hybrid_trained_bge_oof_minus_fast_bge_centred_loo', hybrid_oof, bge),
        ('trained_modernbert_base_minus_slow_gemma_score', pred_logits, slow_tiebroken),
        ('hybrid_trained_bge_oof_minus_slow_gemma_score', hybrid_oof, slow_tiebroken),
        ('hybrid_trained_bge_oof_minus_trained_modernbert_base', hybrid_oof, pred_logits),
    ]
    paired_diffs = {
        key: rescue.paired_operational_diff_bootstrap(
            sc_a, sc_b, y_a, docs_a, folds_a, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
        )
        for key, sc_a, sc_b in paired_specs
    }

    verdicts = evaluate_verdicts(arms, paired_diffs, latency)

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
        'n_total': len(pa_meta),
        'n_pos': int(np.sum(y_a == 1)),
        'n_neg': int(np.sum(y_a == 0)),
        'n_docs': len(all_docs),
        'parity_check': parity,
        'arms': arms,
        'paired_diffs': paired_diffs,
        'hybrid_oof_folds': hybrid_folds,
        'latency': latency,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-97: D-112 Self-Supervised Trained Cross-Paragraph Misplacement Detector (ModernBERT-base)',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv94-dir', type=Path, default=MV94_DIR)
        p.add_argument('--units-path', type=Path, default=UNITS_PATH)
        p.add_argument('--vectors-dir', type=Path, default=VECTORS_DIR)
        p.add_argument('--model-dir', type=Path, default=MODEL_DIR)
        p.add_argument('--record', type=Path, default=RECORD)
        p.add_argument('--no-record', action='store_true')

    for name in ('freeze', 'verify-freeze', 'fit', 'evaluate'):
        sp = sub.add_parser(name)
        _add_common(sp)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2-outputs', action='store_true')
        elif name == 'fit':
            sp.add_argument('--epochs', type=int, default=EPOCHS)
            sp.add_argument('--moves-per-section', type=int, default=MOVES_PER_SECTION_PER_EPOCH)
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv91_results_path=args.mv91_results,
        mv94_dir=args.mv94_dir,
        units_path=args.units_path,
        vectors_dir=args.vectors_dir,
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
        res = fit(**common, epochs=args.epochs, moves_per_section=args.moves_per_section)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_items': res['n_items'],
            'wall_seconds': res['wall_seconds'],
            'latency_median_ms': res['latency_median_ms'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
