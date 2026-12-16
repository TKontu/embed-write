"""MV-98: D-112 Self-Supervised Trained Section-Level Missing-Move Detector (ModernBERT-base 149M).

Tests whether a fast-layer ``ModernBERT-base`` (149M) section-level missing-move detector — reading
the full remaining section prose (``max_length = 2048``, mean-pooled strictly over valid non-pad,
non-special tokens -> linear ``768 -> 8`` binary missing-move head) and trained strictly on
synthetic single-role move deletions generated ONLY from ``fold != k`` training documents (zero
human labels, zero document leakage, 100% offline I9, $0.00 USD) — and its strictly OOF 2-feature
L2-logistic combination with MV-91/MV-93's ``hybrid_oof`` (``hybrid_trained_cooc_oof``) operationally
rescue G-05 missing-move flagging (``precision_at_r50 >= 0.70``, ``recall_at_r50 >= 0.50``,
``unperturbed_ff_per_doc_at_r50 <= 1.0``, ``recall_at_1ff``, ``pr_auc``) on MV-91/MV-93's exact
293-section / 2,344-pair denominator (1,121 deleted positives + 1,223 naturally absent negatives
across 24 docs / 5 verbatim folds, plus ``len_gated_ge8`` 206-section subset: 883 pos + 765 neg;
``length_base_rate``, ``mv84_move_cooc``, ``bge_topic``, and ``hybrid_oof`` parity-checked
``<= 1e-12`` vs mv91/mv93, private ``test_half`` completely untouched), plus LY-01
(``< 100 ms/section``) single-section RTX 3090 latency & pure-inference ``peak_vram_mb``.

Strictly LLM-built/provisional (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115,
I9) — NOT a G-05 pass, NOT MV-46's final operator-edited scheme, carries zero expert/operator
judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 17 pinned
upstream artifacts as raw bytes. They NEVER parse any upstream JSON/JSONL, NEVER call ``numpy.load``,
NEVER load model weights, NEVER read real corpus text, labels, predictions, vectors, or metrics, and
run 0 GPU fits ($0.00 USD). Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv98-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_trained_missing_move_detector freeze --out /work/embed-write/output/moves/mv98-r313
    python -m experiments.d112_trained_missing_move_detector verify-freeze --out /work/embed-write/output/moves/mv98-r313
    python -m experiments.d112_trained_missing_move_detector fit --out /work/embed-write/output/moves/mv98-r313
    python -m experiments.d112_trained_missing_move_detector evaluate --out /work/embed-write/output/moves/mv98-r313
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
from typing import Callable

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_5x_g05_operational_rescue as rescue
from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from experiments import d112_two_layer_slow_verifier as tv
from experiments import d116_public_ood_eval as ood
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-98'
GATE = 'd112_trained_missing_move_detector'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-trained-missing-move-detector-v1'

MV84_DIR = rescue.MV84_DIR
MV91_RESULTS_PATH = rescue.MV91_RESULTS_PATH
MV93_RESULTS_PATH = rescue.OUT / 'results.json'
UNITS_PATH = rescue.UNITS_PATH
VECTORS_DIR = rescue.VECTORS_DIR
MODEL_DIR = Path('/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8')
TRAIN_PYTHON = Path('/work/embed-write-train/venv/bin/python')
OUT = Path('/work/embed-write/output/moves/mv98-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)
STEP2_ONLY_FILES = ('oof_predictions.npz', 'fit_summary.json', 'latency.json', 'results.json')

MV84_FILES = (
    'freeze.json',
    'plan.json',
    'predictions.npz',
    'predictions.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
    'slice_map.json',
)
MV91_FILES = ('results.json',)
MV93_FILES = ('results.json',)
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
    'mv84': dict(g05.MV84_SHA256),
    'mv91': dict(rescue.MV91_SHA256),
    'mv93': {
        'results.json': '4c98a76306ab91c23fb77436b49e5f51f67762ece55aac75c43fe48c1979c5ff',
    },
    'v3_units': dict(pr.V3_UNITS_SHA256),
    'v3_vectors': dict(pr.V3_VECTORS_SHA256),
    'modernbert_base': {
        'config.json': '1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f',
        'model.safetensors': '340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9',
        'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
        'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
        'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
    },
}

SUBSTANTIVE_ROLES = g05.SUBSTANTIVE_ROLES  # 8
N_FOLDS = rescue.N_FOLDS                    # 5
TRAIN_SEED = 98000
BOOT_SEED = 98100
BOOTSTRAP_DRAWS = 2000

# Model & training hyperparameters (K=1 seed per fold: TRAIN_SEED + fold)
MAX_LENGTH = 2048
EPOCHS = 4
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.10
DROPOUT = 0.10
SECTIONS_PER_UPDATE = 8
MAX_GRAD_NORM = 1.0
POS_WEIGHT_MAX = 10.0
LATENCY_WARMUP_SECTIONS = 10
LATENCY_BUDGET_MS = 100.0

HYBRID_LOGISTIC_LAMBDA = 1.0
LOGISTIC_GTOL = rescue.LOGISTIC_GTOL
LOGISTIC_MAX_ITER = rescue.LOGISTIC_MAX_ITER
PARITY_ATOL = rescue.PARITY_ATOL
STD_ATOL = rescue.STD_ATOL
TIE_ATOL = rescue.TIE_ATOL

G05_MIN_PRECISION = rescue.G05_MIN_PRECISION
G05_MIN_RECALL = rescue.G05_MIN_RECALL
G05_MAX_FF_PER_DOC = rescue.G05_MAX_FF_PER_DOC

PART_B_BASE_ARMS = ('length_base_rate', 'mv84_move_cooc', 'bge_topic', 'hybrid_oof')
MV93_GE8_PARITY_ARMS = ('hybrid_oof', 'mv84_move_cooc', 'length_base_rate')
ALL_EVAL_ARMS = (
    'length_base_rate',
    'mv84_move_cooc',
    'bge_topic',
    'hybrid_oof',
    'trained_modernbert_base',
    'hybrid_trained_cooc_oof',
)

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 self-supervised trained section-level missing-move detector '
    '(ModernBERT-base 149M, 5-fold doc-held-out CV, Round 191, D-023, D-034, D-039, D-069, D-081, D-102, '
    'D-108, D-110, D-112, D-115, I9) on MV-91/MV-93 exact 293-section / 2,344-pair denominator '
    '(1,121 deleted positives + 1,223 naturally absent negatives across 24 docs / 5 verbatim folds, '
    'plus len_gated_ge8 206-section subset: 883 pos + 765 neg). NOT a G-05 pass and NOT MV-46 final '
    'operator-edited scheme; carries zero expert/operator judgment; keeps private test_half completely '
    'untouched; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-98 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
    'requires_gq_gpu_lease_and_offline_env': (
        'Step 2 fit must run under gq -c "gpu.3090:12GB cpu:4" with HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 '
        'USE_HUB_KERNELS=NO and matching thread caps (D-069, D-081, I9).'
    ),
}

VERDICT_RULES = {
    'trained_missing_move_g05_verdict': {
        'target': (
            'arms {trained_modernbert_base, hybrid_trained_cooc_oof} vs hybrid_oof & length_base_rate '
            'on exact 293-section / 2,344-pair denominator'
        ),
        'rescues_missing_move_to_g05_bar': (
            'trained_modernbert_base OR hybrid_trained_cooc_oof achieves precision_at_r50 >= 0.70 '
            'AND recall_at_r50 >= 0.50 AND unperturbed_ff_per_doc_at_r50 <= 1.0 '
            'AND beats length_base_rate on pr_auc (ci_lo > 0.0)'
        ),
        'beats_hybrid_oof_below_g05_bar': (
            'neither clears G-05 bar, AND at least one of {trained_modernbert_base, hybrid_trained_cooc_oof} '
            'beats hybrid_oof on delta_pr_auc (ci_lo > 0.0) OR delta_recall_at_1ff (ci_lo > 0.0) '
            'without hurting the other (ci_hi >= 0.0)'
        ),
        'fails_to_beat_hybrid_oof': 'otherwise',
    },
    'hybrid_cooc_gain_verdict': {
        'target': (
            'strictly OOF 2-feature L2-logistic hybrid_trained_cooc_oof vs '
            'components {hybrid_oof, trained_modernbert_base}'
        ),
        'hybrid_beats_both_components': (
            'hybrid_trained_cooc_oof beats BOTH hybrid_oof (delta_pr_auc ci_lo > 0.0) '
            'AND trained_modernbert_base (delta_pr_auc ci_lo > 0.0)'
        ),
        'trained_alone_sufficient': (
            'not above, AND trained_modernbert_base beats hybrid_oof (delta_pr_auc ci_lo > 0.0) '
            'AND hybrid_trained_cooc_oof does not beat trained_modernbert_base (delta_pr_auc ci_lo <= 0.0)'
        ),
        'cooc_dominates_or_mixed': 'otherwise',
    },
    'trained_latency_viability_verdict': {
        'target': (
            'LY-01 live fold-0 pure-inference CUDA section latency '
            '(batch_size=1, torch.cuda.synchronize(), 10 warmup + 293 sections)'
        ),
        'fail_closed': (
            'raises ValueError if median_ms_per_section is None, bool, non-numeric, non-finite (NaN/inf), or <= 0.0'
        ),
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
        Path(pr.__file__).name: mtm._sha256_file(pr.__file__),
        Path(ood.__file__).name: mtm._sha256_file(ood.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-98 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_trained_missing_move_detector verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'fit': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:12GB cpu:4" -e 30m -n "embed-write MV-98 Step 2 fit" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 '
            f'{TRAIN_PYTHON} -m experiments.d112_trained_missing_move_detector fit '
            f'--out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-98 Step 2 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_trained_missing_move_detector evaluate '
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
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Hash all 17 pinned upstream files as raw bytes ONLY. ZERO JSON/JSONL parsing, ZERO np.load, ZERO weights."""
    mv84_dir = Path(mv84_dir)
    mv91_results_path = Path(mv91_results_path)
    mv93_results_path = Path(mv93_results_path)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)
    model_dir = Path(model_dir)

    if not model_dir.is_dir():
        raise SystemExit(f'refused: local ModernBERT-base directory missing: {model_dir}')

    exp = expected_sha256 or {}
    groups: list[tuple[str, Path, tuple[str, ...]]] = [
        ('mv84', mv84_dir, MV84_FILES),
        ('mv91', mv91_results_path.parent, (mv91_results_path.name,)),
        ('mv93', mv93_results_path.parent, (mv93_results_path.name,)),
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
    mv93_results_path: Path = MV93_RESULTS_PATH,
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
        mv93_results_path=mv93_results_path,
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
        'mv93_results_parsed': False,
        'cloud_spend_usd': 0.0,
        'model_spec': {
            'architecture': 'ModernBERT-base',
            'params_m': 149,
            'hidden_size': 768,
            'head': 'linear_binary_missing_move_head_768_to_8',
            'n_substantive_roles': SUBSTANTIVE_ROLES,
            'pooling': 'mean_pool_valid_non_pad_non_special_tokens',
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
            'views_per_eligible_section': 'all_single_role_deletions_plus_unperturbed_view',
            'eligible_section_role_count_range': [2, 7],
            'epochs': EPOCHS,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_share': WARMUP_SHARE,
            'dropout': DROPOUT,
            'sections_per_update': SECTIONS_PER_UPDATE,
            'max_grad_norm': MAX_GRAD_NORM,
            'loss': 'masked_BCEWithLogitsLoss_absent_roles_only_pos_weight_clamped',
            'pos_weight_max': POS_WEIGHT_MAX,
        },
        'evaluation_spec': {
            'denominator': 'exact_mv91_mv93_part_b_293_sections_2344_pairs',
            'expected_n_sections': 293,
            'expected_n_total': 2344,
            'expected_n_pos': 1121,
            'expected_n_neg': 1223,
            'expected_n_docs': 24,
            'len_gated_ge8_expected': {
                'n_sections': 206,
                'n_pos': 883,
                'n_neg': 765,
            },
            'arms': list(ALL_EVAL_ARMS),
            'hybrid_features': ['hybrid_oof', 'trained_modernbert_base'],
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
            'pure_inference_vram_reset': True,
            'timing_scope': 'gpu_forward_pass_with_h2d_copy_after_pretokenization',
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
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-98 Step 1 freeze (RAW-BYTE HASHING ONLY, ZERO reads/np.load/weights)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv98/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    for flag in (
        'step2_run',
        'model_weights_loaded',
        'np_load_called',
        'upstream_contents_read',
        'mv91_results_parsed',
        'mv93_results_parsed',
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
    req_groups = {'mv84', 'mv91', 'mv93', 'v3_units', 'v3_vectors', 'modernbert_base'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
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


# --- Pure-Python / NumPy Section Prose Rendering, Token Pooling & Synthetic Deletion Views -----------------------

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


def render_section_prose(
    paragraphs: list[list[str]],
    sent_roles: dict[tuple[int, int], int],
    delete_role: int | None = None,
) -> str:
    """Render remaining eval-sentence section prose in reading order after deleting ``delete_role``."""
    kept_paras: list[str] = []
    for p_i, sents in enumerate(paragraphs):
        kept_sents: list[str] = []
        for s_i, text in enumerate(sents):
            role = sent_roles.get((p_i, s_i))
            if role is None:
                continue
            if delete_role is not None and role == delete_role:
                continue
            stripped = str(text).strip()
            if stripped:
                kept_sents.append(stripped)
        if kept_sents:
            kept_paras.append(' '.join(kept_sents))
    return '\n\n'.join(kept_paras)


def pool_valid_tokens_numpy(
    hidden_states: np.ndarray,
    attention_mask: np.ndarray,
    special_tokens_mask: np.ndarray,
) -> np.ndarray:
    """Mean-pool (T, D) token states strictly over valid non-pad, non-special tokens (attn==1 & special==0)."""
    h = np.asarray(hidden_states, dtype=np.float64)
    attn = np.asarray(attention_mask, dtype=np.int64)
    special = np.asarray(special_tokens_mask, dtype=np.int64)
    if h.ndim != 2 or attn.ndim != 1 or special.ndim != 1 or not (h.shape[0] == attn.shape[0] == special.shape[0]):
        raise ValueError(
            f'shape mismatch in pool_valid_tokens_numpy: h={h.shape}, attn={attn.shape}, special={special.shape}'
        )
    valid = (attn == 1) & (special == 0)
    if not np.any(valid):
        raise ValueError('no valid non-pad, non-special tokens to pool')
    return h[valid].mean(axis=0)


def generate_synthetic_deletion_views(
    sections: list[dict],
    *,
    held_out_fold: int,
    epoch: int,
    seed: int,
) -> list[dict]:
    """Generate deterministic self-supervised single-role deletion + unperturbed views strictly from fold != k."""
    eligible = [s for s in sections if 2 <= len(s['m_set']) <= 7]
    train_secs = [s for s in eligible if int(s['fold']) != int(held_out_fold)]
    val_secs = [s for s in eligible if int(s['fold']) == int(held_out_fold)]
    assert_zero_doc_leakage([s['doc'] for s in train_secs], [s['doc'] for s in val_secs])

    rng = random.Random(int(seed) * 1009 + int(epoch) * 37 + 13)
    views: list[dict] = []

    for sec in train_secs:
        m_set = set(int(r) for r in sec['m_set'])
        # (i) Every single-role deletion view sec \ {r} for r in M(sec)
        for del_r in sorted(m_set):
            text = render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=del_r)
            if not text.strip():
                continue
            targets = [1.0 if j == del_r else 0.0 for j in range(SUBSTANTIVE_ROLES)]
            # Absent roles in sec \ {del_r}: del_r itself + all r' not in m_set; present roles masked out!
            loss_mask = [(j == del_r) or (j not in m_set) for j in range(SUBSTANTIVE_ROLES)]
            views.append({
                'doc': sec['doc'],
                'section': sec['section'],
                'fold': int(sec['fold']),
                'deleted_role': int(del_r),
                'm_set': sorted(m_set),
                'text': text,
                'targets': targets,
                'loss_mask': loss_mask,
            })

        # (ii) Unperturbed view sec (all absent roles have target 0.0; present roles masked out!)
        text_u = render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=None)
        if text_u.strip():
            targets_u = [0.0] * SUBSTANTIVE_ROLES
            loss_mask_u = [j not in m_set for j in range(SUBSTANTIVE_ROLES)]
            views.append({
                'doc': sec['doc'],
                'section': sec['section'],
                'fold': int(sec['fold']),
                'deleted_role': None,
                'm_set': sorted(m_set),
                'text': text_u,
                'targets': targets_u,
                'loss_mask': loss_mask_u,
            })

    rng.shuffle(views)
    return views


def measure_pure_inference_latency(
    items: list,
    forward_fn: Callable[[object], None],
    *,
    warmup_count: int = LATENCY_WARMUP_SECTIONS,
    cleanup_fn: Callable[[], None] | None = None,
    reset_peak_fn: Callable[[], None] | None = None,
    sync_fn: Callable[[], None] | None = None,
    peak_vram_mb_fn: Callable[[], float] | None = None,
) -> dict:
    """Run pure-inference LY-01 latency benchmark strictly AFTER cleanup and CUDA peak-memory reset."""
    if not items:
        raise ValueError('measure_pure_inference_latency requires at least 1 section')
    if cleanup_fn is not None:
        cleanup_fn()
    if reset_peak_fn is not None:
        reset_peak_fn()

    n_warm = min(int(warmup_count), len(items))
    for item in items[:n_warm]:
        forward_fn(item)
    if sync_fn is not None:
        sync_fn()

    lat_ms: list[float] = []
    for item in items:
        if sync_fn is not None:
            sync_fn()
        t0 = time.perf_counter()
        forward_fn(item)
        if sync_fn is not None:
            sync_fn()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(lat_ms, dtype=np.float64)
    peak_vram = float(peak_vram_mb_fn()) if peak_vram_mb_fn is not None else 0.0
    return {
        'n_warmup': n_warm,
        'n_sections': len(items),
        'median_ms_per_section': float(np.median(lat_arr)),
        'p95_ms_per_section': float(np.percentile(lat_arr, 95)),
        'mean_ms_per_section': float(np.mean(lat_arr)),
        'share_sections_under_100ms': float(np.mean(lat_arr <= LATENCY_BUDGET_MS)),
        'peak_vram_mb': peak_vram,
    }


# --- Step 2 Shared Loader & Exact MV-91/MV-93 Part B Denominator Builder ------------------------------------------

def _load_mv84_sections_for_part_b(
    mv84_dir: Path,
    units_path: Path,
    vectors_dir: Path,
) -> tuple[list[dict], list[str], list[str], dict[str, int]]:
    """Load MV-84 records & section texts (Step 2 ONLY) in exact MV-91/MV-93 Part B structure."""
    plan = mtm._load_json(Path(mv84_dir) / 'plan.json', 'mv84/plan.json')
    role_classes = pd._extract_role_classes(plan, 'mv84')
    mark_names = pd._extract_mark_names(plan, 'mv84')
    if len(role_classes) != g05.NUM_ROLES:
        raise SystemExit(f'refused: expected {g05.NUM_ROLES} role classes in mv84/plan.json, got {len(role_classes)}')
    substantive_roles = list(role_classes[:SUBSTANTIVE_ROLES])

    records, all_docs, fold_of_doc = g05._load_mv84_aligned_records(
        Path(mv84_dir), Path(units_path), Path(vectors_dir), role_classes, mark_names,
    )
    sec_texts = tv._load_section_texts(Path(mv84_dir))

    by_sec: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        by_sec.setdefault((rec['doc'], rec['section']), []).append(rec)

    sections_mv84: list[dict] = []
    for sec_key in sorted(by_sec):
        doc, sec = sec_key
        fold = int(fold_of_doc[doc])
        if sec_key not in sec_texts:
            raise SystemExit(f'refused: missing section text in sections_compat.jsonl for {sec_key!r}')
        sent_roles = {
            (int(r['para_idx']), int(r['in_para_idx'])): int(r['mv84_role_idx'])
            for r in by_sec[sec_key]
        }
        m_recs = [
            {**r, 'hard_role_idx': int(r['mv84_role_idx'])}
            for r in by_sec[sec_key]
            if int(r['mv84_role_idx']) < SUBSTANTIVE_ROLES
        ]
        m_set = {int(r['hard_role_idx']) for r in m_recs}
        if m_set:
            sections_mv84.append({
                'doc': doc,
                'section': sec,
                'fold': fold,
                'paragraphs': [list(p) for p in sec_texts[sec_key]],
                'sent_roles': sent_roles,
                'recs': m_recs,
                'm_set': m_set,
            })

    return sections_mv84, substantive_roles, all_docs, fold_of_doc


def _build_part_b_eval_pairs(sections_mv84: list[dict], *, n_folds: int = N_FOLDS) -> list[dict]:
    """Build exact MV-91/MV-93 Part B evaluation pairs in verbatim (fold -> role -> elig_va section) order."""
    pairs: list[dict] = []
    for k in range(n_folds):
        elig_va = [s for s in sections_mv84 if int(s['fold']) == k and 2 <= len(s['m_set']) <= 7]
        for r in range(SUBSTANTIVE_ROLES):
            for sec in elig_va:
                m_set = sec['m_set']
                if r in m_set:
                    sub = [rec for rec in sec['recs'] if int(rec['hard_role_idx']) != r]
                    if not sub:
                        continue
                    is_pos = 1
                else:
                    is_pos = 0
                item_id = f'B_{sec["doc"]}__{sec["section"]}__r{r}__{"pos" if is_pos else "neg"}'
                pairs.append({
                    'item_id': item_id,
                    'doc': sec['doc'],
                    'section': sec['section'],
                    'fold': k,
                    'role': r,
                    'y': is_pos,
                    'orig_len': len(sec['recs']),
                })
    return pairs


def _compute_part_b_base_scores(
    sections_mv84: list[dict],
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
) -> dict:
    """Compute verbatim MV-91/MV-93 Part B OOF scores (length_base_rate, mv84_move_cooc, bge_topic, hybrid_oof)."""
    fitted_models: dict[tuple[str, int, int], dict] = {}
    hyb_folds: dict[str, dict] = {}

    for k in range(n_folds):
        tr_secs = [s for s in sections_mv84 if int(s['fold']) != k]
        for arm in ('length_base_rate', 'mv84_move_cooc', 'bge_topic'):
            for r in range(SUBSTANTIVE_ROLES):
                fitted_models[(arm, k, r)] = rescue._fit_part_b_role_model(tr_secs, r, arm)

        tr_folds_list = [f for f in range(n_folds) if f != k]
        in_move_l: list[float] = []
        in_bge_l: list[float] = []
        in_y_l: list[int] = []
        for f_in in tr_folds_list:
            in_tr = [s for s in tr_secs if int(s['fold']) != f_in]
            in_va = [s for s in tr_secs if int(s['fold']) == f_in and 2 <= len(s['m_set']) <= 7]
            for r in range(SUBSTANTIVE_ROLES):
                lm, ym, _ = g05._fit_and_predict_role_fold(in_tr, in_va, r, 'mv84_move_cooc', use_teacher=False)
                lb, yb, _ = g05._fit_and_predict_role_fold(in_tr, in_va, r, 'bge_topic', use_teacher=False)
                if len(lm) == 0:
                    continue
                if not np.array_equal(ym, yb):
                    raise SystemExit('refused: Part B inner-LOFO alignment mismatch')
                in_move_l.extend(lm.tolist())
                in_bge_l.extend(lb.tolist())
                in_y_l.extend(ym.tolist())

        in_move = np.asarray(in_move_l, dtype=np.float64)
        in_bge = np.asarray(in_bge_l, dtype=np.float64)
        in_y = np.asarray(in_y_l, dtype=np.int8)
        mu_m = float(np.mean(in_move)) if len(in_move) else 0.0
        sd_m = float(np.std(in_move, ddof=0)) if len(in_move) else 1.0
        sd_m = sd_m if (math.isfinite(sd_m) and sd_m > STD_ATOL) else 1.0
        mu_b = float(np.mean(in_bge)) if len(in_bge) else 0.0
        sd_b = float(np.std(in_bge, ddof=0)) if len(in_bge) else 1.0
        sd_b = sd_b if (math.isfinite(sd_b) and sd_b > STD_ATOL) else 1.0

        zm = (in_move - mu_m) / sd_m
        zb = (in_bge - mu_b) / sd_b
        best_w = float(g05.HYBRID_W_GRID[0])
        best_pr = -1.0
        for w in g05.HYBRID_W_GRID:
            wf = float(w)
            pv = g05.compute_pr_auc(wf * zm + (1.0 - wf) * zb, in_y)
            pnum = -1.0 if pv is None else float(pv)
            if pnum > best_pr + TIE_ATOL:
                best_pr = pnum
                best_w = wf

        hyb_folds[str(k)] = {
            'w_star': best_w,
            'inner_oof_pr_auc': None if best_pr < 0.0 else best_pr,
            'mu_move': mu_m,
            'sigma_move': sd_m,
            'mu_bge': mu_b,
            'sigma_bge': sd_b,
        }

    def _score_subset(arm: str, k: int, r: int, sub_recs: list[dict]) -> float:
        if arm in ('length_base_rate', 'mv84_move_cooc', 'bge_topic'):
            lg = rescue._predict_part_b_role_model(fitted_models[(arm, k, r)], sub_recs)
            return float(g05._sigmoid(lg))
        if arm == 'hybrid_oof':
            lm = rescue._predict_part_b_role_model(fitted_models[('mv84_move_cooc', k, r)], sub_recs)
            lb = rescue._predict_part_b_role_model(fitted_models[('bge_topic', k, r)], sub_recs)
            hf = hyb_folds[str(k)]
            z = hf['w_star'] * ((lm - hf['mu_move']) / hf['sigma_move']) + (1.0 - hf['w_star']) * (
                (lb - hf['mu_bge']) / hf['sigma_bge']
            )
            return float(g05._sigmoid(z))
        raise SystemExit(f'refused: unknown Part B arm {arm!r}')

    raw_scores: dict[str, list[float]] = {a: [] for a in PART_B_BASE_ARMS}
    item_ids: list[str] = []
    docs_list: list[str] = []
    secs_list: list[str] = []
    folds_list: list[int] = []
    roles_list: list[int] = []
    y_list: list[int] = []
    orig_len_list: list[int] = []

    for k in range(n_folds):
        elig_va = [s for s in sections_mv84 if int(s['fold']) == k and 2 <= len(s['m_set']) <= 7]
        for r in range(SUBSTANTIVE_ROLES):
            for sec in elig_va:
                m_set = sec['m_set']
                if r in m_set:
                    sub = [rec for rec in sec['recs'] if int(rec['hard_role_idx']) != r]
                    if not sub:
                        continue
                    is_pos = 1
                else:
                    sub = sec['recs']
                    is_pos = 0
                item_ids.append(f'B_{sec["doc"]}__{sec["section"]}__r{r}__{"pos" if is_pos else "neg"}')
                docs_list.append(sec['doc'])
                secs_list.append(sec['section'])
                folds_list.append(k)
                roles_list.append(r)
                y_list.append(is_pos)
                orig_len_list.append(len(sec['recs']))
                for arm in PART_B_BASE_ARMS:
                    raw_scores[arm].append(_score_subset(arm, k, r, sub))

    elig_all = [s for s in sections_mv84 if 2 <= len(s['m_set']) <= 7]
    return {
        'item_ids': item_ids,
        'docs': docs_list,
        'sections': secs_list,
        'folds': np.asarray(folds_list, dtype=np.int64),
        'roles': np.asarray(roles_list, dtype=np.int64),
        'y': np.asarray(y_list, dtype=np.int8),
        'orig_len': np.asarray(orig_len_list, dtype=np.int64),
        'raw_scores': {a: np.asarray(v, dtype=np.float64) for a, v in raw_scores.items()},
        'hybrid_oof_folds': hyb_folds,
        'eligible_sections_all': len(elig_all),
        'eligible_sections_ge8': sum(1 for s in elig_all if len(s['recs']) >= 8),
    }


# --- Step 2a: PyTorch ModernBERT-base 5-Fold OOF Training + Pure-Inference LY-01 Latency Benchmark ---------------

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


def _tokenize_section_prose(tokenizer, text: str, *, max_length: int = MAX_LENGTH):
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
        return_special_tokens_mask=True,
    )
    input_ids = enc['input_ids']
    attention_mask = enc['attention_mask']
    special_mask = enc['special_tokens_mask']
    was_truncated = False
    if len(input_ids) >= max_length:
        full_ids = tokenizer(
            text,
            truncation=False,
            add_special_tokens=True,
        )['input_ids']
        was_truncated = len(full_ids) > max_length
    return input_ids, attention_mask, special_mask, was_truncated


def _make_missing_move_detector(encoder, dropout: float = DROPOUT):
    import torch

    class ModernBERTMissingMoveDetector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.drop = torch.nn.Dropout(dropout)
            self.head = torch.nn.Linear(int(encoder.config.hidden_size), SUBSTANTIVE_ROLES)

        def forward(self, input_ids, attention_mask, special_tokens_mask, *, use_bf16: bool):
            cast = (
                torch.autocast(input_ids.device.type, dtype=torch.bfloat16)
                if use_bf16 else contextlib.nullcontext()
            )
            with cast:
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                states = out.last_hidden_state[0]
            valid = attention_mask[0].bool() & (~special_tokens_mask[0].bool())
            if not bool(valid.any().item()):
                raise ValueError('no valid non-pad, non-special tokens to pool')
            pooled = states[valid].float().mean(dim=0)
            return self.head(self.drop(pooled))

    return ModernBERTMissingMoveDetector()


def fit(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    epochs: int = EPOCHS,
) -> dict:
    """Step 2a: 5-fold doc-held-out self-supervised ModernBERT-base training + OOF inference + LY-01 latency."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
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

    sections_mv84, _, all_docs, _ = _load_mv84_sections_for_part_b(mv84_dir, units_path, vectors_dir)
    eligible_sections = [s for s in sections_mv84 if 2 <= len(s['m_set']) <= 7]
    eval_pairs = _build_part_b_eval_pairs(sections_mv84, n_folds=N_FOLDS)

    # Index eval pairs by (doc, section, role) -> pair index for exact OOF placement
    pair_idx_by_key: dict[tuple[str, str, int], int] = {
        (p['doc'], p['section'], int(p['role'])): idx
        for idx, p in enumerate(eval_pairs)
    }

    oof_logits = np.full(len(eval_pairs), np.nan, dtype=np.float64)
    fold_summaries: dict[str, dict] = {}
    total_train_trunc_views = 0
    total_eval_trunc_views = 0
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
        model = _make_missing_move_detector(encoder, dropout=DROPOUT).to(device)

        train_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) != fold})
        val_docs = sorted({s['doc'] for s in eligible_sections if int(s['fold']) == fold})
        assert_zero_doc_leakage(train_docs, val_docs)

        # Pre-generate all epochs' deterministic deletion views strictly from fold != k
        epoch_views = [
            generate_synthetic_deletion_views(
                eligible_sections, held_out_fold=fold, epoch=ep, seed=seed,
            )
            for ep in range(epochs)
        ]

        # Per-role pos_weight strictly from fold != k masked training positions, clamped to [1.0, POS_WEIGHT_MAX]
        pos_counts = np.zeros(SUBSTANTIVE_ROLES, dtype=np.float64)
        neg_counts = np.zeros(SUBSTANTIVE_ROLES, dtype=np.float64)
        for ep_v in epoch_views:
            for ex in ep_v:
                for r in range(SUBSTANTIVE_ROLES):
                    if ex['loss_mask'][r]:
                        if ex['targets'][r] >= 0.5:
                            pos_counts[r] += 1.0
                        else:
                            neg_counts[r] += 1.0
        pos_weight_vals = [
            float(min(max(neg_counts[r] / max(1.0, pos_counts[r]), 1.0), POS_WEIGHT_MAX))
            for r in range(SUBSTANTIVE_ROLES)
        ]
        pos_weight_t = torch.tensor(pos_weight_vals, dtype=torch.float32, device=device)

        opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        total_updates = max(1, sum(math.ceil(len(ep_v) / SECTIONS_PER_UPDATE) for ep_v in epoch_views))
        warmup_updates = math.ceil(total_updates * WARMUP_SHARE)

        def _lr_scale(step_i: int) -> float:
            if warmup_updates > 0 and step_i < warmup_updates:
                return (step_i + 1) / warmup_updates
            return max(0.0, (total_updates - step_i) / max(1, total_updates - warmup_updates))

        step_done = 0
        epoch_losses: list[float] = []
        fold_train_trunc = 0
        fold_eval_trunc = 0
        ids_t = attn_t = spec_t = y_t = mask_t = logits = raw_bce = loss = None

        for ep_v in epoch_views:
            model.train()
            ep_loss_vals: list[float] = []
            for start in range(0, len(ep_v), SECTIONS_PER_UPDATE):
                batch = ep_v[start:start + SECTIONS_PER_UPDATE]
                opt.zero_grad(set_to_none=True)
                had_valid = False
                for ex in batch:
                    in_ids, attn, spec, was_tr = _tokenize_section_prose(
                        tokenizer, ex['text'], max_length=MAX_LENGTH,
                    )
                    if was_tr:
                        fold_train_trunc += 1
                    mask_t = torch.tensor(ex['loss_mask'], dtype=torch.bool, device=device)
                    if not bool(mask_t.any().item()):
                        continue
                    ids_t = torch.tensor([in_ids], dtype=torch.long, device=device)
                    attn_t = torch.tensor([attn], dtype=torch.long, device=device)
                    spec_t = torch.tensor([spec], dtype=torch.long, device=device)
                    y_t = torch.tensor(ex['targets'], dtype=torch.float32, device=device)
                    logits = model(ids_t, attn_t, spec_t, use_bf16=use_bf16)
                    raw_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, y_t, pos_weight=pos_weight_t, reduction='none',
                    )
                    loss = raw_bce[mask_t].mean() / float(len(batch))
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

        # Free optimizer, gradients, and last-step GPU tensors before eval and LY-01
        for param in model.parameters():
            param.grad = None
        del opt, pos_weight_t, ids_t, attn_t, spec_t, y_t, mask_t, logits, raw_bce, loss
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        # Held-out fold k inference on exact MV-91/MV-93 293-section / 2,344-pair denominator
        model.eval()
        val_sections = [s for s in eligible_sections if int(s['fold']) == fold]
        with torch.no_grad():
            for sec in val_sections:
                m_set = sec['m_set']
                # 1. Unperturbed section forward pass -> all absent r' not in m_set (y=0 negatives)
                text_u = render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=None)
                in_ids_u, attn_u, spec_u, was_tr_u = _tokenize_section_prose(
                    tokenizer, text_u, max_length=MAX_LENGTH,
                )
                if was_tr_u:
                    fold_eval_trunc += 1
                ids_u = torch.tensor([in_ids_u], dtype=torch.long, device=device)
                attn_tu = torch.tensor([attn_u], dtype=torch.long, device=device)
                spec_tu = torch.tensor([spec_u], dtype=torch.long, device=device)
                logits_u = model(ids_u, attn_tu, spec_tu, use_bf16=use_bf16).detach().cpu().numpy()
                for r_neg in range(SUBSTANTIVE_ROLES):
                    if r_neg not in m_set:
                        pidx = pair_idx_by_key.get((sec['doc'], sec['section'], r_neg))
                        if pidx is not None:
                            oof_logits[pidx] = float(logits_u[r_neg])

                # 2. Single-role deletion forward pass for each r in m_set (y=1 positives)
                for r_pos in sorted(m_set):
                    pidx = pair_idx_by_key.get((sec['doc'], sec['section'], r_pos))
                    if pidx is None:
                        continue
                    text_p = render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=r_pos)
                    in_ids_p, attn_p, spec_p, was_tr_p = _tokenize_section_prose(
                        tokenizer, text_p, max_length=MAX_LENGTH,
                    )
                    if was_tr_p:
                        fold_eval_trunc += 1
                    ids_p = torch.tensor([in_ids_p], dtype=torch.long, device=device)
                    attn_tp = torch.tensor([attn_p], dtype=torch.long, device=device)
                    spec_tp = torch.tensor([spec_p], dtype=torch.long, device=device)
                    logits_p = model(ids_p, attn_tp, spec_tp, use_bf16=use_bf16).detach().cpu().numpy()
                    oof_logits[pidx] = float(logits_p[r_pos])

            # Pure-inference LY-01 latency benchmark using fold-0 checkpoint across all 293 eligible sections
            if fold == 0:
                pretok = [
                    _tokenize_section_prose(
                        tokenizer,
                        render_section_prose(sec['paragraphs'], sec['sent_roles'], delete_role=None),
                        max_length=MAX_LENGTH,
                    )[:3]
                    for sec in eligible_sections
                ]

                def _cleanup_cuda() -> None:
                    gc.collect()
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()

                def _reset_peak_cuda() -> None:
                    if device.type == 'cuda':
                        torch.cuda.reset_peak_memory_stats(device)

                def _sync_cuda() -> None:
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)

                def _fwd_one(tok_tuple: object) -> None:
                    in_ids_l, attn_l, spec_l = tok_tuple  # type: ignore[misc]
                    ids_l = torch.tensor([in_ids_l], dtype=torch.long, device=device)
                    attn_tl = torch.tensor([attn_l], dtype=torch.long, device=device)
                    spec_tl = torch.tensor([spec_l], dtype=torch.long, device=device)
                    _ = model(ids_l, attn_tl, spec_tl, use_bf16=use_bf16)

                def _peak_vram_mb() -> float:
                    if device.type == 'cuda':
                        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                    return 0.0

                lat_stats = measure_pure_inference_latency(
                    pretok,
                    _fwd_one,
                    warmup_count=LATENCY_WARMUP_SECTIONS,
                    cleanup_fn=_cleanup_cuda,
                    reset_peak_fn=_reset_peak_cuda,
                    sync_fn=_sync_cuda,
                    peak_vram_mb_fn=_peak_vram_mb,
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
                    'pure_inference_vram_reset': True,
                    'timing_scope': 'gpu_forward_pass_with_h2d_copy_after_pretokenization',
                    **lat_stats,
                }
                ood._atomic_json(out / 'latency.json', latency_payload)

        total_train_trunc_views += fold_train_trunc
        total_eval_trunc_views += fold_eval_trunc
        fold_summaries[str(fold)] = {
            'seed': seed,
            'n_train_docs': len(train_docs),
            'n_val_docs': len(val_docs),
            'n_val_sections': len(val_sections),
            'pos_weight_by_role': pos_weight_vals,
            'epoch_losses': epoch_losses,
            'n_train_truncated_views': fold_train_trunc,
            'n_eval_truncated_views': fold_eval_trunc,
            'wall_seconds': time.perf_counter() - fold_t0,
        }

        del model, encoder
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if not np.all(np.isfinite(oof_logits)):
        n_bad = int(np.sum(~np.isfinite(oof_logits)))
        raise SystemExit(f'refused: {n_bad} eval pairs missing finite OOF logits after 5-fold fit')

    oof_probs = g05._sigmoid(oof_logits)
    np.savez(
        out / 'oof_predictions.npz',
        item_ids=np.asarray([p['item_id'] for p in eval_pairs]),
        logits=oof_logits,
        probs=oof_probs,
        y=np.asarray([p['y'] for p in eval_pairs], dtype=np.int8),
        folds=np.asarray([p['fold'] for p in eval_pairs], dtype=np.int64),
        roles=np.asarray([p['role'] for p in eval_pairs], dtype=np.int64),
        orig_len=np.asarray([p['orig_len'] for p in eval_pairs], dtype=np.int64),
        doc_ids=np.asarray([p['doc'] for p in eval_pairs]),
        sec_ids=np.asarray([p['section'] for p in eval_pairs]),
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
        'n_pairs': len(eval_pairs),
        'n_pos': int(sum(p['y'] for p in eval_pairs)),
        'n_neg': int(sum(1 - p['y'] for p in eval_pairs)),
        'n_folds': N_FOLDS,
        'epochs': epochs,
        'n_truncated_views': total_train_trunc_views + total_eval_trunc_views,
        'n_train_truncated_views': total_train_trunc_views,
        'n_eval_truncated_views': total_eval_trunc_views,
        'wall_seconds': time.perf_counter() - t_start,
        'folds': fold_summaries,
        'latency_median_ms': latency_payload['median_ms_per_section'] if latency_payload else None,
        'peak_vram_mb': latency_payload['peak_vram_mb'] if latency_payload else None,
    }
    ood._atomic_json(out / 'fit_summary.json', summary)
    return summary


# --- Step 2b: Offline Evaluation, Parity, OOF 2-Feature Logistic, Bootstrap & 3-Axis Verdicts --------------------

def _fit_hybrid_trained_cooc_oof(
    hybrid_oof_scores: np.ndarray,
    trained_scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    lam: float = HYBRID_LOGISTIC_LAMBDA,
) -> tuple[np.ndarray, dict[str, dict]]:
    """Strictly OOF 2-feature Newton-IRLS L2 logistic [hybrid_oof, trained_modernbert_base], gtol=1e-12."""
    X = np.column_stack([
        np.asarray(hybrid_oof_scores, dtype=np.float64),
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
                f'refused: hybrid_trained_cooc_oof fit_logistic_l2 did not converge on fold {k} '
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
    full_arms: dict,
    ge8_arms: dict,
    mv91_results_path: Path,
    mv93_results_path: Path,
    *,
    atol: float = PARITY_ATOL,
) -> dict:
    """Assert <= 1e-12 parity on full 293-section arms (vs mv91 & mv93) and len_gated_ge8 arms (vs mv93)."""
    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )
    mv91_ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
    mv93_ref = mtm._load_json(Path(mv93_results_path), 'mv93/results.json')

    checks: list[tuple[str, dict, dict]] = []
    for arm in PART_B_BASE_ARMS:
        checks.append((
            f'mv91.full.{arm}',
            full_arms[arm],
            mv91_ref['part_b_missing_move']['raw_prob']['arms'][arm],
        ))
        checks.append((
            f'mv93.full.{arm}',
            full_arms[arm],
            mv93_ref['part_b_missing_move_rescue']['base_raw_prob']['arms'][arm],
        ))
    for arm in MV93_GE8_PARITY_ARMS:
        checks.append((
            f'mv93.len_gated_ge8.{arm}',
            ge8_arms[arm],
            mv93_ref['part_b_missing_move_rescue']['policies'][arm]['len_gated_ge8'],
        ))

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
    """Exhaustive 3-axis pre-registered verdicts for MV-98 (strictly fail-closed on None/NaN/non-positive latency)."""
    # 1. trained_missing_move_g05_verdict
    clears_g05 = False
    for arm_name in ('trained_modernbert_base', 'hybrid_trained_cooc_oof'):
        m = arms[arm_name]
        p50 = m['precision_at_r50']['figure']
        r50 = m['recall_at_r50']['figure']
        ff50 = m['unperturbed_ff_per_doc_at_r50']['figure']
        vs_base_lo = paired_diffs[f'{arm_name}_minus_length_base_rate']['delta_pr_auc']['ci_lo']
        if (
            g05._is_finite_num(p50)
            and g05._is_finite_num(r50)
            and g05._is_finite_num(ff50)
            and g05._is_finite_num(vs_base_lo)
            and float(p50) >= G05_MIN_PRECISION
            and float(r50) >= G05_MIN_RECALL
            and float(ff50) <= G05_MAX_FF_PER_DOC
            and float(vs_base_lo) > 0.0
        ):
            clears_g05 = True
            break

    def _beats_hybrid_oof_without_hurting_other(diff_key: str) -> bool:
        d = paired_diffs[diff_key]
        pr_lo = d['delta_pr_auc']['ci_lo']
        pr_hi = d['delta_pr_auc']['ci_hi']
        r1_lo = d['delta_recall_at_1ff']['ci_lo']
        r1_hi = d['delta_recall_at_1ff']['ci_hi']
        pr_beats = g05._is_finite_num(pr_lo) and float(pr_lo) > 0.0
        r1_beats = g05._is_finite_num(r1_lo) and float(r1_lo) > 0.0
        pr_no_hurt = g05._is_finite_num(pr_hi) and float(pr_hi) >= 0.0
        r1_no_hurt = g05._is_finite_num(r1_hi) and float(r1_hi) >= 0.0
        return (pr_beats and r1_no_hurt) or (r1_beats and pr_no_hurt)

    tr_beats_hyb = _beats_hybrid_oof_without_hurting_other('trained_modernbert_base_minus_hybrid_oof')
    hy_beats_hyb = _beats_hybrid_oof_without_hurting_other('hybrid_trained_cooc_oof_minus_hybrid_oof')

    if clears_g05:
        v_g05 = 'rescues_missing_move_to_g05_bar'
    elif tr_beats_hyb or hy_beats_hyb:
        v_g05 = 'beats_hybrid_oof_below_g05_bar'
    else:
        v_g05 = 'fails_to_beat_hybrid_oof'

    # 2. hybrid_cooc_gain_verdict
    hy_vs_hyb_pr_lo = paired_diffs['hybrid_trained_cooc_oof_minus_hybrid_oof']['delta_pr_auc']['ci_lo']
    hy_vs_tr_pr_lo = paired_diffs['hybrid_trained_cooc_oof_minus_trained_modernbert_base']['delta_pr_auc']['ci_lo']
    tr_vs_hyb_pr_lo = paired_diffs['trained_modernbert_base_minus_hybrid_oof']['delta_pr_auc']['ci_lo']

    hy_beats_hyb_pr = g05._is_finite_num(hy_vs_hyb_pr_lo) and float(hy_vs_hyb_pr_lo) > 0.0
    hy_beats_tr_pr = g05._is_finite_num(hy_vs_tr_pr_lo) and float(hy_vs_tr_pr_lo) > 0.0
    tr_beats_hyb_pr = g05._is_finite_num(tr_vs_hyb_pr_lo) and float(tr_vs_hyb_pr_lo) > 0.0

    if hy_beats_hyb_pr and hy_beats_tr_pr:
        v_hybrid = 'hybrid_beats_both_components'
    elif tr_beats_hyb_pr and not hy_beats_tr_pr:
        v_hybrid = 'trained_alone_sufficient'
    else:
        v_hybrid = 'cooc_dominates_or_mixed'

    # 3. trained_latency_viability_verdict (STRICTLY FAIL-CLOSED on None / NaN / inf / non-positive / bool)
    med_ms = latency.get('median_ms_per_section') if isinstance(latency, dict) else None
    if not _is_finite_positive_number(med_ms):
        raise ValueError(f'refused: invalid or missing median_ms_per_section in latency.json: {med_ms!r}')
    v_lat = 'under_100ms_per_section' if float(med_ms) <= LATENCY_BUDGET_MS else 'above_100ms_per_section'

    return {
        'trained_missing_move_g05_verdict': v_g05,
        'hybrid_cooc_gain_verdict': v_hybrid,
        'trained_latency_viability_verdict': v_lat,
    }


def _evaluate_denominator_slice(
    arm_scores: dict[str, np.ndarray],
    y_arr: np.ndarray,
    docs_list: list[str],
    folds_arr: np.ndarray,
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    arms = {
        name: rescue.evaluate_oof_operational_metrics_safe(
            sc, y_arr, docs_list, folds_arr,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        for name, sc in arm_scores.items()
    }
    paired_specs = [
        ('trained_modernbert_base_minus_length_base_rate', 'trained_modernbert_base', 'length_base_rate'),
        ('hybrid_trained_cooc_oof_minus_length_base_rate', 'hybrid_trained_cooc_oof', 'length_base_rate'),
        ('trained_modernbert_base_minus_hybrid_oof', 'trained_modernbert_base', 'hybrid_oof'),
        ('hybrid_trained_cooc_oof_minus_hybrid_oof', 'hybrid_trained_cooc_oof', 'hybrid_oof'),
        ('hybrid_trained_cooc_oof_minus_trained_modernbert_base', 'hybrid_trained_cooc_oof', 'trained_modernbert_base'),
    ]
    paired_diffs = {
        key: rescue.paired_operational_diff_bootstrap(
            arm_scores[a_name], arm_scores[b_name], y_arr, docs_list, folds_arr,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        for key, a_name, b_name in paired_specs
    }
    return {
        'n_total': int(len(y_arr)),
        'n_pos': int(np.sum(y_arr == 1)),
        'n_neg': int(np.sum(y_arr == 0)),
        'arms': arms,
        'paired_diffs': paired_diffs,
    }


def evaluate(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    mv93_results_path: Path = MV93_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    model_dir: Path = MODEL_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    check_parity: bool = True,
) -> dict:
    """Step 2b: Offline evaluation on exact MV-91/MV-93 293-section / 2,344-pair denominator + len_gated_ge8."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv91_results_path=mv91_results_path,
        mv93_results_path=mv93_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
        model_dir=model_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )

    fit_summary = mtm._load_json(out / 'fit_summary.json', 'mv98/fit_summary.json')
    if fit_summary.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: fit_summary.json freeze_sha256 mismatch')
    if fit_summary.get('zero_doc_leakage_verified') is not True:
        raise SystemExit('refused: fit_summary.json did not verify zero_doc_leakage')

    latency = mtm._load_json(out / 'latency.json', 'mv98/latency.json')
    if latency.get('freeze_sha256') != ver['freeze_sha256']:
        raise SystemExit('refused: latency.json freeze_sha256 mismatch')

    sections_mv84, substantive_roles, all_docs, fold_of_doc = _load_mv84_sections_for_part_b(
        mv84_dir, units_path, vectors_dir,
    )
    part_b = _compute_part_b_base_scores(
        sections_mv84, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=N_FOLDS,
    )

    with np.load(out / 'oof_predictions.npz', allow_pickle=False) as npz:
        pred_ids = [str(x) for x in npz['item_ids'].tolist()]
        pred_logits = np.asarray(npz['logits'], dtype=np.float64)
        pred_probs = np.asarray(npz['probs'], dtype=np.float64)
        pred_y = np.asarray(npz['y'], dtype=np.int8)
        pred_folds = np.asarray(npz['folds'], dtype=np.int64)
        pred_roles = np.asarray(npz['roles'], dtype=np.int64)
        pred_orig_len = np.asarray(npz['orig_len'], dtype=np.int64)
        pred_docs = [str(x) for x in npz['doc_ids'].tolist()]

    if pred_ids != part_b['item_ids']:
        raise SystemExit('refused: oof_predictions.npz item_ids do not match MV-91/MV-93 Part B denominator 1-to-1')
    if (
        not np.array_equal(pred_y, part_b['y'])
        or not np.array_equal(pred_folds, part_b['folds'])
        or not np.array_equal(pred_roles, part_b['roles'])
        or not np.array_equal(pred_orig_len, part_b['orig_len'])
        or pred_docs != part_b['docs']
    ):
        raise SystemExit('refused: oof_predictions.npz metadata mismatch against MV-91/MV-93 Part B denominator')
    if not np.all(np.isfinite(pred_logits)) or not np.all(np.isfinite(pred_probs)):
        raise SystemExit('refused: non-finite trained predictions in oof_predictions.npz')

    y_arr = part_b['y']
    folds_arr = part_b['folds']
    roles_arr = part_b['roles']
    orig_len_arr = part_b['orig_len']
    docs_list = part_b['docs']

    hybrid_trained_cooc, hybrid_trained_folds = _fit_hybrid_trained_cooc_oof(
        part_b['raw_scores']['hybrid_oof'], pred_probs, y_arr, folds_arr, n_folds=N_FOLDS,
    )

    full_arm_scores = {
        'length_base_rate': part_b['raw_scores']['length_base_rate'],
        'mv84_move_cooc': part_b['raw_scores']['mv84_move_cooc'],
        'bge_topic': part_b['raw_scores']['bge_topic'],
        'hybrid_oof': part_b['raw_scores']['hybrid_oof'],
        'trained_modernbert_base': pred_probs,
        'hybrid_trained_cooc_oof': hybrid_trained_cooc,
    }
    full_eval = _evaluate_denominator_slice(
        full_arm_scores, y_arr, docs_list, folds_arr,
        all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
    )

    ge8_mask = orig_len_arr >= 8
    ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]
    ge8_arm_scores = {name: sc[ge8_mask] for name, sc in full_arm_scores.items()}
    ge8_eval = _evaluate_denominator_slice(
        ge8_arm_scores, y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
        all_docs=all_docs, fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
    )

    parity = (
        _verify_parity(full_eval['arms'], ge8_eval['arms'], mv91_results_path, mv93_results_path)
        if check_parity
        else {'ok': True, 'checked_fields': 0, 'max_abs_diff': 0.0, 'atol': PARITY_ATOL}
    )

    # Per-role breakdown across all 8 substantive roles
    per_role_breakdown: dict[str, dict[str, dict]] = {}
    for arm in ('length_base_rate', 'hybrid_oof', 'trained_modernbert_base', 'hybrid_trained_cooc_oof'):
        per_role_breakdown[arm] = {}
        for r in range(SUBSTANTIVE_ROLES):
            r_name = substantive_roles[r]
            rmask = roles_arr == r
            r_docs = [d for d, keep in zip(docs_list, rmask) if keep]
            m_r = rescue.evaluate_oof_operational_metrics_safe(
                full_arm_scores[arm][rmask], y_arr[rmask], r_docs, folds_arr[rmask],
                all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=N_FOLDS, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
            )
            if arm != 'length_base_rate':
                m_r['delta_pr_auc_vs_base'] = rescue.paired_pr_auc_diff_bootstrap_safe(
                    full_arm_scores[arm][rmask], full_arm_scores['length_base_rate'][rmask],
                    y_arr[rmask], r_docs,
                    all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
                )
            if arm in ('trained_modernbert_base', 'hybrid_trained_cooc_oof'):
                m_r['delta_pr_auc_vs_hybrid_oof'] = rescue.paired_pr_auc_diff_bootstrap_safe(
                    full_arm_scores[arm][rmask], full_arm_scores['hybrid_oof'][rmask],
                    y_arr[rmask], r_docs,
                    all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED,
                )
            per_role_breakdown[arm][r_name] = m_r

    verdicts = evaluate_verdicts(full_eval['arms'], full_eval['paired_diffs'], latency)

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
        'n_docs': len(all_docs),
        'eligible_sections_all': part_b['eligible_sections_all'],
        'eligible_sections_ge8': part_b['eligible_sections_ge8'],
        'substantive_roles': substantive_roles,
        'parity_check': parity,
        'full_denominator': full_eval,
        'len_gated_ge8': ge8_eval,
        'per_role_breakdown': per_role_breakdown,
        'hybrid_oof_base_folds': part_b['hybrid_oof_folds'],
        'hybrid_trained_cooc_oof_folds': hybrid_trained_folds,
        'latency': latency,
        'verdicts': verdicts,
    }
    ood._atomic_json(out / 'results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-98: D-112 Self-Supervised Trained Section-Level Missing-Move Detector (ModernBERT-base)',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        p.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        p.add_argument('--mv93-results', type=Path, default=MV93_RESULTS_PATH)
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
        elif name == 'evaluate':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    rec = None if args.no_record else args.record
    common = dict(
        out=args.out,
        mv84_dir=args.mv84_dir,
        mv91_results_path=args.mv91_results,
        mv93_results_path=args.mv93_results,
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
        res = fit(**common, epochs=args.epochs)
        print(json.dumps({
            'ok': True,
            'row': ROW,
            'n_pairs': res['n_pairs'],
            'wall_seconds': res['wall_seconds'],
            'latency_median_ms': res['latency_median_ms'],
            'peak_vram_mb': res['peak_vram_mb'],
        }))
    elif args.cmd == 'evaluate':
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)
        print(json.dumps({'ok': True, 'parity_check': res['parity_check'], 'verdicts': res['verdicts']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
