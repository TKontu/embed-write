"""MV-88 Step 1: review-gated freeze of D-112 5x pooled ModernBERT-base (149M) multi-head encoder.

Completes the 2x2 Scaling (3x vs 5x) x Backbone (ModernBERT-base 149M vs ModernBERT-large 395M)
matrix and tests the G-04 fast-layer frontier by training ModernBERT-base (149M) on the exact
byte-for-byte identical 5x pooled dataset frozen by MV-84 (6,037 zero-overlap eval sentences across
24 non-MV-33 discovery docs, 7 areas, 327 unique ``(doc, sec)`` sections, 353 tokenized units,
7,241 total context sentences) from the four D-023-audited zero-overlap D-112 batches:
1. ``mv64-r313`` (24 docs, 61 sections, 1,220 sents; retired v2 role ``refute_or_reject`` masked
   while preserving all 9 shared marks),
2. ``mv67-r313`` (14 docs, 62 sections, 1,212 sents),
3. ``mv73-r313`` rolled-up (13 docs, 66 sections, 1,201 sents),
4. ``mv78-r313`` (9 docs, 180 unique sections, 2,404 sents; cross-checked against audited
   ``mv82-r313/{sections_compat.jsonl,table_compat.jsonl}``),

with 0 pairwise sentence-key overlap across all 6 pairs, 0 MV-33 doc overlap, 0 test-half doc
overlap, 24/24 + 9/9 verbatim folds, byte-for-byte SHA-256 identity of ``sections_compat.jsonl``,
``report_compat.json``, ``table_compat.jsonl``, and ``slice_map.json`` against ``mv84-r313/``,
and identical ``token_ids_sha256`` and ``targets_sha256``.

Uses the evidence-settled 5x ModernBERT-base (149M) training recipe:
- Local cached ``answerdotai/ModernBERT-base`` (149M, rev ``8949b909ec900327062f0ebf497f51aef5e6f0c8``),
- ``include_heading_and_para_marks = false`` (settled by audited MV-77 PR #1520),
- ``loss_weights = {'role': 1.0, each of 9 marks: 1/9}`` (sum 2.0, 1:1 role:marks, settled by MV-80),
- ``mark_pos_weights = {'boosted': 10.0}`` ONLY (settled by MV-81; ``scope_or_limitation`` and all
  7 passing marks kept at default 1.0),
- ``arms = ['shared']`` (15 base fits across 5 folds, at most 30 with replacements),
- ``lr = 1e-4`` (matching audited MV-69/MV-74/MV-75 ModernBERT-base), ``epochs = 24``,
  ``warmup_share = 0.1``, ``sections_per_update = 1``, ``weight_decay = 0.01``,
  ``betas = [0.9, 0.999]``, ``epsilon = 1e-8``, ``clip_grad_norm = 1.0``, ``dropout = 0.1``,
  ``stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}``,
- Fresh disjoint seeds ``BASE_SEEDS = [88001, 88002, 88003]``,
  ``REPLACEMENT_SEEDS = [88004, 88005, 88006]``, bootstrap seeds ``88100..88400``.

Strictly LLM-built provisional rehearsal (D-110, D-112, D-034) — NOT G-04 pass or MV-46's final
operator-edited scheme, carries zero expert/operator judgment, and decides nothing for MV-33,
MV-43, MV-44, or MV-46. Step 1 runs ZERO GPU fits and sends ZERO LLM requests (``$0.00`` USD).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_pooled_5x_base_rehearsal freeze --out /work/embed-write/output/moves/mv88-r313
    python -m experiments.d112_pooled_5x_base_rehearsal compare --out /work/embed-write/output/moves/mv88-r313

Memory: streams 6,037 eval sentences (7,241 context sentences across 327 unique sections) in O(N) memory.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_mv78_external_eval as d112ext
from experiments import d112_pooled_3x_large_rare_posweight_rehearsal as d112rpw
from experiments import d112_pooled_3x_large_rehearsal as d112p3l
from experiments import d112_pooled_3x_large_role2x_rehearsal as d112r2x
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_5x_large_rehearsal as d112p5l
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_inventory as mi
from experiments import preregistration

ROW = 'MV-88'
GATE = 'd112_pooled_5x_base_rehearsal'
MV64_DIR = d112p5l.MV64_DIR
MV67_DIR = d112p5l.MV67_DIR
MV73_DIR = d112p5l.MV73_DIR
MV78_DIR = d112p5l.MV78_DIR
MV68_DIR = d112p5l.MV68_DIR
MV69_DIR = d112p5l.MV69_DIR
MV74_DIR = d112p5l.MV74_DIR
MV75_DIR = d112p5l.MV75_DIR
MV76_DIR = d112p5l.MV76_DIR
MV82_DIR = d112p5l.MV82_DIR
MV84_DIR = d112p5l.OUT
MV33_DIR = d112p5l.MV33_DIR
OUT = Path('/work/embed-write/output/moves/mv88-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODERNBERT_BASE_REVISION = '8949b909ec900327062f0ebf497f51aef5e6f0c8'
MODERNBERT_BASE_DIR = d112p3.MODERNBERT_DIR
MODERNBERT_BASE_SHA256: dict[str, str] = dict(d112p3.MODERNBERT_SHA256)

MV64_SHA256 = dict(d112p5l.MV64_SHA256)
MV67_SHA256 = dict(d112p5l.MV67_SHA256)
MV73_SHA256 = dict(d112p5l.MV73_SHA256)
MV78_SHA256 = dict(d112p5l.MV78_SHA256)
MV74_TABLE_COMPAT_SHA256 = d112p5l.MV74_TABLE_COMPAT_SHA256
MV82_COMPAT_SHA256 = dict(d112p5l.MV82_COMPAT_SHA256)

MV84_COMPAT_SHA256: dict[str, str] = {
    'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
    'report_compat.json': '35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48',
    'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    'slice_map.json': '534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3',
}
EXPECTED_PLAN_TOKEN_IDS_SHA256 = '599a7ef4144ba61bd07e6a58281393b55b28a1d07d09baacc9fdfecf44496c78'
EXPECTED_PLAN_TARGETS_SHA256 = '6bb3c423dc4bffff4fb2a747709c4d956a46c8d2368e1e93387f2f747090c0af'

D112_V3_ROLES = d112p5l.D112_V3_ROLES
D112_V3_MARKS = d112p5l.D112_V3_MARKS
DROPPED_V2_ROLE = d112p5l.DROPPED_V2_ROLE
RARE_MARKS = d112p5l.RARE_MARKS
PASSING_MARKS = d112p5l.PASSING_MARKS

MV88_MARK_POS_WEIGHTS: dict[str, float] = {'boosted': 10.0}
ROLE_LOSS_WEIGHT = 1.0
TOTAL_MARK_LOSS_WEIGHT = 1.0
MV88_LOSS_WEIGHTS: dict[str, float] = {
    'role': ROLE_LOSS_WEIGHT,
    **{m: TOTAL_MARK_LOSS_WEIGHT / len(D112_V3_MARKS) for m in D112_V3_MARKS},
}

ARMS = ['shared']
INCLUDE_HEADING_AND_PARA_MARKS = False
SELECTED_LR = 1e-4
EPOCHS = 24
WARMUP_SHARE = 0.1
EXTRA_FOLDS_SEED = d112p5l.EXTRA_FOLDS_SEED
BASE_SEEDS = [88001, 88002, 88003]
REPLACEMENT_SEEDS = [88004, 88005, 88006]
BOOTSTRAP_SEED = 88100
SUBSET_BOOTSTRAP_SEEDS: dict[str, int] = {
    'mv75_3x': 88100,
    'pooled_5x': 88100,
    'mv67_subset': 88200,
    'mv78_subset': 88300,
    'pooled_5x_calibration': 88400,
}
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))
MIN_TRAIN_FLOOR = 0.60
THRESHOLD_GRID = list(d112cal.THRESHOLD_GRID)

MV75_3X_SLICES = d112p5l.MV75_3X_SLICES
ALL_5X_SLICES = d112p5l.ALL_5X_SLICES
_SHARED_HEADS = ['shared__role', *(f'shared__{m}' for m in D112_V3_MARKS)]

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-88 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2.'
    ),
}

STEP2_VERDICT_RULE = {
    'passing_marks': list(PASSING_MARKS),
    'rare_marks': list(RARE_MARKS),
    'role_min_delta_ci_hi': -0.02,
    'passing_mark_min_kappa': 0.60,
    'passing_mark_min_delta_ci_hi': -0.02,
    'min_significant_marks_for_scale': 3,
    'fast_vs_3x_large_margin': -0.02,
    'scaling_outcomes': [
        'base_scales_beyond_3x',
        'base_matches_3x_with_rare_or_calibrated_gain',
        'base_no_gain_over_3x_or_regressed',
    ],
    'fast_vs_3x_large_outcomes': [
        'base_5x_matches_or_beats_large_3x',
        'base_5x_narrows_but_trails_large_3x',
        'large_3x_still_beats_base_5x',
    ],
    'delta_best_definition': (
        'Each model fixes its winning operating point once on the full sample before bootstrapping '
        '(mv88_best_mode = "0.50" if pk0_full >= pko_full else "oof", finite beats NaN; likewise '
        'baseline_best_mode), and each bootstrap draw evaluates '
        'delta_best(w) = binary_kappa(p_best_pred, y_true, w) - binary_kappa(b_best_pred, y_true, w) '
        'with zero per-draw max().'
    ),
    'description': (
        'Pinned strictly to already-audited MV-75, MV-76, and MV-82 (optional mv84_5x_large_parity '
        'never enters evaluate_verdicts). non_regression_safe = (mv75_3x_vs_mv75 role delta_ci_hi >= -0.02) '
        'and all(mv88_kappa[m] >= 0.60 and delta_vs_mv75_ci_hi[m] >= -0.02 for m in PASSING_MARKS). '
        'scaling_verdict: base_scales_beyond_3x iff shared_train_floor.ok and non_regression_safe and '
        '(mv75_3x_vs_mv75_role_ci_lo > 0.0 or count(mv75_3x_vs_mv75_050_ci_lo[m] > 0.0 for m in 9 marks) >= 3 '
        'or (mv78_vs_mv82_mv75_role_ci_lo > 0.0 and mv75_3x_vs_mv75_role_delta >= 0.0)); '
        'base_matches_3x_with_rare_or_calibrated_gain iff not above and shared_train_floor.ok and '
        'non_regression_safe and (boosted_pr_auc_vs_mv75_ci_lo > 0.0 or scope_pr_auc_vs_mv75_ci_lo > 0.0 '
        'or any(oof_vs_050_ci_lo[m] > 0.0 for m in PASSING_MARKS on full 5x)); '
        'base_no_gain_over_3x_or_regressed otherwise. '
        'fast_vs_3x_large_verdict: base_5x_matches_or_beats_large_3x iff shared_train_floor.ok and '
        'mv75_3x_vs_mv76_role_ci_lo >= -0.02 and mv75_3x_vs_mv76_role_delta >= -0.02 and '
        'all(mv75_3x_vs_mv76_050_ci_hi[m] >= -0.02 for m in PASSING_MARKS); '
        'base_5x_narrows_but_trails_large_3x iff not above and shared_train_floor.ok and '
        'mv75_3x_vs_mv75_role_delta > 0.0 and mv75_3x_vs_mv76_role_delta < 0.0; '
        'large_3x_still_beats_base_5x otherwise.'
    ),
}

STEP2_COMPARISON_RULES = {
    'paired_bootstrap_draws': 2000,
    'bootstrap_seed': BOOTSTRAP_SEED,
    'subset_bootstrap_seeds': dict(SUBSET_BOOTSTRAP_SEEDS),
    'resampling_unit': 'document',
    'shared_train_floor_bar': MIN_TRAIN_FLOOR,
    'threshold_grid_size': len(THRESHOLD_GRID),
    'threshold_grid': list(THRESHOLD_GRID),
    'verdict_rule': copy.deepcopy(STEP2_VERDICT_RULE),
    'comparisons': [
        {
            'name': 'mv75_3x_subset_vs_mv75',
            'description': (
                'Paired MV-88 (5x ModernBERT-base) minus audited MV-75 (3x ModernBERT-base) on '
                'mv75_3x subset (24 docs / 3,633 sents, identical folds): all 10 shared__* heads '
                'at 0.50 + rare-mark calibrated t_oof & threshold-free PR-AUC/ROC-AUC.'
            ),
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
            'rare_marks': list(RARE_MARKS),
        },
        {
            'name': 'mv75_3x_subset_vs_mv76',
            'description': (
                'Paired MV-88 (5x fast ModernBERT-base 149M) minus audited MV-76 (3x slow '
                'ModernBERT-large 395M) on mv75_3x subset (24 docs / 3,633 sents, identical folds): '
                'all 10 shared__* heads at 0.50 + rare-mark PR-AUC/ROC-AUC (G-04 fast-vs-slow test).'
            ),
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
            'rare_marks': list(RARE_MARKS),
        },
        {
            'name': 'mv67_subset_scaling_curve',
            'description': (
                'Paired MV-88 (5x base) minus audited MV-69 (1x), MV-74 (2x), MV-75 (3x base), and '
                'MV-76 (3x large) on MV-67 subset (14 docs / 1,212 sents, identical folds).'
            ),
            'baseline_rows': ['MV-69', 'MV-74', 'MV-75', 'MV-76'],
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'mv78_subset_vs_mv82',
            'description': (
                'Paired MV-88 CV (trained on 5x folds != k) minus audited MV-82 zero-shot MV-75 '
                '(vs_mv82_mv75) AND minus audited MV-82 zero-shot MV-76 (vs_mv82_mv76) on MV-78 '
                'subset (9 docs / 2,404 sents, identical folds) across all 10 shared__* heads at 0.50.'
            ),
            'baseline_rows': ['MV-82 (MV-75 zero-shot)', 'MV-82 (MV-76 zero-shot)'],
            'baseline_dir': str(MV82_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv78_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'pooled_5x_full_calibration',
            'description': (
                'Full 5x (24 docs / 6,037 sents) shared__role + strict nested-CV per-mark threshold '
                'calibration (35-point grid 0.050..0.900 via d112_mark_threshold_calibration) on all '
                '9 marks with PR-AUC, ROC-AUC, Brier, ECE, and paired delta_oof_vs_050.'
            ),
            'bootstrap_seed_role': SUBSET_BOOTSTRAP_SEEDS['pooled_5x'],
            'bootstrap_seed_marks': SUBSET_BOOTSTRAP_SEEDS['pooled_5x_calibration'],
            'marks': list(D112_V3_MARKS),
        },
        {
            'name': 'mv84_5x_large_parity',
            'optional_diagnostic': True,
            'enters_verdict': False,
            'description': (
                'Optional diagnostic ONLY when --mv84-dir is passed with valid predictions.json: '
                'paired MV-88 (5x base 149M) minus MV-84 (5x large 395M) on full 6,037 sents '
                '(24 docs, identical folds) across all 10 shared__* heads.'
            ),
            'baseline_row': 'MV-84',
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['pooled_5x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
    ],
}

DISCLAIMER = (
    'Strictly LLM-built/provisional 5x pooled ModernBERT-base (149M) rehearsal pooling '
    'D-023-audited MV-64 + MV-67 + MV-73 rolled-up + MV-78 (6,037 zero-overlap sentences; '
    'D-110, D-112, D-034) with evidence-settled recipe (lr=1e-4, 1:1 loss_weights, '
    'mark_pos_weights={boosted: 10.0} only, arms=[shared], include_heading_and_para_marks=false). '
    'NOT G-04 pass or MV-46 operator-edited scheme; carries zero expert/operator judgment; '
    'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)


def _finite_lt(val: float | None, threshold: float) -> bool:
    return (
        val is not None
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) < threshold
    )


def verify_inputs(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    mv73_dir: Path = MV73_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path | None = MV82_DIR,
    model_dir: Path = MODERNBERT_BASE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv78_sha256: dict[str, str] | None = MV78_SHA256,
    expected_mv82_compat_sha256: dict[str, str] | None = MV82_COMPAT_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_BASE_SHA256,
) -> dict:
    """Verify MV-64, MV-67, MV-73, MV-78, optional MV-82 compat, ModernBERT-base, MV-33, and 6-pair 0 overlap."""
    return d112p5l.verify_inputs(
        mv64_dir=mv64_dir,
        mv67_dir=mv67_dir,
        mv73_dir=mv73_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        model_dir=model_dir,
        mv33_dir=mv33_dir,
        mv74_table_compat_path=mv74_table_compat_path,
        expected_mv64_sha256=expected_mv64_sha256,
        expected_mv67_sha256=expected_mv67_sha256,
        expected_mv73_sha256=expected_mv73_sha256,
        expected_mv78_sha256=expected_mv78_sha256,
        expected_mv82_compat_sha256=expected_mv82_compat_sha256,
        expected_mv74_table_compat_sha256=expected_mv74_table_compat_sha256,
        expected_model_sha256=expected_model_sha256,
    )


def build_config(
    report_marks: list[str],
    *,
    skip_marks: list[str] | None = None,
    encoder_cfg: dict | None = None,
    model_dir: Path = MODERNBERT_BASE_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_BASE_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json for MV-88 (settled 5x ModernBERT-base recipe)."""
    cfg = d112p3.build_config(
        report_marks,
        skip_marks=skip_marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=model_files_sha256,
    )
    active_marks = [h for h in cfg['heads']['active'] if h != 'role']
    if not active_marks:
        raise SystemExit('refused: MV-88 requires active mark heads')
    if 'boosted' not in active_marks:
        raise SystemExit('refused: MV-88 requires active boosted mark head for mark_pos_weights')

    cfg['arms'] = list(ARMS)
    cfg['input']['include_heading_and_para_marks'] = INCLUDE_HEADING_AND_PARA_MARKS
    cfg['heads']['loss_weights'] = {
        'role': ROLE_LOSS_WEIGHT,
        **{m: TOTAL_MARK_LOSS_WEIGHT / len(active_marks) for m in active_marks},
    }
    cfg['heads']['mark_pos_weights'] = dict(MV88_MARK_POS_WEIGHTS)
    cfg['training']['learning_rate'] = SELECTED_LR
    cfg['training']['epochs'] = EPOCHS
    cfg['training']['warmup_share'] = WARMUP_SHARE
    cfg['training']['sections_per_update'] = 1
    cfg['training']['weight_decay'] = 0.01
    cfg['training']['betas'] = [0.9, 0.999]
    cfg['training']['epsilon'] = 1e-8
    cfg['training']['clip_grad_norm'] = 1.0
    cfg['training']['dropout'] = 0.1
    cfg['training']['seeds'] = list(BASE_SEEDS)
    cfg['training']['replacement_seeds'] = list(REPLACEMENT_SEEDS)
    cfg['stall'] = {h: dict(STALL_RULE) for h in cfg['heads']['active']}
    cfg['evaluation']['bootstrap_seed'] = BOOTSTRAP_SEED
    cfg['evaluation']['min_train_floor'] = MIN_TRAIN_FLOOR
    mtm.check_config(cfg, report_marks)
    return cfg


def _verify_mv84_dataset_parity(
    out_dir: Path,
    generated_sha256: dict[str, str],
    *,
    mv84_compat_dir: Path | None,
    expected_mv84_compat_sha256: dict[str, str] | None,
) -> dict:
    """Fail-closed byte-for-byte SHA-256 verification of the 4 compat files against MV-84 Step 1."""
    compat_files = ('sections_compat.jsonl', 'report_compat.json', 'table_compat.jsonl', 'slice_map.json')
    reference_sha256: dict[str, str] = {}

    if expected_mv84_compat_sha256 is not None:
        for rel in compat_files:
            if rel not in expected_mv84_compat_sha256:
                raise SystemExit(f'refused: expected_mv84_compat_sha256 missing {rel}')
            if generated_sha256[rel] != expected_mv84_compat_sha256[rel]:
                raise SystemExit(
                    f'refused: generated {rel} sha256 ({generated_sha256[rel]}) does not match '
                    f'pinned MV-84 compat sha256 ({expected_mv84_compat_sha256[rel]})'
                )
            reference_sha256[rel] = expected_mv84_compat_sha256[rel]

    if mv84_compat_dir is not None:
        ref_dir = Path(mv84_compat_dir)
        if not ref_dir.is_dir():
            raise SystemExit(f'refused: MV-84 reference compat directory not found: {ref_dir}')
        for rel in compat_files:
            ref_path = ref_dir / rel
            if not ref_path.is_file():
                raise SystemExit(f'refused: MV-84 reference compat file missing: {ref_path}')
            ref_sha = mtm._sha256_file(ref_path)
            if generated_sha256[rel] != ref_sha:
                raise SystemExit(
                    f'refused: generated {rel} sha256 ({generated_sha256[rel]}) is not byte-identical '
                    f'to MV-84 reference {ref_path} ({ref_sha})'
                )
            if (out_dir / rel).read_bytes() != ref_path.read_bytes():
                raise SystemExit(f'refused: generated {rel} bytes differ from MV-84 reference {ref_path}')
            reference_sha256[rel] = ref_sha

    return {
        'checked_against_mv84_dir': mv84_compat_dir is not None,
        'checked_against_pinned_sha256': expected_mv84_compat_sha256 is not None,
        'all_four_byte_identical': bool(reference_sha256) and all(
            generated_sha256[rel] == reference_sha256[rel] for rel in compat_files
        ),
        'compat_sha256': {rel: generated_sha256[rel] for rel in compat_files},
    }


def _step2_commands(out: Path, sections_path: Path, n_folds: int) -> dict:
    """Build exact MV-88 Step 2 parallel dual-3090 fit, predict, read, compare, and serve commands."""
    out_str = str(out)
    sec_str = str(sections_path)
    py_train = (
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
        'PYTHONDONTWRITEBYTECODE=1 /work/embed-write-train/venv/bin/python'
    )
    py_gate = (
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
        'PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python'
    )
    return {
        'fit_3090_folds_0_1_2': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 90m '
            f'-n "embed-write MV-88 fit folds 0 1 2" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds 0 1 2'
        ),
        'fit_3090_folds_3_4': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 75m '
            f'-n "embed-write MV-88 fit folds 3 4" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds 3 4'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m '
            f'-n "embed-write MV-88 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-88 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'compare': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 10m '
            f'-n "embed-write MV-88 compare" -- '
            f'{py_gate} -m experiments.d112_pooled_5x_base_rehearsal compare '
            f'--out {out_str} --write {out_str}/compare.json'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-88 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m '
            f'-n "embed-write MV-88 serve score" -- '
            f'{py_train} -m experiments.move_tagger_serve score '
            f'--bundle {out_str}/bundle-fold0 --sections {sec_str} '
            f'--out {out_str}/serve-preds-fold0.jsonl --device cuda'
        ),
    }


def freeze(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    mv73_dir: Path = MV73_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path | None = MV82_DIR,
    mv84_compat_dir: Path | None = MV84_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    *,
    model_dir: Path = MODERNBERT_BASE_DIR,
    mv33_dir: Path | None = MV33_DIR,
    mv69_table_compat_path: Path | None = MV69_DIR / 'table_compat.jsonl',
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv78_sha256: dict[str, str] | None = MV78_SHA256,
    expected_mv82_compat_sha256: dict[str, str] | None = MV82_COMPAT_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_mv84_compat_sha256: dict[str, str] | None = MV84_COMPAT_SHA256,
    expected_token_ids_sha256: str | None = EXPECTED_PLAN_TOKEN_IDS_SHA256,
    expected_targets_sha256: str | None = EXPECTED_PLAN_TARGETS_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_BASE_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-88 Step 1 freeze (0 fits, 0 LLM requests, $0.00 USD) and write 7 private files + preregistration."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists() or (out / 'plan.json').exists():
        raise SystemExit('refused: freeze.json or plan.json already exists')

    verified = verify_inputs(
        mv64_dir=mv64_dir,
        mv67_dir=mv67_dir,
        mv73_dir=mv73_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        model_dir=model_dir,
        mv33_dir=mv33_dir,
        mv74_table_compat_path=mv74_table_compat_path,
        expected_mv64_sha256=expected_mv64_sha256,
        expected_mv67_sha256=expected_mv67_sha256,
        expected_mv73_sha256=expected_mv73_sha256,
        expected_mv78_sha256=expected_mv78_sha256,
        expected_mv82_compat_sha256=expected_mv82_compat_sha256,
        expected_mv74_table_compat_sha256=expected_mv74_table_compat_sha256,
        expected_model_sha256=expected_model_sha256,
    )
    roles = verified['roles']
    marks = verified['marks']

    cfg = build_config(
        marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=verified['model_sha256'],
    )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mv82_tbl_path = verified['mv78']['mv82_paths']['table_compat.jsonl'] if verified['mv78']['mv82_paths'] else None
    pooled_info = d112p5l.build_pooled_5x_compat(
        mv67_sections_path=verified['mv67']['paths']['sections.jsonl'],
        mv64_sections_path=verified['mv64']['paths']['sections.jsonl'],
        mv73_sections_path=verified['mv73']['paths']['sections.jsonl'],
        mv78_sections_path=verified['mv78']['paths']['sections.jsonl'],
        mv67_table_path=verified['mv67']['paths']['run/table.jsonl'],
        mv64_table_path=verified['mv64']['paths']['run/table.jsonl'],
        mv73_table_path=verified['mv73']['paths']['run/table_rolled_up.jsonl'],
        mv78_table_path=verified['mv78']['paths']['run/table.jsonl'],
        mv78_freeze=verified['mv78']['mv78_freeze'],
        out_dir=out,
        mv67_folds_number=verified['folds_number'],
        mv67_folds_seed=verified['mv67_folds_seed'],
        extra_folds_seed=EXTRA_FOLDS_SEED,
        mv69_table_compat_path=mv69_table_compat_path,
        mv74_table_compat_path=mv74_table_compat_path,
        mv82_table_compat_path=mv82_tbl_path,
    )

    # Keep report_compat.json byte-for-byte identical to MV-84's frozen 5x dataset compat adapter
    report_compat = {
        'adapter': 'mv84_pooled_5x_large_mv67_mv64_mv73_mv78_to_move_tagger_multi_report_compat_v1',
        'source_row': d112p5l.ROW,
        'table_sha256': pooled_info['table_compat_sha256'],
        'roles': list(roles),
        'marks': list(marks),
    }
    mtm.check_report(report_compat)

    report_compat_path = out / 'report_compat.json'
    config_path = out / 'config.json'
    mtm._atomic_json(report_compat_path, report_compat)
    report_compat_sha = mtm._sha256_file(report_compat_path)

    mv84_parity = _verify_mv84_dataset_parity(
        out,
        {
            'sections_compat.jsonl': pooled_info['sections_compat_sha256'],
            'report_compat.json': report_compat_sha,
            'table_compat.jsonl': pooled_info['table_compat_sha256'],
            'slice_map.json': pooled_info['slice_map_sha256'],
        },
        mv84_compat_dir=mv84_compat_dir,
        expected_mv84_compat_sha256=expected_mv84_compat_sha256,
    )

    mtm._atomic_json(config_path, cfg)

    plan_summary = mtm.plan(
        {
            'table': pooled_info['table_compat_path'],
            'sections': pooled_info['sections_compat_path'],
            'report': report_compat_path,
            'config': config_path,
        },
        out,
    )
    plan_snapshot = mtm._load_json(out / 'plan.json', 'plan.json')
    if expected_token_ids_sha256 is not None and plan_snapshot['token_ids_sha256'] != expected_token_ids_sha256:
        raise SystemExit(
            f'refused: plan token_ids_sha256 ({plan_snapshot["token_ids_sha256"]}) does not match '
            f'expected MV-84 token_ids_sha256 ({expected_token_ids_sha256})'
        )
    if expected_targets_sha256 is not None and plan_snapshot['targets_sha256'] != expected_targets_sha256:
        raise SystemExit(
            f'refused: plan targets_sha256 ({plan_snapshot["targets_sha256"]}) does not match '
            f'expected MV-84 targets_sha256 ({expected_targets_sha256})'
        )
    mv84_parity['token_ids_sha256_identical'] = (
        expected_token_ids_sha256 is None or plan_snapshot['token_ids_sha256'] == expected_token_ids_sha256
    )
    mv84_parity['targets_sha256_identical'] = (
        expected_targets_sha256 is None or plan_snapshot['targets_sha256'] == expected_targets_sha256
    )

    n_folds = plan_snapshot['folds']

    fold_summary, role_counts, mark_counts, all_docs, all_sections = d112m._summarize_table(
        pooled_info['table_compat_path'],
        roles,
        marks,
        n_folds,
    )
    fold_breakdown, per_head_source = d112p5l._summarize_pooled_5x_by_source(
        pooled_info['table_compat_path'],
        pooled_info['slice_map_path'],
        roles,
        marks,
        n_folds,
        pooled_info['mv67_docs'],
        pooled_info['mv73_docs'],
        pooled_info['mv78_docs'],
    )
    for f_key, stats in fold_summary.items():
        stats.update(fold_breakdown[f_key])

    forbidden = (
        d112m._collect_forbidden_tokens(verified['mv67']['paths']['sections.jsonl'], all_docs, all_sections)
        | d112m._collect_forbidden_tokens(verified['mv64']['paths']['sections.jsonl'], all_docs, all_sections)
        | d112m._collect_forbidden_tokens(verified['mv73']['paths']['sections.jsonl'], all_docs, all_sections)
        | d112m._collect_forbidden_tokens(verified['mv78']['paths']['sections.jsonl'], all_docs, all_sections)
    )

    all_areas = sorted({a for stats in fold_summary.values() for a in stats['area_names']})
    counts = {
        'documents': plan_snapshot['counts']['documents'],
        'areas': len(all_areas),
        'area_names': all_areas,
        'sections': plan_snapshot['counts']['sections'],
        'units': plan_snapshot['counts']['units'],
        'total_context_sentences': pooled_info['total_context_sentences'],
        'table_rows': plan_snapshot['counts']['table_rows'],
        'eval_sentences': plan_snapshot['counts']['eval_sentences'],
        'agreed_by_head': dict(plan_snapshot['counts']['agreed_by_head']),
        'train_targets_by_head': dict(plan_snapshot['counts']['train_targets_by_head']),
    }

    pooling_summary = {
        'sources': [
            'MV-67 (D-112 v3)',
            'MV-64 (D-112 v2, refute_or_reject role masked)',
            'MV-73 (D-112 v4 rolled-up to v3)',
            'MV-78 (D-112 v3 fresh 2x expansion)',
        ],
        'mv67_documents': verified['mv67_docs_count'],
        'mv64_documents': verified['mv64_docs_count'],
        'mv73_documents': verified['mv73_docs_count'],
        'mv78_documents': verified['mv78_docs_count'],
        'mv78_subset_of_mv64_docs': verified['mv78_subset_of_mv64_docs'],
        'mv64_only_documents': pooled_info['mv64_only_docs_assigned'],
        'mv67_sections': pooled_info['mv67_sections'],
        'mv64_sections': pooled_info['mv64_sections'],
        'mv73_sections': pooled_info['mv73_sections'],
        'mv75_3x_unique_sections': pooled_info['mv75_3x_unique_sections'],
        'mv78_sections': pooled_info['mv78_sections'],
        'shared_sections_75_78': pooled_info['shared_sections_75_78'],
        'unique_sections': pooled_info['unique_sections'],
        'total_context_sentences': pooled_info['total_context_sentences'],
        'mv67_sentences': pooled_info['mv67_rows'],
        'mv64_sentences': pooled_info['mv64_rows'],
        'mv73_sentences': pooled_info['mv73_rows'],
        'mv75_3x_sentences': pooled_info['mv75_3x_rows'],
        'mv78_sentences': pooled_info['mv78_rows'],
        'pooled_sentences': pooled_info['total_rows'],
        'sentence_key_overlap': verified['sentence_key_overlap'],
        'sentence_key_overlap_by_pair': dict(verified['sentence_key_overlap_by_pair']),
        'mv33_docs_overlap': verified['mv33_docs_overlap'],
        'mv33_docs_checked': verified['mv33_docs_checked'],
        'test_half_docs_overlap': verified['test_half_docs_overlap'],
        'masked_refute_or_reject_rows': pooled_info['masked_refute_or_reject_rows'],
        'mv73_none_roles': verified['mv73_none_roles'],
        'mv75_docs_folds_preserved': pooled_info['mv75_docs_folds_preserved'],
        'mv67_docs_folds_preserved': pooled_info['mv67_docs_folds_preserved'],
        'mv73_docs_folds_preserved': pooled_info['mv73_docs_folds_preserved'],
        'mv78_docs_folds_preserved': pooled_info['mv78_docs_folds_preserved'],
        'mv67_folds_seed': verified['mv67_folds_seed'],
        'extra_folds_seed': EXTRA_FOLDS_SEED,
        'document_fold_leakage': 0,
    }

    n_arms = len(cfg['arms'])
    n_base = len(cfg['training']['seeds'])
    n_repl = len(cfg['training']['replacement_seeds'])
    planned_fits = {
        'search': 0,
        'base_final': n_arms * n_folds * n_base,
        'max_with_replacements': n_arms * n_folds * (n_base + n_repl),
        'arms': list(cfg['arms']),
        'folds': n_folds,
        'mv67_folds_seed': verified['mv67_folds_seed'],
        'extra_folds_seed': EXTRA_FOLDS_SEED,
        'base_seeds': list(cfg['training']['seeds']),
        'replacement_seeds': list(cfg['training']['replacement_seeds']),
    }

    training_settings = {
        'encoder_model': 'answerdotai/ModernBERT-base',
        'encoder_revision': MODERNBERT_BASE_REVISION,
        'encoder_kind': cfg['encoder']['kind'],
        'encoder_precision': cfg['encoder']['precision'],
        'encoder_attention': cfg['encoder'].get('attention'),
        'max_tokens': cfg['input']['max_tokens'],
        'include_heading_and_para_marks': cfg['input']['include_heading_and_para_marks'],
        'top_up_in_train': cfg['top_up_in_train'],
        'arms': list(cfg['arms']),
        'loss_weights': dict(cfg['heads']['loss_weights']),
        'mark_pos_weights': dict(cfg['heads']['mark_pos_weights']),
        'loss_weights_role_share': ROLE_LOSS_WEIGHT / (ROLE_LOSS_WEIGHT + TOTAL_MARK_LOSS_WEIGHT),
        'loss_weights_marks_total_share': TOTAL_MARK_LOSS_WEIGHT / (ROLE_LOSS_WEIGHT + TOTAL_MARK_LOSS_WEIGHT),
        'loss_weights_total_sum': ROLE_LOSS_WEIGHT + TOTAL_MARK_LOSS_WEIGHT,
        'learning_rate': cfg['training']['learning_rate'],
        'epochs': cfg['training']['epochs'],
        'warmup_share': cfg['training']['warmup_share'],
        'sections_per_update': cfg['training']['sections_per_update'],
        'weight_decay': cfg['training']['weight_decay'],
        'betas': list(cfg['training']['betas']),
        'epsilon': cfg['training']['epsilon'],
        'clip_grad_norm': cfg['training']['clip_grad_norm'],
        'dropout': cfg['training']['dropout'],
        'seeds': list(cfg['training']['seeds']),
        'replacement_seeds': list(cfg['training']['replacement_seeds']),
        'stall_judge_epoch': STALL_JUDGE_EPOCH,
        'stall': {h: dict(v) for h, v in cfg['stall'].items()},
        'evaluation': {
            'role_other_is_miss': cfg['evaluation']['role_other_is_miss'],
            'bars': dict(cfg['evaluation']['bars']),
            'margins': dict(cfg['evaluation']['margins']),
            'min_train_floor': cfg['evaluation']['min_train_floor'],
            'bootstrap_draws': cfg['evaluation']['bootstrap_draws'],
            'bootstrap_seed': cfg['evaluation']['bootstrap_seed'],
            'subset_bootstrap_seeds': dict(SUBSET_BOOTSTRAP_SEEDS),
        },
    }

    code_sha256 = {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(d112p5l.__file__).name: mtm._sha256_file(d112p5l.__file__),
        Path(d112rpw.__file__).name: mtm._sha256_file(d112rpw.__file__),
        Path(d112r2x.__file__).name: mtm._sha256_file(d112r2x.__file__),
        Path(d112p3l.__file__).name: mtm._sha256_file(d112p3l.__file__),
        Path(d112p3.__file__).name: mtm._sha256_file(d112p3.__file__),
        Path(d112p.__file__).name: mtm._sha256_file(d112p.__file__),
        Path(d112ext.__file__).name: mtm._sha256_file(d112ext.__file__),
        Path(d112cal.__file__).name: mtm._sha256_file(d112cal.__file__),
        Path(d112v3.__file__).name: mtm._sha256_file(d112v3.__file__),
        Path(d112b.__file__).name: mtm._sha256_file(d112b.__file__),
        Path(d112m.__file__).name: mtm._sha256_file(d112m.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(mts.__file__).name: mtm._sha256_file(mts.__file__),
        Path(cl.__file__).name: mtm._sha256_file(cl.__file__),
        **plan_snapshot['code_sha256'],
    }
    artifacts_sha256 = {
        'sections_compat.jsonl': pooled_info['sections_compat_sha256'],
        'report_compat.json': report_compat_sha,
        'table_compat.jsonl': pooled_info['table_compat_sha256'],
        'slice_map.json': pooled_info['slice_map_sha256'],
        'config.json': mtm._sha256_file(config_path),
        'plan.json': plan_summary['plan_sha256'],
    }
    step2 = _step2_commands(out, pooled_info['sections_compat_path'], n_folds)

    freeze_doc = {
        'row': ROW,
        'gate': GATE,
        'decision': 'D-112',
        'version': 'pooled-5x-base-settled-v2-v3-v4rollup-mv78',
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'step2_preconditions': dict(STEP2_PRECONDITIONS),
        'step2_comparison_rules': copy.deepcopy(STEP2_COMPARISON_RULES),
        'roles': roles,
        'marks': marks,
        'active_heads': list(plan_snapshot['active_heads']),
        'skip_marks': list(plan_snapshot['skip_marks']),
        'mark_pos_weights': dict(cfg['heads']['mark_pos_weights']),
        'counts': counts,
        'pooling': pooling_summary,
        'mv84_dataset_parity': mv84_parity,
        'folds_summary': fold_summary,
        'role_class_counts': role_counts,
        'mark_class_counts': mark_counts,
        'per_head_source_comparison': per_head_source,
        'class_share_loss': plan_snapshot['class_share_loss'],
        'planned_fits': planned_fits,
        'training_settings': training_settings,
        'step2_commands': step2,
        'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
        'plan_targets_sha256': plan_snapshot['targets_sha256'],
        'artifacts_sha256': artifacts_sha256,
        'mv64_inputs_sha256': verified['mv64_sha256'],
        'mv67_inputs_sha256': verified['mv67_sha256'],
        'mv73_inputs_sha256': verified['mv73_sha256'],
        'mv78_inputs_sha256': verified['mv78_sha256'],
        'mv82_compat_sha256': verified['mv82_compat_sha256'],
        'mv74_table_compat_sha256': verified['mv74_table_compat_sha256'],
        'model_files_sha256': verified['model_sha256'],
        'code_sha256': code_sha256,
    }

    d112m._assert_no_private_leak(freeze_doc, forbidden, 'freeze.json')
    freeze_path = out / 'freeze.json'
    mtm._atomic_json(freeze_path, freeze_doc)
    freeze_sha256 = mtm._sha256_file(freeze_path)

    record_sha256 = None
    if record_path is not None:
        record_path = Path(record_path)
        record_doc = {
            'gate': GATE,
            'row': ROW,
            'decision': 'D-112',
            'version': 'pooled-5x-base-settled-v2-v3-v4rollup-mv78',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                '5x pooled ModernBERT-base (149M, lr=1e-4, epochs=24, max_replacements=3, '
                'arms=[shared], include_heading_and_para_marks=false, 1:1 loss_weights, '
                'mark_pos_weights={boosted: 10.0} only) on exact byte-identical MV-84 5x dataset '
                '(6,037 zero-overlap eval sentences across 24 docs / 327 unique sections / 353 units; '
                '24/24 + 9/9 verbatim folds; 0 pairwise overlap across all 6 pairs). NOT G-04 pass '
                'or MV-46 operator-edited scheme and decides nothing for MV-33, MV-43, MV-44, or MV-46. '
                'Zero fits run, zero LLM requests sent, $0.00 USD.'
            ),
            'disclaimer': DISCLAIMER,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'step2_preconditions': dict(STEP2_PRECONDITIONS),
            'step2_comparison_rules': copy.deepcopy(STEP2_COMPARISON_RULES),
            'roles': roles,
            'marks': marks,
            'active_heads': list(plan_snapshot['active_heads']),
            'skip_marks': list(plan_snapshot['skip_marks']),
            'mark_pos_weights': dict(cfg['heads']['mark_pos_weights']),
            'counts': counts,
            'pooling': pooling_summary,
            'mv84_dataset_parity': mv84_parity,
            'folds_summary': fold_summary,
            'role_class_counts': role_counts,
            'mark_class_counts': mark_counts,
            'per_head_source_comparison': per_head_source,
            'class_share_loss': plan_snapshot['class_share_loss'],
            'planned_fits': planned_fits,
            'training_settings': training_settings,
            'step2_commands': step2,
            'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
            'plan_targets_sha256': plan_snapshot['targets_sha256'],
            'freeze_sha256': freeze_sha256,
            'plan_sha256': plan_summary['plan_sha256'],
            'artifacts_sha256': {**artifacts_sha256, 'freeze.json': freeze_sha256},
            'mv64_inputs_sha256': verified['mv64_sha256'],
            'mv67_inputs_sha256': verified['mv67_sha256'],
            'mv73_inputs_sha256': verified['mv73_sha256'],
            'mv78_inputs_sha256': verified['mv78_sha256'],
            'mv82_compat_sha256': verified['mv82_compat_sha256'],
            'mv74_table_compat_sha256': verified['mv74_table_compat_sha256'],
            'model_files_sha256': verified['model_sha256'],
            'code_sha256': code_sha256,
        }
        d112m._assert_no_private_leak(record_doc, forbidden, 'preregistration record')
        record_path.parent.mkdir(parents=True, exist_ok=True)
        mtm._atomic_json(record_path, record_doc)
        record_sha256 = mtm._sha256_file(record_path)

    summary = {
        'row': ROW,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'stall_judge_epoch': STALL_JUDGE_EPOCH,
        'active_heads': list(plan_snapshot['active_heads']),
        'skip_marks': list(plan_snapshot['skip_marks']),
        'loss_weights': dict(cfg['heads']['loss_weights']),
        'mark_pos_weights': dict(cfg['heads']['mark_pos_weights']),
        'arms': list(cfg['arms']),
        'folds': n_folds,
        'counts': counts,
        'pooling': pooling_summary,
        'mv84_dataset_parity': mv84_parity,
        'planned_fits': planned_fits,
        'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
        'plan_targets_sha256': plan_snapshot['targets_sha256'],
        'plan_sha256': plan_summary['plan_sha256'],
        'freeze_sha256': freeze_sha256,
        'record_sha256': record_sha256,
        'artifacts_sha256': {**artifacts_sha256, 'freeze.json': freeze_sha256},
    }
    d112m._assert_no_private_leak(summary, forbidden, 'stdout summary')
    return summary


# --- Step 2 verification & comparison helpers ---------------------------------------------------------------------

def verify_shared_train_floor(
    run_dir: Path,
    plan_obj: mtm.Plan,
    plan_sha: str,
    pred_meta: dict,
) -> dict:
    """Fail-closed training-agreement floor check (>= 0.60) across all 150 head slots of selected shared models."""
    return d112p5l.verify_shared_train_floor(run_dir, plan_obj, plan_sha, pred_meta)


def _compare_rare_marks_calibrated(
    *,
    subset_name: str,
    target_slices: tuple[str, ...] | set[str] | str | None,
    pooled_plan: mtm.Plan,
    pooled_npz,
    base_plan: mtm.Plan,
    base_npz,
    slice_entries: dict[str, str],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Nested-CV t_oof calibration, fixed-mode delta_best (zero per-draw max()), PR-AUC & ROC-AUC."""
    aligned_pairs, subset_docs, folds_identical = d112p5l._align_slices_eval_pairs(
        subset_name=subset_name,
        target_slices=target_slices,
        pooled_plan=pooled_plan,
        base_plan=base_plan,
        slice_entries=slice_entries,
        require_identical_folds=True,
    )

    marks_out: dict[str, dict] = {}
    for offset, mark in enumerate(RARE_MARKS):
        arr_key = f'shared__{mark}'
        if arr_key not in pooled_npz or arr_key not in base_npz:
            raise SystemExit(f'refused: {subset_name} missing {arr_key} in predictions.npz')
        p_full = pooled_npz[arr_key]
        b_full = base_npz[arr_key]
        if not np.all(np.isfinite(p_full)) or not np.all(np.isfinite(b_full)):
            raise SystemExit(f'refused: non-finite probabilities for {arr_key}')

        eval_docs: list[str] = []
        eval_truth_int: list[int] = []
        p_indices: list[int] = []
        b_indices: list[int] = []
        for doc, gp, gb in aligned_pairs:
            tp = pooled_plan.truth[mark][gp]
            tb = base_plan.truth[mark][gb]
            if tp is None or tb is None:
                continue
            if tp != tb:
                raise SystemExit(f'refused: {subset_name} truth mismatch for {mark}')
            eval_docs.append(doc)
            eval_truth_int.append(1 if tp == 'yes' else 0)
            p_indices.append(gp)
            b_indices.append(gb)

        if not eval_docs:
            raise SystemExit(f'refused: {subset_name} has zero aligned agreed sentences for {mark}')

        y_true = np.asarray(eval_truth_int, dtype=np.int8)
        fold_arr = np.asarray([pooled_plan.fold_of_doc[d] for d in eval_docs], dtype=np.int64)

        p_mean = p_full[:, p_indices, :].mean(axis=0)
        b_mean = b_full[:, b_indices, :].mean(axis=0)
        p_yes = np.asarray(p_mean[:, pooled_plan.head_classes[mark].index('yes')], dtype=np.float64)
        b_yes = np.asarray(b_mean[:, base_plan.head_classes[mark].index('yes')], dtype=np.float64)

        p_pred_050 = np.asarray(
            [1 if c == 'yes' else 0 for c in mtm._predicted_classes(p_mean, pooled_plan.head_classes[mark])],
            dtype=np.int8,
        )
        b_pred_050 = np.asarray(
            [1 if c == 'yes' else 0 for c in mtm._predicted_classes(b_mean, base_plan.head_classes[mark])],
            dtype=np.int8,
        )

        p_fold_t, p_pred_oof = d112cal.nested_cv_calibrate(
            p_yes, y_true, fold_arr, n_folds=pooled_plan.folds, grid=THRESHOLD_GRID
        )
        b_fold_t, b_pred_oof = d112cal.nested_cv_calibrate(
            b_yes, y_true, fold_arr, n_folds=base_plan.folds, grid=THRESHOLD_GRID
        )

        # Fix each model's winning operating point ONCE on the full sample before bootstrapping (zero per-draw max())
        pk0_full = d112cal.binary_kappa(p_pred_050, y_true)
        pko_full = d112cal.binary_kappa(p_pred_oof, y_true)
        bk0_full = d112cal.binary_kappa(b_pred_050, y_true)
        bko_full = d112cal.binary_kappa(b_pred_oof, y_true)

        mv88_best_mode = d112p5l._select_best_mode(pk0_full, pko_full)
        baseline_best_mode = d112p5l._select_best_mode(bk0_full, bko_full)
        p_best_pred = p_pred_050 if mv88_best_mode == '0.50' else p_pred_oof
        b_best_pred = b_pred_050 if baseline_best_mode == '0.50' else b_pred_oof

        p_order = np.argsort(-p_yes, kind='mergesort')
        p_sorted_scores = p_yes[p_order]
        p_sorted_truth = y_true[p_order]
        p_distinct = np.concatenate([p_sorted_scores[:-1] != p_sorted_scores[1:], [True]])

        b_order = np.argsort(-b_yes, kind='mergesort')
        b_sorted_scores = b_yes[b_order]
        b_sorted_truth = y_true[b_order]
        b_distinct = np.concatenate([b_sorted_scores[:-1] != b_sorted_scores[1:], [True]])

        def _metric_fn(weights):
            pk0 = d112cal.binary_kappa(p_pred_050, y_true, weights)
            bk0 = d112cal.binary_kappa(b_pred_050, y_true, weights)
            pko = d112cal.binary_kappa(p_pred_oof, y_true, weights)
            bko = d112cal.binary_kappa(b_pred_oof, y_true, weights)
            p_best = d112cal.binary_kappa(p_best_pred, y_true, weights)
            b_best = d112cal.binary_kappa(b_best_pred, y_true, weights)
            p_ap = d112rpw._presorted_weighted_ap(p_sorted_truth, p_distinct, p_order, weights)
            b_ap = d112rpw._presorted_weighted_ap(b_sorted_truth, b_distinct, b_order, weights)
            return {
                'mv88_kappa_050': pk0,
                'baseline_kappa_050': bk0,
                'delta_050': pk0 - bk0,
                'mv88_kappa_oof': pko,
                'baseline_kappa_oof': bko,
                'delta_oof': pko - bko,
                'mv88_best_kappa': p_best,
                'baseline_best_kappa': b_best,
                'delta_best': p_best - b_best,
                'mv88_pr_auc': p_ap,
                'baseline_pr_auc': b_ap,
                'delta_pr_auc': p_ap - b_ap,
            }

        boot = mtm._bootstrap_ci(eval_docs, bootstrap_draws, bootstrap_seed + offset, _metric_fn)
        p_roc = d112cal.roc_auc_score(p_yes, y_true)
        b_roc = d112cal.roc_auc_score(b_yes, y_true)

        marks_out[mark] = {
            'agreed_sentences': len(eval_docs),
            'agreed_yes': int(y_true.sum()),
            'mv88_best_mode': mv88_best_mode,
            'baseline_best_mode': baseline_best_mode,
            'mv88_fold_thresholds': p_fold_t,
            'baseline_fold_thresholds': b_fold_t,
            'mv88_kappa_050': boot['mv88_kappa_050'],
            'baseline_kappa_050': boot['baseline_kappa_050'],
            'delta_050': boot['delta_050'],
            'mv88_kappa_oof': boot['mv88_kappa_oof'],
            'baseline_kappa_oof': boot['baseline_kappa_oof'],
            'delta_oof': boot['delta_oof'],
            'mv88_best_kappa': boot['mv88_best_kappa'],
            'baseline_best_kappa': boot['baseline_best_kappa'],
            'delta_best': boot['delta_best'],
            'mv88_pr_auc': boot['mv88_pr_auc'],
            'baseline_pr_auc': boot['baseline_pr_auc'],
            'delta_pr_auc': boot['delta_pr_auc'],
            'mv88_roc_auc': p_roc,
            'baseline_roc_auc': b_roc,
            'delta_roc_auc': (p_roc - b_roc) if (p_roc is not None and b_roc is not None) else None,
            'mv88_classification_050': d112cal.classification_metrics(p_pred_050, y_true),
            'mv88_classification_oof': d112cal.classification_metrics(p_pred_oof, y_true),
            'baseline_classification_050': d112cal.classification_metrics(b_pred_050, y_true),
            'baseline_classification_oof': d112cal.classification_metrics(b_pred_oof, y_true),
        }

    return {
        'slice': 'mv75_3x',
        'documents': len(subset_docs),
        'aligned_eval_sentences': len(aligned_pairs),
        'folds_identical': folds_identical,
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_seed': bootstrap_seed,
        'threshold_grid_size': len(THRESHOLD_GRID),
        'marks': marks_out,
    }


def _compare_mv78_vs_mv82(
    *,
    pooled_plan: mtm.Plan,
    pooled_npz,
    mv82_dir: Path,
    slice_entries: dict[str, str],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> tuple[dict, dict[str, str]]:
    """Paired document-level bootstrap comparing MV-88 CV on MV-78 vs MV-82 zero-shot MV-75 AND MV-76."""
    mv82_dir = Path(mv82_dir)
    frz_path = mv82_dir / 'freeze.json'
    tbl_path = mv82_dir / 'table_compat.jsonl'
    meta_path = mv82_dir / 'score_meta.json'
    npz75_path = mv82_dir / 'mv75_predictions.npz'
    npz76_path = mv82_dir / 'mv76_predictions.npz'
    for p, label in (
        (frz_path, 'mv82/freeze.json'),
        (tbl_path, 'mv82/table_compat.jsonl'),
        (meta_path, 'mv82/score_meta.json'),
        (npz75_path, 'mv82/mv75_predictions.npz'),
        (npz76_path, 'mv82/mv76_predictions.npz'),
    ):
        if not p.is_file():
            raise SystemExit(f'refused: {label} is missing: {p}')

    frz_sha = mtm._sha256_file(frz_path)
    npz75_sha = mtm._sha256_file(npz75_path)
    npz76_sha = mtm._sha256_file(npz76_path)
    score_meta = mtm._load_json(meta_path, 'mv82/score_meta.json')
    if score_meta.get('complete') is not True:
        raise SystemExit('refused: mv82/score_meta.json reports complete != true')
    if score_meta.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: mv82/score_meta.json freeze_sha256 mismatch')
    if score_meta.get('mv75_predictions_sha256') != npz75_sha:
        raise SystemExit('refused: mv82/score_meta.json mv75_predictions_sha256 mismatch')
    if score_meta.get('mv76_predictions_sha256') != npz76_sha:
        raise SystemExit('refused: mv82/score_meta.json mv76_predictions_sha256 mismatch')

    mv82_rows = d112ext._read_jsonl(tbl_path, 'mv82/table_compat.jsonl')
    if score_meta.get('n_eval_sentences') != len(mv82_rows):
        raise SystemExit('refused: mv82/score_meta.json n_eval_sentences mismatch')

    mv82_idx_map: dict[tuple[str, str, int], int] = {
        (r['doc'], r['section'], int(r['sentence'])): i for i, r in enumerate(mv82_rows)
    }
    pooled_idx_map = d112p._plan_key_to_index(pooled_plan)
    mv78_keys = [
        (k.split('\t')[0], k.split('\t')[1], int(k.split('\t')[2]))
        for k, src in slice_entries.items()
        if src == 'mv78'
    ]
    if not mv78_keys:
        raise SystemExit('refused: slice_map has no mv78 entries')

    aligned_pairs: list[tuple[str, int, int]] = []
    subset_docs: set[str] = set()
    for key in mv78_keys:
        doc = key[0]
        if key not in pooled_idx_map:
            raise SystemExit('refused: mv78_subset_vs_mv82 key missing from MV-88 plan')
        if key not in mv82_idx_map:
            raise SystemExit('refused: mv78_subset_vs_mv82 key missing from MV-82 table_compat')
        gp = pooled_idx_map[key]
        gb = mv82_idx_map[key]
        if pooled_plan.fold_of_doc[doc] != mv82_rows[gb]['mv75_fold']:
            raise SystemExit('refused: mv78_subset_vs_mv82 fold mismatch between MV-88 and MV-82')
        subset_docs.add(doc)
        if pooled_plan.eval_mask[gp]:
            aligned_pairs.append((doc, gp, gb))

    heads = ['role', *pooled_plan.marks]
    out_sub: dict[str, dict] = {}
    for sub_name, npz_path in (('vs_mv82_mv75', npz75_path), ('vs_mv82_mv76', npz76_path)):
        metrics_out: dict[str, dict] = {}
        with np.load(npz_path) as mv82_npz:
            for offset, head in enumerate(heads):
                arr_key = f'shared__{head}'
                if arr_key not in pooled_npz:
                    raise SystemExit(f'refused: MV-88 predictions.npz missing {arr_key}')
                if arr_key not in mv82_npz:
                    raise SystemExit(f'refused: MV-82 {npz_path.name} missing {arr_key}')
                p_full = pooled_npz[arr_key]
                b_full = mv82_npz[arr_key]
                if not np.all(np.isfinite(p_full)) or not np.all(np.isfinite(b_full)):
                    raise SystemExit(f'refused: non-finite probabilities for {arr_key}')

                eval_docs: list[str] = []
                eval_truth: list[str] = []
                p_indices: list[int] = []
                b_indices: list[int] = []
                for doc, gp, gb in aligned_pairs:
                    tp = pooled_plan.truth[head][gp]
                    tb = mv82_rows[gb]['agreed_role'] if head == 'role' else mv82_rows[gb]['agreed_marks'][head]
                    if tp is None or tb is None:
                        continue
                    if tp != tb:
                        raise SystemExit(f'refused: mv78_subset_vs_mv82 truth mismatch for {head}')
                    eval_docs.append(doc)
                    eval_truth.append(tp)
                    p_indices.append(gp)
                    b_indices.append(gb)

                if not eval_docs:
                    raise SystemExit(f'refused: mv78_subset_vs_mv82 ({sub_name}) has zero aligned agreed sentences for {arr_key}')

                classes = pooled_plan.head_classes[head]
                p_preds = mtm._predicted_classes(p_full[:, p_indices, :].mean(axis=0), classes)
                b_preds = mtm._predicted_classes(b_full[:, b_indices, :].mean(axis=0), classes)

                def _metric_fn(weights):
                    kp = mi.kappa(p_preds, eval_truth, weights)
                    kb = mi.kappa(b_preds, eval_truth, weights)
                    return {'pooled': kp, 'baseline': kb, 'delta': kp - kb}

                boot = mtm._bootstrap_ci(eval_docs, bootstrap_draws, bootstrap_seed + offset, _metric_fn)
                metrics_out[arr_key] = {
                    'pooled': boot['pooled'],
                    'baseline': boot['baseline'],
                    'delta': boot['delta'],
                }

        out_sub[sub_name] = {
            'slice': 'mv78',
            'documents': len(subset_docs),
            'aligned_eval_sentences': len(aligned_pairs),
            'folds_identical': True,
            'bootstrap_draws': bootstrap_draws,
            'bootstrap_seed': bootstrap_seed,
            'metrics': metrics_out,
        }

    hashes = {
        'mv82_freeze_sha256': frz_sha,
        'mv82_mv75_predictions_sha256': npz75_sha,
        'mv82_mv76_predictions_sha256': npz76_sha,
    }
    return out_sub, hashes


def evaluate_verdicts(
    *,
    shared_train_floor: dict,
    mv75_3x_subset_vs_mv75: dict,
    mv75_3x_subset_vs_mv76: dict,
    mv78_subset_vs_mv82: dict,
    pooled_5x_full_calibration: dict,
) -> dict:
    """Evaluate pre-registered exhaustive MV-88 scaling_verdict & fast_vs_3x_large_verdict."""
    train_floor_ok = bool(isinstance(shared_train_floor, dict) and shared_train_floor.get('ok') is True)

    sh_75 = (
        mv75_3x_subset_vs_mv75['shared_heads']['metrics']
        if isinstance(mv75_3x_subset_vs_mv75, dict) and 'shared_heads' in mv75_3x_subset_vs_mv75
        else mv75_3x_subset_vs_mv75.get('metrics', {})
    )
    if not isinstance(sh_75, dict) or 'shared__role' not in sh_75:
        raise SystemExit('refused: evaluate_verdicts requires mv75_3x_subset_vs_mv75 shared_heads with shared__role')

    rare_75 = mv75_3x_subset_vs_mv75.get('rare_marks_calibrated', {}).get('marks', {})
    if not isinstance(rare_75, dict):
        raise SystemExit('refused: evaluate_verdicts requires mv75_3x_subset_vs_mv75 rare_marks_calibrated.marks')

    sh_76 = (
        mv75_3x_subset_vs_mv76['shared_heads']['metrics']
        if isinstance(mv75_3x_subset_vs_mv76, dict) and 'shared_heads' in mv75_3x_subset_vs_mv76
        else mv75_3x_subset_vs_mv76.get('metrics', {})
    )
    if not isinstance(sh_76, dict) or 'shared__role' not in sh_76:
        raise SystemExit('refused: evaluate_verdicts requires mv75_3x_subset_vs_mv76 shared_heads with shared__role')

    mv78_75_metrics = mv78_subset_vs_mv82.get('vs_mv82_mv75', {}).get('metrics', {})
    if not isinstance(mv78_75_metrics, dict) or 'shared__role' not in mv78_75_metrics:
        raise SystemExit('refused: evaluate_verdicts requires mv78_subset_vs_mv82.vs_mv82_mv75 metrics with shared__role')

    cal_marks = pooled_5x_full_calibration.get('marks', {})
    if not isinstance(cal_marks, dict):
        raise SystemExit('refused: evaluate_verdicts requires pooled_5x_full_calibration.marks')

    # --- 1. non_regression_safe on mv75_3x_subset_vs_mv75 ---
    role_75 = sh_75['shared__role']
    role_75_delta = role_75['delta']['figure']
    role_75_ci_lo, role_75_ci_hi = role_75['delta']['interval']
    role_safe = d112p5l._finite_ge(role_75_ci_hi, -0.02)

    passing_status_vs_mv75: dict[str, dict] = {}
    unsafe_passing_marks: list[str] = []
    for m in PASSING_MARKS:
        key = f'shared__{m}'
        if key not in sh_75:
            raise SystemExit(f'refused: evaluate_verdicts missing {key} in mv75_3x_subset_vs_mv75')
        m_blk = sh_75[key]
        mv88_k = m_blk['pooled']['figure']
        d_hi = m_blk['delta']['interval'][1]
        safe = d112p5l._finite_ge(mv88_k, 0.60) and d112p5l._finite_ge(d_hi, -0.02)
        passing_status_vs_mv75[m] = {
            'mv88_kappa': mv88_k,
            'delta_vs_mv75_ci_hi': d_hi,
            'safe': safe,
        }
        if not safe:
            unsafe_passing_marks.append(m)

    non_regression_safe = role_safe and (len(unsafe_passing_marks) == 0)

    # --- 2. scaling_verdict ---
    sig_marks_vs_mv75: list[str] = []
    for m in D112_V3_MARKS:
        key = f'shared__{m}'
        if key not in sh_75:
            raise SystemExit(f'refused: evaluate_verdicts missing {key} in mv75_3x_subset_vs_mv75')
        if d112p5l._finite_gt(sh_75[key]['delta']['interval'][0], 0.0):
            sig_marks_vs_mv75.append(m)

    mv78_75_role_ci_lo, mv78_75_role_ci_hi = mv78_75_metrics['shared__role']['delta']['interval']

    role_3x_beats_mv75 = d112p5l._finite_gt(role_75_ci_lo, 0.0)
    marks_3x_beats_mv75 = len(sig_marks_vs_mv75) >= 3
    mv78_beats_mv82_mv75_without_3x_drop = (
        d112p5l._finite_gt(mv78_75_role_ci_lo, 0.0) and d112p5l._finite_ge(role_75_delta, 0.0)
    )

    scales_beyond = (
        train_floor_ok
        and non_regression_safe
        and (role_3x_beats_mv75 or marks_3x_beats_mv75 or mv78_beats_mv82_mv75_without_3x_drop)
    )

    boosted_pr_lo = rare_75.get('boosted', {}).get('delta_pr_auc', {}).get('interval', [None, None])[0]
    scope_pr_lo = rare_75.get('scope_or_limitation', {}).get('delta_pr_auc', {}).get('interval', [None, None])[0]
    boosted_pr_gain = d112p5l._finite_gt(boosted_pr_lo, 0.0)
    scope_pr_gain = d112p5l._finite_gt(scope_pr_lo, 0.0)

    cal_gain_passing_marks = [
        m for m in PASSING_MARKS
        if d112p5l._finite_gt(cal_marks.get(m, {}).get('delta_oof_vs_050', {}).get('interval', [None, None])[0], 0.0)
    ]

    matches_with_gain = (
        (not scales_beyond)
        and train_floor_ok
        and non_regression_safe
        and (boosted_pr_gain or scope_pr_gain or len(cal_gain_passing_marks) >= 1)
    )

    if scales_beyond:
        scaling_verdict = 'base_scales_beyond_3x'
    elif matches_with_gain:
        scaling_verdict = 'base_matches_3x_with_rare_or_calibrated_gain'
    else:
        scaling_verdict = 'base_no_gain_over_3x_or_regressed'

    # --- 3. fast_vs_3x_large_verdict (G-04 fast-layer backbone gap) ---
    role_76 = sh_76['shared__role']
    role_76_delta = role_76['delta']['figure']
    role_76_ci_lo, role_76_ci_hi = role_76['delta']['interval']

    passing_below_mv76_margin: list[str] = []
    for m in PASSING_MARKS:
        key = f'shared__{m}'
        if key not in sh_76:
            raise SystemExit(f'refused: evaluate_verdicts missing {key} in mv75_3x_subset_vs_mv76')
        d_hi_76 = sh_76[key]['delta']['interval'][1]
        if not d112p5l._finite_ge(d_hi_76, -0.02):
            passing_below_mv76_margin.append(m)

    matches_or_beats_large_3x = (
        train_floor_ok
        and d112p5l._finite_ge(role_76_ci_lo, -0.02)
        and d112p5l._finite_ge(role_76_delta, -0.02)
        and (len(passing_below_mv76_margin) == 0)
    )
    narrows_but_trails_large_3x = (
        (not matches_or_beats_large_3x)
        and train_floor_ok
        and d112p5l._finite_gt(role_75_delta, 0.0)
        and _finite_lt(role_76_delta, 0.0)
    )

    if matches_or_beats_large_3x:
        fast_vs_3x_large_verdict = 'base_5x_matches_or_beats_large_3x'
    elif narrows_but_trails_large_3x:
        fast_vs_3x_large_verdict = 'base_5x_narrows_but_trails_large_3x'
    else:
        fast_vs_3x_large_verdict = 'large_3x_still_beats_base_5x'

    return {
        'scaling_verdict': scaling_verdict,
        'fast_vs_3x_large_verdict': fast_vs_3x_large_verdict,
        'shared_train_floor_ok': train_floor_ok,
        'non_regression_safe': non_regression_safe,
        'role_safe': role_safe,
        'unsafe_passing_marks': unsafe_passing_marks,
        'passing_marks_below_mv76_margin': passing_below_mv76_margin,
        'role_3x_beats_mv75': role_3x_beats_mv75,
        'sig_marks_vs_mv75_050': sig_marks_vs_mv75,
        'mv78_beats_mv82_mv75_without_3x_drop': mv78_beats_mv82_mv75_without_3x_drop,
        'boosted_pr_auc_vs_mv75_gain': boosted_pr_gain,
        'scope_pr_auc_vs_mv75_gain': scope_pr_gain,
        'calibrated_gain_passing_marks_5x': cal_gain_passing_marks,
        'role_summary': {
            'mv75_3x_vs_mv75_delta': role_75_delta,
            'mv75_3x_vs_mv75_ci': [role_75_ci_lo, role_75_ci_hi],
            'mv75_3x_vs_mv76_delta': role_76_delta,
            'mv75_3x_vs_mv76_ci': [role_76_ci_lo, role_76_ci_hi],
            'mv78_vs_mv82_mv75_ci': [mv78_75_role_ci_lo, mv78_75_role_ci_hi],
        },
        'passing_marks_status_vs_mv75': passing_status_vs_mv75,
        'rule_thresholds': copy.deepcopy(STEP2_VERDICT_RULE),
    }


def compare(
    *,
    pooled_dir: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv74_dir: Path = MV74_DIR,
    mv69_dir: Path = MV69_DIR,
    mv82_dir: Path = MV82_DIR,
    mv84_dir: Path | None = None,
    bootstrap_draws: int = 2000,
    out_path: Path | None = None,
) -> dict:
    """Run all 5 required MV-88 Step 2 comparisons (+ optional mv84 diagnostic), train_floor check, and verdicts."""
    pooled_dir = Path(pooled_dir)
    mv75_dir = Path(mv75_dir)
    mv76_dir = Path(mv76_dir)
    mv74_dir = Path(mv74_dir)
    mv69_dir = Path(mv69_dir)
    mv82_dir = Path(mv82_dir)

    pooled_plan, pooled_plan_sha = mtm._planned(pooled_dir)
    mv75_plan, mv75_plan_sha = d112p5l._load_archived_plan(mv75_dir, 'mv75')
    mv76_plan, mv76_plan_sha = d112p5l._load_archived_plan(mv76_dir, 'mv76')
    mv74_plan, mv74_plan_sha = d112p5l._load_archived_plan(mv74_dir, 'mv74')
    mv69_plan, mv69_plan_sha = d112p5l._load_archived_plan(mv69_dir, 'mv69')

    slice_map = mtm._load_json(pooled_dir / 'slice_map.json', 'slice_map.json')
    slice_entries = slice_map.get('entries')
    if not isinstance(slice_entries, dict) or not slice_entries:
        raise SystemExit('refused: slice_map.json is missing or empty')

    plan_sha = {
        'mv88': pooled_plan_sha,
        'mv75': mv75_plan_sha,
        'mv76': mv76_plan_sha,
        'mv74': mv74_plan_sha,
        'mv69': mv69_plan_sha,
    }
    pred_sha = {
        'mv88': d112p3._verify_predictions_metadata(pooled_dir, 'mv88', pooled_plan_sha),
        'mv75': d112p3._verify_predictions_metadata(mv75_dir, 'mv75', mv75_plan_sha),
        'mv76': d112p3._verify_predictions_metadata(mv76_dir, 'mv76', mv76_plan_sha),
        'mv74': d112p3._verify_predictions_metadata(mv74_dir, 'mv74', mv74_plan_sha),
        'mv69': d112p3._verify_predictions_metadata(mv69_dir, 'mv69', mv69_plan_sha),
    }

    mv88_pred_meta = mtm._load_json(pooled_dir / 'predictions.json', 'mv88 predictions.json')
    shared_train_floor = verify_shared_train_floor(pooled_dir, pooled_plan, pooled_plan_sha, mv88_pred_meta)

    comparisons: dict[str, dict] = {}
    with (
        np.load(pooled_dir / 'predictions.npz') as npz_mv88,
        np.load(mv75_dir / 'predictions.npz') as npz_mv75,
        np.load(mv76_dir / 'predictions.npz') as npz_mv76,
        np.load(mv74_dir / 'predictions.npz') as npz_mv74,
        np.load(mv69_dir / 'predictions.npz') as npz_mv69,
    ):
        # 1. mv75_3x_subset_vs_mv75
        comparisons['mv75_3x_subset_vs_mv75'] = {
            'shared_heads': d112p5l._compare_shared_heads(
                subset_name='mv75_3x_subset_vs_mv75',
                slice_label='mv75_3x',
                target_slices=MV75_3X_SLICES,
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv88,
                base_plan=mv75_plan,
                base_npz=npz_mv75,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            ),
            'rare_marks_calibrated': _compare_rare_marks_calibrated(
                subset_name='mv75_3x_subset_vs_mv75_rare',
                target_slices=MV75_3X_SLICES,
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv88,
                base_plan=mv75_plan,
                base_npz=npz_mv75,
                slice_entries=slice_entries,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            ),
        }

        # 2. mv75_3x_subset_vs_mv76
        comparisons['mv75_3x_subset_vs_mv76'] = {
            'shared_heads': d112p5l._compare_shared_heads(
                subset_name='mv75_3x_subset_vs_mv76',
                slice_label='mv75_3x',
                target_slices=MV75_3X_SLICES,
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv88,
                base_plan=mv76_plan,
                base_npz=npz_mv76,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            ),
            'rare_marks_calibrated': _compare_rare_marks_calibrated(
                subset_name='mv75_3x_subset_vs_mv76_rare',
                target_slices=MV75_3X_SLICES,
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv88,
                base_plan=mv76_plan,
                base_npz=npz_mv76,
                slice_entries=slice_entries,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            ),
        }

        # 3. mv67_subset_scaling_curve (vs mv69, mv74, mv75, mv76)
        comparisons['mv67_subset_scaling_curve'] = {
            'vs_mv69': d112p5l._compare_shared_heads(
                subset_name='mv67_subset_vs_mv69',
                slice_label='mv67',
                target_slices='mv67',
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv88,
                base_plan=mv69_plan,
                base_npz=npz_mv69,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            ),
            'vs_mv74': d112p5l._compare_shared_heads(
                subset_name='mv67_subset_vs_mv74',
                slice_label='mv67',
                target_slices='mv67',
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv88,
                base_plan=mv74_plan,
                base_npz=npz_mv74,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            ),
            'vs_mv75': d112p5l._compare_shared_heads(
                subset_name='mv67_subset_vs_mv75',
                slice_label='mv67',
                target_slices='mv67',
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv88,
                base_plan=mv75_plan,
                base_npz=npz_mv75,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            ),
            'vs_mv76': d112p5l._compare_shared_heads(
                subset_name='mv67_subset_vs_mv76',
                slice_label='mv67',
                target_slices='mv67',
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv88,
                base_plan=mv76_plan,
                base_npz=npz_mv76,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            ),
        }

        # 4. mv78_subset_vs_mv82 (vs_mv82_mv75 + vs_mv82_mv76)
        mv78_cmp, mv82_hashes = _compare_mv78_vs_mv82(
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv88,
            mv82_dir=mv82_dir,
            slice_entries=slice_entries,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv78_subset'],
        )
        comparisons['mv78_subset_vs_mv82'] = mv78_cmp
        pred_sha['mv82_mv75'] = mv82_hashes['mv82_mv75_predictions_sha256']
        pred_sha['mv82_mv76'] = mv82_hashes['mv82_mv76_predictions_sha256']
        plan_sha['mv82_freeze'] = mv82_hashes['mv82_freeze_sha256']

        # 5. pooled_5x_full_calibration
        comparisons['pooled_5x_full_calibration'] = d112p5l._evaluate_pooled_5x_full_calibration(
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv88,
            bootstrap_draws=bootstrap_draws,
            role_bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_5x'],
            marks_bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_5x_calibration'],
        )

        # 6. Optional mv84_5x_large_parity diagnostic (NEVER enters evaluate_verdicts)
        if mv84_dir is not None:
            mv84_path = Path(mv84_dir)
            if (mv84_path / 'predictions.json').is_file():
                mv84_plan, mv84_plan_sha = d112p5l._load_archived_plan(mv84_path, 'mv84')
                mv84_pred_sha = d112p3._verify_predictions_metadata(mv84_path, 'mv84', mv84_plan_sha)
                plan_sha['mv84'] = mv84_plan_sha
                pred_sha['mv84'] = mv84_pred_sha
                with np.load(mv84_path / 'predictions.npz') as npz_mv84:
                    comparisons['mv84_5x_large_parity'] = d112p5l._compare_shared_heads(
                        subset_name='mv84_5x_large_parity',
                        slice_label='pooled_5x',
                        target_slices=None,
                        pooled_plan=pooled_plan,
                        pooled_npz=npz_mv88,
                        base_plan=mv84_plan,
                        base_npz=npz_mv84,
                        slice_entries=slice_entries,
                        require_identical_folds=True,
                        bootstrap_draws=bootstrap_draws,
                        bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_5x'],
                    )

    verdict = evaluate_verdicts(
        shared_train_floor=shared_train_floor,
        mv75_3x_subset_vs_mv75=comparisons['mv75_3x_subset_vs_mv75'],
        mv75_3x_subset_vs_mv76=comparisons['mv75_3x_subset_vs_mv76'],
        mv78_subset_vs_mv82=comparisons['mv78_subset_vs_mv82'],
        pooled_5x_full_calibration=comparisons['pooled_5x_full_calibration'],
    )

    result = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'mark_pos_weights': dict(MV88_MARK_POS_WEIGHTS),
        'subset_bootstrap_seeds': dict(SUBSET_BOOTSTRAP_SEEDS),
        'plan_sha256': plan_sha,
        'predictions_sha256': pred_sha,
        'shared_train_floor': shared_train_floor,
        'comparisons': comparisons,
        'verdict': verdict,
    }

    all_docs = set(pooled_plan.fold_of_doc)
    all_secs = {s['section'] for s in pooled_plan.sections}
    forbidden = d112m._collect_forbidden_tokens(pooled_plan.files['sections'], all_docs, all_secs)
    d112m._assert_no_private_leak(result, forbidden, 'MV-88 comparison')
    json.dumps(result, ensure_ascii=False, allow_nan=False)

    if out_path is not None:
        mtm._atomic_json(Path(out_path), result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-88: D-112 5x pooled ModernBERT-base (149M) multi-head rehearsal freeze & compare.'
    )
    sub = parser.add_subparsers(dest='stage', required=True)

    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv64-dir', type=Path, default=MV64_DIR)
    p_freeze.add_argument('--mv67-dir', type=Path, default=MV67_DIR)
    p_freeze.add_argument('--mv73-dir', type=Path, default=MV73_DIR)
    p_freeze.add_argument('--mv78-dir', type=Path, default=MV78_DIR)
    p_freeze.add_argument('--mv82-dir', type=Path, default=MV82_DIR)
    p_freeze.add_argument('--mv84-compat-dir', type=Path, default=MV84_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_BASE_DIR)
    p_freeze.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
    p_freeze.add_argument('--mv69-table-compat', type=Path, default=MV69_DIR / 'table_compat.jsonl')
    p_freeze.add_argument('--mv74-table-compat', type=Path, default=MV74_DIR / 'table_compat.jsonl')
    p_freeze.add_argument('--out', type=Path, default=OUT)
    p_freeze.add_argument('--record', type=Path, default=RECORD)

    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('--out', type=Path, default=OUT)
    p_cmp.add_argument('--mv75-dir', type=Path, default=MV75_DIR)
    p_cmp.add_argument('--mv76-dir', type=Path, default=MV76_DIR)
    p_cmp.add_argument('--mv74-dir', type=Path, default=MV74_DIR)
    p_cmp.add_argument('--mv69-dir', type=Path, default=MV69_DIR)
    p_cmp.add_argument('--mv82-dir', type=Path, default=MV82_DIR)
    p_cmp.add_argument('--mv84-dir', type=Path, default=None)
    p_cmp.add_argument('--bootstrap-draws', type=int, default=2000)
    p_cmp.add_argument('--write', type=Path, default=None)

    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        res = freeze(
            mv64_dir=args.mv64_dir,
            mv67_dir=args.mv67_dir,
            mv73_dir=args.mv73_dir,
            mv78_dir=args.mv78_dir,
            mv82_dir=args.mv82_dir,
            mv84_compat_dir=args.mv84_compat_dir,
            out=args.out,
            record_path=args.record,
            model_dir=args.model_dir,
            mv33_dir=args.mv33_dir,
            mv69_table_compat_path=args.mv69_table_compat,
            mv74_table_compat_path=args.mv74_table_compat,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.stage == 'compare':
        res = compare(
            pooled_dir=args.out,
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            mv74_dir=args.mv74_dir,
            mv69_dir=args.mv69_dir,
            mv82_dir=args.mv82_dir,
            mv84_dir=args.mv84_dir,
            bootstrap_draws=args.bootstrap_draws,
            out_path=args.write,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
