"""MV-81 Step 1: review-gated freeze of D-112 3x pooled ModernBERT-large rare-mark pos_weight rehearsal.

Tests ONE single controlled factor vs. D-023-audited MV-76 (``PR #1517``) & MV-79 (``PR #1522``),
using MV-58's newly merged ``mark_pos_weights`` (``PR #1525``): setting positive-class training loss
weights ``config['heads']['mark_pos_weights'] = {'scope_or_limitation': 5.0, 'boosted': 10.0}``
(matching ``~sqrt(neg/pos)`` on ``4.49%`` and ``0.98%`` positive prevalence; all 7 already-passing
marks omitted / default ``1.0``), holding every other factor verbatim from MV-76:
- Exact same 3x pooled zero-overlap D-112 dataset (MV-64 + MV-67 + MV-73 rolled-up: 24 non-MV-33
  discovery docs, 7 areas, 160 unique ``(doc, sec)`` sections, 182 units, 3,633 zero-overlap eval
  sentences across 4,724 total section sentences, verbatim 24/24 MV-74/MV-75/MV-76 document folds
  via ``EXTRA_FOLDS_SEED = 74000``, 0 MV-33 overlap, 0 test-half overlap, 26 MV-64
  ``refute_or_reject`` roles masked while preserving all 9 shared marks),
- Local cached ``answerdotai/ModernBERT-large`` (395M, rev ``45bb4654a4d5aaff24dd11d4781fa46d39bf8c13``),
  ``include_heading_and_para_marks = false``, ``loss_weights = {role: 1.0, each of 9 marks: 1/9}``
  (verbatim MV-76 1:1), ``lr = 5e-5``, ``epochs = 24``, ``warmup_share = 0.1``,
  ``sections_per_update = 1``, ``stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}``,
  fresh disjoint seeds ``81001..81003`` + replacement seeds ``81004..81006``,
- ``arms = ["shared"]`` ONLY (15 base models across 5 folds, at most 30 with replacements; audited
  MV-76 already supplies the verbatim-fold unweighted ``shared`` and ``only:role`` baselines).

Strictly LLM-built provisional rehearsal (D-110, D-112, D-034) — NOT MV-46's final operator-edited
scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or
MV-46. Step 1 runs ZERO GPU fits and sends ZERO model requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_pooled_3x_large_rare_posweight_rehearsal freeze --out /work/embed-write/output/moves/mv81-r313
    python -m experiments.d112_pooled_3x_large_rare_posweight_rehearsal compare --out /work/embed-write/output/moves/mv81-r313

Reuses verified helpers from ``experiments.d112_pooled_3x_large_role2x_rehearsal``,
``experiments.d112_pooled_3x_large_rehearsal``, ``experiments.d112_pooled_3x_rehearsal``,
``experiments.d112_pooled_scaling_rehearsal``, ``experiments.d112_mark_threshold_calibration``,
``experiments.d112_v2_multihead_rehearsal``, and unmodified ``experiments.move_tagger_multi.plan``.
Memory: O(4,724) sentences (streams ``table_compat.jsonl`` and ``sections_compat.jsonl``).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_pooled_3x_large_rehearsal as d112p3l
from experiments import d112_pooled_3x_large_role2x_rehearsal as d112r2x
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW = 'MV-81'
GATE = 'd112_pooled_3x_large_rare_posweight_rehearsal'
MV64_DIR = d112p3l.MV64_DIR
MV67_DIR = d112p3l.MV67_DIR
MV73_DIR = d112p3l.MV73_DIR
MV68_DIR = d112p3l.MV68_DIR
MV69_DIR = d112p3l.MV69_DIR
MV74_DIR = d112p3l.MV74_DIR
MV75_DIR = d112p3l.MV75_DIR
MV76_DIR = d112p3l.OUT
MV33_DIR = d112p3l.MV33_DIR
OUT = Path('/work/embed-write/output/moves/mv81-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODERNBERT_LARGE_REVISION = d112p3l.MODERNBERT_LARGE_REVISION
MODERNBERT_LARGE_DIR = d112p3l.MODERNBERT_LARGE_DIR
MODERNBERT_LARGE_SHA256: dict[str, str] = dict(d112p3l.MODERNBERT_LARGE_SHA256)

MV64_SHA256 = d112p3l.MV64_SHA256
MV67_SHA256 = d112p3l.MV67_SHA256
MV73_SHA256 = d112p3l.MV73_SHA256
MV74_TABLE_COMPAT_SHA256 = d112p3l.MV74_TABLE_COMPAT_SHA256
MV76_DATA_ARTIFACTS_SHA256 = dict(d112r2x.MV76_DATA_ARTIFACTS_SHA256)
MV76_PLAN_TOKEN_IDS_SHA256 = d112r2x.MV76_PLAN_TOKEN_IDS_SHA256
MV76_PLAN_TARGETS_SHA256 = d112r2x.MV76_PLAN_TARGETS_SHA256

D112_V3_ROLES = d112p3l.D112_V3_ROLES
D112_V3_MARKS = d112p3l.D112_V3_MARKS
DROPPED_V2_ROLE = d112p3l.DROPPED_V2_ROLE

RARE_MARKS: tuple[str, ...] = ('scope_or_limitation', 'boosted')
PASSING_MARKS: tuple[str, ...] = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)
RARE_MARK_POS_WEIGHTS: dict[str, float] = {
    'scope_or_limitation': 5.0,
    'boosted': 10.0,
}

ROLE_LOSS_WEIGHT = 1.0
TOTAL_MARK_LOSS_WEIGHT = 1.0
MV76_LOSS_WEIGHTS: dict[str, float] = {
    'role': ROLE_LOSS_WEIGHT,
    **{m: TOTAL_MARK_LOSS_WEIGHT / len(D112_V3_MARKS) for m in D112_V3_MARKS},
}

ARMS = ['shared']
INCLUDE_HEADING_AND_PARA_MARKS = False
SELECTED_LR = 5e-5
EPOCHS = 24
WARMUP_SHARE = 0.1
EXTRA_FOLDS_SEED = d112p3l.EXTRA_FOLDS_SEED  # 74000: verbatim 24/24 fold parity with MV-74/MV-75/MV-76
BASE_SEEDS = [81001, 81002, 81003]
REPLACEMENT_SEEDS = [81004, 81005, 81006]
BOOTSTRAP_SEED = 81100
SUBSET_BOOTSTRAP_SEEDS: dict[str, int] = {
    'pooled_3x': 81100,
    'mv67_subset': 81100,
    'mv64_subset': 81200,
    'mv73_subset': 81300,
}
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))
MIN_TRAIN_FLOOR = 0.60
THRESHOLD_GRID = list(d112cal.THRESHOLD_GRID)

_SHARED_HEADS = ['shared__role', *(f'shared__{m}' for m in D112_V3_MARKS)]

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-81 Step 1 must pass independent strong-model D-034 review and merge to main.'
    ),
}

STEP2_VERDICT_RULE = {
    'passing_marks': list(PASSING_MARKS),
    'rare_marks': list(RARE_MARKS),
    'role_min_delta_ci_hi': -0.01,
    'passing_mark_min_kappa': 0.60,
    'passing_mark_min_delta_ci_hi': -0.02,
    'rare_mark_adopt_bar': 0.60,
    'outcomes': [
        'adopt_rare_pos_weights_for_5x',
        'partial_gain_needs_more_positives',
        'neutral_or_regressed_keep_unweighted',
    ],
    'delta_best_definition': (
        'Each model fixes its winning operating point once on the full sample before bootstrapping '
        '(mv81_best_mode = "0.50" if pk0_full >= pko_full else "oof", finite beats NaN; likewise '
        'mv76_best_mode for MV-76), and each bootstrap draw evaluates '
        'delta_best(w) = binary_kappa(p_best_pred, y_true, w) - binary_kappa(b_best_pred, y_true, w) '
        'with no per-draw max().'
    ),
    'description': (
        'non_rare_safe = (role_delta_vs_mv76_ci_hi >= -0.01) and all(mv81_kappa[m] >= 0.60 and '
        'delta_vs_mv76_ci_hi[m] >= -0.02 for m in PASSING_MARKS). '
        'any_rare_hits_bar = any(max(rare[m][kappa_050], rare[m][kappa_oof]) >= 0.60 and '
        'rare[m][delta_best_ci_lo] > 0.0 for m in RARE_MARKS), where delta_best fixes each '
        'model\'s winning operating point (0.50 vs oof) once on the full sample before '
        'bootstrapping (no per-draw max()). '
        'any_rare_sig_gain = any(rare[m][delta_oof_ci_lo] > 0.0 or rare[m][delta_pr_auc_ci_lo] > 0.0 '
        'for m in RARE_MARKS). '
        'adopt_rare_pos_weights_for_5x iff non_rare_safe and any_rare_hits_bar; '
        'partial_gain_needs_more_positives iff non_rare_safe and (not any_rare_hits_bar) and any_rare_sig_gain; '
        'neutral_or_regressed_keep_unweighted otherwise.'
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
            'name': 'pooled_3x_vs_mv76_shared',
            'description': (
                'MV-81 (mark_pos_weights={scope_or_limitation: 5.0, boosted: 10.0}) minus audited '
                'MV-76 (unweighted) on all 10 shared__* heads at default 0.50 across full pooled 3x '
                '(24 docs / 3,633 sents, identical 24/24 folds).'
            ),
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'rare_marks_calibrated_vs_mv76',
            'description': (
                'Nested-CV t_oof calibration (35-point grid 0.050..0.900 via d112_mark_threshold_calibration), '
                'threshold-free PR-AUC and ROC-AUC, and 2,000-draw paired document-level bootstrap deltas '
                '(kappa_050, kappa_oof, fixed-operating-point best_kappa/delta_best with no per-draw max(), '
                'and pr_auc) for scope_or_limitation and boosted vs audited MV-76.'
            ),
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
            'requires_identical_folds': True,
            'marks': list(RARE_MARKS),
        },
        {
            'name': 'mv67_subset_vs_mv76',
            'description': 'MV-81 minus MV-76 shared__* paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical folds).',
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'mv64_subset_vs_mv76',
            'description': 'MV-81 minus MV-76 shared__* paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents, identical folds).',
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'mv73_subset_vs_mv76',
            'description': 'MV-81 minus MV-76 shared__* paired document-level bootstrap on MV-73 rolled-up subset (13 docs / 1,201 sents, identical folds).',
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
    ],
}

DISCLAIMER = (
    'Strictly LLM-built/provisional 3x pooled ModernBERT-large (395M) rare-mark mark_pos_weights '
    '(scope_or_limitation=5.0, boosted=10.0) rehearsal on D-023-audited MV-64 + MV-67 + MV-73 '
    'rolled-up (D-110, D-112). NOT MV-46 operator-edited scheme; carries zero expert/operator '
    'judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)


def verify_inputs(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    mv73_dir: Path = MV73_DIR,
    model_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_LARGE_SHA256,
) -> dict:
    """Verify MV-64, MV-67, MV-73, MV-74 table_compat, ModernBERT-large, MV-33, and explicit exclusions."""
    return d112p3l.verify_inputs(
        mv64_dir=mv64_dir,
        mv67_dir=mv67_dir,
        mv73_dir=mv73_dir,
        model_dir=model_dir,
        mv33_dir=mv33_dir,
        mv74_table_compat_path=mv74_table_compat_path,
        expected_mv64_sha256=expected_mv64_sha256,
        expected_mv67_sha256=expected_mv67_sha256,
        expected_mv73_sha256=expected_mv73_sha256,
        expected_mv74_table_compat_sha256=expected_mv74_table_compat_sha256,
        expected_model_sha256=expected_model_sha256,
    )


def build_config(
    report_marks: list[str],
    *,
    skip_marks: list[str] | None = None,
    encoder_cfg: dict | None = None,
    model_dir: Path = MODERNBERT_LARGE_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_LARGE_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json for MV-81 (ModernBERT-large, shared-only, rare pos_weights)."""
    cfg = d112p3l.build_config(
        report_marks,
        skip_marks=skip_marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=model_files_sha256,
    )
    active_marks = [h for h in cfg['heads']['active'] if h != 'role']
    if not active_marks:
        raise SystemExit('refused: MV-81 requires active mark heads for rare-mark pos_weights')
    missing_rare = [m for m in RARE_MARKS if m not in active_marks]
    if missing_rare:
        raise SystemExit(f'refused: MV-81 requires active rare marks {missing_rare}')

    cfg['arms'] = list(ARMS)
    cfg['input']['include_heading_and_para_marks'] = INCLUDE_HEADING_AND_PARA_MARKS
    cfg['heads']['loss_weights'] = {
        'role': ROLE_LOSS_WEIGHT,
        **{m: TOTAL_MARK_LOSS_WEIGHT / len(active_marks) for m in active_marks},
    }
    cfg['heads']['mark_pos_weights'] = dict(RARE_MARK_POS_WEIGHTS)
    cfg['training']['learning_rate'] = SELECTED_LR
    cfg['training']['epochs'] = EPOCHS
    cfg['training']['warmup_share'] = WARMUP_SHARE
    cfg['training']['sections_per_update'] = 1
    cfg['training']['seeds'] = list(BASE_SEEDS)
    cfg['training']['replacement_seeds'] = list(REPLACEMENT_SEEDS)
    cfg['stall'] = {h: dict(STALL_RULE) for h in cfg['heads']['active']}
    cfg['evaluation']['bootstrap_seed'] = BOOTSTRAP_SEED
    cfg['evaluation']['min_train_floor'] = MIN_TRAIN_FLOOR
    mtm.check_config(cfg, report_marks)
    return cfg


def _step2_commands(out: Path, sections_path: Path, n_folds: int) -> dict:
    """Build exact MV-81 Step 2 RTX 3090 fit, predict, read, compare, and move_tagger_serve commands."""
    out_str = str(out)
    sec_str = str(sections_path)
    all_folds = ' '.join(str(f) for f in range(n_folds))
    py_train = (
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
        'PYTHONDONTWRITEBYTECODE=1 /work/embed-write-train/venv/bin/python'
    )
    py_gate = (
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
        'PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python'
    )
    return {
        'fit_3090': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 180m '
            f'-n "embed-write MV-81 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m '
            f'-n "embed-write MV-81 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-81 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'compare': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-81 compare" -- '
            f'{py_gate} -m experiments.d112_pooled_3x_large_rare_posweight_rehearsal compare '
            f'--out {out_str} --mv76-dir {MV76_DIR} '
            f'--write {out_str}/compare.json'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-81 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 10m '
            f'-n "embed-write MV-81 serve score" -- '
            f'{py_train} -m experiments.move_tagger_serve score '
            f'--bundle {out_str}/bundle-fold0 --sections {sec_str} '
            f'--out {out_str}/serve-preds-fold0.jsonl --device cuda'
        ),
    }


def freeze(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    mv73_dir: Path = MV73_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    *,
    model_dir: Path = MODERNBERT_LARGE_DIR,
    mv33_dir: Path | None = MV33_DIR,
    mv69_table_compat_path: Path | None = MV69_DIR / 'table_compat.jsonl',
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_LARGE_SHA256,
    expected_mv76_data_sha256: dict[str, str] | None = MV76_DATA_ARTIFACTS_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-81 Step 1 freeze (0 fits, 0 model requests, $0.00 USD) and write 7 freeze files + preregistration."""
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
        model_dir=model_dir,
        mv33_dir=mv33_dir,
        mv74_table_compat_path=mv74_table_compat_path,
        expected_mv64_sha256=expected_mv64_sha256,
        expected_mv67_sha256=expected_mv67_sha256,
        expected_mv73_sha256=expected_mv73_sha256,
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
    pooled_info = d112p3.build_pooled_3x_compat(
        mv67_sections_path=verified['mv67']['paths']['sections.jsonl'],
        mv64_sections_path=verified['mv64']['paths']['sections.jsonl'],
        mv73_sections_path=verified['mv73']['paths']['sections.jsonl'],
        mv67_table_path=verified['mv67']['paths']['run/table.jsonl'],
        mv64_table_path=verified['mv64']['paths']['run/table.jsonl'],
        mv73_table_path=verified['mv73']['paths']['run/table_rolled_up.jsonl'],
        out_dir=out,
        mv67_folds_number=verified['folds_number'],
        mv67_folds_seed=verified['mv67_folds_seed'],
        extra_folds_seed=EXTRA_FOLDS_SEED,
        mv69_table_compat_path=mv69_table_compat_path,
        mv74_table_compat_path=mv74_table_compat_path,
    )

    if expected_mv76_data_sha256 is not None:
        actual_data_sha = {
            'sections_compat.jsonl': pooled_info['sections_compat_sha256'],
            'table_compat.jsonl': pooled_info['table_compat_sha256'],
            'slice_map.json': pooled_info['slice_map_sha256'],
        }
        for fname, exp_sha in expected_mv76_data_sha256.items():
            if actual_data_sha.get(fname) != exp_sha:
                raise SystemExit(
                    f'refused: MV-81 {fname} SHA-256 ({actual_data_sha.get(fname)}) '
                    f'differs from audited MV-76 ({exp_sha})'
                )

    report_compat = {
        'adapter': 'mv81_pooled_3x_large_rare_posweight_mv67_mv64_mv73_to_move_tagger_multi_report_compat_v1',
        'source_row': ROW,
        'table_sha256': pooled_info['table_compat_sha256'],
        'roles': list(roles),
        'marks': list(marks),
    }
    mtm.check_report(report_compat)

    report_compat_path = out / 'report_compat.json'
    config_path = out / 'config.json'
    mtm._atomic_json(report_compat_path, report_compat)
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
    if expected_mv76_data_sha256 is not None:
        if plan_snapshot['token_ids_sha256'] != MV76_PLAN_TOKEN_IDS_SHA256:
            raise SystemExit(
                f'refused: MV-81 plan token_ids_sha256 ({plan_snapshot["token_ids_sha256"]}) '
                f'differs from audited MV-76 ({MV76_PLAN_TOKEN_IDS_SHA256})'
            )
        if plan_snapshot['targets_sha256'] != MV76_PLAN_TARGETS_SHA256:
            raise SystemExit(
                f'refused: MV-81 plan targets_sha256 ({plan_snapshot["targets_sha256"]}) '
                f'differs from audited MV-76 ({MV76_PLAN_TARGETS_SHA256})'
            )

    n_folds = plan_snapshot['folds']

    fold_summary, role_counts, mark_counts, all_docs, all_sections = d112m._summarize_table(
        pooled_info['table_compat_path'],
        roles,
        marks,
        n_folds,
    )
    fold_breakdown, per_head_source = d112p3l._summarize_pooled_3x_by_source(
        pooled_info['table_compat_path'],
        pooled_info['slice_map_path'],
        roles,
        marks,
        n_folds,
        pooled_info['mv67_docs'],
        pooled_info['mv73_docs'],
    )
    for f_key, stats in fold_summary.items():
        stats.update(fold_breakdown[f_key])

    forbidden = (
        d112m._collect_forbidden_tokens(verified['mv67']['paths']['sections.jsonl'], all_docs, all_sections)
        | d112m._collect_forbidden_tokens(verified['mv64']['paths']['sections.jsonl'], all_docs, all_sections)
        | d112m._collect_forbidden_tokens(verified['mv73']['paths']['sections.jsonl'], all_docs, all_sections)
    )

    all_areas = sorted({a for stats in fold_summary.values() for a in stats['area_names']})
    counts = {
        'documents': plan_snapshot['counts']['documents'],
        'areas': len(all_areas),
        'area_names': all_areas,
        'sections': plan_snapshot['counts']['sections'],
        'units': plan_snapshot['counts']['units'],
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
        ],
        'mv67_documents': verified['mv67_docs_count'],
        'mv64_documents': verified['mv64_docs_count'],
        'mv73_documents': verified['mv73_docs_count'],
        'mv73_subset_of_mv67_docs': verified['mv73_subset_of_mv67_docs'],
        'mv67_subset_of_mv64_docs': verified['mv67_subset_of_mv64_docs'],
        'mv64_only_documents': pooled_info['mv64_only_docs_assigned'],
        'mv67_sections': pooled_info['mv67_sections'],
        'mv64_sections': pooled_info['mv64_sections'],
        'mv73_sections': pooled_info['mv73_sections'],
        'shared_sections_64_67': pooled_info['shared_sections_64_67'],
        'shared_sections_64_73': pooled_info['shared_sections_64_73'],
        'shared_sections_67_73': pooled_info['shared_sections_67_73'],
        'unique_sections': pooled_info['unique_sections'],
        'mv67_sentences': pooled_info['mv67_rows'],
        'mv64_sentences': pooled_info['mv64_rows'],
        'mv73_sentences': pooled_info['mv73_rows'],
        'pooled_sentences': pooled_info['total_rows'],
        'sentence_key_overlap': verified['sentence_key_overlap'],
        'sentence_key_overlap_by_pair': dict(verified['sentence_key_overlap_by_pair']),
        'mv33_docs_overlap': verified['mv33_docs_overlap'],
        'mv33_docs_checked': verified['mv33_docs_checked'],
        'masked_refute_or_reject_rows': pooled_info['masked_refute_or_reject_rows'],
        'mv73_none_roles': verified['mv73_none_roles'],
        'mv74_docs_folds_preserved': pooled_info['mv74_docs_folds_preserved'],
        'mv67_docs_folds_preserved': pooled_info['mv67_docs_folds_preserved'],
        'mv73_docs_folds_preserved': pooled_info['mv73_docs_folds_preserved'],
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
        'encoder_model': 'answerdotai/ModernBERT-large',
        'encoder_revision': MODERNBERT_LARGE_REVISION,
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
        Path(d112r2x.__file__).name: mtm._sha256_file(d112r2x.__file__),
        Path(d112p3l.__file__).name: mtm._sha256_file(d112p3l.__file__),
        Path(d112p3.__file__).name: mtm._sha256_file(d112p3.__file__),
        Path(d112p.__file__).name: mtm._sha256_file(d112p.__file__),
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
        'report_compat.json': mtm._sha256_file(report_compat_path),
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
        'version': 'pooled-3x-large-rare-posweight-v2-v3-v4rollup',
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
            'version': 'pooled-3x-large-rare-posweight-v2-v3-v4rollup',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                '3x pooled ModernBERT-large (395M, lr=5e-5, max_replacements=3, arms=[shared], '
                'verbatim MV-76 1:1 loss_weights) rare-mark mark_pos_weights rehearsal '
                '(scope_or_limitation=5.0, boosted=10.0; 7 passing marks unweighted at 1.0; '
                'MV-64 + MV-67 + MV-73 rolled-up, 3,633 eval sentences; 26 MV-64 refute_or_reject '
                'rows masked for role while preserving all 9 marks; 24/24 MV-74/MV-75/MV-76 folds '
                'preserved verbatim). NOT MV-46 operator-edited scheme and decides nothing for '
                'MV-33, MV-43, MV-44, or MV-46. Zero fits run, zero model requests sent.'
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


def _presorted_weighted_ap(
    sorted_truth: np.ndarray,
    distinct_mask: np.ndarray,
    order: np.ndarray,
    weights: np.ndarray | None,
) -> float:
    """Exact step-function weighted Average Precision (PR-AUC) using pre-sorted score order."""
    if weights is None:
        w_ord = np.ones(len(sorted_truth), dtype=np.float64)
    else:
        w_ord = np.asarray(weights, dtype=np.float64)[order]
    pos_w = float(w_ord[sorted_truth == 1].sum())
    if pos_w <= 0.0:
        return float('nan')
    tp_cum = np.cumsum(np.where(sorted_truth == 1, w_ord, 0.0))[distinct_mask]
    fp_cum = np.cumsum(np.where(sorted_truth == 0, w_ord, 0.0))[distinct_mask]
    denom = tp_cum + fp_cum
    prec = np.where(denom > 0.0, tp_cum / np.where(denom > 0.0, denom, 1.0), 0.0)
    rec = tp_cum / pos_w
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def _compare_rare_marks_calibrated(
    *,
    pooled_plan: mtm.Plan,
    pooled_npz,
    mv76_plan: mtm.Plan,
    mv76_npz,
    slice_entries: dict[str, str],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Nested-CV t_oof calibration, PR-AUC, ROC-AUC, and paired bootstrap deltas for rare marks vs MV-76."""
    aligned_pairs, subset_docs, folds_identical = d112r2x._align_slice_eval_pairs(
        subset_name='rare_marks_calibrated_vs_mv76',
        target_slice=None,
        pooled_plan=pooled_plan,
        base_plan=mv76_plan,
        slice_entries=slice_entries,
        require_identical_folds=True,
    )

    marks_out: dict[str, dict] = {}
    for offset, mark in enumerate(RARE_MARKS):
        arr_key = f'shared__{mark}'
        if arr_key not in pooled_npz:
            raise SystemExit(f'refused: MV-81 predictions.npz missing {arr_key}')
        if arr_key not in mv76_npz:
            raise SystemExit(f'refused: MV-76 predictions.npz missing {arr_key}')
        p_full = pooled_npz[arr_key]
        b_full = mv76_npz[arr_key]
        if not np.all(np.isfinite(p_full)) or not np.all(np.isfinite(b_full)):
            raise SystemExit(f'refused: non-finite probabilities for {arr_key}')

        eval_docs: list[str] = []
        eval_truth_int: list[int] = []
        p_indices: list[int] = []
        b_indices: list[int] = []
        for doc, gp, gb in aligned_pairs:
            tp = pooled_plan.truth[mark][gp]
            tb = mv76_plan.truth[mark][gb]
            if tp is None or tb is None:
                continue
            if tp != tb:
                raise SystemExit(f'refused: rare_marks_calibrated_vs_mv76 truth mismatch for {mark}')
            eval_docs.append(doc)
            eval_truth_int.append(1 if tp == 'yes' else 0)
            p_indices.append(gp)
            b_indices.append(gb)

        if not eval_docs:
            raise SystemExit(f'refused: rare_marks_calibrated_vs_mv76 has zero aligned agreed sentences for {mark}')

        y_true = np.asarray(eval_truth_int, dtype=np.int8)
        fold_arr = np.asarray([pooled_plan.fold_of_doc[d] for d in eval_docs], dtype=np.int64)

        p_mean = p_full[:, p_indices, :].mean(axis=0)
        b_mean = b_full[:, b_indices, :].mean(axis=0)
        p_yes_idx = pooled_plan.head_classes[mark].index('yes')
        b_yes_idx = mv76_plan.head_classes[mark].index('yes')
        p_yes = np.asarray(p_mean[:, p_yes_idx], dtype=np.float64)
        b_yes = np.asarray(b_mean[:, b_yes_idx], dtype=np.float64)

        p_pred_050 = np.asarray(
            [1 if c == 'yes' else 0 for c in mtm._predicted_classes(p_mean, pooled_plan.head_classes[mark])],
            dtype=np.int8,
        )
        b_pred_050 = np.asarray(
            [1 if c == 'yes' else 0 for c in mtm._predicted_classes(b_mean, mv76_plan.head_classes[mark])],
            dtype=np.int8,
        )

        p_fold_t, p_pred_oof = d112cal.nested_cv_calibrate(
            p_yes, y_true, fold_arr, n_folds=pooled_plan.folds, grid=THRESHOLD_GRID
        )
        b_fold_t, b_pred_oof = d112cal.nested_cv_calibrate(
            b_yes, y_true, fold_arr, n_folds=mv76_plan.folds, grid=THRESHOLD_GRID
        )

        # Fix each model's winning operating point ONCE on the full sample before bootstrapping
        # (eliminates convex upward bias from per-draw max(pk0, pko) - max(bk0, bko)).
        pk0_full = d112cal.binary_kappa(p_pred_050, y_true)
        pko_full = d112cal.binary_kappa(p_pred_oof, y_true)
        bk0_full = d112cal.binary_kappa(b_pred_050, y_true)
        bko_full = d112cal.binary_kappa(b_pred_oof, y_true)

        mv81_best_mode = _select_best_mode(pk0_full, pko_full)
        mv76_best_mode = _select_best_mode(bk0_full, bko_full)
        p_best_pred = p_pred_050 if mv81_best_mode == '0.50' else p_pred_oof
        b_best_pred = b_pred_050 if mv76_best_mode == '0.50' else b_pred_oof

        # Pre-sort scores once for fast exact weighted PR-AUC across 2,000 bootstrap draws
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
            p_ap = _presorted_weighted_ap(p_sorted_truth, p_distinct, p_order, weights)
            b_ap = _presorted_weighted_ap(b_sorted_truth, b_distinct, b_order, weights)
            return {
                'mv81_kappa_050': pk0,
                'mv76_kappa_050': bk0,
                'delta_050': pk0 - bk0,
                'mv81_kappa_oof': pko,
                'mv76_kappa_oof': bko,
                'delta_oof': pko - bko,
                'mv81_best_kappa': p_best,
                'mv76_best_kappa': b_best,
                'delta_best': p_best - b_best,
                'mv81_pr_auc': p_ap,
                'mv76_pr_auc': b_ap,
                'delta_pr_auc': p_ap - b_ap,
            }

        boot = mtm._bootstrap_ci(eval_docs, bootstrap_draws, bootstrap_seed + offset, _metric_fn)
        p_roc = d112cal.roc_auc_score(p_yes, y_true)
        b_roc = d112cal.roc_auc_score(b_yes, y_true)

        marks_out[mark] = {
            'agreed_sentences': len(eval_docs),
            'agreed_yes': int(y_true.sum()),
            'mv81_best_mode': mv81_best_mode,
            'mv76_best_mode': mv76_best_mode,
            'mv81_fold_thresholds': p_fold_t,
            'mv76_fold_thresholds': b_fold_t,
            'mv81_kappa_050': boot['mv81_kappa_050'],
            'mv76_kappa_050': boot['mv76_kappa_050'],
            'delta_050': boot['delta_050'],
            'mv81_kappa_oof': boot['mv81_kappa_oof'],
            'mv76_kappa_oof': boot['mv76_kappa_oof'],
            'delta_oof': boot['delta_oof'],
            'mv81_best_kappa': boot['mv81_best_kappa'],
            'mv76_best_kappa': boot['mv76_best_kappa'],
            'delta_best': boot['delta_best'],
            'mv81_pr_auc': boot['mv81_pr_auc'],
            'mv76_pr_auc': boot['mv76_pr_auc'],
            'delta_pr_auc': boot['delta_pr_auc'],
            'mv81_roc_auc': p_roc,
            'mv76_roc_auc': b_roc,
            'delta_roc_auc': (p_roc - b_roc) if (p_roc is not None and b_roc is not None) else None,
            'mv81_classification_050': d112cal.classification_metrics(p_pred_050, y_true),
            'mv81_classification_oof': d112cal.classification_metrics(p_pred_oof, y_true),
            'mv76_classification_050': d112cal.classification_metrics(b_pred_050, y_true),
            'mv76_classification_oof': d112cal.classification_metrics(b_pred_oof, y_true),
        }

    return {
        'slice': 'pooled_3x',
        'documents': len(subset_docs),
        'aligned_eval_sentences': len(aligned_pairs),
        'folds_identical': folds_identical,
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_seed': bootstrap_seed,
        'threshold_grid_size': len(THRESHOLD_GRID),
        'marks': marks_out,
    }


def _finite_ge(val: float | None, threshold: float) -> bool:
    return val is not None and isinstance(val, (int, float)) and math.isfinite(val) and float(val) >= threshold


def _finite_gt(val: float | None, threshold: float) -> bool:
    return val is not None and isinstance(val, (int, float)) and math.isfinite(val) and float(val) > threshold


def evaluate_verdict(pooled_vs_mv76_shared: dict, rare_marks_calibrated_vs_mv76: dict) -> dict:
    """Evaluate pre-registered exhaustive MV-81 decision rule for 5x pooled ModernBERT-large recipe."""
    metrics = (
        pooled_vs_mv76_shared['metrics']
        if isinstance(pooled_vs_mv76_shared, dict) and 'metrics' in pooled_vs_mv76_shared
        else pooled_vs_mv76_shared
    )
    if not isinstance(metrics, dict) or 'shared__role' not in metrics:
        raise SystemExit('refused: evaluate_verdict requires pooled_3x_vs_mv76_shared metrics with shared__role')

    rare_marks = (
        rare_marks_calibrated_vs_mv76['marks']
        if isinstance(rare_marks_calibrated_vs_mv76, dict) and 'marks' in rare_marks_calibrated_vs_mv76
        else rare_marks_calibrated_vs_mv76
    )
    if not isinstance(rare_marks, dict):
        raise SystemExit('refused: evaluate_verdict requires rare_marks_calibrated_vs_mv76 marks dict')

    role_blk = metrics['shared__role']
    role_ci_lo, role_ci_hi = role_blk['delta']['interval']
    role_safe = _finite_ge(role_ci_hi, -0.01)

    passing_status: dict[str, dict] = {}
    unsafe_passing_marks: list[str] = []
    for m in PASSING_MARKS:
        key = f'shared__{m}'
        if key not in metrics:
            raise SystemExit(f'refused: evaluate_verdict missing required passing mark {key}')
        m_blk = metrics[key]
        mv81_k = m_blk['pooled']['figure']
        d_hi = m_blk['delta']['interval'][1]
        safe = _finite_ge(mv81_k, 0.60) and _finite_ge(d_hi, -0.02)
        passing_status[m] = {
            'mv81_kappa': mv81_k,
            'delta_vs_mv76_ci_hi': d_hi,
            'safe': safe,
        }
        if not safe:
            unsafe_passing_marks.append(m)

    non_rare_safe = role_safe and (len(unsafe_passing_marks) == 0)

    rare_status: dict[str, dict] = {}
    hits_bar_marks: list[str] = []
    sig_gain_marks: list[str] = []
    for m in RARE_MARKS:
        if m not in rare_marks:
            raise SystemExit(f'refused: evaluate_verdict missing required rare mark {m}')
        r_blk = rare_marks[m]
        k050 = r_blk['mv81_kappa_050']['figure']
        koof = r_blk['mv81_kappa_oof']['figure']
        d_best_lo = r_blk['delta_best']['interval'][0]
        d_oof_lo = r_blk['delta_oof']['interval'][0]
        d_pr_lo = r_blk['delta_pr_auc']['interval'][0]

        best_k = None
        if k050 is not None and koof is not None and math.isfinite(k050) and math.isfinite(koof):
            best_k = max(float(k050), float(koof))
        elif k050 is not None and math.isfinite(k050):
            best_k = float(k050)
        elif koof is not None and math.isfinite(koof):
            best_k = float(koof)

        hits_bar = _finite_ge(best_k, 0.60) and _finite_gt(d_best_lo, 0.0)
        sig_gain = _finite_gt(d_oof_lo, 0.0) or _finite_gt(d_pr_lo, 0.0)
        if hits_bar:
            hits_bar_marks.append(m)
        if sig_gain:
            sig_gain_marks.append(m)
        rare_status[m] = {
            'kappa_050': k050,
            'kappa_oof': koof,
            'best_kappa': best_k,
            'delta_best_ci_lo': d_best_lo,
            'delta_oof_ci_lo': d_oof_lo,
            'delta_pr_auc_ci_lo': d_pr_lo,
            'hits_bar': hits_bar,
            'sig_gain': sig_gain,
        }

    any_rare_hits_bar = len(hits_bar_marks) > 0
    any_rare_sig_gain = len(sig_gain_marks) > 0

    if non_rare_safe and any_rare_hits_bar:
        verdict = 'adopt_rare_pos_weights_for_5x'
    elif non_rare_safe and (not any_rare_hits_bar) and any_rare_sig_gain:
        verdict = 'partial_gain_needs_more_positives'
    else:
        verdict = 'neutral_or_regressed_keep_unweighted'

    return {
        'verdict': verdict,
        'non_rare_safe': non_rare_safe,
        'role_safe': role_safe,
        'unsafe_passing_marks': unsafe_passing_marks,
        'any_rare_hits_bar': any_rare_hits_bar,
        'any_rare_sig_gain': any_rare_sig_gain,
        'rare_marks_hitting_bar': hits_bar_marks,
        'rare_marks_with_sig_gain': sig_gain_marks,
        'role_summary': {
            'mv81_shared_role': role_blk['pooled']['figure'],
            'mv76_shared_role': role_blk['baseline']['figure'],
            'role_delta_vs_mv76_shared': role_blk['delta']['figure'],
            'role_delta_vs_mv76_shared_ci': [role_ci_lo, role_ci_hi],
        },
        'passing_marks_status': passing_status,
        'rare_marks_status': rare_status,
        'rule_thresholds': copy.deepcopy(STEP2_VERDICT_RULE),
    }


_HEX_LOWER = frozenset('0123456789abcdef')


def _is_sha256_hex(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in _HEX_LOWER for ch in val)


def _select_best_mode(k050: float, koof: float) -> str:
    """Select winning operating point ('0.50' vs 'oof') once on the full sample (finite beats NaN)."""
    f0 = math.isfinite(k050)
    fo = math.isfinite(koof)
    if f0 and fo:
        return '0.50' if k050 >= koof else 'oof'
    if f0:
        return '0.50'
    if fo:
        return 'oof'
    return '0.50'


def _load_archived_plan(run_dir: Path, label: str) -> tuple[mtm.Plan, str]:
    """Fail-closed loader for an archived baseline plan.json (e.g. MV-76 frozen before PR #1525).

    Verifies plan.json exists and parses cleanly, all recorded input files exist on disk and match
    held['files_sha256'], held['code_sha256'] is a non-empty dict[str, str] of 64-char hex SHA-256
    strings, and mtm.build_plan(held['files']).snapshot equals held on EVERY key except code_sha256.
    Returns (rebuilt_plan, sha256_bytes(plan.json)).
    """
    run_dir = Path(run_dir)
    plan_path = run_dir / 'plan.json'
    if not plan_path.is_file():
        raise SystemExit(f'refused: {label} plan.json is missing')
    plan_bytes = plan_path.read_bytes()
    held = mtm._load_json(plan_path, f'{label} plan.json')
    if not isinstance(held, dict):
        raise SystemExit(f'refused: {label} plan.json must be a JSON object')

    files = held.get('files')
    files_sha = held.get('files_sha256')
    if not isinstance(files, dict) or not files or not isinstance(files_sha, dict):
        raise SystemExit(f'refused: {label} plan.json missing files or files_sha256')
    if set(files.keys()) != set(files_sha.keys()):
        raise SystemExit(f'refused: {label} plan.json files and files_sha256 keys differ')
    for name, fpath in files.items():
        expected_sha = files_sha[name]
        if not isinstance(name, str) or not isinstance(fpath, str) or not _is_sha256_hex(expected_sha):
            raise SystemExit(f'refused: {label} plan.json malformed files/files_sha256 entry for {name}')
        p = Path(fpath)
        if not p.is_file() or mtm._sha256_file(p) != expected_sha:
            raise SystemExit(f'refused: {label} input file {name} has changed since plan')

    code_sha = held.get('code_sha256')
    if (
        not isinstance(code_sha, dict)
        or not code_sha
        or not all(isinstance(k, str) and bool(k) and _is_sha256_hex(v) for k, v in code_sha.items())
    ):
        raise SystemExit(f'refused: {label} plan.json has malformed code_sha256')

    rebuilt = mtm.build_plan(files)
    rebuilt_snap = json.loads(json.dumps(rebuilt.snapshot))
    rebuilt_cmp = {k: v for k, v in rebuilt_snap.items() if k != 'code_sha256'}
    held_cmp = {k: v for k, v in held.items() if k != 'code_sha256'}
    if rebuilt_cmp != held_cmp:
        raise SystemExit(f'refused: {label} rebuilt plan differs from plan.json')

    return rebuilt, hashlib.sha256(plan_bytes).hexdigest()


def compare(
    *,
    pooled_dir: Path = OUT,
    mv76_dir: Path = MV76_DIR,
    bootstrap_draws: int = 2000,
    out_path: Path | None = None,
) -> dict:
    """Compare MV-81 shared predictions against audited MV-76 (default 0.50, calibrated rare marks, and per-slice)."""
    pooled_dir = Path(pooled_dir)
    mv76_dir = Path(mv76_dir)

    pooled_plan, pooled_plan_sha = mtm._planned(pooled_dir)
    mv76_plan, mv76_plan_sha = _load_archived_plan(mv76_dir, 'mv76')

    slice_map = mtm._load_json(pooled_dir / 'slice_map.json', 'slice_map.json')
    slice_entries = slice_map.get('entries')
    if not isinstance(slice_entries, dict) or not slice_entries:
        raise SystemExit('refused: slice_map.json is missing or empty')

    pred_sha = {
        'mv81': d112p3._verify_predictions_metadata(pooled_dir, 'mv81', pooled_plan_sha),
        'mv76': d112p3._verify_predictions_metadata(mv76_dir, 'mv76', mv76_plan_sha),
    }
    plan_sha = {
        'mv81': pooled_plan_sha,
        'mv76': mv76_plan_sha,
    }

    mv81_pred_meta = mtm._load_json(pooled_dir / 'predictions.json', 'mv81 predictions.json')
    shared_train_floor = d112r2x.verify_shared_train_floor(pooled_dir, pooled_plan, pooled_plan_sha, mv81_pred_meta)

    comparisons: dict[str, dict] = {}
    with (
        np.load(pooled_dir / 'predictions.npz') as npz_mv81,
        np.load(mv76_dir / 'predictions.npz') as npz_mv76,
    ):
        comparisons['pooled_3x_vs_mv76_shared'] = d112r2x._compare_shared_heads(
            subset_name='pooled_3x_vs_mv76_shared',
            target_slice=None,
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv81,
            base_plan=mv76_plan,
            base_npz=npz_mv76,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
        )
        comparisons['rare_marks_calibrated_vs_mv76'] = _compare_rare_marks_calibrated(
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv81,
            mv76_plan=mv76_plan,
            mv76_npz=npz_mv76,
            slice_entries=slice_entries,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
        )
        comparisons['mv67_subset_vs_mv76'] = d112r2x._compare_shared_heads(
            subset_name='mv67_subset_vs_mv76',
            target_slice='mv67',
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv81,
            base_plan=mv76_plan,
            base_npz=npz_mv76,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
        )
        comparisons['mv64_subset_vs_mv76'] = d112r2x._compare_shared_heads(
            subset_name='mv64_subset_vs_mv76',
            target_slice='mv64',
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv81,
            base_plan=mv76_plan,
            base_npz=npz_mv76,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
        )
        comparisons['mv73_subset_vs_mv76'] = d112r2x._compare_shared_heads(
            subset_name='mv73_subset_vs_mv76',
            target_slice='mv73',
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv81,
            base_plan=mv76_plan,
            base_npz=npz_mv76,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
        )

    verdict = evaluate_verdict(
        comparisons['pooled_3x_vs_mv76_shared'],
        comparisons['rare_marks_calibrated_vs_mv76'],
    )

    result = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'mark_pos_weights': dict(RARE_MARK_POS_WEIGHTS),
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
    d112m._assert_no_private_leak(result, forbidden, 'MV-81 comparison')
    json.dumps(result, ensure_ascii=False, allow_nan=False)

    if out_path is not None:
        mtm._atomic_json(Path(out_path), result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-81: D-112 3x pooled ModernBERT-large rare-mark pos_weight rehearsal freeze & compare.'
    )
    sub = parser.add_subparsers(dest='stage', required=True)

    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv64-dir', type=Path, default=MV64_DIR)
    p_freeze.add_argument('--mv67-dir', type=Path, default=MV67_DIR)
    p_freeze.add_argument('--mv73-dir', type=Path, default=MV73_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_LARGE_DIR)
    p_freeze.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
    p_freeze.add_argument('--mv69-table-compat', type=Path, default=MV69_DIR / 'table_compat.jsonl')
    p_freeze.add_argument('--mv74-table-compat', type=Path, default=MV74_DIR / 'table_compat.jsonl')
    p_freeze.add_argument('--out', type=Path, default=OUT)
    p_freeze.add_argument('--record', type=Path, default=RECORD)

    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('--out', type=Path, default=OUT)
    p_cmp.add_argument('--mv76-dir', type=Path, default=MV76_DIR)
    p_cmp.add_argument('--bootstrap-draws', type=int, default=2000)
    p_cmp.add_argument('--write', type=Path, default=None)

    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        res = freeze(
            mv64_dir=args.mv64_dir,
            mv67_dir=args.mv67_dir,
            mv73_dir=args.mv73_dir,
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
            mv76_dir=args.mv76_dir,
            bootstrap_draws=args.bootstrap_draws,
            out_path=args.write,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
