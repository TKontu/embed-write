"""MV-80 Step 1: review-gated freeze of D-112 3x pooled ModernBERT-large role-2x multi-task rehearsal.

Tests ONE single controlled factor vs. D-023-audited MV-76 (``PR #1517``): raising the multi-task
loss weight on ``role`` from ``1.0`` (1:1 = 50%/50% role-vs-marks) to ``2.0`` while keeping each of
the 9 marks at ``1/9`` (total mark weight ``1.0``, sum ``3.0`` -> 2:1 = 66.7% role / 33.3% marks),
holding every other factor verbatim from MV-76:
- Exact same 3x pooled zero-overlap D-112 dataset (MV-64 + MV-67 + MV-73 rolled-up: 24 non-MV-33
  discovery docs, 7 areas, 160 unique ``(doc, sec)`` sections, 182 units, 3,633 zero-overlap eval
  sentences across 4,724 total section sentences, verbatim 24/24 MV-74/MV-75/MV-76 document folds
  via ``EXTRA_FOLDS_SEED = 74000``, 0 MV-33 overlap, 0 test-half overlap, 26 MV-64
  ``refute_or_reject`` roles masked while preserving all 9 shared marks),
- Local cached ``answerdotai/ModernBERT-large`` (395M, rev ``45bb4654a4d5aaff24dd11d4781fa46d39bf8c13``),
  ``include_heading_and_para_marks = false``, ``lr = 5e-5``, ``epochs = 24``, ``warmup_share = 0.1``,
  ``sections_per_update = 1``, ``stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}``,
  fresh disjoint seeds ``80001..80003`` + replacement seeds ``80004..80006``,
- ``arms = ["shared"]`` ONLY (15 base models across 5 folds; audited MV-76 supplies the verbatim-fold
  ``only:role`` 0.7037 and ``shared`` 0.6911 baselines).

Strictly LLM-built provisional rehearsal (D-110, D-112, D-034) — NOT MV-46's final operator-edited
scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or
MV-46. Step 1 runs ZERO GPU fits and sends ZERO model requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_pooled_3x_large_role2x_rehearsal freeze --out /work/embed-write/output/moves/mv80-r313
    python -m experiments.d112_pooled_3x_large_role2x_rehearsal compare --out /work/embed-write/output/moves/mv80-r313

Reuses verified helpers from ``experiments.d112_pooled_3x_large_rehearsal``,
``experiments.d112_pooled_3x_rehearsal``, ``experiments.d112_pooled_scaling_rehearsal``,
``experiments.d112_v2_multihead_rehearsal``, and unmodified ``experiments.move_tagger_multi.plan``.
Memory: O(4,724) sentences (streams ``table_compat.jsonl`` and ``sections_compat.jsonl``).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_pooled_3x_large_rehearsal as d112p3l
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_inventory as mi
from experiments import preregistration

ROW = 'MV-80'
GATE = 'd112_pooled_3x_large_role2x_rehearsal'
MV64_DIR = d112p3l.MV64_DIR
MV67_DIR = d112p3l.MV67_DIR
MV73_DIR = d112p3l.MV73_DIR
MV68_DIR = d112p3l.MV68_DIR
MV69_DIR = d112p3l.MV69_DIR
MV74_DIR = d112p3l.MV74_DIR
MV75_DIR = d112p3l.MV75_DIR
MV76_DIR = d112p3l.OUT
MV33_DIR = d112p3l.MV33_DIR
OUT = Path('/work/embed-write/output/moves/mv80-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODERNBERT_LARGE_REVISION = d112p3l.MODERNBERT_LARGE_REVISION
MODERNBERT_LARGE_DIR = d112p3l.MODERNBERT_LARGE_DIR
MODERNBERT_LARGE_SHA256: dict[str, str] = dict(d112p3l.MODERNBERT_LARGE_SHA256)

MV64_SHA256 = d112p3l.MV64_SHA256
MV67_SHA256 = d112p3l.MV67_SHA256
MV73_SHA256 = d112p3l.MV73_SHA256
MV74_TABLE_COMPAT_SHA256 = d112p3l.MV74_TABLE_COMPAT_SHA256

MV76_DATA_ARTIFACTS_SHA256: dict[str, str] = {
    'sections_compat.jsonl': '770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
    'slice_map.json': 'd08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba',
}
MV76_PLAN_TOKEN_IDS_SHA256 = '79a1a659811c8c4f5b96d6caeabc9766e2b67857e271330f4f6780bd62e3b089'
MV76_PLAN_TARGETS_SHA256 = 'e495a0069c07ec7d6d16edc80f92f9d98af18e52acc9528e999578dcbb31754d'

D112_V3_ROLES = d112p3l.D112_V3_ROLES
D112_V3_MARKS = d112p3l.D112_V3_MARKS
DROPPED_V2_ROLE = d112p3l.DROPPED_V2_ROLE

ROLE_LOSS_WEIGHT = 2.0
TOTAL_MARK_LOSS_WEIGHT = 1.0
ROLE2X_LOSS_WEIGHTS: dict[str, float] = {
    'role': ROLE_LOSS_WEIGHT,
    **{m: TOTAL_MARK_LOSS_WEIGHT / len(D112_V3_MARKS) for m in D112_V3_MARKS},
}

ARMS = ['shared']
INCLUDE_HEADING_AND_PARA_MARKS = False
SELECTED_LR = 5e-5
EPOCHS = 24
WARMUP_SHARE = 0.1
EXTRA_FOLDS_SEED = d112p3l.EXTRA_FOLDS_SEED  # 74000: verbatim 24/24 fold parity with MV-74/MV-75/MV-76
BASE_SEEDS = [80001, 80002, 80003]
REPLACEMENT_SEEDS = [80004, 80005, 80006]
BOOTSTRAP_SEED = 80100
SUBSET_BOOTSTRAP_SEEDS = {
    'pooled_3x': 80100,
    'mv67_subset': 80100,
    'mv64_subset': 80200,
    'mv73_subset': 80300,
}
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))
MIN_TRAIN_FLOOR = 0.60
INTERFERENCE_MARGIN = 0.02

PASSING_MARKS: tuple[str, ...] = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)
_SHARED_HEADS = ['shared__role', *(f'shared__{m}' for m in D112_V3_MARKS)]

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-80 Step 1 must pass independent strong-model D-034 review and merge to main.'
    ),
}

STEP2_VERDICT_RULE = {
    'passing_marks': list(PASSING_MARKS),
    'mark_min_kappa': 0.60,
    'mark_min_delta_ci_hi': -0.02,
    'role_adopt_target_kappa': 0.70,
    'role_reject_delta_ci_hi': -0.01,
    'outcomes': [
        'adopt_role2x_for_5x',
        'neutral_keep_mv76_1to1',
        'reject_role2x_keep_mv76_1to1',
    ],
    'description': (
        'marks_safe = all(mv80_kappa[m] >= 0.60 and delta_vs_mv76_ci_hi[m] >= -0.02 for m in PASSING_MARKS). '
        'adopt_role2x_for_5x iff marks_safe and (role_delta_ci_lo > 0.0 or (mv80_shared_role >= 0.70 and role_delta > 0.0)); '
        'neutral_keep_mv76_1to1 iff marks_safe and role_delta_ci_hi >= -0.01 (and not adopt); '
        'reject_role2x_keep_mv76_1to1 otherwise.'
    ),
}

STEP2_COMPARISON_RULES = {
    'paired_bootstrap_draws': 2000,
    'bootstrap_seed': BOOTSTRAP_SEED,
    'subset_bootstrap_seeds': dict(SUBSET_BOOTSTRAP_SEEDS),
    'resampling_unit': 'document',
    'shared_train_floor_bar': MIN_TRAIN_FLOOR,
    'interference_margin': INTERFERENCE_MARGIN,
    'verdict_rule': copy.deepcopy(STEP2_VERDICT_RULE),
    'comparisons': [
        {
            'name': 'pooled_3x_vs_mv76_shared',
            'description': 'MV-80 (role=2.0, marks=1/9) minus audited MV-76 (1:1) on all 10 shared__* heads across full pooled 3x (24 docs / 3,633 sents, identical 24/24 folds).',
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'pooled_3x_role_vs_mv76_only_role',
            'description': 'MV-80 shared__role paired against audited MV-76 only:role__role (0.7037) on full pooled 3x (24 docs / 2,408 agreed role sents), reporting cross-run interference D_vs_mv76_only_role with margin 0.02.',
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
            'requires_identical_folds': True,
            'heads': ['shared__role vs only:role__role'],
        },
        {
            'name': 'pooled_3x_vs_mv75_shared',
            'description': 'MV-80 (ModernBERT-large role-2x) minus audited MV-75 (ModernBERT-base 1:1) on all 10 shared__* heads across full pooled 3x (24 docs / 3,633 sents, identical 24/24 folds).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'mv67_subset_vs_mv76',
            'description': 'MV-80 minus MV-76 shared__* paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical folds).',
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'mv64_subset_vs_mv76',
            'description': 'MV-80 minus MV-76 shared__* paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents, identical folds).',
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'mv73_subset_vs_mv76',
            'description': 'MV-80 minus MV-76 shared__* paired document-level bootstrap on MV-73 rolled-up subset (13 docs / 1,201 sents, identical folds).',
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
    ],
}

DISCLAIMER = (
    'Strictly LLM-built/provisional 3x pooled ModernBERT-large (395M) role-2x (2:1 loss weight) '
    'rehearsal on D-023-audited MV-64 + MV-67 + MV-73 rolled-up (D-110, D-112). NOT MV-46 '
    'operator-edited scheme; carries zero expert/operator judgment; decides nothing for MV-33, '
    'MV-43, MV-44, or MV-46.'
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
    """Build explicit zero-hidden-default MV-58 config.json for MV-80 (ModernBERT-large, shared-only, role=2.0)."""
    cfg = d112p3l.build_config(
        report_marks,
        skip_marks=skip_marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=model_files_sha256,
    )
    active_marks = [h for h in cfg['heads']['active'] if h != 'role']
    if not active_marks:
        raise SystemExit('refused: MV-80 requires active mark heads for role-2x loss weighting')
    cfg['arms'] = list(ARMS)
    cfg['input']['include_heading_and_para_marks'] = INCLUDE_HEADING_AND_PARA_MARKS
    cfg['heads']['loss_weights'] = {
        'role': ROLE_LOSS_WEIGHT,
        **{m: TOTAL_MARK_LOSS_WEIGHT / len(active_marks) for m in active_marks},
    }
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
    """Build exact MV-80 Step 2 RTX 3090 fit, predict, read, compare, and move_tagger_serve commands."""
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
            f'-n "embed-write MV-80 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m '
            f'-n "embed-write MV-80 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-80 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'compare': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-80 compare" -- '
            f'{py_gate} -m experiments.d112_pooled_3x_large_role2x_rehearsal compare '
            f'--out {out_str} --mv76-dir {MV76_DIR} --mv75-dir {MV75_DIR} '
            f'--write {out_str}/compare.json'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-80 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 10m '
            f'-n "embed-write MV-80 serve score" -- '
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
    """Execute MV-80 Step 1 freeze (0 fits, 0 model requests, $0.00 USD) and write 7 freeze files + preregistration."""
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
                    f'refused: MV-80 {fname} SHA-256 ({actual_data_sha.get(fname)}) '
                    f'differs from audited MV-76 ({exp_sha})'
                )

    report_compat = {
        'adapter': 'mv80_pooled_3x_large_role2x_mv67_mv64_mv73_to_move_tagger_multi_report_compat_v1',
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
        Path(d112p3l.__file__).name: mtm._sha256_file(d112p3l.__file__),
        Path(d112p3.__file__).name: mtm._sha256_file(d112p3.__file__),
        Path(d112p.__file__).name: mtm._sha256_file(d112p.__file__),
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
        'version': 'pooled-3x-large-role2x-v2-v3-v4rollup',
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
            'version': 'pooled-3x-large-role2x-v2-v3-v4rollup',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                '3x pooled ModernBERT-large (395M, lr=5e-5, max_replacements=3, arms=[shared]) '
                'role-prioritized 2:1 multi-task loss-weight rehearsal (MV-64 + MV-67 + MV-73 '
                'rolled-up, 3,633 eval sentences; 10 active heads: role weight 2.0, each of 9 '
                'marks weight 1/9, sum 3.0; 26 MV-64 refute_or_reject rows masked for role while '
                'preserving all 9 marks; 24/24 MV-74/MV-75/MV-76 folds preserved verbatim). NOT '
                'MV-46 operator-edited scheme and decides nothing for MV-33, MV-43, MV-44, or '
                'MV-46. Zero fits run, zero model requests sent.'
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


def verify_shared_train_floor(
    run_dir: Path,
    plan_obj: mtm.Plan,
    plan_sha: str,
    pred_meta: dict,
) -> dict:
    """Fail-closed training-agreement floor check across all selected MV-80 shared-arm models.

    ``move_tagger_multi.read`` only checks ``min_train_floor`` on ``only:*`` arms; since MV-80 runs
    ``arms = ["shared"]`` only, ``compare`` enforces the same ``min_train_floor`` (0.60) on every
    selected ``shared`` model's per-head final training agreement.
    """
    bar = float(plan_obj.config['evaluation']['min_train_floor'])
    k_need = len(plan_obj.config['training']['seeds'])
    selected = pred_meta.get('selected_models')
    if not isinstance(selected, dict) or not selected:
        raise SystemExit('refused: MV-80 predictions.json missing non-empty selected_models for shared train_floor check')

    meta_cache: dict[tuple[int, str], dict] = {}
    min_by_head: dict[str, float] = {}
    failures: list[dict] = []
    checked_slots = 0

    for h in plan_obj.active_heads:
        head_key = f'shared__{h}'
        by_fold = selected.get(head_key)
        if not isinstance(by_fold, dict):
            raise SystemExit(f'refused: MV-80 predictions.json selected_models missing {head_key}')
        head_min = float('inf')
        for f in range(plan_obj.folds):
            entries = by_fold.get(str(f))
            if not isinstance(entries, list) or len(entries) != k_need:
                raise SystemExit(
                    f'refused: MV-80 selected_models[{head_key}][{f}] expected {k_need} entries, '
                    f'got {len(entries) if isinstance(entries, list) else type(entries).__name__}'
                )
            for entry in entries:
                seed = entry.get('seed')
                stem = entry.get('stem')
                if not isinstance(stem, str) or not stem:
                    raise SystemExit(f'refused: MV-80 selected_models[{head_key}][{f}] missing model stem')
                cache_key = (f, stem)
                if cache_key not in meta_cache:
                    meta_path = Path(run_dir) / f'fold-{f}' / f'{stem}.json'
                    if not meta_path.is_file():
                        raise SystemExit(f'refused: MV-80 selected model metadata missing: {meta_path}')
                    m_obj = mtm._load_json(meta_path, f'fold-{f}/{stem}.json')
                    if m_obj.get('plan_sha256') != plan_sha:
                        raise SystemExit(f'refused: MV-80 fold-{f}/{stem}.json plan_sha256 mismatch')
                    if m_obj.get('arm') != 'shared' or m_obj.get('fold') != f or m_obj.get('seed') != seed:
                        raise SystemExit(f'refused: MV-80 fold-{f}/{stem}.json arm/fold/seed mismatch')
                    if m_obj.get('finite') is not True:
                        raise SystemExit(f'refused: MV-80 fold-{f}/{stem}.json reports finite != true')
                    if entry.get('weights_sha256') and m_obj.get('weights_sha256') != entry['weights_sha256']:
                        raise SystemExit(f'refused: MV-80 fold-{f}/{stem}.json weights_sha256 mismatch')
                    meta_cache[cache_key] = m_obj

                m_obj = meta_cache[cache_key]
                agreements = m_obj.get('agreement')
                val = agreements.get(h) if isinstance(agreements, dict) else None
                checked_slots += 1
                if val is None or not isinstance(val, (int, float)) or not math.isfinite(val) or float(val) < bar:
                    failures.append({
                        'arm': 'shared',
                        'head': h,
                        'fold': f,
                        'seed': seed,
                        'agreement': val,
                    })
                else:
                    head_min = min(head_min, float(val))
        min_by_head[h] = head_min

    if failures:
        first = failures[0]
        raise SystemExit(
            f'refused: MV-80 shared train_floor check failed ({len(failures)} slot(s) below {bar:.2f}; '
            f'first: head={first["head"]} fold={first["fold"]} seed={first["seed"]} '
            f'agreement={first["agreement"]})'
        )

    return {
        'bar': bar,
        'ok': True,
        'checked_models': len(meta_cache),
        'checked_head_slots': checked_slots,
        'min_agreement_by_head': min_by_head,
        'failures': [],
    }


def _align_slice_eval_pairs(
    *,
    subset_name: str,
    target_slice: str | None,
    pooled_plan: mtm.Plan,
    base_plan: mtm.Plan,
    slice_entries: dict[str, str],
    require_identical_folds: bool,
) -> tuple[list[tuple[str, int, int]], set[str], bool]:
    """Align eval sentences between two plans on all slices (target_slice=None) or one named slice."""
    pooled_idx_map = d112p._plan_key_to_index(pooled_plan)
    base_idx_map = d112p._plan_key_to_index(base_plan)

    keys: list[tuple[str, str, int]] = []
    for k_str, src in slice_entries.items():
        if target_slice is not None and src != target_slice:
            continue
        doc, sec, sent_s = k_str.split('\t')
        keys.append((doc, sec, int(sent_s)))
    if not keys:
        raise SystemExit(f'refused: slice_map has no entries for {target_slice or "pooled_3x"}')

    aligned_pairs: list[tuple[str, int, int]] = []
    subset_docs: set[str] = set()
    folds_identical = True
    for key in keys:
        doc = key[0]
        if key not in pooled_idx_map:
            raise SystemExit(f'refused: {subset_name} key missing from pooled plan')
        if key not in base_idx_map:
            raise SystemExit(f'refused: {subset_name} key missing from baseline plan')
        gp = pooled_idx_map[key]
        gb = base_idx_map[key]
        if pooled_plan.eval_mask[gp] != base_plan.eval_mask[gb]:
            raise SystemExit(f'refused: {subset_name} eval_mask mismatch on aligned sentence')
        if pooled_plan.fold_of_doc[doc] != base_plan.fold_of_doc[doc]:
            folds_identical = False
            if require_identical_folds:
                raise SystemExit(f'refused: {subset_name} fold mismatch between pooled and baseline plans')
        subset_docs.add(doc)
        if pooled_plan.eval_mask[gp]:
            aligned_pairs.append((doc, gp, gb))

    return aligned_pairs, subset_docs, folds_identical


def _compare_shared_heads(
    *,
    subset_name: str,
    target_slice: str | None,
    pooled_plan: mtm.Plan,
    pooled_npz,
    base_plan: mtm.Plan,
    base_npz,
    slice_entries: dict[str, str],
    require_identical_folds: bool,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Paired document-level bootstrap comparing all 10 shared__* heads (MV-80 minus baseline)."""
    aligned_pairs, subset_docs, folds_identical = _align_slice_eval_pairs(
        subset_name=subset_name,
        target_slice=target_slice,
        pooled_plan=pooled_plan,
        base_plan=base_plan,
        slice_entries=slice_entries,
        require_identical_folds=require_identical_folds,
    )

    heads = ['role', *pooled_plan.marks]
    metrics_out: dict[str, dict] = {}
    for offset, head in enumerate(heads):
        arr_key = f'shared__{head}'
        if arr_key not in pooled_npz:
            raise SystemExit(f'refused: pooled predictions.npz missing {arr_key}')
        if arr_key not in base_npz:
            raise SystemExit(f'refused: baseline predictions.npz missing {arr_key}')
        p_full = pooled_npz[arr_key]
        b_full = base_npz[arr_key]
        if not np.all(np.isfinite(p_full)) or not np.all(np.isfinite(b_full)):
            raise SystemExit(f'refused: non-finite probabilities for {arr_key}')

        eval_docs: list[str] = []
        eval_truth: list[str] = []
        p_indices: list[int] = []
        b_indices: list[int] = []
        for doc, gp, gb in aligned_pairs:
            tp = pooled_plan.truth[head][gp]
            tb = base_plan.truth[head][gb]
            if tp is None or tb is None:
                continue
            if tp != tb:
                raise SystemExit(f'refused: {subset_name} truth mismatch for {head} on aligned sentence')
            eval_docs.append(doc)
            eval_truth.append(tp)
            p_indices.append(gp)
            b_indices.append(gb)

        if not eval_docs:
            raise SystemExit(f'refused: {subset_name} has zero aligned agreed sentences for {arr_key}')

        p_preds = mtm._predicted_classes(p_full[:, p_indices, :].mean(axis=0), pooled_plan.head_classes[head])
        b_preds = mtm._predicted_classes(b_full[:, b_indices, :].mean(axis=0), base_plan.head_classes[head])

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

    return {
        'slice': target_slice if target_slice is not None else 'pooled_3x',
        'documents': len(subset_docs),
        'aligned_eval_sentences': len(aligned_pairs),
        'folds_identical': folds_identical,
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_seed': bootstrap_seed,
        'metrics': metrics_out,
    }


def _compare_role_vs_only_role(
    *,
    subset_name: str,
    pooled_plan: mtm.Plan,
    pooled_npz,
    mv76_plan: mtm.Plan,
    mv76_npz,
    slice_entries: dict[str, str],
    bootstrap_draws: int,
    bootstrap_seed: int,
    margin: float = INTERFERENCE_MARGIN,
) -> dict:
    """Paired document-level bootstrap comparing MV-80 shared__role against audited MV-76 only:role__role."""
    aligned_pairs, subset_docs, folds_identical = _align_slice_eval_pairs(
        subset_name=subset_name,
        target_slice=None,
        pooled_plan=pooled_plan,
        base_plan=mv76_plan,
        slice_entries=slice_entries,
        require_identical_folds=True,
    )

    p_key = 'shared__role'
    b_key = 'only:role__role'
    if p_key not in pooled_npz:
        raise SystemExit(f'refused: MV-80 predictions.npz missing {p_key}')
    if b_key not in mv76_npz:
        raise SystemExit(f'refused: MV-76 predictions.npz missing {b_key}')
    p_full = pooled_npz[p_key]
    b_full = mv76_npz[b_key]
    if not np.all(np.isfinite(p_full)) or not np.all(np.isfinite(b_full)):
        raise SystemExit(f'refused: non-finite probabilities for {subset_name}')

    eval_docs: list[str] = []
    eval_truth: list[str] = []
    p_indices: list[int] = []
    b_indices: list[int] = []
    for doc, gp, gb in aligned_pairs:
        tp = pooled_plan.truth['role'][gp]
        tb = mv76_plan.truth['role'][gb]
        if tp is None or tb is None:
            continue
        if tp != tb:
            raise SystemExit(f'refused: {subset_name} truth mismatch for role on aligned sentence')
        eval_docs.append(doc)
        eval_truth.append(tp)
        p_indices.append(gp)
        b_indices.append(gb)

    if not eval_docs:
        raise SystemExit(f'refused: {subset_name} has zero aligned agreed role sentences')

    p_preds = mtm._predicted_classes(p_full[:, p_indices, :].mean(axis=0), pooled_plan.head_classes['role'])
    b_preds = mtm._predicted_classes(b_full[:, b_indices, :].mean(axis=0), mv76_plan.head_classes['role'])

    def _metric_fn(weights):
        kp = mi.kappa(p_preds, eval_truth, weights)
        kb = mi.kappa(b_preds, eval_truth, weights)
        return {'pooled': kp, 'baseline': kb, 'delta': kp - kb}

    boot = mtm._bootstrap_ci(eval_docs, bootstrap_draws, bootstrap_seed, _metric_fn)
    d_hi = boot['delta']['interval'][1]
    d_block = {
        'figure': boot['delta']['figure'],
        'interval': list(boot['delta']['interval']),
        'margin': margin,
        'costs_more_than_margin': (d_hi is not None and d_hi < -margin),
    }

    return {
        'slice': 'pooled_3x',
        'documents': len(subset_docs),
        'aligned_eval_sentences': len(aligned_pairs),
        'agreed_role_sentences': len(eval_docs),
        'folds_identical': folds_identical,
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_seed': bootstrap_seed,
        'pooled_head': p_key,
        'baseline_head': b_key,
        'pooled': boot['pooled'],
        'baseline': boot['baseline'],
        'D_vs_mv76_only_role': d_block,
    }


def evaluate_verdict(pooled_vs_mv76_shared: dict) -> dict:
    """Evaluate pre-registered exhaustive MV-80 decision rule for 5x pooled ModernBERT-large recipe."""
    metrics = (
        pooled_vs_mv76_shared['metrics']
        if isinstance(pooled_vs_mv76_shared, dict) and 'metrics' in pooled_vs_mv76_shared
        else pooled_vs_mv76_shared
    )
    if not isinstance(metrics, dict) or 'shared__role' not in metrics:
        raise SystemExit('refused: evaluate_verdict requires pooled_3x_vs_mv76_shared metrics with shared__role')

    passing_status: dict[str, dict] = {}
    unsafe_marks: list[str] = []
    for m in PASSING_MARKS:
        key = f'shared__{m}'
        if key not in metrics:
            raise SystemExit(f'refused: evaluate_verdict missing required passing mark {key}')
        m_blk = metrics[key]
        mv80_k = m_blk['pooled']['figure']
        d_hi = m_blk['delta']['interval'][1]
        safe = (
            mv80_k is not None
            and d_hi is not None
            and mv80_k >= 0.60
            and d_hi >= -0.02
        )
        passing_status[m] = {
            'mv80_kappa': mv80_k,
            'delta_vs_mv76_ci_hi': d_hi,
            'safe': safe,
        }
        if not safe:
            unsafe_marks.append(m)

    marks_safe = len(unsafe_marks) == 0

    role_blk = metrics['shared__role']
    mv80_role = role_blk['pooled']['figure']
    role_delta = role_blk['delta']['figure']
    role_ci_lo, role_ci_hi = role_blk['delta']['interval']

    adopt_trigger = (
        marks_safe
        and (
            (role_ci_lo is not None and role_ci_lo > 0.0)
            or (
                mv80_role is not None
                and role_delta is not None
                and mv80_role >= 0.70
                and role_delta > 0.0
            )
        )
    )
    neutral_trigger = (
        marks_safe
        and not adopt_trigger
        and role_ci_hi is not None
        and role_ci_hi >= -0.01
    )

    if adopt_trigger:
        verdict = 'adopt_role2x_for_5x'
    elif neutral_trigger:
        verdict = 'neutral_keep_mv76_1to1'
    else:
        verdict = 'reject_role2x_keep_mv76_1to1'

    return {
        'verdict': verdict,
        'marks_safe': marks_safe,
        'unsafe_marks': unsafe_marks,
        'role_summary': {
            'mv80_shared_role': mv80_role,
            'mv76_shared_role': role_blk['baseline']['figure'],
            'role_delta_vs_mv76_shared': role_delta,
            'role_delta_vs_mv76_shared_ci': [role_ci_lo, role_ci_hi],
        },
        'passing_marks_status': passing_status,
        'rule_thresholds': copy.deepcopy(STEP2_VERDICT_RULE),
    }


def compare(
    *,
    pooled_dir: Path = OUT,
    mv76_dir: Path = MV76_DIR,
    mv75_dir: Path = MV75_DIR,
    bootstrap_draws: int = 2000,
    out_path: Path | None = None,
) -> dict:
    """Compare MV-80 shared predictions against audited MV-76 (shared & only:role) and MV-75 (shared)."""
    pooled_dir = Path(pooled_dir)
    mv76_dir = Path(mv76_dir)
    mv75_dir = Path(mv75_dir)

    pooled_plan, pooled_plan_sha = mtm._planned(pooled_dir)
    mv76_plan, mv76_plan_sha = mtm._planned(mv76_dir)
    mv75_plan, mv75_plan_sha = mtm._planned(mv75_dir)

    slice_map = mtm._load_json(pooled_dir / 'slice_map.json', 'slice_map.json')
    slice_entries = slice_map.get('entries')
    if not isinstance(slice_entries, dict) or not slice_entries:
        raise SystemExit('refused: slice_map.json is missing or empty')

    pred_sha = {
        'mv80': d112p3._verify_predictions_metadata(pooled_dir, 'mv80', pooled_plan_sha),
        'mv76': d112p3._verify_predictions_metadata(mv76_dir, 'mv76', mv76_plan_sha),
        'mv75': d112p3._verify_predictions_metadata(mv75_dir, 'mv75', mv75_plan_sha),
    }
    plan_sha = {
        'mv80': pooled_plan_sha,
        'mv76': mv76_plan_sha,
        'mv75': mv75_plan_sha,
    }

    mv80_pred_meta = mtm._load_json(pooled_dir / 'predictions.json', 'mv80 predictions.json')
    shared_train_floor = verify_shared_train_floor(pooled_dir, pooled_plan, pooled_plan_sha, mv80_pred_meta)

    comparisons: dict[str, dict] = {}
    with (
        np.load(pooled_dir / 'predictions.npz') as npz_mv80,
        np.load(mv76_dir / 'predictions.npz') as npz_mv76,
        np.load(mv75_dir / 'predictions.npz') as npz_mv75,
    ):
        comparisons['pooled_3x_vs_mv76_shared'] = _compare_shared_heads(
            subset_name='pooled_3x_vs_mv76_shared',
            target_slice=None,
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv80,
            base_plan=mv76_plan,
            base_npz=npz_mv76,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
        )
        comparisons['pooled_3x_role_vs_mv76_only_role'] = _compare_role_vs_only_role(
            subset_name='pooled_3x_role_vs_mv76_only_role',
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv80,
            mv76_plan=mv76_plan,
            mv76_npz=npz_mv76,
            slice_entries=slice_entries,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
        )
        comparisons['pooled_3x_vs_mv75_shared'] = _compare_shared_heads(
            subset_name='pooled_3x_vs_mv75_shared',
            target_slice=None,
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv80,
            base_plan=mv75_plan,
            base_npz=npz_mv75,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
        )
        comparisons['mv67_subset_vs_mv76'] = _compare_shared_heads(
            subset_name='mv67_subset_vs_mv76',
            target_slice='mv67',
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv80,
            base_plan=mv76_plan,
            base_npz=npz_mv76,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
        )
        comparisons['mv64_subset_vs_mv76'] = _compare_shared_heads(
            subset_name='mv64_subset_vs_mv76',
            target_slice='mv64',
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv80,
            base_plan=mv76_plan,
            base_npz=npz_mv76,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
        )
        comparisons['mv73_subset_vs_mv76'] = _compare_shared_heads(
            subset_name='mv73_subset_vs_mv76',
            target_slice='mv73',
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv80,
            base_plan=mv76_plan,
            base_npz=npz_mv76,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
        )

    verdict = evaluate_verdict(comparisons['pooled_3x_vs_mv76_shared'])

    result = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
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
    d112m._assert_no_private_leak(result, forbidden, 'MV-80 comparison')
    json.dumps(result, ensure_ascii=False, allow_nan=False)

    if out_path is not None:
        mtm._atomic_json(Path(out_path), result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-80: D-112 3x pooled ModernBERT-large role-2x (2:1 loss weight) rehearsal freeze & compare.'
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
    p_cmp.add_argument('--mv75-dir', type=Path, default=MV75_DIR)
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
            mv75_dir=args.mv75_dir,
            bootstrap_draws=args.bootstrap_draws,
            out_path=args.write,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
