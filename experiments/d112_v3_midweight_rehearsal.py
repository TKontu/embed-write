"""MV-72 Step 1: review-gated freeze of D-112 v3 midweight (1/3 per mark) multi-head ModernBERT-base rehearsal.

Completes the 2x2 matrix (scheme quality [v2 vs v3] x mark loss weight [1/9 balanced vs 1/3 midweight])
after audited MV-68 (PR #1477, v2 balanced), MV-69 (PR #1485, v3 balanced), and MV-70 (PR #1486, v2
midweight), freezing a D-112 v3 intermediate-weight (``1/3`` per mark) multi-head ``ModernBERT-base``
rehearsal on MV-67's D-023-audited ``table.jsonl`` (``1,212`` sentences across ``14`` remaining disjoint
non-MV-33 discovery documents spanning ``5`` corpus areas, ``62`` sections, ``75`` tokenized units,
``5`` document-level folds ``seed = 67004``, ``10`` active heads = ``8`` tightened D-112 v3 roles +
``other`` [``9`` role classes] and ``9`` D-112 v3 binary marks, ``skip_marks = []``).

Combines MV-69's cleaner D-112 v3 labels (``role shared = 0.5350``, ``quantified = 0.7758``,
``causal_or_explanatory = 0.6448``, ``hedged = 0.5678``, ``comparative_or_contrastive = 0.5047``,
``0`` shared stalls) with MV-70's winning geometric-midpoint mark weight
(``loss_weights = {"role": 1.0, <each of 9 marks>: 1.0 / 3.0}``, total mark weight ``3.0``, total
sum ``4.0``, ``25%`` role / ``75%`` marks — ``0`` stalls across all 30 models and ``+0.10`` mark
recovery with zero role penalty vs MV-68) and fresh MV-72 seeds (``72001..72005``,
``bootstrap_seed = 72100``).

Strictly LLM-built provisional rehearsal on MV-67's D-023-audited ``table.jsonl`` (D-110, D-112,
D-034) — NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and
decides nothing for MV-33, MV-43, MV-44, or MV-46. Runs ZERO GPU fits and sends ZERO model
requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_v3_midweight_rehearsal freeze --out /work/embed-write/output/moves/mv72-r313

Reuses verified helpers from ``experiments.d112_v3_multihead_rehearsal``,
``experiments.d112_v2_midweight_rehearsal``, and ``experiments.d112_v2_multihead_rehearsal`` without
modifying any of them, and delegates tokenization/plan to unmodified ``experiments.move_tagger_multi.plan``.
Memory: O(1,212) sentences (streams ``table.jsonl`` once per pass).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

from experiments import closed_labelling as cl
from experiments import d112_v2_midweight_rehearsal as d112w
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW = 'MV-72'
GATE = 'd112_v3_midweight_rehearsal'
MV67_DIR = d112v3.MV67_DIR
OUT = Path('/work/embed-write/output/moves/mv72-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
MODERNBERT_DIR = d112v3.MODERNBERT_DIR
MV67_SHA256 = d112v3.MV67_SHA256
MODERNBERT_SHA256 = d112v3.MODERNBERT_SHA256

D112_V3_ROLES = d112v3.D112_V3_ROLES
D112_V3_MARKS = d112v3.D112_V3_MARKS

ROLE_LOSS_WEIGHT = d112w.ROLE_LOSS_WEIGHT
TOTAL_MARK_LOSS_WEIGHT = d112w.TOTAL_MARK_LOSS_WEIGHT
MIDWEIGHT_LOSS_WEIGHTS: dict[str, float] = d112w.build_midweight_loss_weights(list(D112_V3_MARKS))

MV47_AUDITED_LR_GRID = list(d112v3.MV47_AUDITED_LR_GRID)
SELECTED_LR = 1e-4
EPOCHS = 24
WARMUP_SHARE = 0.1
BASE_SEEDS = [72001, 72002, 72003]
REPLACEMENT_SEEDS = [72004, 72005]
BOOTSTRAP_SEED = 72100
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))

MATRIX_BASELINES = {
    'mv68': {
        'row': 'MV-68',
        'pr': '#1477',
        'merge_commit': 'f4fe189',
        'dataset': 'MV-64 D-112 v2 audited table.jsonl (1,220 sentences, 24 docs, 7 areas, 9 roles + other)',
        'loss_weights': 'balanced (role = 1.0, each of 9 marks = 1/9, sum = 2.0; 50% role / 50% marks)',
        'role_shared_kappa': 0.5285,
        'role_shared_ci95': [0.4834, 0.5738],
        'role_only_kappa': 0.4970,
        'role_only_ci95': [0.4353, 0.5561],
        'role_interference_d': 0.0316,
        'role_interference_ci95': [-0.0020, 0.0689],
    },
    'mv69': {
        'row': 'MV-69',
        'pr': '#1485',
        'merge_commit': 'b0c53b1',
        'dataset': 'MV-67 D-112 v3 audited table.jsonl (1,212 sentences, 14 docs, 5 areas, 8 roles + other)',
        'loss_weights': 'balanced (role = 1.0, each of 9 marks = 1/9, sum = 2.0; 50% role / 50% marks)',
        'role_shared_kappa': 0.5350,
        'role_shared_ci95': [0.4704, 0.5959],
        'role_only_kappa': 0.5378,
        'role_only_ci95': [0.4787, 0.5925],
        'role_interference_d': -0.0028,
        'role_interference_ci95': [-0.0393, 0.0311],
        'quantified_shared_kappa': 0.7758,
        'causal_or_explanatory_shared_kappa': 0.6448,
        'hedged_shared_kappa': 0.5678,
        'comparative_or_contrastive_shared_kappa': 0.5047,
        'shared_stalls': 0,
    },
    'mv70': {
        'row': 'MV-70',
        'pr': '#1486',
        'merge_commit': '0dc04b2',
        'dataset': 'MV-64 D-112 v2 audited table.jsonl (1,220 sentences, 24 docs, 7 areas, 9 roles + other)',
        'loss_weights': 'midweight (role = 1.0, each of 9 marks = 1/3, sum = 4.0; 25% role / 75% marks)',
        'role_shared_kappa': 0.5272,
        'role_shared_ci95': [0.4751, 0.5802],
        'role_only_kappa': 0.5300,
        'role_only_ci95': [0.4771, 0.5824],
        'role_interference_d': -0.0028,
        'role_interference_ci95': [-0.0260, 0.0202],
        'hedged_shared_kappa': 0.5189,
        'signposting_or_metadiscourse_shared_kappa': 0.5775,
        'quantified_shared_kappa': 0.7556,
        'causal_or_explanatory_shared_kappa': 0.5495,
        'total_stalls': 0,
    },
    'controlled_delta': (
        'Completes the 2x2 matrix over scheme quality (MV-64 v2 vs MV-67 v3) and mark loss weight '
        '(1/9 balanced vs 1/3 midweight): holds MV-67 v3 population, folds (seed=67004), encoder, '
        'lr=1e-4, epochs=24, warmup_share=0.1, stall epoch_share=0.5, and arms=["shared","only:role"] '
        'constant vs MV-69, switching only loss_weights to MV-70 midweight (role=1.0, 9 marks=1/3 each, '
        'total mark weight 3.0, sum 4.0, 25% role / 75% marks) and fresh MV-72 seeds '
        '(72001..72005, bootstrap_seed=72100).'
    ),
}

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-72 Step 1 must pass independent strong-model D-034 review and merge to main.'
    ),
}

DISCLAIMER = (
    'Strictly LLM-built/provisional rehearsal on MV-67 D-023-audited table.jsonl (D-110, D-112). '
    'NOT MV-46 operator-edited scheme; carries zero expert/operator judgment; decides nothing for '
    'MV-33, MV-43, MV-44, or MV-46.'
)


def verify_mv67_inputs(
    mv67_dir: Path = MV67_DIR,
    model_dir: Path = MODERNBERT_DIR,
    *,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Strictly verify all 6 MV-67 private inputs and all 5 ModernBERT-base weights; delegates to MV-69."""
    return d112v3.verify_mv67_inputs(
        mv67_dir=mv67_dir,
        model_dir=model_dir,
        expected_mv67_sha256=expected_mv67_sha256,
        expected_model_sha256=expected_model_sha256,
    )


def build_config(
    report_marks: list[str],
    *,
    skip_marks: list[str] | None = None,
    encoder_cfg: dict | None = None,
    model_dir: Path = MODERNBERT_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json with MV-70 midweight loss_weights and MV-72 seeds."""
    skipped = list(skip_marks or [])
    skipped_set = set(skipped)
    active_marks = [m for m in report_marks if m not in skipped_set]
    active = ['role', *active_marks]
    loss_weights = d112w.build_midweight_loss_weights(active_marks)

    if encoder_cfg is None:
        encoder = {
            'kind': 'hf',
            'model_dir': str(Path(model_dir).resolve()),
            'files_sha256': dict(model_files_sha256),
            'attention': 'sdpa',
            'precision': 'bf16',
        }
    else:
        encoder = copy.deepcopy(encoder_cfg)

    cfg = {
        'encoder': encoder,
        'input': {
            'max_tokens': 2048,
            'include_heading_and_para_marks': False,
        },
        'heads': {
            'active': active,
            'skip_marks': skipped,
            'loss_weights': loss_weights,
        },
        'top_up_in_train': False,
        'arms': ['shared', 'only:role'],
        'training': {
            'learning_rate': SELECTED_LR,
            'epochs': EPOCHS,
            'warmup_share': WARMUP_SHARE,
            'sections_per_update': 1,
            'weight_decay': 0.01,
            'betas': [0.9, 0.999],
            'epsilon': 1e-8,
            'clip_grad_norm': 1.0,
            'dropout': 0.1,
            'seeds': list(BASE_SEEDS),
            'replacement_seeds': list(REPLACEMENT_SEEDS),
        },
        'stall': {h: dict(STALL_RULE) for h in active},
        'evaluation': {
            'role_other_is_miss': False,
            'bars': {h: 0.60 for h in active},
            'margins': {h: 0.02 for h in active},
            'min_train_floor': 0.60,
            'bootstrap_draws': 2000,
            'bootstrap_seed': BOOTSTRAP_SEED,
        },
    }
    mtm.check_config(cfg, report_marks)
    return cfg


def _step2_commands(out: Path, sections_path: Path, n_folds: int) -> dict:
    """Build exact MV-72 Step 2 GPU fit, predict, read, and move_tagger_serve commands."""
    out_str = str(out)
    sec_str = str(sections_path)
    all_folds = ' '.join(str(f) for f in range(n_folds))
    py_train = (
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
        'PYTHONDONTWRITEBYTECODE=1 /work/embed-write-train/venv/bin/python'
    )
    py_gate = (
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
        'PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python'
    )
    return {
        'fit_3090': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 120m '
            f'-n "embed-write MV-72 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m '
            f'-n "embed-write MV-72 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-72 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-72 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m '
            f'-n "embed-write MV-72 serve score" -- '
            f'{py_train} -m experiments.move_tagger_serve score '
            f'--bundle {out_str}/bundle-fold0 --sections {sec_str} '
            f'--out {out_str}/serve-preds-fold0.jsonl --device cuda'
        ),
    }


def freeze(
    mv67_dir: Path = MV67_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    *,
    model_dir: Path = MODERNBERT_DIR,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-72 Step 1 freeze (0 fits, 0 model requests, 0.00 USD) and write freeze + preregistration."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists() or (out / 'plan.json').exists():
        raise SystemExit('refused: freeze.json or plan.json already exists')

    verified = verify_mv67_inputs(
        mv67_dir=mv67_dir,
        model_dir=model_dir,
        expected_mv67_sha256=expected_mv67_sha256,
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
    report_compat_path = out / 'report_compat.json'
    table_compat_path = out / 'table_compat.jsonl'
    config_path = out / 'config.json'

    mtm._atomic_json(report_compat_path, verified['report_compat'])
    table_compat_info = d112m.build_table_compat(
        verified['paths']['run/table.jsonl'],
        table_compat_path,
        folds_number=verified['folds_number'],
        folds_seed=verified['folds_seed'],
    )
    mtm._atomic_json(config_path, cfg)

    plan_summary = mtm.plan(
        {
            'table': table_compat_path,
            'sections': verified['paths']['sections.jsonl'],
            'report': report_compat_path,
            'config': config_path,
        },
        out,
    )
    plan_snapshot = mtm._load_json(out / 'plan.json', 'plan.json')
    n_folds = plan_snapshot['folds']

    fold_summary, role_counts, mark_counts, all_docs, all_sections = d112m._summarize_table(
        table_compat_path,
        roles,
        marks,
        n_folds,
    )
    forbidden = d112m._collect_forbidden_tokens(verified['paths']['sections.jsonl'], all_docs, all_sections)
    mv67_summary = dict(d112m._summarize_mv64_report(verified['report']))
    mv67_summary['adapter_note'] = (
        'Deterministic report_compat.json and table_compat.jsonl adapters written inside the '
        'private mv72-r313 folder (byte-identical to MV-69) allow move_tagger_multi.plan to run '
        'unmodified on all 10 heads (role [8 tightened D-112 v3 roles + other] + 9 marks, '
        'skip_marks=[]) without editing move_tagger_multi.py, move_tagger_serve.py, '
        'd112_v3_multihead_rehearsal.py, d112_v2_midweight_rehearsal.py, or any MV-67 artifact.'
    )

    active_heads = list(plan_snapshot['active_heads'])
    skip_marks = list(plan_snapshot['skip_marks'])
    counts = {
        'documents': plan_snapshot['counts']['documents'],
        'areas': verified['mv67_freeze'].get('population', {}).get('main', {}).get('areas'),
        'sections': plan_snapshot['counts']['sections'],
        'units': plan_snapshot['counts']['units'],
        'table_rows': plan_snapshot['counts']['table_rows'],
        'eval_sentences': plan_snapshot['counts']['eval_sentences'],
        'agreed_by_head': dict(plan_snapshot['counts']['agreed_by_head']),
        'train_targets_by_head': dict(plan_snapshot['counts']['train_targets_by_head']),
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
        'folds_seed': verified['folds_seed'],
        'base_seeds': list(cfg['training']['seeds']),
        'replacement_seeds': list(cfg['training']['replacement_seeds']),
        'lr_selection_note': (
            'move_tagger_multi.py takes a fixed learning_rate rather than an internal search grid; '
            'held constant at 1e-4 (from MV-47 audited grid [1e-4, 2e-4, 3e-4] and MV-68/MV-69/MV-70) '
            'to complete the 2x2 matrix combining MV-67 v3 labels with MV-70 midweight (1/3 per mark) '
            'loss weights.'
        ),
    }

    training_settings = {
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
        'mv47_audited_lr_grid': list(MV47_AUDITED_LR_GRID),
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
        },
    }

    code_sha256 = {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(d112v3.__file__).name: mtm._sha256_file(d112v3.__file__),
        Path(d112w.__file__).name: mtm._sha256_file(d112w.__file__),
        Path(d112m.__file__).name: mtm._sha256_file(d112m.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(mts.__file__).name: mtm._sha256_file(mts.__file__),
        Path(cl.__file__).name: mtm._sha256_file(cl.__file__),
        **plan_snapshot['code_sha256'],
    }
    artifacts_sha256 = {
        'report_compat.json': mtm._sha256_file(report_compat_path),
        'table_compat.jsonl': table_compat_info['table_compat_sha256'],
        'config.json': mtm._sha256_file(config_path),
        'plan.json': plan_summary['plan_sha256'],
    }
    step2 = _step2_commands(out, verified['paths']['sections.jsonl'], n_folds)

    freeze_doc = {
        'row': ROW,
        'gate': GATE,
        'decision': 'D-112',
        'version': 'v3',
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'matrix_baselines': copy.deepcopy(MATRIX_BASELINES),
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'step2_preconditions': dict(STEP2_PRECONDITIONS),
        'roles': roles,
        'marks': marks,
        'active_heads': active_heads,
        'skip_marks': skip_marks,
        'counts': counts,
        'folds_summary': fold_summary,
        'role_class_counts': role_counts,
        'mark_class_counts': mark_counts,
        'class_share_loss': plan_snapshot['class_share_loss'],
        'mv67_rehearsal_status': mv67_summary,
        'planned_fits': planned_fits,
        'training_settings': training_settings,
        'step2_commands': step2,
        'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
        'plan_targets_sha256': plan_snapshot['targets_sha256'],
        'artifacts_sha256': artifacts_sha256,
        'mv67_inputs_sha256': verified['mv67_sha256'],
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
            'version': 'v3',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                'midweight (1/3 per mark) multi-head ModernBERT-base rehearsal on MV-67 D-023-audited '
                'table.jsonl (10 active heads: role [8 tightened D-112 v3 roles + other] weight 1.0, '
                'each of 9 D-112 v3 marks weight 1/3, total mark weight 3.0, sum 4.0, 25% role / 75% '
                'marks; completes 2x2 matrix after audited MV-68 PR #1477, MV-69 PR #1485, and MV-70 '
                'PR #1486). NOT MV-46 operator-edited scheme and decides nothing for MV-33, MV-43, '
                'MV-44, or MV-46. Zero fits run, zero model requests sent.'
            ),
            'disclaimer': DISCLAIMER,
            'matrix_baselines': copy.deepcopy(MATRIX_BASELINES),
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'step2_preconditions': dict(STEP2_PRECONDITIONS),
            'roles': roles,
            'marks': marks,
            'active_heads': active_heads,
            'skip_marks': skip_marks,
            'counts': counts,
            'folds_summary': fold_summary,
            'role_class_counts': role_counts,
            'mark_class_counts': mark_counts,
            'class_share_loss': plan_snapshot['class_share_loss'],
            'mv67_rehearsal_status': mv67_summary,
            'planned_fits': planned_fits,
            'training_settings': training_settings,
            'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
            'plan_targets_sha256': plan_snapshot['targets_sha256'],
            'freeze_sha256': freeze_sha256,
            'plan_sha256': plan_summary['plan_sha256'],
            'artifacts_sha256': artifacts_sha256,
            'mv67_inputs_sha256': verified['mv67_sha256'],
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
        'active_heads': active_heads,
        'skip_marks': skip_marks,
        'loss_weights': dict(cfg['heads']['loss_weights']),
        'arms': list(cfg['arms']),
        'folds': n_folds,
        'counts': counts,
        'planned_fits': planned_fits,
        'plan_sha256': plan_summary['plan_sha256'],
        'freeze_sha256': freeze_sha256,
        'record_sha256': record_sha256,
        'artifacts_sha256': artifacts_sha256,
    }
    d112m._assert_no_private_leak(summary, forbidden, 'stdout summary')
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-72 Step 1: D-112 v3 midweight (1/3 per mark) multi-head ModernBERT-base rehearsal freeze (zero fits).'
    )
    sub = parser.add_subparsers(dest='stage', required=True)
    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv67-dir', type=Path, default=MV67_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_DIR)
    p_freeze.add_argument('--out', type=Path, default=OUT)
    p_freeze.add_argument('--record', type=Path, default=RECORD)
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        res = freeze(
            mv67_dir=args.mv67_dir,
            out=args.out,
            record_path=args.record,
            model_dir=args.model_dir,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
