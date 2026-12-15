"""MV-69 Step 1: review-gated freeze of D-112 v3 balanced-loss multi-head ModernBERT-base rehearsal.

Freezes a D-112 v3 balanced-loss multi-head ``ModernBERT-base`` rehearsal on MV-67's D-023-audited
``table.jsonl`` (``1,212`` sentences across ``14`` remaining disjoint non-MV-33 discovery documents
spanning ``5`` corpus areas, ``62`` sections, ``5`` document-level folds ``seed = 67004``, ``10``
active heads = ``8`` tightened D-112 v3 roles + ``other`` [``9`` role classes] and ``9`` D-112 v3
binary marks, ``skip_marks = []``), using MV-68's exact balanced-loss recipe
(``loss_weights = {"role": 1.0, <each of 9 marks>: 1.0 / 9.0}``, 50% role / 50% total marks,
total sum ``2.0``) and fresh MV-69 seeds (``69001..69005``, ``bootstrap_seed = 69100``).

Isolates **scheme quality** (MV-64 v2 overall role kappa ``0.5547``, ``4/9`` roles ``>= 0.60`` ->
MV-67 v3 overall role kappa ``0.6126``, ``6/8`` roles ``>= 0.60``, ``7/9`` marks ``>= 0.60``,
``outside = 3.81%``) under MV-68's balanced-loss recipe (``role`` ``shared = 0.5285``,
``D = +0.0316``).

Strictly LLM-built provisional rehearsal on MV-67's D-023-audited ``table.jsonl`` (D-110, D-112,
D-034) — NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and
decides nothing for MV-33, MV-43, MV-44, or MV-46. Runs ZERO GPU fits and sends ZERO model
requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_v3_multihead_rehearsal freeze --out /work/embed-write/output/moves/mv69-r313

Reuses verified helpers from ``experiments.d112_v2_multihead_rehearsal`` and
``experiments.d112_v2_balanced_loss_rehearsal`` without modifying either, and delegates
tokenization/plan to unmodified ``experiments.move_tagger_multi.plan``.
Memory: O(1,212) sentences (streams ``table.jsonl`` once per pass).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

from experiments import closed_labelling as cl
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW = 'MV-69'
GATE = 'd112_v3_multihead_rehearsal'
MV67_DIR = Path('/work/embed-write/output/moves/mv67-r313')
OUT = Path('/work/embed-write/output/moves/mv69-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
MODERNBERT_DIR = d112m.MODERNBERT_DIR
MODERNBERT_SHA256 = d112m.MODERNBERT_SHA256

# Pinned sha256 digests of all 6 MV-67 D-023-audited private artifacts.
MV67_SHA256 = {
    'freeze.json': '7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a',
    'scheme.json': '516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b',
    'config.json': '61f72d0911b95083eab7845a4038448409e42ef0782720dcdf34ff26a5abf0d3',
    'sections.jsonl': '4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2',
    'run/report.json': '916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000',
    'run/table.jsonl': 'dea9631c5559f90007ca6459fe2bd221c0a0c732cb944ddd081586ea47ce1023',
}

D112_V3_ROLES = (
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
)
D112_V3_MARKS = d112b.D112_V2_MARKS

ROLE_LOSS_WEIGHT = d112b.ROLE_LOSS_WEIGHT
TOTAL_MARK_LOSS_WEIGHT = d112b.TOTAL_MARK_LOSS_WEIGHT
BALANCED_LOSS_WEIGHTS: dict[str, float] = d112b.build_balanced_loss_weights(list(D112_V3_MARKS))

MV47_AUDITED_LR_GRID = list(d112m.MV47_AUDITED_LR_GRID)
SELECTED_LR = 1e-4
EPOCHS = 24
WARMUP_SHARE = 0.1
BASE_SEEDS = [69001, 69002, 69003]
REPLACEMENT_SEEDS = [69004, 69005]
BOOTSTRAP_SEED = 69100
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))

MV68_BASELINE = {
    'row': 'MV-68',
    'step1_pr': '#1471',
    'step2_lane': 'R313/A394',
    'dataset': 'MV-64 D-112 v2 audited table.jsonl (1,220 sentences, 24 docs, 7 areas, 9 roles + other)',
    'loss_weights': 'balanced (role = 1.0, each of 9 marks = 1/9, sum = 2.0)',
    'role_shared_kappa': 0.5285,
    'role_shared_ci95': [0.4834, 0.5738],
    'role_only_kappa': 0.4970,
    'role_only_ci95': [0.4353, 0.5561],
    'role_interference_d': 0.0316,
    'role_interference_ci95': [-0.0020, 0.0689],
    'controlled_delta': (
        'Hold MV-68 balanced-loss multi-head recipe constant (loss_weights role=1.0, '
        '9 marks=1/9 each, lr=1e-4, epochs=24, warmup_share=0.1, stall epoch_share=0.5) '
        'and replace MV-64 v2 labels (overall role kappa 0.5547, 4/9 roles >= 0.60) with '
        'MV-67 v3 labels (overall role kappa 0.6126, 6/8 roles >= 0.60, 7/9 marks >= 0.60, '
        'outside=3.81%, 1,212 sentences, 14 disjoint docs, 5 areas, 5 folds seed=67004) '
        'and fresh MV-69 seeds (69001..69005, bootstrap_seed=69100).'
    ),
}

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-69 Step 1 must pass independent strong-model D-034 review and merge to main.'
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
    """Strictly verify all 6 MV-67 private inputs and all 5 ModernBERT-base weights; fail closed."""
    mv67_dir = Path(mv67_dir)
    model_dir = Path(model_dir)
    if not mv67_dir.is_dir():
        raise SystemExit(f'refused: MV-67 directory is missing: {mv67_dir}')
    if not model_dir.is_dir():
        raise SystemExit(f'refused: model directory is missing: {model_dir}')

    actual_mv67: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for rel, want in expected_mv67_sha256.items():
        fpath = mv67_dir / rel
        if not fpath.is_file():
            raise SystemExit(f'refused: MV-67 input file is missing: {rel}')
        got = mtm._sha256_file(fpath)
        if got != want:
            raise SystemExit(f'refused: MV-67 sha256 mismatch for {rel}: got {got}, expected {want}')
        actual_mv67[rel] = got
        paths[rel] = fpath

    actual_model: dict[str, str] = {}
    for fname, want in expected_model_sha256.items():
        fpath = model_dir / fname
        if not fpath.is_file():
            raise SystemExit(f'refused: model file is missing: {fname}')
        got = mtm._sha256_file(fpath)
        if got != want:
            raise SystemExit(f'refused: model sha256 mismatch for {fname}: got {got}, expected {want}')
        actual_model[fname] = got

    mv67_freeze = mtm._load_json(paths['freeze.json'], 'mv67 freeze.json')
    scheme = mtm._load_json(paths['scheme.json'], 'mv67 scheme.json')
    mv67_config = mtm._load_json(paths['config.json'], 'mv67 config.json')
    report = mtm._load_json(paths['run/report.json'], 'mv67 report.json')

    pinned = mv67_freeze.get('sha256', {})
    for rel in ('scheme.json', 'config.json', 'sections.jsonl'):
        if pinned.get(rel) != actual_mv67[rel]:
            raise SystemExit(f'refused: {rel} sha256 does not match mv67 freeze.json')

    report_compat = d112m.build_report_compat(report, actual_mv67['run/table.jsonl'])
    report_compat['adapter'] = 'mv67_to_move_tagger_multi_report_compat_v1'
    roles, marks = mtm.check_report(report_compat)

    scheme_roles = [r['name'] for r in scheme.get('roles', [])]
    scheme_marks = [m['name'] for m in scheme.get('marks', [])]
    if [*scheme_roles, 'other'] != roles or scheme_marks != marks:
        raise SystemExit('refused: mv67 scheme.json role/mark names do not match run/report.json')

    folds_gate_freeze = mv67_freeze.get('gates', {}).get('folds', {})
    folds_gate_config = mv67_config.get('gates', {}).get('folds', {})
    if folds_gate_freeze != folds_gate_config:
        raise SystemExit('refused: mv67 config.json gates.folds does not match mv67 freeze.json')
    folds_number = folds_gate_config.get('number')
    folds_seed = folds_gate_config.get('seed')
    if not isinstance(folds_number, int) or isinstance(folds_number, bool) or folds_number < 2:
        raise SystemExit('refused: mv67 config.json gates.folds.number is missing or malformed')
    if not isinstance(folds_seed, int) or isinstance(folds_seed, bool) or folds_seed < 0:
        raise SystemExit('refused: mv67 config.json gates.folds.seed is missing or malformed')

    return {
        'paths': paths,
        'mv67_sha256': actual_mv67,
        'model_sha256': actual_model,
        'mv67_freeze': mv67_freeze,
        'mv67_config': mv67_config,
        'scheme': scheme,
        'report': report,
        'report_compat': report_compat,
        'roles': roles,
        'marks': marks,
        'folds_number': folds_number,
        'folds_seed': folds_seed,
    }


def build_config(
    report_marks: list[str],
    *,
    skip_marks: list[str] | None = None,
    encoder_cfg: dict | None = None,
    model_dir: Path = MODERNBERT_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json with MV-68 balanced loss_weights and MV-69 seeds."""
    skipped = list(skip_marks or [])
    skipped_set = set(skipped)
    active_marks = [m for m in report_marks if m not in skipped_set]
    active = ['role', *active_marks]
    loss_weights = d112b.build_balanced_loss_weights(active_marks)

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
    """Build exact MV-69 Step 2 GPU fit, predict, read, and move_tagger_serve commands."""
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
            f'-n "embed-write MV-69 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m '
            f'-n "embed-write MV-69 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-69 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-69 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m '
            f'-n "embed-write MV-69 serve score" -- '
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
    """Execute MV-69 Step 1 freeze (0 fits, 0 model requests, 0.00 USD) and write freeze + preregistration."""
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
        'private mv69-r313 folder allow move_tagger_multi.plan to run unmodified on all 10 '
        'heads (role [8 named D-112 v3 roles + other] + 9 marks, skip_marks=[]) without editing '
        'move_tagger_multi.py, move_tagger_serve.py, d112_v2_multihead_rehearsal.py, '
        'd112_v2_balanced_loss_rehearsal.py, or any MV-67 artifact.'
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
            'held constant at 1e-4 (from MV-47 audited grid [1e-4, 2e-4, 3e-4] and MV-68 balanced-loss '
            'baseline) to isolate D-112 v3 scheme quality as the controlled delta.'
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
        Path(d112b.__file__).name: mtm._sha256_file(d112b.__file__),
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
        'baseline_reference': copy.deepcopy(MV68_BASELINE),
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
                'balanced-loss multi-head ModernBERT-base rehearsal on MV-67 D-023-audited '
                'table.jsonl (10 active heads: role [8 tightened D-112 v3 roles + other] weight 1.0, '
                'each of 9 D-112 v3 marks weight 1/9, sum 2.0; isolates scheme quality under MV-68 '
                'balanced-loss recipe). NOT MV-46 operator-edited scheme and decides nothing for '
                'MV-33, MV-43, MV-44, or MV-46. Zero fits run, zero model requests sent.'
            ),
            'disclaimer': DISCLAIMER,
            'baseline_reference': copy.deepcopy(MV68_BASELINE),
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
        description='MV-69 Step 1: D-112 v3 balanced-loss multi-head ModernBERT-base rehearsal freeze (zero fits).'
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
