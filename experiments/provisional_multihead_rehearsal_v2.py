"""MV-65 Step 1: review-gated freeze of provisional multi-head ModernBERT-base rehearsal v2 (D-110, D-034).

Follow-up to MV-62 (PR #1451 / fa01a22): tests the single controlled stall-rule adjustment diagnosed
by MV-62 (``epoch_share = 0.5`` -> epoch 12 of 24, well after the 2.4-epoch linear warmup, instead
of MV-62's ``epoch_share = 0.125`` -> epoch 3, where all 83/83 flagged head-seed instances later
converged cleanly by epoch 24 with ``e24/CSL`` in ``[0.0524, 0.2146]`` and min train agreement
``0.9906``). All other hyperparameters, inputs, arms, and evaluation settings stay identical to MV-62.

Strictly LLM-built provisional rehearsal on MV-61's D-023-audited ``table.jsonl`` — NOT MV-46's
final operator-edited scheme, and decides nothing for MV-43, MV-44, or MV-46. Runs ZERO GPU fits
and sends ZERO model requests (0.00 USD cloud spend).

Caller: its own command line, unwired in product code by design::

    python -m experiments.provisional_multihead_rehearsal_v2 freeze --out /work/embed-write/output/moves/mv65-r313

Delegates planning to ``experiments.move_tagger_multi.plan`` without modifying ``move_tagger_multi.py``,
``move_tagger_serve.py``, ``provisional_multihead_rehearsal.py``, or any MV-61/MV-62 artifact. Emits
strictly opaque slot names (``role-3, 7, 9, 11, 13`` + ``other`` and ``mark-1, 3, 4, 5``) in
``freeze.json``, preregistration JSON, and stdout — zero candidate names, zero private corpus text,
and zero document IDs.

Memory: O(1,507) sentences (streams ``table.jsonl`` once and delegates tokenization to ``move_tagger_multi``).
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path

from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW = 'MV-65'
GATE = 'provisional_multihead_rehearsal_v2'
MV61_DIR = Path('/work/embed-write/output/moves/mv61-r313')
OUT = Path('/work/embed-write/output/moves/mv65-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
MODERNBERT_DIR = Path('/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8')

# Pinned sha256 digests of MV-61's D-023-audited private artifacts.
MV61_SHA256 = {
    'run/table.jsonl': '3a024aadb9d8e665c0103e135c15735c9ab30fd2573881f32c478047144a1290',
    'run/report.json': '17466e3387ee3f48e13cb529bcb99b6e0eb8bc7b9f8dd731f6aada3eb86325da',
    'sections.jsonl': '424e400c62e79ab4c9e7faf9b152aa8b596912ee5343d38a40703cd8e1b97f12',
    'freeze.json': '96ca04380c9396b56da038be47a9ffed71a021938f1e3837126311a4aaed17b9',
}

# Pinned sha256 digests of local ModernBERT-base snapshot files.
MODERNBERT_SHA256 = {
    'config.json': '1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f',
    'model.safetensors': '340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9',
    'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
    'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
    'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
}

# Identical to MV-62 except for seeds and the single controlled stall epoch_share adjustment.
MV47_AUDITED_LR_GRID = [1e-4, 2e-4, 3e-4]
SELECTED_LR = 1e-4
EPOCHS = 24
WARMUP_SHARE = 0.1
BASE_SEEDS = [65001, 65002, 65003]
REPLACEMENT_SEEDS = [65004, 65005]
BOOTSTRAP_SEED = 65100
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))

STALL_ADJUSTMENT_FROM_MV62 = {
    'prior_row': 'MV-62',
    'prior_pr': '#1451',
    'prior_merge_commit': 'fa01a22',
    'prior_results_doc': 'docs/discovery/provisional-multihead-rehearsal-results-r313.md',
    'mv62_epoch_share': 0.125,
    'mv62_judge_epoch': 3,
    'mv65_epoch_share': STALL_RULE['epoch_share'],
    'mv65_judge_epoch': STALL_JUDGE_EPOCH,
    'warmup_epochs': round(EPOCHS * WARMUP_SHARE, 4),
    'rationale': (
        'MV-62 checked stall at epoch 3 of 24 (0.6 epochs after the 2.4-epoch linear warmup), '
        'flagging 83 head-seed instances whose epoch-24 loss/CSL all converged cleanly in '
        '[0.0524, 0.2146] with min training agreement 0.9906 across all 47 fits. MV-65 holds '
        'all other training and evaluation settings fixed and moves only epoch_share from 0.125 '
        'to 0.5 (judge_ep = 12 of 24).'
    ),
}


def verify_mv61_inputs(
    mv61_dir: Path = MV61_DIR,
    model_dir: Path = MODERNBERT_DIR,
    *,
    expected_mv61_sha256: dict[str, str] = MV61_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Strictly verify MV-61 private artifacts and local ModernBERT-base weights; fail closed on mismatch."""
    mv61_dir = Path(mv61_dir)
    model_dir = Path(model_dir)
    if not mv61_dir.is_dir():
        raise SystemExit(f'refused: MV-61 directory is missing: {mv61_dir}')
    if not model_dir.is_dir():
        raise SystemExit(f'refused: model directory is missing: {model_dir}')

    actual_mv61: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for rel, want in expected_mv61_sha256.items():
        fpath = mv61_dir / rel
        if not fpath.is_file():
            raise SystemExit(f'refused: MV-61 input file is missing: {rel}')
        got = mtm._sha256_file(fpath)
        if got != want:
            raise SystemExit(f'refused: MV-61 sha256 mismatch for {rel}: got {got}, expected {want}')
        actual_mv61[rel] = got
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

    report = mtm._load_json(paths['run/report.json'], 'report.json')
    roles, marks = mtm.check_report(report)
    mv61_freeze = mtm._load_json(paths['freeze.json'], 'mv61 freeze.json')

    pinned_sec_sha = mv61_freeze.get('artifacts_sha256', {}).get('sections.jsonl')
    if pinned_sec_sha != actual_mv61['sections.jsonl']:
        raise SystemExit(
            f'refused: sections.jsonl sha256 ({actual_mv61["sections.jsonl"]}) '
            f'does not match mv61 freeze.json ({pinned_sec_sha})'
        )

    return {
        'paths': paths,
        'mv61_sha256': actual_mv61,
        'model_sha256': actual_model,
        'report': report,
        'mv61_freeze': mv61_freeze,
        'roles': roles,
        'marks': marks,
    }


def build_config(
    report_marks: list[str],
    *,
    encoder_cfg: dict | None = None,
    model_dir: Path = MODERNBERT_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json validated by move_tagger_multi.check_config."""
    active = ['role', *report_marks]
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
            'skip_marks': [],
            'loss_weights': {h: 1.0 for h in active},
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


def _opaque_maps(roles: list[str], marks: list[str], mv61_freeze: dict) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Map raw private role/mark names from MV-61 report.json to opaque slot identifiers."""
    scheme = mv61_freeze.get('scheme', {})
    role_slots = scheme.get('role_slots')
    mark_slots = scheme.get('mark_slots')
    named_roles = [r for r in roles if r != 'other']
    if not isinstance(role_slots, list) or len(role_slots) != len(named_roles):
        raise SystemExit('refused: mv61 freeze.json role_slots does not match report.json named roles')
    if not isinstance(mark_slots, list) or len(mark_slots) != len(marks):
        raise SystemExit('refused: mv61 freeze.json mark_slots does not match report.json marks')
    role_map = {raw: f'role-{slot}' for raw, slot in zip(named_roles, role_slots, strict=True)}
    role_map['other'] = 'other'
    mark_map = {raw: f'mark-{slot}' for raw, slot in zip(marks, mark_slots, strict=True)}
    head_map = {'role': 'role', **mark_map}
    return role_map, mark_map, head_map


def _summarize_table_opaque(
    table_path: Path,
    roles: list[str],
    marks: list[str],
    role_map: dict[str, str],
    mark_map: dict[str, str],
    n_folds: int,
) -> tuple[dict, dict, dict, set[str]]:
    """Stream table.jsonl once to compute opaque-slot class counts and fold sentence/doc counts."""
    fold_docs: dict[int, set[str]] = {f: set() for f in range(n_folds)}
    fold_sents: Counter[int] = Counter()
    all_docs: set[str] = set()

    role_counts = {
        role_map[r]: {'agreed_main': 0, 'reader_a_main': 0, 'reader_b_main': 0, 'soft_mass_main': 0.0}
        for r in roles
    }
    mark_counts = {
        mark_map[m]: {'agreed_yes': 0, 'agreed_no': 0, 'agreed_total': 0, 'train_targets': 0, 'soft_yes_mass': 0.0}
        for m in marks
    }

    with Path(table_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row['doc']
            all_docs.add(doc)
            if row['use'] != 'main' or not row['counts']:
                continue
            fold = row['fold']
            fold_docs[fold].add(doc)
            fold_sents[fold] += 1

            rcell = row['role']
            if rcell['A'] is not None:
                role_counts[role_map[rcell['A']]]['reader_a_main'] += 1
            if rcell['B'] is not None:
                role_counts[role_map[rcell['B']]]['reader_b_main'] += 1
            if rcell['A'] == rcell['B'] and rcell['A'] is not None:
                role_counts[role_map[rcell['A']]]['agreed_main'] += 1
            if rcell['soft'] is not None:
                for k, v in rcell['soft'].items():
                    role_counts[role_map[k]]['soft_mass_main'] += float(v)

            for m in marks:
                mcell = row['marks'][m]
                mslot = mark_map[m]
                if mcell['A'] == mcell['B'] and mcell['A'] in ('yes', 'no'):
                    mark_counts[mslot]['agreed_total'] += 1
                    if mcell['A'] == 'yes':
                        mark_counts[mslot]['agreed_yes'] += 1
                    else:
                        mark_counts[mslot]['agreed_no'] += 1
                if mcell['soft'] is not None:
                    mark_counts[mslot]['train_targets'] += 1
                    mark_counts[mslot]['soft_yes_mass'] += float(mcell['soft'])

    for stats in role_counts.values():
        stats['soft_mass_main'] = round(stats['soft_mass_main'], 4)
    for stats in mark_counts.values():
        stats['soft_yes_mass'] = round(stats['soft_yes_mass'], 4)

    fold_summary = {
        str(f): {'documents': len(fold_docs[f]), 'eval_sentences': fold_sents[f]}
        for f in range(n_folds)
    }
    return fold_summary, role_counts, mark_counts, all_docs


def _summarize_mv61_gates_opaque(report: dict, role_map: dict[str, str], mark_map: dict[str, str]) -> dict:
    """Summarize MV-61 Gate 3 and Gate 7 rehearsal status using opaque slots only."""
    gates = report.get('gates', {})
    g3 = gates.get('3 kappa', {})
    g7 = gates.get('7 examples', {})

    g3_failed = []
    for cat in g3.get('categories', []):
        if not cat.get('holds'):
            slot = role_map[cat['name']] if cat['kind'] == 'role' else mark_map[cat['name']]
            g3_failed.append({'slot': slot, 'kappa': round(float(cat['kappa']), 4)})

    g7_failed = []
    for cat in g7.get('categories', []):
        if not cat.get('holds'):
            slot = role_map[cat['name']] if cat['kind'] == 'role' else mark_map[cat['name']]
            g7_failed.append({'slot': slot, 'agreed_positives': int(cat['examples'])})

    return {
        'gate_3_kappa_holds': bool(g3.get('holds', False)),
        'gate_3_bar': g3.get('least'),
        'gate_3_below_bar_slots': g3_failed,
        'gate_7_examples_holds': bool(g7.get('holds', False)),
        'gate_7_bar': g7.get('least'),
        'gate_7_below_bar_slots': g7_failed,
        'marks_below_50_agreed_positives': [x['slot'] for x in g7_failed if x['slot'].startswith('mark-')],
        'rehearsal_acceptance_note': (
            'move_tagger_multi.plan accepts MV-61 report.json cleanly without modifying move_tagger_multi.py '
            'or report.json; all 4 provisional marks passed Gate 7 (>= 50 agreed positives), so skip_marks=[] '
            'and all 5 heads (role + mark-1, 3, 4, 5) are active in this provisional rehearsal.'
        ),
    }


def _step2_commands(out: Path, sections_path: Path, n_folds: int) -> dict:
    """Build exact Step 2 GPU fit, predict, read, and move_tagger_serve commands."""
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
            f'-n "embed-write MV-65 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m '
            f'-n "embed-write MV-65 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-65 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-65 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m '
            f'-n "embed-write MV-65 serve score" -- '
            f'{py_train} -m experiments.move_tagger_serve score '
            f'--bundle {out_str}/bundle-fold0 --sections {sec_str} '
            f'--out {out_str}/serve-preds-fold0.jsonl --device cuda'
        ),
    }


def _assert_no_private_leak(obj: dict, forbidden_tokens: set[str], label: str) -> None:
    """Fail closed if any private candidate name or document ID appears in an opaque output object."""
    blob = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    for tok in sorted(forbidden_tokens):
        if tok and tok in blob:
            raise SystemExit(f'refused: privacy guard detected forbidden private token in {label}')


def freeze(
    mv61_dir: Path = MV61_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    *,
    model_dir: Path = MODERNBERT_DIR,
    expected_mv61_sha256: dict[str, str] = MV61_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-65 Step 1 freeze (0 fits, 0 model requests, 0.00 USD) and write freeze + preregistration."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists() or (out / 'plan.json').exists():
        raise SystemExit('refused: freeze.json or plan.json already exists')

    verified = verify_mv61_inputs(
        mv61_dir=mv61_dir,
        model_dir=model_dir,
        expected_mv61_sha256=expected_mv61_sha256,
        expected_model_sha256=expected_model_sha256,
    )
    roles = verified['roles']
    marks = verified['marks']
    role_map, mark_map, head_map = _opaque_maps(roles, marks, verified['mv61_freeze'])

    cfg = build_config(
        marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=verified['model_sha256'],
    )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    config_path = out / 'config.json'
    mtm._atomic_json(config_path, cfg)

    plan_summary = mtm.plan(
        {
            'table': verified['paths']['run/table.jsonl'],
            'sections': verified['paths']['sections.jsonl'],
            'report': verified['paths']['run/report.json'],
            'config': config_path,
        },
        out,
    )
    plan_snapshot = mtm._load_json(out / 'plan.json', 'plan.json')
    n_folds = plan_snapshot['folds']

    fold_summary, role_counts, mark_counts, all_docs = _summarize_table_opaque(
        verified['paths']['run/table.jsonl'],
        roles,
        marks,
        role_map,
        mark_map,
        n_folds,
    )
    gate_status = _summarize_mv61_gates_opaque(verified['report'], role_map, mark_map)

    opaque_roles = [role_map[r] for r in roles]
    opaque_marks = [mark_map[m] for m in marks]
    active_heads_opaque = [head_map[h] for h in plan_snapshot['active_heads']]
    skip_marks_opaque = [mark_map[m] for m in plan_snapshot['skip_marks']]

    counts_opaque = {
        'documents': plan_snapshot['counts']['documents'],
        'sections': plan_snapshot['counts']['sections'],
        'units': plan_snapshot['counts']['units'],
        'table_rows': plan_snapshot['counts']['table_rows'],
        'eval_sentences': plan_snapshot['counts']['eval_sentences'],
        'agreed_by_head_opaque': {
            head_map[h]: v for h, v in plan_snapshot['counts']['agreed_by_head'].items()
        },
        'train_targets_by_head_opaque': {
            head_map[h]: v for h, v in plan_snapshot['counts']['train_targets_by_head'].items()
        },
    }
    csl_opaque = [
        {head_map[h]: v for h, v in f_map.items()}
        for f_map in plan_snapshot['class_share_loss']
    ]

    n_arms = len(cfg['arms'])
    n_base = len(cfg['training']['seeds'])
    n_repl = len(cfg['training']['replacement_seeds'])
    planned_fits = {
        'search': 0,
        'base_final': n_arms * n_folds * n_base,
        'max_with_replacements': n_arms * n_folds * (n_base + n_repl),
        'arms': list(cfg['arms']),
        'folds': n_folds,
        'base_seeds': list(cfg['training']['seeds']),
        'replacement_seeds': list(cfg['training']['replacement_seeds']),
        'lr_selection_note': (
            'move_tagger_multi.py takes a fixed learning_rate rather than an internal search grid; '
            'selected 1e-4 from MV-47 audited grid [1e-4, 2e-4, 3e-4] where 1e-4 won all 5/5 folds.'
        ),
    }

    training_settings_opaque = {
        'encoder_kind': cfg['encoder']['kind'],
        'encoder_precision': cfg['encoder']['precision'],
        'encoder_attention': cfg['encoder'].get('attention'),
        'max_tokens': cfg['input']['max_tokens'],
        'include_heading_and_para_marks': cfg['input']['include_heading_and_para_marks'],
        'top_up_in_train': cfg['top_up_in_train'],
        'arms': list(cfg['arms']),
        'loss_weights_opaque': {head_map[h]: v for h, v in cfg['heads']['loss_weights'].items()},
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
        'stall_opaque': {head_map[h]: dict(v) for h, v in cfg['stall'].items()},
        'evaluation_opaque': {
            'role_other_is_miss': cfg['evaluation']['role_other_is_miss'],
            'bars_opaque': {head_map[h]: v for h, v in cfg['evaluation']['bars'].items()},
            'margins_opaque': {head_map[h]: v for h, v in cfg['evaluation']['margins'].items()},
            'min_train_floor': cfg['evaluation']['min_train_floor'],
            'bootstrap_draws': cfg['evaluation']['bootstrap_draws'],
            'bootstrap_seed': cfg['evaluation']['bootstrap_seed'],
        },
    }

    code_sha256 = {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(mts.__file__).name: mtm._sha256_file(mts.__file__),
        **plan_snapshot['code_sha256'],
    }
    artifacts_sha256 = {
        'config.json': mtm._sha256_file(config_path),
        'plan.json': plan_summary['plan_sha256'],
    }
    step2 = _step2_commands(out, verified['paths']['sections.jsonl'], n_folds)

    freeze_doc = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'stall_adjustment_from_mv62': dict(STALL_ADJUSTMENT_FROM_MV62),
        'opaque_roles': opaque_roles,
        'opaque_marks': opaque_marks,
        'active_heads_opaque': active_heads_opaque,
        'skip_marks_opaque': skip_marks_opaque,
        'counts': counts_opaque,
        'folds_summary': fold_summary,
        'role_class_counts': role_counts,
        'mark_class_counts': mark_counts,
        'class_share_loss_opaque': csl_opaque,
        'mv61_rehearsal_gate_status': gate_status,
        'planned_fits': planned_fits,
        'training_settings': training_settings_opaque,
        'step2_commands': step2,
        'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
        'plan_targets_sha256': plan_snapshot['targets_sha256'],
        'artifacts_sha256': artifacts_sha256,
        'mv61_inputs_sha256': verified['mv61_sha256'],
        'model_files_sha256': verified['model_sha256'],
        'code_sha256': code_sha256,
    }

    forbidden = {r for r in roles if r != 'other'} | set(marks) | all_docs
    _assert_no_private_leak(freeze_doc, forbidden, 'freeze.json')

    freeze_path = out / 'freeze.json'
    mtm._atomic_json(freeze_path, freeze_doc)
    freeze_sha256 = mtm._sha256_file(freeze_path)

    record_sha256 = None
    if record_path is not None:
        record_path = Path(record_path)
        record_doc = {
            'gate': GATE,
            'row': ROW,
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110). Strictly LLM-built provisional multi-head '
                'ModernBERT-base rehearsal v2 on MV-61 audited table.jsonl testing the single controlled '
                'stall-rule adjustment from MV-62 (PR #1451, fa01a22): epoch_share=0.5 (judge_ep=12 of 24) '
                'vs MV-62 epoch_share=0.125 (judge_ep=3 of 24). NOT MV-46 operator-edited scheme and '
                'decides nothing for MV-43, MV-44, or MV-46. Zero fits run, zero model requests sent.'
            ),
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'stall_adjustment_from_mv62': dict(STALL_ADJUSTMENT_FROM_MV62),
            'opaque_roles': opaque_roles,
            'opaque_marks': opaque_marks,
            'active_heads_opaque': active_heads_opaque,
            'skip_marks_opaque': skip_marks_opaque,
            'counts': counts_opaque,
            'folds_summary': fold_summary,
            'role_class_counts': role_counts,
            'mark_class_counts': mark_counts,
            'class_share_loss_opaque': csl_opaque,
            'mv61_rehearsal_gate_status': gate_status,
            'planned_fits': planned_fits,
            'training_settings': training_settings_opaque,
            'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
            'plan_targets_sha256': plan_snapshot['targets_sha256'],
            'freeze_sha256': freeze_sha256,
            'plan_sha256': plan_summary['plan_sha256'],
            'artifacts_sha256': artifacts_sha256,
            'mv61_inputs_sha256': verified['mv61_sha256'],
            'model_files_sha256': verified['model_sha256'],
            'code_sha256': code_sha256,
        }
        _assert_no_private_leak(record_doc, forbidden, 'preregistration record')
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
        'active_heads_opaque': active_heads_opaque,
        'skip_marks_opaque': skip_marks_opaque,
        'arms': list(cfg['arms']),
        'folds': n_folds,
        'counts': counts_opaque,
        'planned_fits': planned_fits,
        'plan_sha256': plan_summary['plan_sha256'],
        'freeze_sha256': freeze_sha256,
        'record_sha256': record_sha256,
    }
    _assert_no_private_leak(summary, forbidden, 'stdout summary')
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-65 Step 1: provisional multi-head ModernBERT-base rehearsal v2 freeze (zero fits).'
    )
    sub = parser.add_subparsers(dest='stage', required=True)
    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv61-dir', type=Path, default=MV61_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_DIR)
    p_freeze.add_argument('--out', type=Path, default=OUT)
    p_freeze.add_argument('--record', type=Path, default=RECORD)
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        res = freeze(
            mv61_dir=args.mv61_dir,
            out=args.out,
            record_path=args.record,
            model_dir=args.model_dir,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
