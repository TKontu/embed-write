"""MV-66 Step 1: review-gated freeze of D-112 v2 multi-head ModernBERT-base rehearsal (D-110, D-112, D-034).

Freezes a multi-head ``ModernBERT-base`` rehearsal over MV-64's D-023-audited ``table.jsonl``
(``1,220`` sentences across ``24`` non-MV-33 discovery documents spanning ``7`` corpus areas, ``5``
document-level folds, ``9`` D-112 v2 roles + ``other`` = ``10`` role classes, and ``9`` D-112 v2
binary marks = ``10`` active heads total).

Strictly LLM-built provisional rehearsal on MV-64's D-023-audited ``table.jsonl`` — NOT MV-46's
final operator-edited scheme, and decides nothing for MV-33, MV-43, MV-44, or MV-46. Runs ZERO GPU
fits and sends ZERO model requests (0.00 USD cloud spend).

Caller: its own command line, unwired in product code by design::

    python -m experiments.d112_v2_multihead_rehearsal freeze --out /work/embed-write/output/moves/mv66-r313

Writes deterministic compatibility adapters (``report_compat.json`` and ``table_compat.jsonl``)
inside the private output folder so ``experiments.move_tagger_multi.plan`` runs completely
unmodified without editing ``move_tagger_multi.py``, ``move_tagger_serve.py``, or any MV-64
artifact. Emits zero private corpus text, zero document IDs, zero section IDs, and zero document
titles in ``freeze.json``, preregistration JSON, and stdout.

Memory: O(1,220) sentences (streams ``table.jsonl`` once per pass and delegates tokenization to
``move_tagger_multi``).
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
import os
from pathlib import Path

from experiments import closed_labelling as cl
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW = 'MV-66'
GATE = 'd112_v2_multihead_rehearsal'
MV64_DIR = Path('/work/embed-write/output/moves/mv64-r313')
OUT = Path('/work/embed-write/output/moves/mv66-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
MODERNBERT_DIR = Path('/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8')

# Pinned sha256 digests of MV-64's D-023-audited private artifacts.
MV64_SHA256 = {
    'freeze.json': '8a479d74cbb81744a8bb4ba105efcd765ae67e2d88c369fad9187474c1b47b82',
    'scheme.json': 'd6c87535fc55a4a0c3641babbdbbf3edb3cb00db5924827463edc1703c9a3e07',
    'sections.jsonl': '9bb3c16a9c6592052521d9147a77468887e340f6f44d51c7097742564c621c69',
    'run/table.jsonl': '0f8326bd5a6edae80d40893e5d8a94c2d2672678926132aa05eebb0eaebe93e1',
    'run/report.json': 'c48bed514d5cdeb9175f0d2a88c1d67237dca4bc1d4bd4993f471e648dc0487e',
}

# Pinned sha256 digests of local ModernBERT-base snapshot files (same pins as MV-65).
MODERNBERT_SHA256 = {
    'config.json': '1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f',
    'model.safetensors': '340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9',
    'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
    'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
    'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
}

MV47_AUDITED_LR_GRID = [1e-4, 2e-4, 3e-4]
SELECTED_LR = 1e-4
EPOCHS = 24
WARMUP_SHARE = 0.1
BASE_SEEDS = [66001, 66002, 66003]
REPLACEMENT_SEEDS = [66004, 66005]
BOOTSTRAP_SEED = 66100
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-66 Step 1 must pass independent strong-model D-034 review and merge to main.'
    ),
    'requires_mv65_step2_stall_validation': (
        'MV-65 Step 2 (R313/A377) must confirm that stall[h].epoch_share = 0.5 '
        '(judge_ep = 12 of 24) completes cleanly before MV-66 Step 2 is submitted.'
    ),
}

DISCLAIMER = (
    'Strictly LLM-built/provisional rehearsal on MV-64 D-023-audited table.jsonl (D-110, D-112). '
    'NOT MV-46 operator-edited scheme; carries zero expert/operator judgment; decides nothing for '
    'MV-33, MV-43, MV-44, or MV-46.'
)


def build_report_compat(mv64_report: dict, table_sha256: str) -> dict:
    """Convert MV-64 run/report.json (list[dict] roles/marks) into move_tagger_multi.check_report schema."""
    if not isinstance(mv64_report, dict):
        raise SystemExit('refused: MV-64 report.json is malformed')
    if mv64_report.get('table_sha256') != table_sha256:
        raise SystemExit(
            f'refused: MV-64 report.json table_sha256 ({mv64_report.get("table_sha256")}) '
            f'does not match run/table.jsonl ({table_sha256})'
        )
    raw_roles = mv64_report.get('roles')
    raw_marks = mv64_report.get('marks')
    if not isinstance(raw_roles, list) or not raw_roles or not all(
        isinstance(r, dict) and isinstance(r.get('name'), str) and r['name'].strip()
        for r in raw_roles
    ):
        raise SystemExit('refused: MV-64 report.json roles must be a non-empty list of dicts with name')
    if not isinstance(raw_marks, list) or not all(
        isinstance(m, dict) and isinstance(m.get('name'), str) and m['name'].strip()
        for m in raw_marks
    ):
        raise SystemExit('refused: MV-64 report.json marks must be a list of dicts with name')

    role_names = [r['name'] for r in raw_roles]
    if 'other' in role_names:
        raise SystemExit('refused: MV-64 report.json named roles must not already contain "other"')
    roles = [*role_names, 'other']
    marks = [m['name'] for m in raw_marks]

    compat = {
        'adapter': 'mv64_to_move_tagger_multi_report_compat_v1',
        'source_row': mv64_report.get('row'),
        'table_sha256': table_sha256,
        'roles': roles,
        'marks': marks,
    }
    mtm.check_report(compat)
    return compat


def build_table_compat(
    raw_table_path: Path,
    out_table_path: Path,
    *,
    folds_number: int,
    folds_seed: int,
) -> dict:
    """Deterministically adapt MV-64's 6-key table.jsonl to MV-58's table schema with document-level folds."""
    raw_table_path = Path(raw_table_path)
    out_table_path = Path(out_table_path)
    if not raw_table_path.is_file():
        raise SystemExit(f'refused: raw table.jsonl is missing: {raw_table_path}')
    if not isinstance(folds_number, int) or isinstance(folds_number, bool) or folds_number < 2:
        raise SystemExit('refused: folds_number must be an integer >= 2')
    if not isinstance(folds_seed, int) or isinstance(folds_seed, bool) or folds_seed < 0:
        raise SystemExit('refused: folds_seed must be a non-negative integer')

    # Pass 1: stream document sentence counts (O(|docs|))
    sizes: Counter[str] = Counter()
    row_count = 0
    with raw_table_path.open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row.get('doc')
            if not isinstance(doc, str) or not doc.strip():
                raise SystemExit(f'refused: raw table line {line_no} missing doc')
            sizes[doc] += 1
            row_count += 1
    if row_count == 0:
        raise SystemExit('refused: raw table.jsonl is empty')

    folds = cl.make_folds(sizes, number=folds_number, seed=folds_seed)
    fold_of_doc = {doc: k for k, fold in enumerate(folds) for doc in fold}

    # Pass 2: stream adapted rows atomically to out_table_path
    out_table_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part_path = out_table_path.with_name(out_table_path.name + '.part')
    with raw_table_path.open('r', encoding='utf-8') as src, part_path.open('w', encoding='utf-8') as dst:
        for line_no, raw in enumerate(src, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            for req in ('doc', 'section', 'sentence', 'area', 'role', 'marks'):
                if req not in row:
                    raise SystemExit(f'refused: raw table line {line_no} missing {req}')
            adapted = {
                'doc': row['doc'],
                'section': row['section'],
                'sentence': row['sentence'],
                'area': row['area'],
                'use': 'main',
                'counts': True,
                'top_up': [],
                'fold': fold_of_doc[row['doc']],
                'role': row['role'],
                'marks': row['marks'],
            }
            dst.write(json.dumps(adapted, ensure_ascii=False, allow_nan=False) + '\n')
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(part_path, out_table_path)

    return {
        'table_compat_sha256': mtm._sha256_file(out_table_path),
        'folds': len(folds),
        'folds_seed': folds_seed,
        'rows': row_count,
        'fold_of_doc': fold_of_doc,
    }


def verify_mv64_inputs(
    mv64_dir: Path = MV64_DIR,
    model_dir: Path = MODERNBERT_DIR,
    *,
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Strictly verify all 5 MV-64 private inputs and all 5 ModernBERT-base weights; fail closed."""
    mv64_dir = Path(mv64_dir)
    model_dir = Path(model_dir)
    if not mv64_dir.is_dir():
        raise SystemExit(f'refused: MV-64 directory is missing: {mv64_dir}')
    if not model_dir.is_dir():
        raise SystemExit(f'refused: model directory is missing: {model_dir}')

    actual_mv64: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for rel, want in expected_mv64_sha256.items():
        fpath = mv64_dir / rel
        if not fpath.is_file():
            raise SystemExit(f'refused: MV-64 input file is missing: {rel}')
        got = mtm._sha256_file(fpath)
        if got != want:
            raise SystemExit(f'refused: MV-64 sha256 mismatch for {rel}: got {got}, expected {want}')
        actual_mv64[rel] = got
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

    mv64_freeze = mtm._load_json(paths['freeze.json'], 'mv64 freeze.json')
    scheme = mtm._load_json(paths['scheme.json'], 'mv64 scheme.json')
    report = mtm._load_json(paths['run/report.json'], 'mv64 report.json')

    pinned = mv64_freeze.get('sha256', {})
    if pinned.get('scheme.json') != actual_mv64['scheme.json']:
        raise SystemExit('refused: scheme.json sha256 does not match mv64 freeze.json')
    if pinned.get('sections.jsonl') != actual_mv64['sections.jsonl']:
        raise SystemExit('refused: sections.jsonl sha256 does not match mv64 freeze.json')

    report_compat = build_report_compat(report, actual_mv64['run/table.jsonl'])
    roles, marks = mtm.check_report(report_compat)

    scheme_roles = [r['name'] for r in scheme.get('roles', [])]
    scheme_marks = [m['name'] for m in scheme.get('marks', [])]
    if [*scheme_roles, 'other'] != roles or scheme_marks != marks:
        raise SystemExit('refused: mv64 scheme.json role/mark names do not match run/report.json')

    folds_gate = mv64_freeze.get('gates', {}).get('folds', {})
    folds_number = folds_gate.get('number')
    folds_seed = folds_gate.get('seed')
    if not isinstance(folds_number, int) or isinstance(folds_number, bool) or folds_number < 2:
        raise SystemExit('refused: mv64 freeze.json gates.folds.number is missing or malformed')
    if not isinstance(folds_seed, int) or isinstance(folds_seed, bool) or folds_seed < 0:
        raise SystemExit('refused: mv64 freeze.json gates.folds.seed is missing or malformed')

    return {
        'paths': paths,
        'mv64_sha256': actual_mv64,
        'model_sha256': actual_model,
        'mv64_freeze': mv64_freeze,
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
    """Build explicit zero-hidden-default MV-58 config.json validated by move_tagger_multi.check_config."""
    skipped = list(skip_marks or [])
    skipped_set = set(skipped)
    active = ['role', *(m for m in report_marks if m not in skipped_set)]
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


def _collect_forbidden_tokens(sections_path: Path, docs: set[str], section_ids: set[str]) -> set[str]:
    """Build privacy-guard token set of all private doc IDs, doc slugs, section IDs, and long headings."""
    forbidden: set[str] = set(docs) | set(section_ids)
    for doc in docs:
        parts = Path(doc).parts
        if len(parts) >= 2 and len(parts[1]) >= 4:
            forbidden.add(parts[1])
    with Path(sections_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            sec = json.loads(raw)
            heading = sec.get('heading')
            if isinstance(heading, str) and len(heading.strip()) >= 12:
                forbidden.add(heading.strip())
    return forbidden


def _summarize_table(
    table_compat_path: Path,
    roles: list[str],
    marks: list[str],
    n_folds: int,
) -> tuple[dict, dict, dict, set[str], set[str]]:
    """Stream table_compat.jsonl once to compute fold/area counts and per-head label counts."""
    fold_docs: dict[int, set[str]] = {f: set() for f in range(n_folds)}
    fold_areas: dict[int, set[str]] = {f: set() for f in range(n_folds)}
    fold_sents: Counter[int] = Counter()
    all_docs: set[str] = set()
    all_sections: set[str] = set()

    role_counts = {
        r: {'agreed_main': 0, 'reader_a_main': 0, 'reader_b_main': 0, 'soft_mass_main': 0.0}
        for r in roles
    }
    mark_counts = {
        m: {
            'agreed_yes': 0,
            'agreed_no': 0,
            'agreed_total': 0,
            'train_targets': 0,
            'soft_yes_mass': 0.0,
            'agreed_yes_by_fold': [0] * n_folds,
        }
        for m in marks
    }

    with Path(table_compat_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row['doc']
            all_docs.add(doc)
            all_sections.add(row['section'])
            if row['use'] != 'main' or not row['counts']:
                continue
            fold = row['fold']
            fold_docs[fold].add(doc)
            fold_areas[fold].add(row['area'])
            fold_sents[fold] += 1

            rcell = row['role']
            if rcell['A'] is not None:
                role_counts[rcell['A']]['reader_a_main'] += 1
            if rcell['B'] is not None:
                role_counts[rcell['B']]['reader_b_main'] += 1
            if rcell['A'] == rcell['B'] and rcell['A'] is not None:
                role_counts[rcell['A']]['agreed_main'] += 1
            if rcell['soft'] is not None:
                for k, v in rcell['soft'].items():
                    role_counts[k]['soft_mass_main'] += float(v)

            for m in marks:
                mcell = row['marks'][m]
                if mcell['A'] == mcell['B'] and mcell['A'] in ('yes', 'no'):
                    mark_counts[m]['agreed_total'] += 1
                    if mcell['A'] == 'yes':
                        mark_counts[m]['agreed_yes'] += 1
                        mark_counts[m]['agreed_yes_by_fold'][fold] += 1
                    else:
                        mark_counts[m]['agreed_no'] += 1
                if mcell['soft'] is not None:
                    mark_counts[m]['train_targets'] += 1
                    mark_counts[m]['soft_yes_mass'] += float(mcell['soft'])

    for stats in role_counts.values():
        stats['soft_mass_main'] = round(stats['soft_mass_main'], 4)
    for stats in mark_counts.values():
        stats['soft_yes_mass'] = round(stats['soft_yes_mass'], 4)

    fold_summary = {
        str(f): {
            'documents': len(fold_docs[f]),
            'eval_sentences': fold_sents[f],
            'areas': len(fold_areas[f]),
            'area_names': sorted(fold_areas[f]),
        }
        for f in range(n_folds)
    }
    return fold_summary, role_counts, mark_counts, all_docs, all_sections


def _summarize_mv64_report(report: dict) -> dict:
    """Summarize MV-64 audited reader agreement metrics (strictly aggregate counts/kappas)."""
    roles_below = [
        {'name': r['name'], 'kappa': round(float(r['kappa']), 4), 'both_yes': int(r['both_yes'])}
        for r in report.get('roles', [])
        if not r.get('holds_kappa')
    ]
    marks_below = [
        {'name': m['name'], 'kappa': round(float(m['kappa']), 4), 'both_yes': int(m['both_yes'])}
        for m in report.get('marks', [])
        if not m.get('holds_kappa')
    ]
    return {
        'overall_role_kappa': report.get('overall_role_kappa', {}).get('kappa'),
        'outside_mean_share': report.get('outside', {}).get('mean_share'),
        'roles_passing_kappa': report.get('roles_passing_kappa'),
        'marks_passing_kappa': report.get('marks_passing_kappa'),
        'roles_below_kappa_0_60': roles_below,
        'marks_below_kappa_0_60': marks_below,
        'adapter_note': (
            'Deterministic report_compat.json and table_compat.jsonl adapters written inside the '
            'private mv66-r313 folder allow move_tagger_multi.plan to run unmodified on all 10 '
            'heads (role + 9 marks, skip_marks=[]) without editing move_tagger_multi.py or any '
            'MV-64 artifact.'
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
            f'-n "embed-write MV-66 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m '
            f'-n "embed-write MV-66 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-66 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-66 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m '
            f'-n "embed-write MV-66 serve score" -- '
            f'{py_train} -m experiments.move_tagger_serve score '
            f'--bundle {out_str}/bundle-fold0 --sections {sec_str} '
            f'--out {out_str}/serve-preds-fold0.jsonl --device cuda'
        ),
    }


def _assert_no_private_leak(obj: dict, forbidden_tokens: set[str], label: str) -> None:
    """Fail closed if any private document ID, slug, section ID, or heading appears in output."""
    blob = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    for tok in sorted(forbidden_tokens):
        if tok and tok in blob:
            raise SystemExit(f'refused: privacy guard detected forbidden private token in {label}')


def freeze(
    mv64_dir: Path = MV64_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    *,
    model_dir: Path = MODERNBERT_DIR,
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-66 Step 1 freeze (0 fits, 0 model requests, 0.00 USD) and write freeze + preregistration."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists() or (out / 'plan.json').exists():
        raise SystemExit('refused: freeze.json or plan.json already exists')

    verified = verify_mv64_inputs(
        mv64_dir=mv64_dir,
        model_dir=model_dir,
        expected_mv64_sha256=expected_mv64_sha256,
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
    table_compat_info = build_table_compat(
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

    fold_summary, role_counts, mark_counts, all_docs, all_sections = _summarize_table(
        table_compat_path,
        roles,
        marks,
        n_folds,
    )
    forbidden = _collect_forbidden_tokens(verified['paths']['sections.jsonl'], all_docs, all_sections)
    mv64_summary = _summarize_mv64_report(verified['report'])

    active_heads = list(plan_snapshot['active_heads'])
    skip_marks = list(plan_snapshot['skip_marks'])
    counts = {
        'documents': plan_snapshot['counts']['documents'],
        'areas': verified['mv64_freeze'].get('population', {}).get('main', {}).get('areas'),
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
            'selected 1e-4 from MV-47 audited grid [1e-4, 2e-4, 3e-4] where 1e-4 won all 5/5 folds.'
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
        'version': 'v2',
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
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
        'mv64_rehearsal_status': mv64_summary,
        'planned_fits': planned_fits,
        'training_settings': training_settings,
        'step2_commands': step2,
        'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
        'plan_targets_sha256': plan_snapshot['targets_sha256'],
        'artifacts_sha256': artifacts_sha256,
        'mv64_inputs_sha256': verified['mv64_sha256'],
        'model_files_sha256': verified['model_sha256'],
        'code_sha256': code_sha256,
    }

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
            'decision': 'D-112',
            'version': 'v2',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                'multi-head ModernBERT-base rehearsal on MV-64 audited table.jsonl (10 active heads: '
                'role + 9 D-112 v2 marks; stall epoch_share=0.5, judge_ep=12 of 24). NOT MV-46 '
                'operator-edited scheme and decides nothing for MV-33, MV-43, MV-44, or MV-46. '
                'Zero fits run, zero model requests sent.'
            ),
            'disclaimer': DISCLAIMER,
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
            'mv64_rehearsal_status': mv64_summary,
            'planned_fits': planned_fits,
            'training_settings': training_settings,
            'plan_token_ids_sha256': plan_snapshot['token_ids_sha256'],
            'plan_targets_sha256': plan_snapshot['targets_sha256'],
            'freeze_sha256': freeze_sha256,
            'plan_sha256': plan_summary['plan_sha256'],
            'artifacts_sha256': artifacts_sha256,
            'mv64_inputs_sha256': verified['mv64_sha256'],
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
        'active_heads': active_heads,
        'skip_marks': skip_marks,
        'arms': list(cfg['arms']),
        'folds': n_folds,
        'counts': counts,
        'planned_fits': planned_fits,
        'plan_sha256': plan_summary['plan_sha256'],
        'freeze_sha256': freeze_sha256,
        'record_sha256': record_sha256,
        'artifacts_sha256': artifacts_sha256,
    }
    _assert_no_private_leak(summary, forbidden, 'stdout summary')
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-66 Step 1: D-112 v2 multi-head ModernBERT-base rehearsal freeze (zero fits).'
    )
    sub = parser.add_subparsers(dest='stage', required=True)
    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv64-dir', type=Path, default=MV64_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_DIR)
    p_freeze.add_argument('--out', type=Path, default=OUT)
    p_freeze.add_argument('--record', type=Path, default=RECORD)
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        res = freeze(
            mv64_dir=args.mv64_dir,
            out=args.out,
            record_path=args.record,
            model_dir=args.model_dir,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
