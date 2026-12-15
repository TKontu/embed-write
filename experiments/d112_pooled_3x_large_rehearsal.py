"""MV-76 Step 1: review-gated freeze of D-112 3x pooled ModernBERT-large (395M) multi-head rehearsal.

Tests whether scaling the shared encoder backbone from ``ModernBERT-base`` (149M, MV-75) to
already-cached local ``answerdotai/ModernBERT-large`` (395M, revision
``45bb4654a4d5aaff24dd11d4781fa46d39bf8c13``, Apache-2.0, identical tokenizer to base) on the exact
same 3x pooled D-112 dataset (MV-64 + MV-67 + MV-73 rolled-up: 24 non-MV-33 discovery docs, 7 areas,
160 unique sections, 182 units, 3,633 zero-overlap sentences, verbatim 24/24 MV-74/MV-75 document
folds, 0 MV-33 overlap, 0 test-half overlap, 26 MV-64 ``refute_or_reject`` roles masked while
preserving all 9 shared marks) under MV-69/MV-74/MV-75's balanced-loss recipe (10 active heads,
``skip_marks = []``, ``role = 1.0``, each of 9 marks ``= 1/9``, sum ``2.0``,
``arms = ["shared", "only:role"]``, ``epochs = 24``, ``warmup_share = 0.1``,
``sections_per_update = 1``, ``stall[h].epoch_share = 0.5`` -> ``judge_ep = 12``,
``threshold = 0.95``) with MV-52's winning ``ModernBERT-large`` learning rate (``lr = 5e-5``,
chosen in 4/5 MV-52 folds where ``1e-4`` stalled) and ``max_replacements = 3`` (3 base seeds
``76001..76003`` + 3 replacement seeds ``76004..76006``, closing MV-52's short-fold failure mode)
lifts held-out role and mark kappas.

Strictly LLM-built provisional rehearsal (D-110, D-112, D-034) — NOT MV-46's final operator-edited
scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or
MV-46. Step 1 runs ZERO GPU fits and sends ZERO model requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_pooled_3x_large_rehearsal freeze --out /work/embed-write/output/moves/mv76-r313
    python -m experiments.d112_pooled_3x_large_rehearsal compare --out /work/embed-write/output/moves/mv76-r313

Reuses verified helpers from ``experiments.d112_pooled_3x_rehearsal``,
``experiments.d112_pooled_scaling_rehearsal``, ``experiments.d112_v3_multihead_rehearsal``,
``experiments.d112_v2_balanced_loss_rehearsal``, and ``experiments.d112_v2_multihead_rehearsal``
without modifying any of them, and delegates tokenization/plan to unmodified
``experiments.move_tagger_multi.plan``.
Memory: O(3,633) sentences (streams ``table.jsonl`` / ``table_rolled_up.jsonl`` and ``sections.jsonl``).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_inventory as mi
from experiments import preregistration

ROW = 'MV-76'
GATE = 'd112_pooled_3x_large_rehearsal'
MV64_DIR = d112p3.MV64_DIR
MV67_DIR = d112p3.MV67_DIR
MV73_DIR = d112p3.MV73_DIR
MV68_DIR = d112p3.MV68_DIR
MV69_DIR = d112p3.MV69_DIR
MV74_DIR = d112p3.MV74_DIR
MV75_DIR = d112p3.OUT
MV33_DIR = d112p3.MV33_DIR
OUT = Path('/work/embed-write/output/moves/mv76-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODERNBERT_LARGE_REVISION = '45bb4654a4d5aaff24dd11d4781fa46d39bf8c13'
MODERNBERT_LARGE_DIR = Path('/work/embed-write-train/ModernBERT-large') / MODERNBERT_LARGE_REVISION
MODERNBERT_LARGE_SHA256 = {
    'config.json': '55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca',
    'model.safetensors': '44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f',
    'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
    'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
    'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
}

MV64_SHA256 = d112p3.MV64_SHA256
MV67_SHA256 = d112p3.MV67_SHA256
MV73_SHA256 = d112p3.MV73_SHA256
MV74_TABLE_COMPAT_SHA256 = d112p3.MV74_TABLE_COMPAT_SHA256

D112_V3_ROLES = d112p3.D112_V3_ROLES
D112_V3_MARKS = d112p3.D112_V3_MARKS
DROPPED_V2_ROLE = d112p3.DROPPED_V2_ROLE

ROLE_LOSS_WEIGHT = d112p3.ROLE_LOSS_WEIGHT
TOTAL_MARK_LOSS_WEIGHT = d112p3.TOTAL_MARK_LOSS_WEIGHT
BALANCED_LOSS_WEIGHTS: dict[str, float] = dict(d112p3.BALANCED_LOSS_WEIGHTS)

MV52_LARGE_LR_GRID = [2e-5, 5e-5, 1e-4]
SELECTED_LR = 5e-5
EPOCHS = 24
WARMUP_SHARE = 0.1
EXTRA_FOLDS_SEED = d112p3.EXTRA_FOLDS_SEED  # 74000: verbatim 24/24 fold parity with MV-74 & MV-75
BASE_SEEDS = [76001, 76002, 76003]
REPLACEMENT_SEEDS = [76004, 76005, 76006]
BOOTSTRAP_SEED = 76100
SUBSET_BOOTSTRAP_SEEDS = {
    'mv67_subset': 76100,
    'mv64_subset': 76200,
    'mv73_subset': 76300,
    'pooled_3x': 76100,
}
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))
EXPECTED_EXCLUSION_KEYS = ('mv33_docs_overlap', 'test_half_docs_overlap')

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-76 Step 1 must pass independent strong-model D-034 review and merge to main.'
    ),
}

_ALL_HEADS = ['shared__role', 'only:role__role', *(f'shared__{m}' for m in D112_V3_MARKS)]

STEP2_COMPARISON_RULES = {
    'paired_bootstrap_draws': 2000,
    'bootstrap_seed': BOOTSTRAP_SEED,
    'subset_bootstrap_seeds': dict(SUBSET_BOOTSTRAP_SEEDS),
    'resampling_unit': 'document',
    'comparisons': [
        {
            'name': 'pooled_3x_vs_mv75',
            'description': 'MV-76 (ModernBERT-large) minus MV-75 (ModernBERT-base) paired document-level bootstrap on full pooled 3x (24 docs / 3,633 sents, identical 24/24 folds; optional --mv75-dir).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv67_subset_vs_mv75',
            'description': 'MV-76 minus MV-75 paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical folds; optional --mv75-dir).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv64_subset_vs_mv75',
            'description': 'MV-76 minus MV-75 paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents, identical folds; optional --mv75-dir).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv73_subset_vs_mv75',
            'description': 'MV-76 minus MV-75 paired document-level bootstrap on MV-73 rolled-up subset (13 docs / 1,201 sents, identical folds; optional --mv75-dir).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv67_subset_vs_mv69',
            'description': 'MV-76 minus MV-69 paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical MV-67 folds).',
            'baseline_row': 'MV-69',
            'baseline_dir': str(MV69_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv64_subset_vs_mv68',
            'description': 'MV-76 minus MV-68 paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents; 26 refute_or_reject rows masked for role, all 9 marks evaluated on full agreed intersection).',
            'baseline_row': 'MV-68',
            'baseline_dir': str(MV68_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': False,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv73_subset',
            'description': 'MV-76 standalone document-level bootstrap on MV-73 rolled-up subset (13 docs / 1,201 sents, MV-67/MV-74/MV-75 folds).',
            'baseline_row': None,
            'baseline_dir': None,
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
            'requires_identical_folds': False,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv67_subset_vs_mv74',
            'description': 'MV-76 (3x large) minus MV-74 (2x base) paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical 24/24 folds; optional --mv74-dir).',
            'baseline_row': 'MV-74',
            'baseline_dir': str(MV74_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv64_subset_vs_mv74',
            'description': 'MV-76 (3x large) minus MV-74 (2x base) paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents, identical 24/24 folds; optional --mv74-dir).',
            'baseline_row': 'MV-74',
            'baseline_dir': str(MV74_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
    ],
}

DISCLAIMER = (
    'Strictly LLM-built/provisional 3x pooled ModernBERT-large (395M) rehearsal on D-023-audited '
    'MV-64 + MV-67 + MV-73 rolled-up (D-110, D-112). NOT MV-46 operator-edited scheme; carries '
    'zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)


def _check_pinned_exclusions(
    label: str,
    frz: dict,
    expected_keys: tuple[str, ...] = EXPECTED_EXCLUSION_KEYS,
) -> None:
    """Fail closed if any required exclusion key is missing or non-zero in freeze.json."""
    slice_obj = frz.get('slice')
    excl = slice_obj.get('exclusions') if isinstance(slice_obj, dict) else None
    if not isinstance(excl, dict):
        raise SystemExit(f'refused: {label} freeze.json missing slice.exclusions dict')
    for key in expected_keys:
        if key not in excl:
            raise SystemExit(f'refused: {label} freeze.json missing required exclusion key {key!r}')
        if excl[key] != 0:
            raise SystemExit(f'refused: {label} freeze.json reports non-zero {key} ({excl[key]})')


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
    verified = d112p3.verify_inputs(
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
    for label, frz in (
        ('MV-64', verified['mv64']['mv64_freeze']),
        ('MV-67', verified['mv67']['mv67_freeze']),
        ('MV-73', verified['mv73']['mv73_freeze']),
    ):
        _check_pinned_exclusions(label, frz)
    return verified


def build_config(
    report_marks: list[str],
    *,
    skip_marks: list[str] | None = None,
    encoder_cfg: dict | None = None,
    model_dir: Path = MODERNBERT_LARGE_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_LARGE_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json for ModernBERT-large (lr=5e-5, max_replacements=3)."""
    cfg = d112p.build_config(
        report_marks,
        skip_marks=skip_marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=model_files_sha256,
    )
    cfg['training']['learning_rate'] = SELECTED_LR
    cfg['training']['epochs'] = EPOCHS
    cfg['training']['warmup_share'] = WARMUP_SHARE
    cfg['training']['sections_per_update'] = 1
    cfg['training']['seeds'] = list(BASE_SEEDS)
    cfg['training']['replacement_seeds'] = list(REPLACEMENT_SEEDS)
    cfg['stall'] = {h: dict(STALL_RULE) for h in cfg['heads']['active']}
    cfg['evaluation']['bootstrap_seed'] = BOOTSTRAP_SEED
    mtm.check_config(cfg, report_marks)
    return cfg


def _summarize_pooled_3x_by_source(
    table_compat_path: Path,
    slice_map_path: Path,
    roles: list[str],
    marks: list[str],
    n_folds: int,
    mv67_docs: set[str],
    mv73_docs: set[str],
) -> tuple[dict, dict]:
    """Compute per-fold source breakdown (unique sections keyed by (doc, sec)) and per-head counts."""
    slice_entries = mtm._load_json(slice_map_path, 'slice_map.json')['entries']
    fold_src_docs = {f: {'mv67': set(), 'mv73': set(), 'mv64_only': set()} for f in range(n_folds)}
    fold_src_sents = {f: {'mv67': 0, 'mv64': 0, 'mv73': 0} for f in range(n_folds)}
    fold_src_secs: dict[int, set[tuple[str, str]]] = {f: set() for f in range(n_folds)}

    role_agreed = {r: {'pooled': 0, 'mv67': 0, 'mv64': 0, 'mv73': 0} for r in roles}
    mark_agreed_yes = {m: {'pooled': 0, 'mv67': 0, 'mv64': 0, 'mv73': 0} for m in marks}
    head_agreed_total = {h: {'pooled': 0, 'mv67': 0, 'mv64': 0, 'mv73': 0} for h in ['role', *marks]}

    with Path(table_compat_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            if row['use'] != 'main' or not row['counts']:
                continue
            doc, sec, sent, fold = row['doc'], row['section'], row['sentence'], row['fold']
            src = slice_entries[f'{doc}\t{sec}\t{sent}']
            fold_src_secs[fold].add((doc, sec))
            fold_src_sents[fold][src] += 1
            if doc in mv67_docs:
                fold_src_docs[fold]['mv67'].add(doc)
            else:
                fold_src_docs[fold]['mv64_only'].add(doc)
            if doc in mv73_docs:
                fold_src_docs[fold]['mv73'].add(doc)

            rc = row['role']
            if rc['A'] == rc['B'] and rc['A'] is not None:
                role_agreed[rc['A']]['pooled'] += 1
                role_agreed[rc['A']][src] += 1
                head_agreed_total['role']['pooled'] += 1
                head_agreed_total['role'][src] += 1

            for m in marks:
                mc = row['marks'][m]
                if mc['A'] == mc['B'] and mc['A'] in ('yes', 'no'):
                    head_agreed_total[m]['pooled'] += 1
                    head_agreed_total[m][src] += 1
                    if mc['A'] == 'yes':
                        mark_agreed_yes[m]['pooled'] += 1
                        mark_agreed_yes[m][src] += 1

    fold_breakdown = {
        str(f): {
            'sections': len(fold_src_secs[f]),
            'mv67_documents': len(fold_src_docs[f]['mv67']),
            'mv73_documents': len(fold_src_docs[f]['mv73']),
            'mv64_only_documents': len(fold_src_docs[f]['mv64_only']),
            'mv67_sentences': fold_src_sents[f]['mv67'],
            'mv64_sentences': fold_src_sents[f]['mv64'],
            'mv73_sentences': fold_src_sents[f]['mv73'],
        }
        for f in range(n_folds)
    }
    per_head_source = {
        'head_agreed_total': head_agreed_total,
        'role_agreed_by_class': role_agreed,
        'mark_agreed_yes': mark_agreed_yes,
    }
    return fold_breakdown, per_head_source


def _step2_commands(out: Path, sections_path: Path, n_folds: int) -> dict:
    """Build exact MV-76 Step 2 RTX 3090 fit, predict, read, compare, and move_tagger_serve commands."""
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
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 360m '
            f'-n "embed-write MV-76 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 25m '
            f'-n "embed-write MV-76 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-76 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'compare_subsets': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-76 compare subsets" -- '
            f'{py_gate} -m experiments.d112_pooled_3x_large_rehearsal compare '
            f'--out {out_str} --mv69-dir {MV69_DIR} --mv68-dir {MV68_DIR} '
            f'--mv74-dir {MV74_DIR} --mv75-dir {MV75_DIR} '
            f'--write {out_str}/subset_compare.json'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-76 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 10m '
            f'-n "embed-write MV-76 serve score" -- '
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
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-76 Step 1 freeze (0 fits, 0 model requests, $0.00 USD) and write freeze + preregistration."""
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

    report_compat = {
        'adapter': 'mv76_pooled_3x_large_mv67_mv64_mv73_to_move_tagger_multi_report_compat_v1',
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
    fold_breakdown, per_head_source = _summarize_pooled_3x_by_source(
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
        'mv52_large_lr_grid': list(MV52_LARGE_LR_GRID),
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
        'version': 'pooled-3x-large-v2-v3-v4rollup',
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
            'version': 'pooled-3x-large-v2-v3-v4rollup',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                '3x pooled ModernBERT-large (395M, lr=5e-5, max_replacements=3) multi-head rehearsal '
                '(MV-64 + MV-67 + MV-73 rolled-up, 3,633 sentences; 10 active heads: role [8 D-112 v3 '
                'roles + other] weight 1.0, each of 9 marks weight 1/9, sum 2.0; 26 MV-64 '
                'refute_or_reject rows masked for role while preserving all 9 marks; 24/24 MV-74/MV-75 '
                'folds preserved verbatim). NOT MV-46 operator-edited scheme and decides nothing for '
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


def _compare_pooled_all(
    *,
    subset_name: str,
    pooled_plan: mtm.Plan,
    pooled_npz,
    base_plan: mtm.Plan,
    base_npz,
    slice_entries: dict[str, str],
    require_identical_folds: bool,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Paired document-level bootstrap comparison on the full pooled 3x dataset (MV-76 minus MV-75)."""
    pooled_idx_map = d112p._plan_key_to_index(pooled_plan)
    base_idx_map = d112p._plan_key_to_index(base_plan)

    all_keys: list[tuple[str, str, int]] = []
    for k_str in slice_entries:
        doc, sec, sent_s = k_str.split('\t')
        all_keys.append((doc, sec, int(sent_s)))
    if not all_keys:
        raise SystemExit('refused: slice_map has no entries for pooled_3x')

    aligned_pairs: list[tuple[str, int, int]] = []
    subset_docs: set[str] = set()
    folds_identical = True
    for key in all_keys:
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

    head_specs: list[tuple[str, str]] = [
        ('shared', 'role'),
        ('only:role', 'role'),
        *(('shared', m) for m in pooled_plan.marks),
    ]
    metrics_out: dict[str, dict] = {}
    for offset, (arm, head) in enumerate(head_specs):
        arr_key = f'{arm}__{head}'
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
            return {
                'pooled': kp,
                'baseline': kb,
                'delta': kp - kb,
            }

        boot = mtm._bootstrap_ci(eval_docs, bootstrap_draws, bootstrap_seed + offset, _metric_fn)
        metrics_out[arr_key] = {
            'pooled': boot['pooled'],
            'baseline': boot['baseline'],
            'delta': boot['delta'],
        }

    return {
        'slice': 'pooled_3x',
        'documents': len(subset_docs),
        'aligned_eval_sentences': len(aligned_pairs),
        'folds_identical': folds_identical,
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_seed': bootstrap_seed,
        'metrics': metrics_out,
    }


def compare_subsets(
    *,
    pooled_dir: Path = OUT,
    mv69_dir: Path = MV69_DIR,
    mv68_dir: Path = MV68_DIR,
    mv74_dir: Path | None = None,
    mv75_dir: Path | None = None,
    bootstrap_draws: int = 2000,
    out_path: Path | None = None,
) -> dict:
    """Compare MV-76 predictions against MV-75 (pooled 3x + subsets), MV-74, MV-69, MV-68, and standalone MV-73."""
    pooled_dir = Path(pooled_dir)
    mv69_dir = Path(mv69_dir)
    mv68_dir = Path(mv68_dir)
    mv74_path = Path(mv74_dir) if mv74_dir is not None else None
    mv75_path = Path(mv75_dir) if mv75_dir is not None else None

    pooled_plan, pooled_plan_sha = mtm._planned(pooled_dir)
    mv69_plan, mv69_plan_sha = mtm._planned(mv69_dir)
    mv68_plan, mv68_plan_sha = mtm._planned(mv68_dir)

    slice_map = mtm._load_json(pooled_dir / 'slice_map.json', 'slice_map.json')
    slice_entries = slice_map.get('entries')
    if not isinstance(slice_entries, dict) or not slice_entries:
        raise SystemExit('refused: slice_map.json is missing or empty')

    pred_sha = {
        'mv76': d112p3._verify_predictions_metadata(pooled_dir, 'mv76', pooled_plan_sha),
        'mv69': d112p3._verify_predictions_metadata(mv69_dir, 'mv69', mv69_plan_sha),
        'mv68': d112p3._verify_predictions_metadata(mv68_dir, 'mv68', mv68_plan_sha),
    }
    plan_sha = {
        'mv76': pooled_plan_sha,
        'mv69': mv69_plan_sha,
        'mv68': mv68_plan_sha,
    }

    mv74_plan = None
    if mv74_path is not None:
        mv74_plan, mv74_plan_sha = mtm._planned(mv74_path)
        plan_sha['mv74'] = mv74_plan_sha
        pred_sha['mv74'] = d112p3._verify_predictions_metadata(mv74_path, 'mv74', mv74_plan_sha)

    mv75_plan = None
    if mv75_path is not None:
        mv75_plan, mv75_plan_sha = mtm._planned(mv75_path)
        plan_sha['mv75'] = mv75_plan_sha
        pred_sha['mv75'] = d112p3._verify_predictions_metadata(mv75_path, 'mv75', mv75_plan_sha)

    comparisons: dict[str, dict] = {}
    with (
        np.load(pooled_dir / 'predictions.npz') as npz_pooled,
        np.load(mv69_dir / 'predictions.npz') as npz_mv69,
        np.load(mv68_dir / 'predictions.npz') as npz_mv68,
    ):
        comparisons['mv67_subset_vs_mv69'] = d112p._compare_one_subset(
            subset_name='mv67_subset_vs_mv69',
            target_slice='mv67',
            pooled_plan=pooled_plan,
            pooled_npz=npz_pooled,
            base_plan=mv69_plan,
            base_npz=npz_mv69,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
        )
        comparisons['mv64_subset_vs_mv68'] = d112p._compare_one_subset(
            subset_name='mv64_subset_vs_mv68',
            target_slice='mv64',
            pooled_plan=pooled_plan,
            pooled_npz=npz_pooled,
            base_plan=mv68_plan,
            base_npz=npz_mv68,
            slice_entries=slice_entries,
            require_identical_folds=False,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
        )
        comparisons['mv73_subset'] = d112p3._evaluate_standalone_subset(
            subset_name='mv73_subset',
            target_slice='mv73',
            pooled_plan=pooled_plan,
            pooled_npz=npz_pooled,
            slice_entries=slice_entries,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
        )
        if mv74_path is not None and mv74_plan is not None:
            with np.load(mv74_path / 'predictions.npz') as npz_mv74:
                comparisons['mv67_subset_vs_mv74'] = d112p._compare_one_subset(
                    subset_name='mv67_subset_vs_mv74',
                    target_slice='mv67',
                    pooled_plan=pooled_plan,
                    pooled_npz=npz_pooled,
                    base_plan=mv74_plan,
                    base_npz=npz_mv74,
                    slice_entries=slice_entries,
                    require_identical_folds=True,
                    bootstrap_draws=bootstrap_draws,
                    bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
                )
                comparisons['mv64_subset_vs_mv74'] = d112p._compare_one_subset(
                    subset_name='mv64_subset_vs_mv74',
                    target_slice='mv64',
                    pooled_plan=pooled_plan,
                    pooled_npz=npz_pooled,
                    base_plan=mv74_plan,
                    base_npz=npz_mv74,
                    slice_entries=slice_entries,
                    require_identical_folds=True,
                    bootstrap_draws=bootstrap_draws,
                    bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
                )
        if mv75_path is not None and mv75_plan is not None:
            with np.load(mv75_path / 'predictions.npz') as npz_mv75:
                comparisons['pooled_3x_vs_mv75'] = _compare_pooled_all(
                    subset_name='pooled_3x_vs_mv75',
                    pooled_plan=pooled_plan,
                    pooled_npz=npz_pooled,
                    base_plan=mv75_plan,
                    base_npz=npz_mv75,
                    slice_entries=slice_entries,
                    require_identical_folds=True,
                    bootstrap_draws=bootstrap_draws,
                    bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
                )
                comparisons['mv67_subset_vs_mv75'] = d112p._compare_one_subset(
                    subset_name='mv67_subset_vs_mv75',
                    target_slice='mv67',
                    pooled_plan=pooled_plan,
                    pooled_npz=npz_pooled,
                    base_plan=mv75_plan,
                    base_npz=npz_mv75,
                    slice_entries=slice_entries,
                    require_identical_folds=True,
                    bootstrap_draws=bootstrap_draws,
                    bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
                )
                comparisons['mv64_subset_vs_mv75'] = d112p._compare_one_subset(
                    subset_name='mv64_subset_vs_mv75',
                    target_slice='mv64',
                    pooled_plan=pooled_plan,
                    pooled_npz=npz_pooled,
                    base_plan=mv75_plan,
                    base_npz=npz_mv75,
                    slice_entries=slice_entries,
                    require_identical_folds=True,
                    bootstrap_draws=bootstrap_draws,
                    bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
                )
                comparisons['mv73_subset_vs_mv75'] = d112p._compare_one_subset(
                    subset_name='mv73_subset_vs_mv75',
                    target_slice='mv73',
                    pooled_plan=pooled_plan,
                    pooled_npz=npz_pooled,
                    base_plan=mv75_plan,
                    base_npz=npz_mv75,
                    slice_entries=slice_entries,
                    require_identical_folds=True,
                    bootstrap_draws=bootstrap_draws,
                    bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
                )

    result = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'subset_bootstrap_seeds': dict(SUBSET_BOOTSTRAP_SEEDS),
        'plan_sha256': plan_sha,
        'predictions_sha256': pred_sha,
        'comparisons': comparisons,
    }

    all_docs = set(pooled_plan.fold_of_doc)
    all_secs = {s['section'] for s in pooled_plan.sections}
    forbidden = d112m._collect_forbidden_tokens(pooled_plan.files['sections'], all_docs, all_secs)
    d112m._assert_no_private_leak(result, forbidden, 'subset comparison')
    json.dumps(result, ensure_ascii=False, allow_nan=False)

    if out_path is not None:
        mtm._atomic_json(Path(out_path), result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-76: D-112 3x pooled ModernBERT-large (395M) multi-head rehearsal freeze & compare.'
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
    p_cmp.add_argument('--mv69-dir', type=Path, default=MV69_DIR)
    p_cmp.add_argument('--mv68-dir', type=Path, default=MV68_DIR)
    p_cmp.add_argument('--mv74-dir', type=Path, default=None)
    p_cmp.add_argument('--mv75-dir', type=Path, default=None)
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
        res = compare_subsets(
            pooled_dir=args.out,
            mv69_dir=args.mv69_dir,
            mv68_dir=args.mv68_dir,
            mv74_dir=args.mv74_dir,
            mv75_dir=args.mv75_dir,
            bootstrap_draws=args.bootstrap_draws,
            out_path=args.write,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
