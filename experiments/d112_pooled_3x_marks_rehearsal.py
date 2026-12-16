"""MV-77 Step 1: review-gated freeze of D-112 3x pooled ModernBERT-base heading + paragraph-mark rehearsal.

Tests the single controlled input toggle ``include_heading_and_para_marks = true`` (already
natively implemented in unmodified ``experiments/move_tagger_multi.py`` and
``experiments/move_tagger_serve.py``, left ``false`` in MV-61..76) on the exact same 3x pooled
D-112 dataset (MV-64 + MV-67 + MV-73 rolled-up: 24 non-MV-33 discovery docs, 7 areas, 160 unique
``(doc, sec)`` sections, 3,633 zero-overlap eval sentences, verbatim 24/24 MV-74/MV-75 document
folds, 0 MV-33 overlap, 0 test-half overlap, 26 MV-64 ``refute_or_reject`` roles masked while
preserving all 9 shared marks) under MV-75's exact ``ModernBERT-base`` (149M) balanced-loss recipe
(10 active heads, ``skip_marks = []``, ``role = 1.0``, each of 9 marks ``= 1/9``, sum ``2.0``,
``arms = ["shared", "only:role"]``, ``lr = 1e-4``, ``epochs = 24``, ``warmup_share = 0.1``,
``sections_per_update = 1``, ``weight_decay = 0.01``, ``dropout = 0.1``,
``stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 2}`` -> ``judge_ep = 12``,
fresh seeds ``77001..77003`` + replacement seeds ``77004..77005``, ``bootstrap_seed = 77100``).

Directly settles MV-53's open input question (``R = +0.0188 [+0.0062, +0.0310]``) on the D-112
multi-head encoder at zero serving cost. Strictly LLM-built provisional rehearsal (D-110, D-112,
D-034) — NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and
decides nothing for MV-33, MV-43, MV-44, or MV-46. Step 1 runs ZERO GPU fits and sends ZERO model
requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_pooled_3x_marks_rehearsal freeze --out /work/embed-write/output/moves/mv77-r313
    python -m experiments.d112_pooled_3x_marks_rehearsal compare --out /work/embed-write/output/moves/mv77-r313

Reuses verified helpers from ``experiments.d112_pooled_3x_large_rehearsal``,
``experiments.d112_pooled_3x_rehearsal``, ``experiments.d112_pooled_scaling_rehearsal``,
``experiments.d112_v3_multihead_rehearsal``, ``experiments.d112_v2_balanced_loss_rehearsal``, and
``experiments.d112_v2_multihead_rehearsal`` without modifying any of them, and delegates
tokenization/plan to unmodified ``experiments.move_tagger_multi.plan``.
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
from experiments import d112_pooled_3x_large_rehearsal as d112p3l
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW = 'MV-77'
GATE = 'd112_pooled_3x_marks_rehearsal'
MV64_DIR = d112p3.MV64_DIR
MV67_DIR = d112p3.MV67_DIR
MV73_DIR = d112p3.MV73_DIR
MV68_DIR = d112p3.MV68_DIR
MV69_DIR = d112p3.MV69_DIR
MV74_DIR = d112p3.MV74_DIR
MV75_DIR = d112p3.OUT
MV33_DIR = d112p3.MV33_DIR
OUT = Path('/work/embed-write/output/moves/mv77-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODERNBERT_BASE_REVISION = '8949b909ec900327062f0ebf497f51aef5e6f0c8'
MODERNBERT_BASE_DIR = d112p3.MODERNBERT_DIR
MODERNBERT_BASE_SHA256: dict[str, str] = dict(d112p3.MODERNBERT_SHA256)

MV64_SHA256 = d112p3.MV64_SHA256
MV67_SHA256 = d112p3.MV67_SHA256
MV73_SHA256 = d112p3.MV73_SHA256
MV74_TABLE_COMPAT_SHA256 = d112p3.MV74_TABLE_COMPAT_SHA256

# Pinned MV-75 (include_heading_and_para_marks = false) hashes for Step 1 parity & delta verification
MV75_PLAN_TOKEN_IDS_SHA256 = '79a1a659811c8c4f5b96d6caeabc9766e2b67857e271330f4f6780bd62e3b089'
MV75_PLAN_TARGETS_SHA256 = 'e495a0069c07ec7d6d16edc80f92f9d98af18e52acc9528e999578dcbb31754d'
MV75_DATA_ARTIFACTS_SHA256: dict[str, str] = {
    'sections_compat.jsonl': '770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
    'slice_map.json': 'd08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba',
}

D112_V3_ROLES = d112p3.D112_V3_ROLES
D112_V3_MARKS = d112p3.D112_V3_MARKS
DROPPED_V2_ROLE = d112p3.DROPPED_V2_ROLE

ROLE_LOSS_WEIGHT = d112p3.ROLE_LOSS_WEIGHT
TOTAL_MARK_LOSS_WEIGHT = d112p3.TOTAL_MARK_LOSS_WEIGHT
BALANCED_LOSS_WEIGHTS: dict[str, float] = dict(d112p3.BALANCED_LOSS_WEIGHTS)

MAX_TOKENS = 2048
INCLUDE_HEADING_AND_PARA_MARKS = True
SELECTED_LR = 1e-4
EPOCHS = 24
WARMUP_SHARE = 0.1
WEIGHT_DECAY = 0.01
DROPOUT = 0.1
EXTRA_FOLDS_SEED = d112p3.EXTRA_FOLDS_SEED  # 74000: verbatim 24/24 fold parity with MV-74 & MV-75
BASE_SEEDS = [77001, 77002, 77003]
REPLACEMENT_SEEDS = [77004, 77005]
BOOTSTRAP_SEED = 77100
SUBSET_BOOTSTRAP_SEEDS = {
    'mv67_subset': 77100,
    'mv64_subset': 77200,
    'mv73_subset': 77300,
    'pooled_3x': 77100,
}
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))
EXPECTED_EXCLUSION_KEYS = d112p3l.EXPECTED_EXCLUSION_KEYS

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-77 Step 1 must pass independent strong-model D-034 review and merge to main.'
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
            'description': 'MV-77 (include_heading_and_para_marks=true) minus MV-75 (include_heading_and_para_marks=false) paired document-level bootstrap on full pooled 3x (24 docs / 3,633 sents, identical 24/24 folds; optional --mv75-dir).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['pooled_3x'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv67_subset_vs_mv75',
            'description': 'MV-77 minus MV-75 paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical folds; optional --mv75-dir).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv64_subset_vs_mv75',
            'description': 'MV-77 minus MV-75 paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents, identical folds; optional --mv75-dir).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv73_subset_vs_mv75',
            'description': 'MV-77 minus MV-75 paired document-level bootstrap on MV-73 rolled-up subset (13 docs / 1,201 sents, identical folds; optional --mv75-dir).',
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv67_subset_vs_mv69',
            'description': 'MV-77 minus MV-69 paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical MV-67 folds).',
            'baseline_row': 'MV-69',
            'baseline_dir': str(MV69_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv64_subset_vs_mv68',
            'description': 'MV-77 minus MV-68 paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents; 26 refute_or_reject rows masked for role, all 9 marks evaluated on full agreed intersection).',
            'baseline_row': 'MV-68',
            'baseline_dir': str(MV68_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': False,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv73_subset',
            'description': 'MV-77 standalone document-level bootstrap on MV-73 rolled-up subset (13 docs / 1,201 sents, MV-67/MV-74/MV-75 folds).',
            'baseline_row': None,
            'baseline_dir': None,
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
            'requires_identical_folds': False,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv67_subset_vs_mv74',
            'description': 'MV-77 (3x base + heading/para marks) minus MV-74 (2x base) paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical 24/24 folds; optional --mv74-dir).',
            'baseline_row': 'MV-74',
            'baseline_dir': str(MV74_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': list(_ALL_HEADS),
        },
        {
            'name': 'mv64_subset_vs_mv74',
            'description': 'MV-77 (3x base + heading/para marks) minus MV-74 (2x base) paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents, identical 24/24 folds; optional --mv74-dir).',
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
    'Strictly LLM-built/provisional 3x pooled ModernBERT-base (149M) heading + paragraph-mark '
    'rehearsal on D-023-audited MV-64 + MV-67 + MV-73 rolled-up (D-110, D-112). NOT MV-46 '
    'operator-edited scheme; carries zero expert/operator judgment; decides nothing for MV-33, '
    'MV-43, MV-44, or MV-46.'
)

# Re-export MV-76's (doc, sec) per-fold helper and explicit exclusion check
_check_pinned_exclusions = d112p3l._check_pinned_exclusions
_summarize_pooled_3x_by_source = d112p3l._summarize_pooled_3x_by_source


def verify_inputs(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    mv73_dir: Path = MV73_DIR,
    model_dir: Path = MODERNBERT_BASE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_BASE_SHA256,
) -> dict:
    """Verify MV-64, MV-67, MV-73, MV-74 table_compat, ModernBERT-base, MV-33, and explicit exclusions."""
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
    model_dir: Path = MODERNBERT_BASE_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_BASE_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json for ModernBERT-base with heading + para marks."""
    cfg = d112p.build_config(
        report_marks,
        skip_marks=skip_marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=model_files_sha256,
    )
    cfg['input'] = {
        'max_tokens': MAX_TOKENS,
        'include_heading_and_para_marks': INCLUDE_HEADING_AND_PARA_MARKS,
    }
    cfg['training']['learning_rate'] = SELECTED_LR
    cfg['training']['epochs'] = EPOCHS
    cfg['training']['warmup_share'] = WARMUP_SHARE
    cfg['training']['sections_per_update'] = 1
    cfg['training']['weight_decay'] = WEIGHT_DECAY
    cfg['training']['dropout'] = DROPOUT
    cfg['training']['seeds'] = list(BASE_SEEDS)
    cfg['training']['replacement_seeds'] = list(REPLACEMENT_SEEDS)
    cfg['stall'] = {h: dict(STALL_RULE) for h in cfg['heads']['active']}
    cfg['evaluation']['bootstrap_seed'] = BOOTSTRAP_SEED
    mtm.check_config(cfg, report_marks)
    return cfg


def _summarize_heading_and_para_coverage(
    sections_compat_path: Path,
    plan_snapshot: dict,
    *,
    artifacts_sha256: dict[str, str],
    expected_mv75_token_ids_sha256: str | None = MV75_PLAN_TOKEN_IDS_SHA256,
    expected_mv75_targets_sha256: str | None = MV75_PLAN_TARGETS_SHA256,
    expected_mv75_artifacts_sha256: dict[str, str] | None = MV75_DATA_ARTIFACTS_SHA256,
) -> dict:
    """Compute aggregate heading/paragraph coverage (ZERO heading text) and verify MV-75 parity/delta."""
    sections_total = 0
    sections_with_heading = 0
    sections_multi_paragraph = 0
    total_paragraphs = 0

    with Path(sections_compat_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            sec = json.loads(raw)
            sections_total += 1
            if mtm._is_str(sec.get('heading')):
                sections_with_heading += 1
            nonempty_paras = [p for p in sec.get('paragraphs', []) if p.get('frame')]
            n_paras = len(nonempty_paras)
            total_paragraphs += n_paras
            if n_paras > 1:
                sections_multi_paragraph += 1

    tokenized_units = int(plan_snapshot['counts']['units'])
    token_ids_sha256 = plan_snapshot['token_ids_sha256']
    targets_sha256 = plan_snapshot['targets_sha256']

    token_ids_differs_from_mv75: bool | None = None
    if expected_mv75_token_ids_sha256 is not None:
        if token_ids_sha256 == expected_mv75_token_ids_sha256:
            raise SystemExit(
                'refused: plan token_ids_sha256 unexpectedly equals MV-75 '
                '(include_heading_and_para_marks=True had no effect)'
            )
        token_ids_differs_from_mv75 = True

    targets_matches_mv75: bool | None = None
    if expected_mv75_targets_sha256 is not None:
        if targets_sha256 != expected_mv75_targets_sha256:
            raise SystemExit(
                'refused: plan targets_sha256 differs from MV-75 '
                '(expected identical targets under input-only toggle)'
            )
        targets_matches_mv75 = True

    data_artifacts_match_mv75: bool | None = None
    if expected_mv75_artifacts_sha256 is not None:
        for name, expected_hash in expected_mv75_artifacts_sha256.items():
            actual_hash = artifacts_sha256.get(name)
            if actual_hash != expected_hash:
                raise SystemExit(
                    f'refused: {name} sha256 ({actual_hash}) differs from MV-75 ({expected_hash})'
                )
        data_artifacts_match_mv75 = True

    return {
        'include_heading_and_para_marks': INCLUDE_HEADING_AND_PARA_MARKS,
        'max_tokens': MAX_TOKENS,
        'sections_total': sections_total,
        'sections_with_heading': sections_with_heading,
        'sections_without_heading': sections_total - sections_with_heading,
        'sections_multi_paragraph': sections_multi_paragraph,
        'total_paragraphs': total_paragraphs,
        'tokenized_units': tokenized_units,
        'extra_units_beyond_sections': tokenized_units - sections_total,
        'token_ids_differs_from_mv75': token_ids_differs_from_mv75,
        'targets_matches_mv75': targets_matches_mv75,
        'data_artifacts_match_mv75': data_artifacts_match_mv75,
    }


def _step2_commands(out: Path, sections_path: Path, n_folds: int) -> dict:
    """Build exact MV-77 Step 2 RTX 3090 fit, predict, read, compare, and move_tagger_serve commands."""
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
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:2 -e 240m '
            f'-n "embed-write MV-77 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:2 -e 20m '
            f'-n "embed-write MV-77 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-77 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'compare_subsets': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-77 compare subsets" -- '
            f'{py_gate} -m experiments.d112_pooled_3x_marks_rehearsal compare '
            f'--out {out_str} --mv69-dir {MV69_DIR} --mv68-dir {MV68_DIR} '
            f'--mv74-dir {MV74_DIR} --mv75-dir {MV75_DIR} '
            f'--write {out_str}/subset_compare.json'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-77 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:2 -e 10m '
            f'-n "embed-write MV-77 serve score" -- '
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
    model_dir: Path = MODERNBERT_BASE_DIR,
    mv33_dir: Path | None = MV33_DIR,
    mv69_table_compat_path: Path | None = MV69_DIR / 'table_compat.jsonl',
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_BASE_SHA256,
    expected_mv75_token_ids_sha256: str | None = MV75_PLAN_TOKEN_IDS_SHA256,
    expected_mv75_targets_sha256: str | None = MV75_PLAN_TARGETS_SHA256,
    expected_mv75_artifacts_sha256: dict[str, str] | None = MV75_DATA_ARTIFACTS_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-77 Step 1 freeze (0 fits, 0 model requests, $0.00 USD) and write freeze + preregistration."""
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
        'adapter': 'mv77_pooled_3x_marks_mv67_mv64_mv73_to_move_tagger_multi_report_compat_v1',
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

    artifacts_sha256 = {
        'sections_compat.jsonl': pooled_info['sections_compat_sha256'],
        'report_compat.json': mtm._sha256_file(report_compat_path),
        'table_compat.jsonl': pooled_info['table_compat_sha256'],
        'slice_map.json': pooled_info['slice_map_sha256'],
        'config.json': mtm._sha256_file(config_path),
        'plan.json': plan_summary['plan_sha256'],
    }

    tokenization_marks_summary = _summarize_heading_and_para_coverage(
        pooled_info['sections_compat_path'],
        plan_snapshot,
        artifacts_sha256=artifacts_sha256,
        expected_mv75_token_ids_sha256=expected_mv75_token_ids_sha256,
        expected_mv75_targets_sha256=expected_mv75_targets_sha256,
        expected_mv75_artifacts_sha256=expected_mv75_artifacts_sha256,
    )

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
    step2 = _step2_commands(out, pooled_info['sections_compat_path'], n_folds)

    freeze_doc = {
        'row': ROW,
        'gate': GATE,
        'decision': 'D-112',
        'version': 'pooled-3x-marks-v2-v3-v4rollup',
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
        'tokenization_marks_summary': tokenization_marks_summary,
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
            'version': 'pooled-3x-marks-v2-v3-v4rollup',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                '3x pooled ModernBERT-base (149M, include_heading_and_para_marks=true, lr=1e-4, '
                'max_replacements=2) multi-head rehearsal (MV-64 + MV-67 + MV-73 rolled-up, 3,633 '
                'sentences; 10 active heads: role [8 D-112 v3 roles + other] weight 1.0, each of '
                '9 marks weight 1/9, sum 2.0; 26 MV-64 refute_or_reject rows masked for role while '
                'preserving all 9 marks; 24/24 MV-74/MV-75 folds preserved verbatim). NOT MV-46 '
                'operator-edited scheme and decides nothing for MV-33, MV-43, MV-44, or MV-46. '
                'Zero fits run, zero model requests sent.'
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
            'tokenization_marks_summary': tokenization_marks_summary,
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
        'tokenization_marks_summary': tokenization_marks_summary,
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
    """Compare MV-77 predictions against MV-75 (pooled 3x + subsets), MV-74, MV-69, MV-68, and standalone MV-73."""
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
        'mv77': d112p3._verify_predictions_metadata(pooled_dir, 'mv77', pooled_plan_sha),
        'mv69': d112p3._verify_predictions_metadata(mv69_dir, 'mv69', mv69_plan_sha),
        'mv68': d112p3._verify_predictions_metadata(mv68_dir, 'mv68', mv68_plan_sha),
    }
    plan_sha = {
        'mv77': pooled_plan_sha,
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
                comparisons['pooled_3x_vs_mv75'] = d112p3l._compare_pooled_all(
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
        description='MV-77: D-112 3x pooled ModernBERT-base heading + paragraph-mark rehearsal freeze & compare.'
    )
    sub = parser.add_subparsers(dest='stage', required=True)

    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv64-dir', type=Path, default=MV64_DIR)
    p_freeze.add_argument('--mv67-dir', type=Path, default=MV67_DIR)
    p_freeze.add_argument('--mv73-dir', type=Path, default=MV73_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_BASE_DIR)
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
