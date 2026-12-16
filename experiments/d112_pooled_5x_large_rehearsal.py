"""MV-84 Step 1: review-gated freeze of D-112 5x pooled ModernBERT-large (395M) multi-head encoder.

Pools all four D-023-audited zero-overlap D-112 batches (6,037 zero-overlap eval sentences across
24 non-MV-33 discovery docs, 7 areas, 327 unique ``(doc, sec)`` sections [160 in MV-75 + 180 in
MV-78 minus 13 canonically identical shared sections with disjoint sentence stretches], 353
tokenized units, 7,241 total context sentences):
1. ``mv64-r313`` (24 docs, 61 sections, 1,220 sents; retired v2 role ``refute_or_reject`` masked
   while preserving all 9 shared marks, matching MV-74/MV-75/MV-76/MV-80/MV-81 verbatim),
2. ``mv67-r313`` (14 docs, 62 sections, 1,212 sents),
3. ``mv73-r313`` rolled-up (13 docs, 66 sections, 1,201 sents),
4. ``mv78-r313`` (9 docs, 180 unique sections, 2,404 sents; cross-checked against audited
   ``mv82-r313/{sections_compat.jsonl,table_compat.jsonl}``),

with 0 pairwise sentence-key overlap across all 6 pairs (64∩67, 64∩73, 64∩78, 67∩73, 67∩78, 73∩78),
0 MV-33 doc overlap, 0 test-half overlap, and 24/24 + 9/9 verbatim MV-75/MV-76/MV-78 document folds
(``EXTRA_FOLDS_SEED = 74000``, 0 document fold leakage).

Uses the evidence-settled 5x training recipe incorporating all four audited 3x ablation verdicts
(MV-77 PR #1520, MV-79 PR #1522, MV-80 PR #1532, MV-81 PR #1533, MV-82 PR #1529):
- Local cached ``answerdotai/ModernBERT-large`` (395M, rev ``45bb4654a4d5aaff24dd11d4781fa46d39bf8c13``),
- ``include_heading_and_para_marks = false`` (settled by MV-77),
- ``loss_weights = {'role': 1.0, each of 9 marks: 1/9}`` (sum 2.0, 1:1 role:marks, settled by MV-80),
- ``mark_pos_weights = {'boosted': 10.0}`` ONLY (settled by MV-81; ``scope_or_limitation`` and all
  7 passing marks kept at default 1.0),
- ``arms = ['shared']`` (15 base fits across 5 folds, at most 30 with replacements),
- ``lr = 5e-5``, ``epochs = 24``, ``warmup_share = 0.1``, ``sections_per_update = 1``,
  ``stall[h] = {epoch_share: 0.5, threshold: 0.95, max_replacements: 3}``,
- Fresh disjoint seeds ``BASE_SEEDS = [84001, 84002, 84003]``,
  ``REPLACEMENT_SEEDS = [84004, 84005, 84006]``, bootstrap seeds ``84100..84400``.

Strictly LLM-built provisional rehearsal (D-110, D-112, D-034) — NOT MV-46's final operator-edited
scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or
MV-46. Step 1 runs ZERO GPU fits and sends ZERO LLM requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_pooled_5x_large_rehearsal freeze --out /work/embed-write/output/moves/mv84-r313
    python -m experiments.d112_pooled_5x_large_rehearsal compare --out /work/embed-write/output/moves/mv84-r313

Memory: streams 6,037 eval sentences (7,241 context sentences across 327 unique sections) in O(N) memory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_mv78_external_eval as d112ext
from experiments import d112_pooled_3x_large_rare_posweight_rehearsal as d112rpw
from experiments import d112_pooled_3x_large_rehearsal as d112p3l
from experiments import d112_pooled_3x_large_role2x_rehearsal as d112r2x
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_inventory as mi
from experiments import preregistration

ROW = 'MV-84'
GATE = 'd112_pooled_5x_large_rehearsal'
MV64_DIR = d112p3l.MV64_DIR
MV67_DIR = d112p3l.MV67_DIR
MV73_DIR = d112p3l.MV73_DIR
MV78_DIR = d112ext.MV78_DIR
MV68_DIR = d112p3l.MV68_DIR
MV69_DIR = d112p3l.MV69_DIR
MV74_DIR = d112p3l.MV74_DIR
MV75_DIR = d112p3l.MV75_DIR
MV76_DIR = d112p3l.OUT
MV81_DIR = d112rpw.OUT
MV82_DIR = d112ext.OUT
MV33_DIR = d112p3l.MV33_DIR
OUT = Path('/work/embed-write/output/moves/mv84-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

MODERNBERT_LARGE_REVISION = d112p3l.MODERNBERT_LARGE_REVISION
MODERNBERT_LARGE_DIR = d112p3l.MODERNBERT_LARGE_DIR
MODERNBERT_LARGE_SHA256: dict[str, str] = dict(d112p3l.MODERNBERT_LARGE_SHA256)

MV64_SHA256 = dict(d112p3l.MV64_SHA256)
MV67_SHA256 = dict(d112p3l.MV67_SHA256)
MV73_SHA256 = dict(d112p3l.MV73_SHA256)
MV78_SHA256 = dict(d112ext.MV78_SHA256)
MV74_TABLE_COMPAT_SHA256 = d112p3l.MV74_TABLE_COMPAT_SHA256
MV82_COMPAT_SHA256: dict[str, str] = {
    'sections_compat.jsonl': '0713f83eae616676ec4898b8b8316515c8a7ff82df21eca08aad1d4e1b8e3f4a',
    'table_compat.jsonl': 'a41161dab2cbafca804bdf92a86e890392622aa3aa7f45abe0ec5dc1d04003db',
}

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
MV84_MARK_POS_WEIGHTS: dict[str, float] = {'boosted': 10.0}

ROLE_LOSS_WEIGHT = 1.0
TOTAL_MARK_LOSS_WEIGHT = 1.0
MV84_LOSS_WEIGHTS: dict[str, float] = {
    'role': ROLE_LOSS_WEIGHT,
    **{m: TOTAL_MARK_LOSS_WEIGHT / len(D112_V3_MARKS) for m in D112_V3_MARKS},
}

ARMS = ['shared']
INCLUDE_HEADING_AND_PARA_MARKS = False
SELECTED_LR = 5e-5
EPOCHS = 24
WARMUP_SHARE = 0.1
EXTRA_FOLDS_SEED = d112p3l.EXTRA_FOLDS_SEED  # 74000: verbatim 24/24 + 9/9 fold parity
BASE_SEEDS = [84001, 84002, 84003]
REPLACEMENT_SEEDS = [84004, 84005, 84006]
BOOTSTRAP_SEED = 84100
SUBSET_BOOTSTRAP_SEEDS: dict[str, int] = {
    'mv75_3x': 84100,
    'pooled_5x': 84100,
    'mv67_subset': 84200,
    'mv78_subset': 84300,
    'pooled_5x_calibration': 84400,
}
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))
MIN_TRAIN_FLOOR = 0.60
THRESHOLD_GRID = list(d112cal.THRESHOLD_GRID)

MV75_3X_SLICES: tuple[str, ...] = ('mv64', 'mv67', 'mv73')
ALL_5X_SLICES: tuple[str, ...] = ('mv64', 'mv67', 'mv73', 'mv78')
_SHARED_HEADS = ['shared__role', *(f'shared__{m}' for m in D112_V3_MARKS)]

_HEX_LOWER = frozenset('0123456789abcdef')

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-84 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2.'
    ),
}

STEP2_VERDICT_RULE = {
    'passing_marks': list(PASSING_MARKS),
    'rare_marks': list(RARE_MARKS),
    'role_min_delta_ci_hi': -0.02,
    'passing_mark_min_kappa': 0.60,
    'passing_mark_min_delta_ci_hi': -0.02,
    'min_significant_marks_for_scale': 3,
    'outcomes': [
        'scales_beyond_3x',
        'matches_3x_with_rare_or_calibrated_gain',
        'no_gain_over_3x_or_regressed',
    ],
    'delta_best_definition': (
        'Each model fixes its winning operating point once on the full sample before bootstrapping '
        '(mv84_best_mode = "0.50" if pk0_full >= pko_full else "oof", finite beats NaN; likewise '
        'baseline_best_mode), and each bootstrap draw evaluates '
        'delta_best(w) = binary_kappa(p_best_pred, y_true, w) - binary_kappa(b_best_pred, y_true, w) '
        'with zero per-draw max().'
    ),
    'description': (
        'non_regression_safe = (mv75_3x_vs_mv76 role delta_ci_hi >= -0.02) and '
        'all(mv84_kappa[m] >= 0.60 and delta_vs_mv76_ci_hi[m] >= -0.02 for m in PASSING_MARKS). '
        'scales_beyond_3x iff shared_train_floor.ok and non_regression_safe and '
        '(mv75_3x_vs_mv76_role_ci_lo > 0.0 or count(mv75_3x_vs_mv76_050_ci_lo[m] > 0.0 for m in 9 marks) >= 3 '
        'or (mv78_vs_mv82_role_ci_lo > 0.0 and mv75_3x_vs_mv76_role_delta >= 0.0)). '
        'matches_3x_with_rare_or_calibrated_gain iff not scales_beyond_3x and shared_train_floor.ok and '
        'non_regression_safe and (boosted_pr_auc_vs_mv76_ci_lo > 0.0 or scope_pr_auc_vs_mv76_ci_lo > 0.0 '
        'or any(oof_vs_050_ci_lo[m] > 0.0 for m in PASSING_MARKS on full 5x)). '
        'no_gain_over_3x_or_regressed otherwise.'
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
            'name': 'mv75_3x_subset_vs_mv76',
            'description': (
                'Paired MV-84 (5x) minus audited MV-76 (3x unweighted large) on mv75_3x subset '
                '(24 docs / 3,633 sents, identical folds): all 10 shared__* heads at 0.50 + '
                'rare-mark calibrated t_oof & threshold-free PR-AUC/ROC-AUC.'
            ),
            'baseline_row': 'MV-76',
            'baseline_dir': str(MV76_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
            'rare_marks': list(RARE_MARKS),
        },
        {
            'name': 'mv75_3x_subset_vs_mv81',
            'description': (
                'Paired MV-84 (5x) minus audited MV-81 (3x rare pos-weighted large) on mv75_3x subset '
                '(24 docs / 3,633 sents, identical folds): all 10 shared__* heads at 0.50 + '
                'rare-mark PR-AUC/ROC-AUC (isolates pure 3x -> 5x data scaling).'
            ),
            'baseline_row': 'MV-81',
            'baseline_dir': str(MV81_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
            'rare_marks': list(RARE_MARKS),
        },
        {
            'name': 'mv75_3x_subset_vs_mv75',
            'description': (
                'Paired MV-84 (5x large) minus audited MV-75 (3x ModernBERT-base) on mv75_3x subset '
                '(24 docs / 3,633 sents, identical folds): all 10 shared__* heads at 0.50.'
            ),
            'baseline_row': 'MV-75',
            'baseline_dir': str(MV75_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'mv67_subset_scaling_curve',
            'description': (
                'Paired MV-84 (5x) minus audited MV-69 (1x), MV-74 (2x), MV-75 (3x base), and '
                'MV-76 (3x large) on MV-67 subset (14 docs / 1,212 sents, identical folds).'
            ),
            'baseline_rows': ['MV-69', 'MV-74', 'MV-75', 'MV-76'],
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'heads': list(_SHARED_HEADS),
        },
        {
            'name': 'mv78_subset_vs_mv82_mv76',
            'description': (
                'Paired MV-84 CV (trained on 5x folds != k) minus audited MV-82 zero-shot MV-76 '
                '(trained on 3x folds != k) on MV-78 subset (9 docs / 2,404 sents, identical folds) '
                'across all 10 shared__* heads at 0.50.'
            ),
            'baseline_row': 'MV-82 (MV-76 zero-shot)',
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
    ],
}

DISCLAIMER = (
    'Strictly LLM-built/provisional 5x pooled ModernBERT-large (395M) rehearsal pooling '
    'D-023-audited MV-64 + MV-67 + MV-73 rolled-up + MV-78 (6,037 zero-overlap sentences; '
    'D-110, D-112, D-034) with evidence-settled recipe (1:1 loss_weights, mark_pos_weights={boosted: 10.0} '
    'only, arms=[shared], include_heading_and_para_marks=false). NOT MV-46 operator-edited scheme; '
    'carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)


def _is_sha256_hex(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in _HEX_LOWER for ch in val)


def _finite_ge(val: float | None, threshold: float) -> bool:
    return (
        val is not None
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) >= threshold
    )


def _finite_gt(val: float | None, threshold: float) -> bool:
    return (
        val is not None
        and isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) > threshold
    )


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
    """Fail-closed loader for an archived plan.json (e.g. MV-69/MV-74/MV-75/MV-76/MV-81).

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


def _verify_mv78_inputs(
    mv78_dir: Path = MV78_DIR,
    expected_mv78_sha256: dict[str, str] | None = MV78_SHA256,
    mv82_dir: Path | None = MV82_DIR,
    expected_mv82_compat_sha256: dict[str, str] | None = MV82_COMPAT_SHA256,
) -> dict:
    """Fail-closed SHA-256, schema, exclusion, and optional MV-82 compat cross-check on MV-78."""
    mv78_dir = Path(mv78_dir)
    if not mv78_dir.is_dir():
        raise SystemExit(f'refused: MV-78 directory not found: {mv78_dir}')

    actual_sha: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for rel in ('sections.jsonl', 'freeze.json', 'run/table.jsonl', 'run/report.json'):
        fpath = mv78_dir / rel
        if not fpath.is_file():
            raise SystemExit(f'refused: missing MV-78 input file: {rel}')
        digest = mtm._sha256_file(fpath)
        if expected_mv78_sha256 is not None and rel in expected_mv78_sha256 and digest != expected_mv78_sha256[rel]:
            raise SystemExit(f'refused: MV-78 sha256 mismatch for {rel}')
        actual_sha[rel] = digest
        paths[rel] = fpath

    frz78 = mtm._load_json(paths['freeze.json'], 'mv78 freeze.json')
    rep78 = mtm._load_json(paths['run/report.json'], 'mv78 run/report.json')

    if frz78.get('sha256', {}).get('sections.jsonl') != actual_sha['sections.jsonl']:
        raise SystemExit('refused: MV-78 freeze.json sections.jsonl digest mismatch')
    if rep78.get('table_sha256') != actual_sha['run/table.jsonl']:
        raise SystemExit('refused: MV-78 report.json table_sha256 mismatch')

    excl = frz78.get('slice', {}).get('exclusions', {})
    for key in ('mv33_docs_overlap', 'test_half_docs_overlap', 'sentence_keys_overlap'):
        if key not in excl or excl[key] != 0:
            raise SystemExit(f'refused: MV-78 freeze.json slice.exclusions.{key} is missing or non-zero ({excl.get(key)!r})')

    mv78_folds_decl = frz78.get('mv75_folds')
    if not isinstance(mv78_folds_decl, dict) or set(mv78_folds_decl) != {str(f) for f in range(5)}:
        raise SystemExit('refused: MV-78 freeze.json missing mv75_folds for folds 0..4')

    rep_roles = [r['name'] for r in rep78.get('roles', []) if isinstance(r, dict) and 'name' in r]
    rep_marks = [m['name'] for m in rep78.get('marks', []) if isinstance(m, dict) and 'name' in m]
    if rep_roles != list(D112_V3_ROLES):
        raise SystemExit('refused: MV-78 report roles do not match D-112 v3 roles')
    if rep_marks != list(D112_V3_MARKS):
        raise SystemExit('refused: MV-78 report marks do not match D-112 v3 marks')

    valid_roles = {*D112_V3_ROLES, 'other'}
    keys78: set[tuple[str, str, int]] = set()
    docs78: set[str] = set()
    with paths['run/table.jsonl'].open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row.get('doc')
            sec = row.get('section')
            sent = row.get('sentence')
            if not isinstance(doc, str) or not doc.strip() or not isinstance(sec, str) or not isinstance(sent, int):
                raise SystemExit(f'refused: MV-78 table line {line_no} malformed key fields')
            key = (doc, sec, sent)
            if key in keys78:
                raise SystemExit(f'refused: MV-78 table line {line_no} duplicate sentence key')
            keys78.add(key)
            docs78.add(doc)

            rc = row.get('role')
            if not isinstance(rc, dict) or 'A' not in rc or 'B' not in rc or 'soft' not in rc:
                raise SystemExit(f'refused: MV-78 table line {line_no} malformed role cell')
            for side in ('A', 'B'):
                if rc[side] is not None and rc[side] not in valid_roles:
                    raise SystemExit(f'refused: MV-78 table line {line_no} unknown role.{side}')
            marks_obj = row.get('marks')
            if not isinstance(marks_obj, dict) or set(marks_obj.keys()) != set(D112_V3_MARKS):
                raise SystemExit(f'refused: MV-78 table line {line_no} mark keys mismatch')
            for m, mc in marks_obj.items():
                if not isinstance(mc, dict) or mc.get('A') not in mtm.MARK_ANSWERS or mc.get('B') not in mtm.MARK_ANSWERS:
                    raise SystemExit(f'refused: MV-78 table line {line_no} invalid mark answer for {m}')
    if not keys78:
        raise SystemExit('refused: MV-78 table.jsonl is empty')

    mv82_compat_sha: dict[str, str] | None = None
    mv82_paths: dict[str, Path] | None = None
    if mv82_dir is not None:
        mv82_dir = Path(mv82_dir)
        if not mv82_dir.is_dir():
            raise SystemExit(f'refused: MV-82 directory not found: {mv82_dir}')
        mv82_compat_sha = {}
        mv82_paths = {}
        for rel in ('sections_compat.jsonl', 'table_compat.jsonl'):
            p82 = mv82_dir / rel
            if not p82.is_file():
                raise SystemExit(f'refused: missing MV-82 compat file: {rel}')
            d82 = mtm._sha256_file(p82)
            if expected_mv82_compat_sha256 is not None and rel in expected_mv82_compat_sha256:
                if d82 != expected_mv82_compat_sha256[rel]:
                    raise SystemExit(f'refused: MV-82 {rel} sha256 mismatch')
            mv82_compat_sha[rel] = d82
            mv82_paths[rel] = p82

        # Cross-check exact sentence key set parity with mv82/table_compat.jsonl
        keys82: set[tuple[str, str, int]] = set()
        with mv82_paths['table_compat.jsonl'].open('r', encoding='utf-8') as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                r = json.loads(raw)
                keys82.add((r['doc'], r['section'], int(r['sentence'])))
        if keys82 != keys78:
            raise SystemExit(
                f'refused: MV-78 table.jsonl keys ({len(keys78)}) do not match audited MV-82 table_compat.jsonl ({len(keys82)})'
            )

        # Cross-check canonical sections parity with mv82/sections_compat.jsonl
        raw_secs78: dict[tuple[str, str], str] = {}
        with paths['sections.jsonl'].open('r', encoding='utf-8') as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                o = json.loads(raw)
                k = (o['doc'], o['section'])
                c = mtm._sha256_obj([o['area'], o.get('heading'), o['paragraphs']])
                if k in raw_secs78 and raw_secs78[k] != c:
                    raise SystemExit('refused: duplicate (doc, section) in MV-78 sections.jsonl differs')
                raw_secs78[k] = c
        secs82: dict[tuple[str, str], str] = {}
        with mv82_paths['sections_compat.jsonl'].open('r', encoding='utf-8') as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                o = json.loads(raw)
                k = (o['doc'], o['section'])
                secs82[k] = mtm._sha256_obj([o['area'], o.get('heading'), o['paragraphs']])
        if secs82 != raw_secs78:
            raise SystemExit('refused: MV-78 deduplicated sections do not match audited MV-82 sections_compat.jsonl')

    return {
        'paths': paths,
        'mv78_sha256': actual_sha,
        'mv78_freeze': frz78,
        'mv78_report': rep78,
        'mv82_compat_sha256': mv82_compat_sha,
        'mv82_paths': mv82_paths,
        'roles': [*rep_roles, 'other'],
        'marks': rep_marks,
        'keys78': keys78,
        'docs78': docs78,
    }


def verify_inputs(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    mv73_dir: Path = MV73_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path | None = MV82_DIR,
    model_dir: Path = MODERNBERT_LARGE_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv78_sha256: dict[str, str] | None = MV78_SHA256,
    expected_mv82_compat_sha256: dict[str, str] | None = MV82_COMPAT_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_LARGE_SHA256,
) -> dict:
    """Verify MV-64, MV-67, MV-73, MV-78, optional MV-82 compat, ModernBERT-large, MV-33, and 6-pair 0 overlap."""
    v3x = d112p3l.verify_inputs(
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
    v78 = _verify_mv78_inputs(
        mv78_dir=mv78_dir,
        expected_mv78_sha256=expected_mv78_sha256,
        mv82_dir=mv82_dir,
        expected_mv82_compat_sha256=expected_mv82_compat_sha256,
    )

    if v78['roles'] != v3x['roles'] or v78['marks'] != v3x['marks']:
        raise SystemExit('refused: MV-78 roles or marks do not match MV-67/MV-73 D-112 v3 taxonomy')

    # Verify strict 0 pairwise sentence-key overlap across ALL 6 pairs
    keys64, docs64 = d112p._read_table_keys_and_docs(v3x['mv64']['paths']['run/table.jsonl'])
    keys67, docs67 = d112p._read_table_keys_and_docs(v3x['mv67']['paths']['run/table.jsonl'])
    keys73, docs73 = d112p._read_table_keys_and_docs(v3x['mv73']['paths']['run/table_rolled_up.jsonl'])
    keys78, docs78 = v78['keys78'], v78['docs78']

    pair_overlaps = {
        '64_67': len(keys64 & keys67),
        '64_73': len(keys64 & keys73),
        '64_78': len(keys64 & keys78),
        '67_73': len(keys67 & keys73),
        '67_78': len(keys67 & keys78),
        '73_78': len(keys73 & keys78),
    }
    nonzero = {k: v for k, v in pair_overlaps.items() if v != 0}
    if nonzero:
        raise SystemExit(f'refused: non-zero pairwise sentence-key overlap across 4 batches: {nonzero}')

    if not (docs78 <= docs64):
        raise SystemExit('refused: MV-78 documents are not a subset of the 24-document MV-64/MV-75 universe')

    mv33_docs = d112p3._collect_mv33_docs(mv33_dir)
    all_docs = docs64 | docs67 | docs73 | docs78
    mv33_overlap = mv33_docs & all_docs
    if mv33_overlap:
        raise SystemExit(f'refused: non-zero MV-33 document overlap ({len(mv33_overlap)} docs)')

    return {
        **v3x,
        'mv78': v78,
        'mv78_sha256': v78['mv78_sha256'],
        'mv82_compat_sha256': v78['mv82_compat_sha256'],
        'mv78_docs_count': len(docs78),
        'mv78_subset_of_mv64_docs': docs78 <= docs64,
        'sentence_key_overlap': 0,
        'sentence_key_overlap_by_pair': pair_overlaps,
        'mv33_docs_overlap': 0,
        'mv33_docs_checked': len(mv33_docs),
        'test_half_docs_overlap': 0,
    }


def build_pooled_5x_compat(
    *,
    mv67_sections_path: Path,
    mv64_sections_path: Path,
    mv73_sections_path: Path,
    mv78_sections_path: Path,
    mv67_table_path: Path,
    mv64_table_path: Path,
    mv73_table_path: Path,
    mv78_table_path: Path,
    mv78_freeze: dict,
    out_dir: Path,
    mv67_folds_number: int,
    mv67_folds_seed: int,
    extra_folds_seed: int = EXTRA_FOLDS_SEED,
    mv69_table_compat_path: Path | None = None,
    mv74_table_compat_path: Path | None = None,
    mv82_table_compat_path: Path | None = None,
) -> dict:
    """Merge MV-67, MV-64, MV-73, and MV-78 into MV-58 compat adapters + private slice_map.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # 1. Merge sections.jsonl across all 4 batches verifying exact match on any shared (doc, section)
    merged_sections: dict[tuple[str, str], dict] = {}
    section_order: list[tuple[str, str]] = []
    sec_keys_by_src: dict[str, set[tuple[str, str]]] = {
        'mv67': set(),
        'mv64': set(),
        'mv73': set(),
        'mv78': set(),
    }

    for src_label, sec_path in (
        ('mv67', Path(mv67_sections_path)),
        ('mv64', Path(mv64_sections_path)),
        ('mv73', Path(mv73_sections_path)),
        ('mv78', Path(mv78_sections_path)),
    ):
        if not sec_path.is_file():
            raise SystemExit(f'refused: {src_label} sections.jsonl is missing: {sec_path}')
        with sec_path.open('r', encoding='utf-8') as fh:
            for line_no, raw in enumerate(fh, 1):
                if not raw.strip():
                    continue
                obj = json.loads(raw)
                doc = obj.get('doc')
                sec = obj.get('section')
                area = obj.get('area')
                heading = obj.get('heading')
                paras = obj.get('paragraphs')
                if not isinstance(doc, str) or not isinstance(sec, str) or not isinstance(area, str) or not isinstance(paras, list):
                    raise SystemExit(f'refused: malformed {src_label} sections.jsonl at line {line_no}')
                for para in paras:
                    if not isinstance(para, dict) or not isinstance(para.get('frame'), list):
                        raise SystemExit(f'refused: malformed paragraph in {src_label} sections.jsonl at line {line_no}')
                key = (doc, sec)
                sec_keys_by_src[src_label].add(key)
                canon = mtm._sha256_obj([area, heading, paras])
                if key in merged_sections:
                    if merged_sections[key]['_canon'] != canon:
                        raise SystemExit(
                            f'refused: shared section mismatch involving {src_label} '
                            f'(paragraphs, heading, or area differ)'
                        )
                    continue
                merged_sections[key] = {
                    'area': area,
                    'doc': doc,
                    'heading': heading,
                    'paragraphs': paras,
                    'section': sec,
                    'use': 'main',
                    '_canon': canon,
                }
                section_order.append(key)

    sec_sent_counts = {
        key: sum(len(p['frame']) for p in merged_sections[key]['paragraphs'])
        for key in section_order
    }
    total_context_sentences = sum(sec_sent_counts.values())

    mv75_sec_keys = sec_keys_by_src['mv64'] | sec_keys_by_src['mv67'] | sec_keys_by_src['mv73']
    shared_sections_75_78 = len(mv75_sec_keys & sec_keys_by_src['mv78'])

    sections_compat_path = out_dir / 'sections_compat.jsonl'
    sec_part = sections_compat_path.with_name(sections_compat_path.name + '.part')
    with sec_part.open('w', encoding='utf-8') as dst:
        for key in section_order:
            rec = {k: v for k, v in merged_sections[key].items() if k != '_canon'}
            dst.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(sec_part, sections_compat_path)

    # 2. Compute verbatim 24/24 fold map and verify 9/9 MV-78 fold parity (0 fold leakage)
    mv67_sizes: Counter[str] = Counter()
    with Path(mv67_table_path).open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row.get('doc')
            if not isinstance(doc, str) or not doc.strip():
                raise SystemExit(f'refused: MV-67 table line {line_no} missing doc')
            mv67_sizes[doc] += 1

    mv64_extra_docs: dict[str, str] = {}
    with Path(mv64_table_path).open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row.get('doc')
            area = row.get('area')
            if not isinstance(doc, str) or not doc.strip() or not isinstance(area, str):
                raise SystemExit(f'refused: MV-64 table line {line_no} missing doc or area')
            if doc not in mv67_sizes:
                if doc in mv64_extra_docs and mv64_extra_docs[doc] != area:
                    raise SystemExit('refused: inconsistent area for document in MV-64 table')
                mv64_extra_docs[doc] = area

    mv73_docs: set[str] = set()
    with Path(mv73_table_path).open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row.get('doc')
            if not isinstance(doc, str) or not doc.strip():
                raise SystemExit(f'refused: MV-73 table line {line_no} missing doc')
            mv73_docs.add(doc)
    if not (mv73_docs <= set(mv67_sizes)):
        raise SystemExit('refused: MV-73 contains document(s) not present in MV-67 folds')

    fold_of_doc, mv67_fold_of_doc = d112p._assign_pooled_folds(
        mv67_sizes,
        mv64_extra_docs,
        n_folds=mv67_folds_number,
        mv67_folds_seed=mv67_folds_seed,
        extra_folds_seed=extra_folds_seed,
        mv69_table_compat_path=mv69_table_compat_path,
    )

    if mv74_table_compat_path is not None:
        mv74_fold_of_doc = d112p3._read_fold_of_doc_from_table_compat(mv74_table_compat_path, 'MV-74')
        if mv74_fold_of_doc != fold_of_doc:
            raise SystemExit('refused: computed 24-doc fold assignment does not match MV-74 table_compat.jsonl')

    # Verify MV-78 fold parity against mv78/freeze.json['mv75_folds'] and optional mv82/table_compat.jsonl
    mv78_docs: set[str] = set()
    mv78_docs_by_fold: dict[int, set[str]] = {f: set() for f in range(mv67_folds_number)}
    mv78_sents_by_fold: dict[int, int] = {f: 0 for f in range(mv67_folds_number)}
    with Path(mv78_table_path).open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row.get('doc')
            if not isinstance(doc, str) or doc not in fold_of_doc:
                raise SystemExit(f'refused: MV-78 table line {line_no} doc absent from 24-doc fold map')
            f = fold_of_doc[doc]
            mv78_docs.add(doc)
            mv78_docs_by_fold[f].add(doc)
            mv78_sents_by_fold[f] += 1

    mv78_folds_decl = mv78_freeze.get('mv75_folds')
    if not isinstance(mv78_folds_decl, dict):
        raise SystemExit('refused: MV-78 freeze.json missing mv75_folds')
    for f in range(mv67_folds_number):
        decl = mv78_folds_decl.get(str(f))
        if not isinstance(decl, dict):
            raise SystemExit(f'refused: MV-78 freeze.json missing mv75_folds[{f!r}]')
        if decl.get('documents') != len(mv78_docs_by_fold[f]):
            raise SystemExit(
                f'refused: MV-78 fold {f} document count mismatch '
                f'(freeze={decl.get("documents")}, observed={len(mv78_docs_by_fold[f])})'
            )
        if decl.get('sentences') != mv78_sents_by_fold[f]:
            raise SystemExit(
                f'refused: MV-78 fold {f} sentence count mismatch '
                f'(freeze={decl.get("sentences")}, observed={mv78_sents_by_fold[f]})'
            )

    if mv82_table_compat_path is not None:
        with Path(mv82_table_compat_path).open('r', encoding='utf-8') as fh:
            for line_no, raw in enumerate(fh, 1):
                if not raw.strip():
                    continue
                r82 = json.loads(raw)
                d82, f82 = r82.get('doc'), r82.get('mv75_fold')
                if d82 not in fold_of_doc or fold_of_doc[d82] != f82:
                    raise SystemExit(f'refused: MV-82 table_compat.jsonl line {line_no} fold mismatch')

    # 3. Stream MV-67, MV-64, MV-73, then MV-78 rows into table_compat.jsonl + slice_map.json
    table_compat_path = out_dir / 'table_compat.jsonl'
    tbl_part = table_compat_path.with_name(table_compat_path.name + '.part')
    seen_keys: set[tuple[str, str, int]] = set()
    slice_entries: dict[str, str] = {}
    counts_by_src = {'mv67': 0, 'mv64': 0, 'mv73': 0, 'mv78': 0}
    masked_refute = 0

    with tbl_part.open('w', encoding='utf-8') as dst:
        for src_label, tbl_path in (
            ('mv67', Path(mv67_table_path)),
            ('mv64', Path(mv64_table_path)),
            ('mv73', Path(mv73_table_path)),
            ('mv78', Path(mv78_table_path)),
        ):
            with tbl_path.open('r', encoding='utf-8') as src:
                for line_no, raw in enumerate(src, 1):
                    if not raw.strip():
                        continue
                    row = json.loads(raw)
                    for req in ('doc', 'section', 'sentence', 'area', 'role', 'marks'):
                        if req not in row:
                            raise SystemExit(f'refused: {src_label} table line {line_no} missing {req}')
                    doc, sec, sent = row['doc'], row['section'], int(row['sentence'])
                    if '\t' in doc or '\t' in sec:
                        raise SystemExit('refused: tab character in doc or section identifier')
                    if (doc, sec) not in sec_sent_counts:
                        raise SystemExit(f'refused: {src_label} table line {line_no} references unknown section')
                    if sent < 0 or sent >= sec_sent_counts[(doc, sec)]:
                        raise SystemExit(f'refused: {src_label} table line {line_no} sentence index out of range')
                    key = (doc, sec, sent)
                    if key in seen_keys:
                        raise SystemExit(f'refused: duplicate sentence key across pooled tables at {src_label} line {line_no}')
                    seen_keys.add(key)

                    role_cell = row['role']
                    if src_label == 'mv64':
                        role_cell, was_masked = d112p._mask_refute_if_present(role_cell)
                        if was_masked:
                            masked_refute += 1
                    counts_by_src[src_label] += 1

                    adapted = {
                        'doc': doc,
                        'section': sec,
                        'sentence': sent,
                        'area': row['area'],
                        'use': 'main',
                        'counts': True,
                        'top_up': [],
                        'fold': fold_of_doc[doc],
                        'role': role_cell,
                        'marks': row['marks'],
                    }
                    dst.write(json.dumps(adapted, ensure_ascii=False, allow_nan=False) + '\n')
                    slice_entries[f'{doc}\t{sec}\t{sent}'] = src_label
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(tbl_part, table_compat_path)

    mv75_3x_rows = counts_by_src['mv67'] + counts_by_src['mv64'] + counts_by_src['mv73']
    total_rows = mv75_3x_rows + counts_by_src['mv78']
    slice_map_path = out_dir / 'slice_map.json'
    slice_map_doc = {
        'version': 2,
        'groups': {'mv75_3x': list(MV75_3X_SLICES)},
        'counts': {
            'mv67': counts_by_src['mv67'],
            'mv64': counts_by_src['mv64'],
            'mv73': counts_by_src['mv73'],
            'mv75_3x': mv75_3x_rows,
            'mv78': counts_by_src['mv78'],
            'total': total_rows,
        },
        'entries': slice_entries,
    }
    mtm._atomic_json(slice_map_path, slice_map_doc)

    return {
        'sections_compat_path': sections_compat_path,
        'sections_compat_sha256': mtm._sha256_file(sections_compat_path),
        'table_compat_path': table_compat_path,
        'table_compat_sha256': mtm._sha256_file(table_compat_path),
        'slice_map_path': slice_map_path,
        'slice_map_sha256': mtm._sha256_file(slice_map_path),
        'mv67_sections': len(sec_keys_by_src['mv67']),
        'mv64_sections': len(sec_keys_by_src['mv64']),
        'mv73_sections': len(sec_keys_by_src['mv73']),
        'mv75_3x_unique_sections': len(mv75_sec_keys),
        'mv78_sections': len(sec_keys_by_src['mv78']),
        'shared_sections_75_78': shared_sections_75_78,
        'unique_sections': len(section_order),
        'total_context_sentences': total_context_sentences,
        'mv67_rows': counts_by_src['mv67'],
        'mv64_rows': counts_by_src['mv64'],
        'mv73_rows': counts_by_src['mv73'],
        'mv75_3x_rows': mv75_3x_rows,
        'mv78_rows': counts_by_src['mv78'],
        'total_rows': total_rows,
        'masked_refute_or_reject_rows': masked_refute,
        'mv75_docs_folds_preserved': len(fold_of_doc),
        'mv67_docs_folds_preserved': len(mv67_fold_of_doc),
        'mv73_docs_folds_preserved': len(mv73_docs),
        'mv78_docs_folds_preserved': len(mv78_docs),
        'mv64_only_docs_assigned': len(mv64_extra_docs),
        'fold_of_doc': fold_of_doc,
        'mv67_docs': set(mv67_fold_of_doc),
        'mv73_docs': mv73_docs,
        'mv78_docs': mv78_docs,
        'mv64_only_docs': set(mv64_extra_docs),
    }


def _summarize_pooled_5x_by_source(
    table_compat_path: Path,
    slice_map_path: Path,
    roles: list[str],
    marks: list[str],
    n_folds: int,
    mv67_docs: set[str],
    mv73_docs: set[str],
    mv78_docs: set[str],
) -> tuple[dict, dict]:
    """Compute per-fold source breakdown and per-head agreed positive counts across all 4 batches."""
    slice_entries = mtm._load_json(slice_map_path, 'slice_map.json')['entries']
    fold_src_docs = {f: {'mv67': set(), 'mv73': set(), 'mv78': set(), 'mv64_only': set()} for f in range(n_folds)}
    fold_src_sents = {f: {'mv67': 0, 'mv64': 0, 'mv73': 0, 'mv78': 0} for f in range(n_folds)}
    fold_src_secs = {f: set() for f in range(n_folds)}

    keys_all = ('pooled_5x', 'mv75_3x', 'mv67', 'mv64', 'mv73', 'mv78')
    role_agreed = {r: {k: 0 for k in keys_all} for r in roles}
    mark_agreed_yes = {m: {k: 0 for k in keys_all} for m in marks}
    head_agreed_total = {h: {k: 0 for k in keys_all} for h in ['role', *marks]}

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
            if doc in mv78_docs:
                fold_src_docs[fold]['mv78'].add(doc)

            in_3x = src in MV75_3X_SLICES
            rc = row['role']
            if rc['A'] == rc['B'] and rc['A'] is not None:
                role_agreed[rc['A']]['pooled_5x'] += 1
                role_agreed[rc['A']][src] += 1
                head_agreed_total['role']['pooled_5x'] += 1
                head_agreed_total['role'][src] += 1
                if in_3x:
                    role_agreed[rc['A']]['mv75_3x'] += 1
                    head_agreed_total['role']['mv75_3x'] += 1

            for m in marks:
                mc = row['marks'][m]
                if mc['A'] == mc['B'] and mc['A'] in ('yes', 'no'):
                    head_agreed_total[m]['pooled_5x'] += 1
                    head_agreed_total[m][src] += 1
                    if in_3x:
                        head_agreed_total[m]['mv75_3x'] += 1
                    if mc['A'] == 'yes':
                        mark_agreed_yes[m]['pooled_5x'] += 1
                        mark_agreed_yes[m][src] += 1
                        if in_3x:
                            mark_agreed_yes[m]['mv75_3x'] += 1

    fold_breakdown = {
        str(f): {
            'sections': len(fold_src_secs[f]),
            'mv67_documents': len(fold_src_docs[f]['mv67']),
            'mv73_documents': len(fold_src_docs[f]['mv73']),
            'mv78_documents': len(fold_src_docs[f]['mv78']),
            'mv64_only_documents': len(fold_src_docs[f]['mv64_only']),
            'mv67_sentences': fold_src_sents[f]['mv67'],
            'mv64_sentences': fold_src_sents[f]['mv64'],
            'mv73_sentences': fold_src_sents[f]['mv73'],
            'mv75_3x_sentences': fold_src_sents[f]['mv67'] + fold_src_sents[f]['mv64'] + fold_src_sents[f]['mv73'],
            'mv78_sentences': fold_src_sents[f]['mv78'],
        }
        for f in range(n_folds)
    }
    per_head_source = {
        'head_agreed_total': head_agreed_total,
        'role_agreed_by_class': role_agreed,
        'mark_agreed_yes': mark_agreed_yes,
    }
    return fold_breakdown, per_head_source


def build_config(
    report_marks: list[str],
    *,
    skip_marks: list[str] | None = None,
    encoder_cfg: dict | None = None,
    model_dir: Path = MODERNBERT_LARGE_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_LARGE_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json for MV-84 (settled 5x recipe)."""
    cfg = d112p3l.build_config(
        report_marks,
        skip_marks=skip_marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=model_files_sha256,
    )
    active_marks = [h for h in cfg['heads']['active'] if h != 'role']
    if not active_marks:
        raise SystemExit('refused: MV-84 requires active mark heads')
    if 'boosted' not in active_marks:
        raise SystemExit('refused: MV-84 requires active boosted mark head for mark_pos_weights')

    cfg['arms'] = list(ARMS)
    cfg['input']['include_heading_and_para_marks'] = INCLUDE_HEADING_AND_PARA_MARKS
    cfg['heads']['loss_weights'] = {
        'role': ROLE_LOSS_WEIGHT,
        **{m: TOTAL_MARK_LOSS_WEIGHT / len(active_marks) for m in active_marks},
    }
    cfg['heads']['mark_pos_weights'] = dict(MV84_MARK_POS_WEIGHTS)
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
    """Build exact MV-84 Step 2 parallel dual-3090 fit, predict, read, compare, and serve commands."""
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
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 180m '
            f'-n "embed-write MV-84 fit folds 0 1 2" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds 0 1 2'
        ),
        'fit_3090_folds_3_4': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 150m '
            f'-n "embed-write MV-84 fit folds 3 4" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds 3 4'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 20m '
            f'-n "embed-write MV-84 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-84 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'compare': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 10m '
            f'-n "embed-write MV-84 compare" -- '
            f'{py_gate} -m experiments.d112_pooled_5x_large_rehearsal compare '
            f'--out {out_str} --write {out_str}/compare.json'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m '
            f'-n "embed-write MV-84 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:12GB -c cpu:2 -e 15m '
            f'-n "embed-write MV-84 serve score" -- '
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
    expected_mv78_sha256: dict[str, str] | None = MV78_SHA256,
    expected_mv82_compat_sha256: dict[str, str] | None = MV82_COMPAT_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_LARGE_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-84 Step 1 freeze (0 fits, 0 LLM requests, $0.00 USD) and write 7 private files + preregistration."""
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
    pooled_info = build_pooled_5x_compat(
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

    report_compat = {
        'adapter': 'mv84_pooled_5x_large_mv67_mv64_mv73_mv78_to_move_tagger_multi_report_compat_v1',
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
    fold_breakdown, per_head_source = _summarize_pooled_5x_by_source(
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
        'version': 'pooled-5x-large-settled-v2-v3-v4rollup-mv78',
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
            'version': 'pooled-5x-large-settled-v2-v3-v4rollup-mv78',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                '5x pooled ModernBERT-large (395M, lr=5e-5, epochs=24, max_replacements=3, '
                'arms=[shared], include_heading_and_para_marks=false, 1:1 loss_weights, '
                'mark_pos_weights={boosted: 10.0} only) pooling MV-64 + MV-67 + MV-73 rolled-up + '
                'MV-78 (6,037 zero-overlap eval sentences across 24 docs / 327 unique sections / 353 units; '
                '24/24 + 9/9 verbatim folds; 0 pairwise overlap across all 6 pairs). NOT MV-46 '
                'operator-edited scheme and decides nothing for MV-33, MV-43, MV-44, or MV-46. '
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
    bar = float(plan_obj.config['evaluation']['min_train_floor'])
    k_need = len(plan_obj.config['training']['seeds'])
    selected = pred_meta.get('selected_models')
    if not isinstance(selected, dict) or not selected:
        raise SystemExit('refused: MV-84 predictions.json missing non-empty selected_models for shared train_floor check')

    meta_cache: dict[tuple[int, str], dict] = {}
    min_by_head: dict[str, float] = {}
    failures: list[dict] = []
    checked_slots = 0

    for h in plan_obj.active_heads:
        head_key = f'shared__{h}'
        by_fold = selected.get(head_key)
        if not isinstance(by_fold, dict):
            raise SystemExit(f'refused: MV-84 predictions.json selected_models missing {head_key}')
        head_min = float('inf')
        for f in range(plan_obj.folds):
            entries = by_fold.get(str(f))
            if not isinstance(entries, list) or len(entries) != k_need:
                raise SystemExit(
                    f'refused: MV-84 selected_models[{head_key}][{f}] expected {k_need} entries, '
                    f'got {len(entries) if isinstance(entries, list) else type(entries).__name__}'
                )
            for entry in entries:
                seed = entry.get('seed')
                stem = entry.get('stem')
                if not isinstance(stem, str) or not stem:
                    raise SystemExit(f'refused: MV-84 selected_models[{head_key}][{f}] missing model stem')
                cache_key = (f, stem)
                if cache_key not in meta_cache:
                    meta_path = Path(run_dir) / f'fold-{f}' / f'{stem}.json'
                    if not meta_path.is_file():
                        raise SystemExit(f'refused: MV-84 selected model metadata missing: {meta_path}')
                    m_obj = mtm._load_json(meta_path, f'fold-{f}/{stem}.json')
                    if m_obj.get('plan_sha256') != plan_sha:
                        raise SystemExit(f'refused: MV-84 fold-{f}/{stem}.json plan_sha256 mismatch')
                    if m_obj.get('arm') != 'shared' or m_obj.get('fold') != f or m_obj.get('seed') != seed:
                        raise SystemExit(f'refused: MV-84 fold-{f}/{stem}.json arm/fold/seed mismatch')
                    if m_obj.get('finite') is not True:
                        raise SystemExit(f'refused: MV-84 fold-{f}/{stem}.json reports finite != true')
                    if entry.get('weights_sha256') and m_obj.get('weights_sha256') != entry['weights_sha256']:
                        raise SystemExit(f'refused: MV-84 fold-{f}/{stem}.json weights_sha256 mismatch')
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
            f'refused: MV-84 shared train_floor check failed ({len(failures)} slot(s) below {bar:.2f}; '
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


def _align_slices_eval_pairs(
    *,
    subset_name: str,
    target_slices: tuple[str, ...] | set[str] | str | None,
    pooled_plan: mtm.Plan,
    base_plan: mtm.Plan,
    slice_entries: dict[str, str],
    require_identical_folds: bool,
) -> tuple[list[tuple[str, int, int]], set[str], bool]:
    """Align eval sentences between two plans on all slices (None), one slice (str), or a slice group."""
    pooled_idx_map = d112p._plan_key_to_index(pooled_plan)
    base_idx_map = d112p._plan_key_to_index(base_plan)

    if target_slices is None:
        allowed = None
    elif isinstance(target_slices, str):
        allowed = {target_slices}
    else:
        allowed = set(target_slices)

    keys: list[tuple[str, str, int]] = []
    for k_str, src in slice_entries.items():
        if allowed is not None and src not in allowed:
            continue
        doc, sec, sent_s = k_str.split('\t')
        keys.append((doc, sec, int(sent_s)))
    if not keys:
        raise SystemExit(f'refused: slice_map has no entries for {subset_name}')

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
    slice_label: str,
    target_slices: tuple[str, ...] | set[str] | str | None,
    pooled_plan: mtm.Plan,
    pooled_npz,
    base_plan: mtm.Plan,
    base_npz,
    slice_entries: dict[str, str],
    require_identical_folds: bool,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Paired document-level bootstrap comparing all 10 shared__* heads (MV-84 minus baseline)."""
    aligned_pairs, subset_docs, folds_identical = _align_slices_eval_pairs(
        subset_name=subset_name,
        target_slices=target_slices,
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
            raise SystemExit(f'refused: MV-84 predictions.npz missing {arr_key}')
        if arr_key not in base_npz:
            raise SystemExit(f'refused: {subset_name} baseline predictions.npz missing {arr_key}')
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
        'slice': slice_label,
        'documents': len(subset_docs),
        'aligned_eval_sentences': len(aligned_pairs),
        'folds_identical': folds_identical,
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_seed': bootstrap_seed,
        'metrics': metrics_out,
    }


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
    aligned_pairs, subset_docs, folds_identical = _align_slices_eval_pairs(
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

        mv84_best_mode = _select_best_mode(pk0_full, pko_full)
        baseline_best_mode = _select_best_mode(bk0_full, bko_full)
        p_best_pred = p_pred_050 if mv84_best_mode == '0.50' else p_pred_oof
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
                'mv84_kappa_050': pk0,
                'baseline_kappa_050': bk0,
                'delta_050': pk0 - bk0,
                'mv84_kappa_oof': pko,
                'baseline_kappa_oof': bko,
                'delta_oof': pko - bko,
                'mv84_best_kappa': p_best,
                'baseline_best_kappa': b_best,
                'delta_best': p_best - b_best,
                'mv84_pr_auc': p_ap,
                'baseline_pr_auc': b_ap,
                'delta_pr_auc': p_ap - b_ap,
            }

        boot = mtm._bootstrap_ci(eval_docs, bootstrap_draws, bootstrap_seed + offset, _metric_fn)
        p_roc = d112cal.roc_auc_score(p_yes, y_true)
        b_roc = d112cal.roc_auc_score(b_yes, y_true)

        marks_out[mark] = {
            'agreed_sentences': len(eval_docs),
            'agreed_yes': int(y_true.sum()),
            'mv84_best_mode': mv84_best_mode,
            'baseline_best_mode': baseline_best_mode,
            'mv84_fold_thresholds': p_fold_t,
            'baseline_fold_thresholds': b_fold_t,
            'mv84_kappa_050': boot['mv84_kappa_050'],
            'baseline_kappa_050': boot['baseline_kappa_050'],
            'delta_050': boot['delta_050'],
            'mv84_kappa_oof': boot['mv84_kappa_oof'],
            'baseline_kappa_oof': boot['baseline_kappa_oof'],
            'delta_oof': boot['delta_oof'],
            'mv84_best_kappa': boot['mv84_best_kappa'],
            'baseline_best_kappa': boot['baseline_best_kappa'],
            'delta_best': boot['delta_best'],
            'mv84_pr_auc': boot['mv84_pr_auc'],
            'baseline_pr_auc': boot['baseline_pr_auc'],
            'delta_pr_auc': boot['delta_pr_auc'],
            'mv84_roc_auc': p_roc,
            'baseline_roc_auc': b_roc,
            'delta_roc_auc': (p_roc - b_roc) if (p_roc is not None and b_roc is not None) else None,
            'mv84_classification_050': d112cal.classification_metrics(p_pred_050, y_true),
            'mv84_classification_oof': d112cal.classification_metrics(p_pred_oof, y_true),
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


def _compare_mv78_vs_mv82_mv76(
    *,
    pooled_plan: mtm.Plan,
    pooled_npz,
    mv82_dir: Path,
    slice_entries: dict[str, str],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> tuple[dict, dict[str, str]]:
    """Paired document-level bootstrap comparing MV-84 CV on MV-78 vs audited MV-82 zero-shot MV-76."""
    mv82_dir = Path(mv82_dir)
    frz_path = mv82_dir / 'freeze.json'
    tbl_path = mv82_dir / 'table_compat.jsonl'
    meta_path = mv82_dir / 'score_meta.json'
    npz_path = mv82_dir / 'mv76_predictions.npz'
    for p, label in (
        (frz_path, 'mv82/freeze.json'),
        (tbl_path, 'mv82/table_compat.jsonl'),
        (meta_path, 'mv82/score_meta.json'),
        (npz_path, 'mv82/mv76_predictions.npz'),
    ):
        if not p.is_file():
            raise SystemExit(f'refused: {label} is missing: {p}')

    frz_sha = mtm._sha256_file(frz_path)
    npz_sha = mtm._sha256_file(npz_path)
    score_meta = mtm._load_json(meta_path, 'mv82/score_meta.json')
    if score_meta.get('complete') is not True:
        raise SystemExit('refused: mv82/score_meta.json reports complete != true')
    if score_meta.get('freeze_sha256') != frz_sha:
        raise SystemExit('refused: mv82/score_meta.json freeze_sha256 mismatch')
    if score_meta.get('mv76_predictions_sha256') != npz_sha:
        raise SystemExit('refused: mv82/score_meta.json mv76_predictions_sha256 mismatch')

    mv82_rows = d112ext._read_jsonl(tbl_path, 'mv82/table_compat.jsonl')
    if score_meta.get('n_eval_sentences') != len(mv82_rows):
        raise SystemExit('refused: mv82/score_meta.json n_eval_sentences mismatch')

    mv82_idx_map: dict[tuple[str, str, int], int] = {}
    for i, r in enumerate(mv82_rows):
        mv82_idx_map[(r['doc'], r['section'], int(r['sentence']))] = i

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
            raise SystemExit('refused: mv78_subset_vs_mv82_mv76 key missing from MV-84 plan')
        if key not in mv82_idx_map:
            raise SystemExit('refused: mv78_subset_vs_mv82_mv76 key missing from MV-82 table_compat')
        gp = pooled_idx_map[key]
        gb = mv82_idx_map[key]
        if pooled_plan.fold_of_doc[doc] != mv82_rows[gb]['mv75_fold']:
            raise SystemExit('refused: mv78_subset_vs_mv82_mv76 fold mismatch between MV-84 and MV-82')
        subset_docs.add(doc)
        if pooled_plan.eval_mask[gp]:
            aligned_pairs.append((doc, gp, gb))

    heads = ['role', *pooled_plan.marks]
    metrics_out: dict[str, dict] = {}
    with np.load(npz_path) as mv82_npz:
        for offset, head in enumerate(heads):
            arr_key = f'shared__{head}'
            if arr_key not in pooled_npz:
                raise SystemExit(f'refused: MV-84 predictions.npz missing {arr_key}')
            if arr_key not in mv82_npz:
                raise SystemExit(f'refused: MV-82 mv76_predictions.npz missing {arr_key}')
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
                    raise SystemExit(f'refused: mv78_subset_vs_mv82_mv76 truth mismatch for {head}')
                eval_docs.append(doc)
                eval_truth.append(tp)
                p_indices.append(gp)
                b_indices.append(gb)

            if not eval_docs:
                raise SystemExit(f'refused: mv78_subset_vs_mv82_mv76 has zero aligned agreed sentences for {arr_key}')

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

    block = {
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
        'mv82_mv76_predictions_sha256': npz_sha,
    }
    return block, hashes


def _evaluate_pooled_5x_full_calibration(
    *,
    pooled_plan: mtm.Plan,
    pooled_npz,
    bootstrap_draws: int,
    role_bootstrap_seed: int,
    marks_bootstrap_seed: int,
) -> dict:
    """Full 5x shared__role + strict nested-CV per-mark threshold calibration across all 9 marks."""
    eval_indices = [i for i, flag in enumerate(pooled_plan.eval_mask) if flag]
    if not eval_indices:
        raise SystemExit('refused: MV-84 plan has zero eval sentences')

    # Full 5x shared__role
    role_key = 'shared__role'
    if role_key not in pooled_npz:
        raise SystemExit(f'refused: MV-84 predictions.npz missing {role_key}')
    p_role = pooled_npz[role_key]
    if not np.all(np.isfinite(p_role)):
        raise SystemExit(f'refused: non-finite probabilities for {role_key}')

    role_docs: list[str] = []
    role_truth: list[str] = []
    role_idx: list[int] = []
    for gp in eval_indices:
        t = pooled_plan.truth['role'][gp]
        if t is None:
            continue
        role_docs.append(pooled_plan.doc_of_sent[gp])
        role_truth.append(t)
        role_idx.append(gp)
    if not role_docs:
        raise SystemExit('refused: MV-84 full 5x has zero agreed role sentences')

    role_preds = mtm._predicted_classes(p_role[:, role_idx, :].mean(axis=0), pooled_plan.head_classes['role'])
    role_boot = mtm._bootstrap_ci(
        role_docs,
        bootstrap_draws,
        role_bootstrap_seed,
        lambda w: {'kappa': mi.kappa(role_preds, role_truth, w)},
    )['kappa']

    # Strict nested-CV calibration on all 9 marks
    marks_out: dict[str, dict] = {}
    for offset, mark in enumerate(pooled_plan.marks):
        arr_key = f'shared__{mark}'
        if arr_key not in pooled_npz:
            raise SystemExit(f'refused: MV-84 predictions.npz missing {arr_key}')
        p_full = pooled_npz[arr_key]
        if not np.all(np.isfinite(p_full)):
            raise SystemExit(f'refused: non-finite probabilities for {arr_key}')

        m_docs: list[str] = []
        m_truth_int: list[int] = []
        m_idx: list[int] = []
        for gp in eval_indices:
            t = pooled_plan.truth[mark][gp]
            if t is None:
                continue
            m_docs.append(pooled_plan.doc_of_sent[gp])
            m_truth_int.append(1 if t == 'yes' else 0)
            m_idx.append(gp)
        if not m_docs:
            raise SystemExit(f'refused: MV-84 full 5x has zero agreed sentences for {mark}')

        y_true = np.asarray(m_truth_int, dtype=np.int8)
        fold_arr = np.asarray([pooled_plan.fold_of_doc[d] for d in m_docs], dtype=np.int64)
        mean_probs = p_full[:, m_idx, :].mean(axis=0)
        yes_idx = pooled_plan.head_classes[mark].index('yes')
        p_yes = np.asarray(mean_probs[:, yes_idx], dtype=np.float64)

        pred_050 = np.asarray(
            [1 if c == 'yes' else 0 for c in mtm._predicted_classes(mean_probs, pooled_plan.head_classes[mark])],
            dtype=np.int8,
        )
        fold_t, pred_oof = d112cal.nested_cv_calibrate(
            p_yes, y_true, fold_arr, n_folds=pooled_plan.folds, grid=THRESHOLD_GRID
        )

        def _metric_fn(weights):
            k0 = d112cal.binary_kappa(pred_050, y_true, weights)
            ko = d112cal.binary_kappa(pred_oof, y_true, weights)
            return {'kappa_050': k0, 'kappa_oof': ko, 'delta_oof_vs_050': ko - k0}

        boot = mtm._bootstrap_ci(m_docs, bootstrap_draws, marks_bootstrap_seed + offset, _metric_fn)
        marks_out[mark] = {
            'agreed_sentences': len(m_docs),
            'agreed_yes': int(y_true.sum()),
            'fold_thresholds': fold_t,
            'kappa_050': boot['kappa_050'],
            'kappa_oof': boot['kappa_oof'],
            'delta_oof_vs_050': boot['delta_oof_vs_050'],
            'classification_050': d112cal.classification_metrics(pred_050, y_true),
            'classification_oof': d112cal.classification_metrics(pred_oof, y_true),
            'threshold_free': {
                'pr_auc': d112cal.average_precision_score(p_yes, y_true),
                'roc_auc': d112cal.roc_auc_score(p_yes, y_true),
                'brier': d112cal.brier_score(p_yes, y_true),
                'ece_10': d112cal.expected_calibration_error(p_yes, y_true, n_bins=10),
            },
        }

    return {
        'slice': 'pooled_5x',
        'documents': len(pooled_plan.fold_of_doc),
        'eval_sentences': len(eval_indices),
        'bootstrap_draws': bootstrap_draws,
        'role_bootstrap_seed': role_bootstrap_seed,
        'marks_bootstrap_seed': marks_bootstrap_seed,
        'threshold_grid_size': len(THRESHOLD_GRID),
        'shared__role': role_boot,
        'marks': marks_out,
    }


def evaluate_verdicts(
    *,
    shared_train_floor: dict,
    mv75_3x_subset_vs_mv76: dict,
    mv78_subset_vs_mv82_mv76: dict,
    pooled_5x_full_calibration: dict,
) -> dict:
    """Evaluate pre-registered exhaustive MV-84 decision rule."""
    train_floor_ok = bool(isinstance(shared_train_floor, dict) and shared_train_floor.get('ok') is True)

    sh_76 = (
        mv75_3x_subset_vs_mv76['shared_heads']['metrics']
        if isinstance(mv75_3x_subset_vs_mv76, dict) and 'shared_heads' in mv75_3x_subset_vs_mv76
        else mv75_3x_subset_vs_mv76.get('metrics', {})
    )
    if not isinstance(sh_76, dict) or 'shared__role' not in sh_76:
        raise SystemExit('refused: evaluate_verdicts requires mv75_3x_subset_vs_mv76 shared_heads with shared__role')

    rare_76 = mv75_3x_subset_vs_mv76.get('rare_marks_calibrated', {}).get('marks', {})
    if not isinstance(rare_76, dict):
        raise SystemExit('refused: evaluate_verdicts requires mv75_3x_subset_vs_mv76 rare_marks_calibrated.marks')

    mv78_metrics = mv78_subset_vs_mv82_mv76.get('metrics', {})
    if not isinstance(mv78_metrics, dict) or 'shared__role' not in mv78_metrics:
        raise SystemExit('refused: evaluate_verdicts requires mv78_subset_vs_mv82_mv76 metrics with shared__role')

    cal_marks = pooled_5x_full_calibration.get('marks', {})
    if not isinstance(cal_marks, dict):
        raise SystemExit('refused: evaluate_verdicts requires pooled_5x_full_calibration.marks')

    role_76 = sh_76['shared__role']
    role_76_delta = role_76['delta']['figure']
    role_76_ci_lo, role_76_ci_hi = role_76['delta']['interval']
    role_safe = _finite_ge(role_76_ci_hi, -0.02)

    passing_status: dict[str, dict] = {}
    unsafe_passing_marks: list[str] = []
    for m in PASSING_MARKS:
        key = f'shared__{m}'
        if key not in sh_76:
            raise SystemExit(f'refused: evaluate_verdicts missing {key} in mv75_3x_subset_vs_mv76')
        m_blk = sh_76[key]
        mv84_k = m_blk['pooled']['figure']
        d_hi = m_blk['delta']['interval'][1]
        safe = _finite_ge(mv84_k, 0.60) and _finite_ge(d_hi, -0.02)
        passing_status[m] = {
            'mv84_kappa': mv84_k,
            'delta_vs_mv76_ci_hi': d_hi,
            'safe': safe,
        }
        if not safe:
            unsafe_passing_marks.append(m)

    non_regression_safe = role_safe and (len(unsafe_passing_marks) == 0)

    sig_marks_vs_mv76: list[str] = []
    for m in D112_V3_MARKS:
        key = f'shared__{m}'
        if key not in sh_76:
            raise SystemExit(f'refused: evaluate_verdicts missing {key} in mv75_3x_subset_vs_mv76')
        if _finite_gt(sh_76[key]['delta']['interval'][0], 0.0):
            sig_marks_vs_mv76.append(m)

    mv78_role_ci_lo, mv78_role_ci_hi = mv78_metrics['shared__role']['delta']['interval']

    role_3x_beats_mv76 = _finite_gt(role_76_ci_lo, 0.0)
    marks_3x_beats_mv76 = len(sig_marks_vs_mv76) >= 3
    mv78_beats_mv82_without_3x_drop = _finite_gt(mv78_role_ci_lo, 0.0) and _finite_ge(role_76_delta, 0.0)

    scales_beyond = (
        train_floor_ok
        and non_regression_safe
        and (role_3x_beats_mv76 or marks_3x_beats_mv76 or mv78_beats_mv82_without_3x_drop)
    )

    boosted_pr_lo = rare_76.get('boosted', {}).get('delta_pr_auc', {}).get('interval', [None, None])[0]
    scope_pr_lo = rare_76.get('scope_or_limitation', {}).get('delta_pr_auc', {}).get('interval', [None, None])[0]
    boosted_pr_gain = _finite_gt(boosted_pr_lo, 0.0)
    scope_pr_gain = _finite_gt(scope_pr_lo, 0.0)

    cal_gain_passing_marks = [
        m for m in PASSING_MARKS
        if _finite_gt(cal_marks.get(m, {}).get('delta_oof_vs_050', {}).get('interval', [None, None])[0], 0.0)
    ]

    matches_with_gain = (
        (not scales_beyond)
        and train_floor_ok
        and non_regression_safe
        and (boosted_pr_gain or scope_pr_gain or len(cal_gain_passing_marks) >= 1)
    )

    if scales_beyond:
        verdict = 'scales_beyond_3x'
    elif matches_with_gain:
        verdict = 'matches_3x_with_rare_or_calibrated_gain'
    else:
        verdict = 'no_gain_over_3x_or_regressed'

    return {
        'verdict': verdict,
        'shared_train_floor_ok': train_floor_ok,
        'non_regression_safe': non_regression_safe,
        'role_safe': role_safe,
        'unsafe_passing_marks': unsafe_passing_marks,
        'role_3x_beats_mv76': role_3x_beats_mv76,
        'sig_marks_vs_mv76_050': sig_marks_vs_mv76,
        'mv78_beats_mv82_without_3x_drop': mv78_beats_mv82_without_3x_drop,
        'boosted_pr_auc_vs_mv76_gain': boosted_pr_gain,
        'scope_pr_auc_vs_mv76_gain': scope_pr_gain,
        'calibrated_gain_passing_marks_5x': cal_gain_passing_marks,
        'role_summary': {
            'mv75_3x_vs_mv76_delta': role_76_delta,
            'mv75_3x_vs_mv76_ci': [role_76_ci_lo, role_76_ci_hi],
            'mv78_vs_mv82_ci': [mv78_role_ci_lo, mv78_role_ci_hi],
        },
        'passing_marks_status': passing_status,
        'rule_thresholds': copy.deepcopy(STEP2_VERDICT_RULE),
    }


def compare(
    *,
    pooled_dir: Path = OUT,
    mv76_dir: Path = MV76_DIR,
    mv81_dir: Path = MV81_DIR,
    mv75_dir: Path = MV75_DIR,
    mv74_dir: Path = MV74_DIR,
    mv69_dir: Path = MV69_DIR,
    mv82_dir: Path = MV82_DIR,
    bootstrap_draws: int = 2000,
    out_path: Path | None = None,
) -> dict:
    """Run all 6 pre-registered MV-84 Step 2 comparisons, shared train_floor check, and exhaustive verdict."""
    pooled_dir = Path(pooled_dir)
    mv76_dir = Path(mv76_dir)
    mv81_dir = Path(mv81_dir)
    mv75_dir = Path(mv75_dir)
    mv74_dir = Path(mv74_dir)
    mv69_dir = Path(mv69_dir)
    mv82_dir = Path(mv82_dir)

    pooled_plan, pooled_plan_sha = mtm._planned(pooled_dir)
    mv76_plan, mv76_plan_sha = _load_archived_plan(mv76_dir, 'mv76')
    mv81_plan, mv81_plan_sha = _load_archived_plan(mv81_dir, 'mv81')
    mv75_plan, mv75_plan_sha = _load_archived_plan(mv75_dir, 'mv75')
    mv74_plan, mv74_plan_sha = _load_archived_plan(mv74_dir, 'mv74')
    mv69_plan, mv69_plan_sha = _load_archived_plan(mv69_dir, 'mv69')

    slice_map = mtm._load_json(pooled_dir / 'slice_map.json', 'slice_map.json')
    slice_entries = slice_map.get('entries')
    if not isinstance(slice_entries, dict) or not slice_entries:
        raise SystemExit('refused: slice_map.json is missing or empty')

    plan_sha = {
        'mv84': pooled_plan_sha,
        'mv76': mv76_plan_sha,
        'mv81': mv81_plan_sha,
        'mv75': mv75_plan_sha,
        'mv74': mv74_plan_sha,
        'mv69': mv69_plan_sha,
    }
    pred_sha = {
        'mv84': d112p3._verify_predictions_metadata(pooled_dir, 'mv84', pooled_plan_sha),
        'mv76': d112p3._verify_predictions_metadata(mv76_dir, 'mv76', mv76_plan_sha),
        'mv81': d112p3._verify_predictions_metadata(mv81_dir, 'mv81', mv81_plan_sha),
        'mv75': d112p3._verify_predictions_metadata(mv75_dir, 'mv75', mv75_plan_sha),
        'mv74': d112p3._verify_predictions_metadata(mv74_dir, 'mv74', mv74_plan_sha),
        'mv69': d112p3._verify_predictions_metadata(mv69_dir, 'mv69', mv69_plan_sha),
    }

    mv84_pred_meta = mtm._load_json(pooled_dir / 'predictions.json', 'mv84 predictions.json')
    shared_train_floor = verify_shared_train_floor(pooled_dir, pooled_plan, pooled_plan_sha, mv84_pred_meta)

    comparisons: dict[str, dict] = {}
    with (
        np.load(pooled_dir / 'predictions.npz') as npz_mv84,
        np.load(mv76_dir / 'predictions.npz') as npz_mv76,
        np.load(mv81_dir / 'predictions.npz') as npz_mv81,
        np.load(mv75_dir / 'predictions.npz') as npz_mv75,
        np.load(mv74_dir / 'predictions.npz') as npz_mv74,
        np.load(mv69_dir / 'predictions.npz') as npz_mv69,
    ):
        # 1. mv75_3x_subset_vs_mv76
        comparisons['mv75_3x_subset_vs_mv76'] = {
            'shared_heads': _compare_shared_heads(
                subset_name='mv75_3x_subset_vs_mv76',
                slice_label='mv75_3x',
                target_slices=MV75_3X_SLICES,
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv84,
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
                pooled_npz=npz_mv84,
                base_plan=mv76_plan,
                base_npz=npz_mv76,
                slice_entries=slice_entries,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            ),
        }

        # 2. mv75_3x_subset_vs_mv81
        comparisons['mv75_3x_subset_vs_mv81'] = {
            'shared_heads': _compare_shared_heads(
                subset_name='mv75_3x_subset_vs_mv81',
                slice_label='mv75_3x',
                target_slices=MV75_3X_SLICES,
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv84,
                base_plan=mv81_plan,
                base_npz=npz_mv81,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            ),
            'rare_marks_calibrated': _compare_rare_marks_calibrated(
                subset_name='mv75_3x_subset_vs_mv81_rare',
                target_slices=MV75_3X_SLICES,
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv84,
                base_plan=mv81_plan,
                base_npz=npz_mv81,
                slice_entries=slice_entries,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
            ),
        }

        # 3. mv75_3x_subset_vs_mv75
        comparisons['mv75_3x_subset_vs_mv75'] = _compare_shared_heads(
            subset_name='mv75_3x_subset_vs_mv75',
            slice_label='mv75_3x',
            target_slices=MV75_3X_SLICES,
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv84,
            base_plan=mv75_plan,
            base_npz=npz_mv75,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv75_3x'],
        )

        # 4. mv67_subset_scaling_curve (vs mv69, mv74, mv75, mv76)
        comparisons['mv67_subset_scaling_curve'] = {
            'vs_mv69': _compare_shared_heads(
                subset_name='mv67_subset_vs_mv69',
                slice_label='mv67',
                target_slices='mv67',
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv84,
                base_plan=mv69_plan,
                base_npz=npz_mv69,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            ),
            'vs_mv74': _compare_shared_heads(
                subset_name='mv67_subset_vs_mv74',
                slice_label='mv67',
                target_slices='mv67',
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv84,
                base_plan=mv74_plan,
                base_npz=npz_mv74,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            ),
            'vs_mv75': _compare_shared_heads(
                subset_name='mv67_subset_vs_mv75',
                slice_label='mv67',
                target_slices='mv67',
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv84,
                base_plan=mv75_plan,
                base_npz=npz_mv75,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            ),
            'vs_mv76': _compare_shared_heads(
                subset_name='mv67_subset_vs_mv76',
                slice_label='mv67',
                target_slices='mv67',
                pooled_plan=pooled_plan,
                pooled_npz=npz_mv84,
                base_plan=mv76_plan,
                base_npz=npz_mv76,
                slice_entries=slice_entries,
                require_identical_folds=True,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            ),
        }

        # 5. mv78_subset_vs_mv82_mv76
        mv78_cmp, mv82_hashes = _compare_mv78_vs_mv82_mv76(
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv84,
            mv82_dir=mv82_dir,
            slice_entries=slice_entries,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['mv78_subset'],
        )
        comparisons['mv78_subset_vs_mv82_mv76'] = mv78_cmp
        pred_sha['mv82_mv76'] = mv82_hashes['mv82_mv76_predictions_sha256']
        plan_sha['mv82_freeze'] = mv82_hashes['mv82_freeze_sha256']

        # 6. pooled_5x_full_calibration
        comparisons['pooled_5x_full_calibration'] = _evaluate_pooled_5x_full_calibration(
            pooled_plan=pooled_plan,
            pooled_npz=npz_mv84,
            bootstrap_draws=bootstrap_draws,
            role_bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_5x'],
            marks_bootstrap_seed=SUBSET_BOOTSTRAP_SEEDS['pooled_5x_calibration'],
        )

    verdict = evaluate_verdicts(
        shared_train_floor=shared_train_floor,
        mv75_3x_subset_vs_mv76=comparisons['mv75_3x_subset_vs_mv76'],
        mv78_subset_vs_mv82_mv76=comparisons['mv78_subset_vs_mv82_mv76'],
        pooled_5x_full_calibration=comparisons['pooled_5x_full_calibration'],
    )

    result = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'mark_pos_weights': dict(MV84_MARK_POS_WEIGHTS),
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
    d112m._assert_no_private_leak(result, forbidden, 'MV-84 comparison')
    json.dumps(result, ensure_ascii=False, allow_nan=False)

    if out_path is not None:
        mtm._atomic_json(Path(out_path), result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-84: D-112 5x pooled ModernBERT-large multi-head rehearsal freeze & compare.'
    )
    sub = parser.add_subparsers(dest='stage', required=True)

    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv64-dir', type=Path, default=MV64_DIR)
    p_freeze.add_argument('--mv67-dir', type=Path, default=MV67_DIR)
    p_freeze.add_argument('--mv73-dir', type=Path, default=MV73_DIR)
    p_freeze.add_argument('--mv78-dir', type=Path, default=MV78_DIR)
    p_freeze.add_argument('--mv82-dir', type=Path, default=MV82_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_LARGE_DIR)
    p_freeze.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
    p_freeze.add_argument('--mv69-table-compat', type=Path, default=MV69_DIR / 'table_compat.jsonl')
    p_freeze.add_argument('--mv74-table-compat', type=Path, default=MV74_DIR / 'table_compat.jsonl')
    p_freeze.add_argument('--out', type=Path, default=OUT)
    p_freeze.add_argument('--record', type=Path, default=RECORD)

    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('--out', type=Path, default=OUT)
    p_cmp.add_argument('--mv76-dir', type=Path, default=MV76_DIR)
    p_cmp.add_argument('--mv81-dir', type=Path, default=MV81_DIR)
    p_cmp.add_argument('--mv75-dir', type=Path, default=MV75_DIR)
    p_cmp.add_argument('--mv74-dir', type=Path, default=MV74_DIR)
    p_cmp.add_argument('--mv69-dir', type=Path, default=MV69_DIR)
    p_cmp.add_argument('--mv82-dir', type=Path, default=MV82_DIR)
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
            mv81_dir=args.mv81_dir,
            mv75_dir=args.mv75_dir,
            mv74_dir=args.mv74_dir,
            mv69_dir=args.mv69_dir,
            mv82_dir=args.mv82_dir,
            bootstrap_draws=args.bootstrap_draws,
            out_path=args.write,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
