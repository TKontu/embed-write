"""MV-75 Step 1: review-gated freeze of D-112 3x pooled-data scaling (MV-64 + MV-67 + MV-73 rolled-up) rehearsal.

Pools D-023-audited MV-64 (24 non-MV-33 discovery docs, 7 areas, 61 sections, 1,220 sentences),
MV-67 (14 subset docs, 5 areas, 62 sections, 1,212 sentences), and MV-73 rolled-up (13 subset docs,
5 areas, 66 sections, 1,201 sentences; 0 pairwise sentence-key overlap across all 3 pairs,
10/10 64∩67, 10/10 64∩73, and 13/13 67∩73 exact shared-section canonical match -> 160 unique
sections, 3,633 sentences) under MV-69/MV-74's balanced-loss multi-head ``ModernBERT-base`` recipe
(``loss_weights = {"role": 1.0, <each of 9 marks>: 1/9}``, sum ``2.0``, ``skip_marks = []``,
``arms = ["shared", "only:role"]``, ``lr = 1e-4``, ``epochs = 24``, ``warmup_share = 0.1``,
``stall = {epoch_share: 0.5, threshold: 0.95, max_replacements: 2}``) and fresh MV-75 seeds
(``75001..75005``; subset bootstrap seeds ``75100`` [MV-67], ``75200`` [MV-64], ``75300`` [MV-73]).

Preserves all 24/24 MV-74 document fold assignments verbatim (14/14 MV-67 docs with ``seed = 67004``,
which automatically covers all 13/13 MV-73 docs, plus 10/10 MV-64-only docs with ``seed = 74000``),
completing the exact ``1x (MV-69) -> 2x (MV-74) -> 3x (MV-75)`` paired data-scaling curve with zero
document leakage. Drops MV-64's retired v2 role ``refute_or_reject`` cleanly by masking its role cell
(``{"A": None, "B": None, "soft": None}``) while preserving all 9 shared marks verbatim.

Strictly LLM-built provisional rehearsal (D-110, D-112, D-034) — NOT MV-46's final operator-edited
scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or
MV-46. Step 1 runs ZERO GPU fits and sends ZERO model requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_pooled_3x_rehearsal freeze --out /work/embed-write/output/moves/mv75-r313
    python -m experiments.d112_pooled_3x_rehearsal compare --out /work/embed-write/output/moves/mv75-r313

Reuses verified helpers from ``experiments.d112_pooled_scaling_rehearsal``,
``experiments.d112_v3_multihead_rehearsal``, ``experiments.d112_v2_balanced_loss_rehearsal``, and
``experiments.d112_v2_multihead_rehearsal`` without modifying any of them, and delegates
tokenization/plan to unmodified ``experiments.move_tagger_multi.plan``.
Memory: O(3,633) sentences (streams ``table.jsonl`` / ``table_rolled_up.jsonl`` and ``sections.jsonl``).
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_inventory as mi
from experiments import preregistration

ROW = 'MV-75'
GATE = 'd112_pooled_3x_rehearsal'
MV64_DIR = d112p.MV64_DIR
MV67_DIR = d112p.MV67_DIR
MV73_DIR = Path('/work/embed-write/output/moves/mv73-r313')
MV68_DIR = d112p.MV68_DIR
MV69_DIR = d112p.MV69_DIR
MV74_DIR = d112p.OUT
MV33_DIR = d112p.MV33_DIR
OUT = Path('/work/embed-write/output/moves/mv75-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
MODERNBERT_DIR = d112p.MODERNBERT_DIR

MV64_SHA256 = d112p.MV64_SHA256
MV67_SHA256 = d112p.MV67_SHA256
MV73_SHA256 = {
    'freeze.json': 'eb78ff50ee1600d13cd36687968fce3b064159cab9cb0474c3528887104ec89a',
    'sections.jsonl': '6f00a9af9d5c58c7c8031cbb5689696e329646da699dd61c66ab0ae1ed642e46',
    'run/report.json': 'e90d4256b0d1f996403ae03cdc304679ea899d74f92cef514941c69ffd6f809f',
    'run/table_rolled_up.jsonl': 'fb13f3d5cc842b053b1bfcc74d4192435201a26fdfc4fef4380623b3ac3a7b39',
    'run/comparison.json': '0bd2481ce23e7e9124e3a4ba72becfccf43ee7ca71438af4155ddd28907640ab',
}
MV74_TABLE_COMPAT_SHA256 = '711d6662a7e56c761156c984800ee7cfd1be4886242412b8277e87042937a298'
MODERNBERT_SHA256 = d112p.MODERNBERT_SHA256

D112_V3_ROLES = d112p.D112_V3_ROLES
D112_V3_MARKS = d112p.D112_V3_MARKS
DROPPED_V2_ROLE = d112p.DROPPED_V2_ROLE

ROLE_LOSS_WEIGHT = d112p.ROLE_LOSS_WEIGHT
TOTAL_MARK_LOSS_WEIGHT = d112p.TOTAL_MARK_LOSS_WEIGHT
BALANCED_LOSS_WEIGHTS: dict[str, float] = dict(d112p.BALANCED_LOSS_WEIGHTS)

MV47_AUDITED_LR_GRID = list(d112p.MV47_AUDITED_LR_GRID)
SELECTED_LR = 1e-4
EPOCHS = 24
WARMUP_SHARE = 0.1
EXTRA_FOLDS_SEED = d112p.EXTRA_FOLDS_SEED  # 74000: verbatim 24/24 fold parity with MV-74
BASE_SEEDS = [75001, 75002, 75003]
REPLACEMENT_SEEDS = [75004, 75005]
BOOTSTRAP_SEED = 75100
SUBSET_BOOTSTRAP_SEEDS = {
    'mv67_subset': 75100,
    'mv64_subset': 75200,
    'mv73_subset': 75300,
}
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-75 Step 1 must pass independent strong-model D-034 review and merge to main.'
    ),
}

STEP2_COMPARISON_RULES = {
    'paired_bootstrap_draws': 2000,
    'bootstrap_seed': BOOTSTRAP_SEED,
    'subset_bootstrap_seeds': dict(SUBSET_BOOTSTRAP_SEEDS),
    'resampling_unit': 'document',
    'comparisons': [
        {
            'name': 'mv67_subset_vs_mv69',
            'description': 'MV-75 minus MV-69 paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical MV-67 folds).',
            'baseline_row': 'MV-69',
            'baseline_dir': str(MV69_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'heads': ['shared__role', 'only:role__role', *(f'shared__{m}' for m in D112_V3_MARKS)],
        },
        {
            'name': 'mv64_subset_vs_mv68',
            'description': 'MV-75 minus MV-68 paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents; 26 refute_or_reject rows masked for role, all 9 marks evaluated on full agreed intersection).',
            'baseline_row': 'MV-68',
            'baseline_dir': str(MV68_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': False,
            'heads': ['shared__role', 'only:role__role', *(f'shared__{m}' for m in D112_V3_MARKS)],
        },
        {
            'name': 'mv73_subset',
            'description': 'MV-75 standalone document-level bootstrap on MV-73 rolled-up subset (13 docs / 1,201 sents, MV-67/MV-74 folds).',
            'baseline_row': None,
            'baseline_dir': None,
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv73_subset'],
            'requires_identical_folds': False,
            'heads': ['shared__role', 'only:role__role', *(f'shared__{m}' for m in D112_V3_MARKS)],
        },
        {
            'name': 'mv67_subset_vs_mv74',
            'description': 'MV-75 (3x) minus MV-74 (2x) paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical 24/24 folds; optional --mv74-dir).',
            'baseline_row': 'MV-74',
            'baseline_dir': str(MV74_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv67_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': ['shared__role', 'only:role__role', *(f'shared__{m}' for m in D112_V3_MARKS)],
        },
        {
            'name': 'mv64_subset_vs_mv74',
            'description': 'MV-75 (3x) minus MV-74 (2x) paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents, identical 24/24 folds; optional --mv74-dir).',
            'baseline_row': 'MV-74',
            'baseline_dir': str(MV74_DIR),
            'bootstrap_seed': SUBSET_BOOTSTRAP_SEEDS['mv64_subset'],
            'requires_identical_folds': True,
            'optional': True,
            'heads': ['shared__role', 'only:role__role', *(f'shared__{m}' for m in D112_V3_MARKS)],
        },
    ],
}

DISCLAIMER = (
    'Strictly LLM-built/provisional 3x pooled rehearsal on D-023-audited MV-64 + MV-67 + MV-73 rolled-up '
    '(D-110, D-112). NOT MV-46 operator-edited scheme; carries zero expert/operator judgment; '
    'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)


def _collect_mv33_docs(mv33_dir: Path | None) -> set[str]:
    """Shape-aware MV-33 document collector (fails closed if mv33_dir is given and yields 0 docs)."""
    if mv33_dir is None:
        return set()
    mv33_dir = Path(mv33_dir)
    if not mv33_dir.is_dir():
        raise SystemExit(f'refused: MV-33 directory not found: {mv33_dir}')

    docs: set[str] = set()

    # Primary canonical MV-33 schema: freeze.json -> sections[i]['key'] = [doc_id, section_heading]
    frz_path = mv33_dir / 'freeze.json'
    if frz_path.is_file():
        payload = json.loads(frz_path.read_text(encoding='utf-8'))
        if isinstance(payload, dict):
            sections = payload.get('sections')
            if isinstance(sections, list):
                for sec in sections:
                    if not isinstance(sec, dict):
                        continue
                    key = sec.get('key')
                    if isinstance(key, list) and key and isinstance(key[0], str) and key[0].strip():
                        docs.add(key[0])
                    elif isinstance(sec.get('doc'), str) and sec['doc'].strip():
                        docs.add(sec['doc'])

    # Secondary schemas: sections.jsonl or key-moves-gold-*.json (both list and dict shapes)
    sec_path = mv33_dir / 'sections.jsonl'
    if sec_path.is_file():
        with sec_path.open('r', encoding='utf-8') as fh:
            for raw in fh:
                if raw.strip():
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and isinstance(obj.get('doc'), str) and obj['doc'].strip():
                        docs.add(obj['doc'])

    for gold in sorted(mv33_dir.glob('key-moves-gold-*.json')):
        payload = json.loads(gold.read_text(encoding='utf-8'))
        if not isinstance(payload, dict):
            continue
        items = payload.get('items')
        iter_items = items.values() if isinstance(items, dict) else (items if isinstance(items, list) else ())
        for item in iter_items:
            if isinstance(item, dict) and isinstance(item.get('doc'), str) and item['doc'].strip():
                docs.add(item['doc'])
        secs = payload.get('sections')
        if isinstance(secs, list):
            for sec in secs:
                if isinstance(sec, dict):
                    if isinstance(sec.get('doc'), str) and sec['doc'].strip():
                        docs.add(sec['doc'])
                    elif isinstance(sec.get('key'), list) and sec['key'] and isinstance(sec['key'][0], str):
                        docs.add(sec['key'][0])

    if not docs:
        raise SystemExit(
            f'refused: MV-33 directory yielded zero document IDs (unexpected schema): {mv33_dir}'
        )
    return docs


def _verify_mv73_inputs(
    mv73_dir: Path = MV73_DIR,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
) -> dict:
    """Fail-closed SHA-256 and schema check on MV-73 rolled-up inputs."""
    mv73_dir = Path(mv73_dir)
    if not mv73_dir.is_dir():
        raise SystemExit(f'refused: MV-73 directory not found: {mv73_dir}')

    actual_sha: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for rel, exp in expected_mv73_sha256.items():
        fpath = mv73_dir / rel
        if not fpath.is_file():
            raise SystemExit(f'refused: missing MV-73 input file: {rel}')
        digest = mtm._sha256_file(fpath)
        if digest != exp:
            raise SystemExit(f'refused: MV-73 sha256 mismatch for {rel}')
        actual_sha[rel] = digest
        paths[rel] = fpath

    frz73 = mtm._load_json(paths['freeze.json'], 'mv73 freeze.json')
    rep73 = mtm._load_json(paths['run/report.json'], 'mv73 run/report.json')
    cmp73 = mtm._load_json(paths['run/comparison.json'], 'mv73 run/comparison.json')

    if frz73.get('sha256', {}).get('sections.jsonl') != actual_sha['sections.jsonl']:
        raise SystemExit('refused: MV-73 freeze.json sections.jsonl digest mismatch')
    if cmp73.get('mv73_rolled_up_table_sha256') != actual_sha['run/table_rolled_up.jsonl']:
        raise SystemExit('refused: MV-73 comparison.json rolled-up table digest mismatch')

    excl = frz73.get('slice', {}).get('exclusions', {})
    if 'mv33_docs_overlap' in excl and excl['mv33_docs_overlap'] != 0:
        raise SystemExit(f'refused: MV-73 freeze.json reports non-zero MV-33 overlap ({excl["mv33_docs_overlap"]})')
    if 'test_half_docs_overlap' in excl and excl['test_half_docs_overlap'] != 0:
        raise SystemExit(
            f'refused: MV-73 freeze.json reports non-zero test-half overlap ({excl["test_half_docs_overlap"]})'
        )

    rolled = cmp73.get('rolled_up', {})
    rolled_roles = [r['name'] for r in rolled.get('roles', []) if isinstance(r, dict) and 'name' in r]
    rolled_marks = [m['name'] for m in rolled.get('marks', []) if isinstance(m, dict) and 'name' in m]
    if rolled_roles != list(D112_V3_ROLES):
        raise SystemExit('refused: MV-73 rolled-up roles do not match D-112 v3 roles')
    if rolled_marks != list(D112_V3_MARKS):
        raise SystemExit('refused: MV-73 rolled-up marks do not match D-112 v3 marks')

    # Verify 0 None roles and valid v3 role/mark keys across all rows of table_rolled_up.jsonl
    valid_roles = {*D112_V3_ROLES, 'other'}
    none_roles = 0
    with paths['run/table_rolled_up.jsonl'].open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            rc = row.get('role')
            if not isinstance(rc, dict) or rc.get('A') is None or rc.get('B') is None or rc.get('soft') is None:
                none_roles += 1
            else:
                if rc['A'] not in valid_roles or rc['B'] not in valid_roles:
                    raise SystemExit(f'refused: MV-73 rolled-up line {line_no} has unknown role')
            marks_obj = row.get('marks')
            if not isinstance(marks_obj, dict) or set(marks_obj.keys()) != set(D112_V3_MARKS):
                raise SystemExit(f'refused: MV-73 rolled-up line {line_no} mark keys mismatch')
    if none_roles > 0:
        raise SystemExit(f'refused: MV-73 rolled-up table contains {none_roles} None role rows')

    return {
        'paths': paths,
        'mv73_sha256': actual_sha,
        'mv73_freeze': frz73,
        'mv73_report': rep73,
        'mv73_comparison': cmp73,
        'roles': [*rolled_roles, 'other'],
        'marks': rolled_marks,
        'none_roles': none_roles,
    }


def verify_inputs(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    mv73_dir: Path = MV73_DIR,
    model_dir: Path = MODERNBERT_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Strictly verify MV-64 (5), MV-67 (6), MV-73 (5), MV-74 table_compat (1), ModernBERT (5), MV-33, and 0 overlaps."""
    v64 = d112m.verify_mv64_inputs(
        mv64_dir=mv64_dir,
        model_dir=model_dir,
        expected_mv64_sha256=expected_mv64_sha256,
        expected_model_sha256=expected_model_sha256,
    )
    v67 = d112v3.verify_mv67_inputs(
        mv67_dir=mv67_dir,
        model_dir=model_dir,
        expected_mv67_sha256=expected_mv67_sha256,
        expected_model_sha256=expected_model_sha256,
    )
    v73 = _verify_mv73_inputs(
        mv73_dir=mv73_dir,
        expected_mv73_sha256=expected_mv73_sha256,
    )

    mv74_table_sha = None
    if mv74_table_compat_path is not None:
        p74 = Path(mv74_table_compat_path)
        if not p74.is_file():
            raise SystemExit(f'refused: MV-74 table_compat.jsonl not found: {p74}')
        mv74_table_sha = mtm._sha256_file(p74)
        if expected_mv74_table_compat_sha256 is not None and mv74_table_sha != expected_mv74_table_compat_sha256:
            raise SystemExit('refused: MV-74 table_compat.jsonl sha256 mismatch')

    # Verify exact mark and role compatibility across all 3 sources
    if v64['marks'] != v67['marks'] or v67['marks'] != v73['marks'] or v67['marks'] != list(D112_V3_MARKS):
        raise SystemExit('refused: MV-64, MV-67, and MV-73 mark lists do not match D-112 v3 marks')
    if v67['roles'] != [*D112_V3_ROLES, 'other'] or v73['roles'] != v67['roles']:
        raise SystemExit('refused: MV-67 and MV-73 role lists do not match D-112 v3 roles + other')
    role_diff = set(v64['roles']) - set(v67['roles'])
    if role_diff != {DROPPED_V2_ROLE} or not (set(v67['roles']) < set(v64['roles'])):
        raise SystemExit('refused: MV-64 roles must equal MV-67 roles plus dropped refute_or_reject')

    # Verify zero MV-33 and test-half overlap from provenance
    for label, frz in (
        ('MV-64', v64['mv64_freeze']),
        ('MV-67', v67['mv67_freeze']),
        ('MV-73', v73['mv73_freeze']),
    ):
        excl = frz.get('slice', {}).get('exclusions', {})
        if 'mv33_docs_overlap' in excl and excl['mv33_docs_overlap'] != 0:
            raise SystemExit(f'refused: {label} freeze.json reports non-zero MV-33 overlap ({excl["mv33_docs_overlap"]})')
        if 'test_half_docs_overlap' in excl and excl['test_half_docs_overlap'] != 0:
            raise SystemExit(
                f'refused: {label} freeze.json reports non-zero test-half overlap ({excl["test_half_docs_overlap"]})'
            )

    # Verify strict 0 pairwise sentence-key overlap across all 3 pairs
    keys64, docs64 = d112p._read_table_keys_and_docs(v64['paths']['run/table.jsonl'])
    keys67, docs67 = d112p._read_table_keys_and_docs(v67['paths']['run/table.jsonl'])
    keys73, docs73 = d112p._read_table_keys_and_docs(v73['paths']['run/table_rolled_up.jsonl'])
    ov_64_67 = keys64 & keys67
    ov_64_73 = keys64 & keys73
    ov_67_73 = keys67 & keys73
    if ov_64_67:
        raise SystemExit(f'refused: non-zero sentence-key overlap between MV-64 and MV-67 ({len(ov_64_67)} sentences)')
    if ov_64_73:
        raise SystemExit(f'refused: non-zero sentence-key overlap between MV-64 and MV-73 ({len(ov_64_73)} sentences)')
    if ov_67_73:
        raise SystemExit(f'refused: non-zero sentence-key overlap between MV-67 and MV-73 ({len(ov_67_73)} sentences)')

    if not (docs73 <= docs67):
        raise SystemExit('refused: MV-73 documents are not a subset of MV-67 documents')
    if not (docs67 <= docs64):
        raise SystemExit('refused: MV-67 documents are not a subset of MV-64 documents')

    # Shape-aware MV-33 doc disjointness check
    mv33_docs = _collect_mv33_docs(mv33_dir)
    all_docs = docs64 | docs67 | docs73
    mv33_overlap = mv33_docs & all_docs
    if mv33_overlap:
        raise SystemExit(f'refused: non-zero MV-33 document overlap ({len(mv33_overlap)} docs)')

    return {
        'mv64': v64,
        'mv67': v67,
        'mv73': v73,
        'mv64_sha256': v64['mv64_sha256'],
        'mv67_sha256': v67['mv67_sha256'],
        'mv73_sha256': v73['mv73_sha256'],
        'mv74_table_compat_sha256': mv74_table_sha,
        'model_sha256': v67['model_sha256'],
        'roles': list(v67['roles']),
        'marks': list(v67['marks']),
        'folds_number': v67['folds_number'],
        'mv67_folds_seed': v67['folds_seed'],
        'sentence_key_overlap': 0,
        'sentence_key_overlap_by_pair': {'64_67': 0, '64_73': 0, '67_73': 0},
        'mv33_docs_overlap': 0,
        'mv33_docs_checked': len(mv33_docs),
        'mv64_docs_count': len(docs64),
        'mv67_docs_count': len(docs67),
        'mv73_docs_count': len(docs73),
        'mv73_subset_of_mv67_docs': docs73 <= docs67,
        'mv67_subset_of_mv64_docs': docs67 <= docs64,
        'mv73_none_roles': v73['none_roles'],
    }


def _read_fold_of_doc_from_table_compat(path: Path, label: str) -> dict[str, int]:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {label} table_compat.jsonl not found: {p}')
    fold_of_doc: dict[str, int] = {}
    with p.open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            r = json.loads(raw)
            d, f = r['doc'], r['fold']
            if d in fold_of_doc and fold_of_doc[d] != f:
                raise SystemExit(f'refused: {label} table_compat.jsonl has document in multiple folds')
            fold_of_doc[d] = f
    return fold_of_doc


def build_pooled_3x_compat(
    *,
    mv67_sections_path: Path,
    mv64_sections_path: Path,
    mv73_sections_path: Path,
    mv67_table_path: Path,
    mv64_table_path: Path,
    mv73_table_path: Path,
    out_dir: Path,
    mv67_folds_number: int,
    mv67_folds_seed: int,
    extra_folds_seed: int = EXTRA_FOLDS_SEED,
    mv69_table_compat_path: Path | None = None,
    mv74_table_compat_path: Path | None = None,
) -> dict:
    """Merge MV-67, MV-64, and MV-73 sections & tables into MV-58 compat adapters + private slice_map.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # 1. Merge sections.jsonl across MV-67, MV-64, MV-73 verifying exact match on all shared (doc, section)
    merged_sections: dict[tuple[str, str], dict] = {}
    section_order: list[tuple[str, str]] = []
    sec_keys_by_src: dict[str, set[tuple[str, str]]] = {'mv67': set(), 'mv64': set(), 'mv73': set()}

    for src_label, sec_path in (
        ('mv67', Path(mv67_sections_path)),
        ('mv64', Path(mv64_sections_path)),
        ('mv73', Path(mv73_sections_path)),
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

    shared_64_67 = len(sec_keys_by_src['mv64'] & sec_keys_by_src['mv67'])
    shared_64_73 = len(sec_keys_by_src['mv64'] & sec_keys_by_src['mv73'])
    shared_67_73 = len(sec_keys_by_src['mv67'] & sec_keys_by_src['mv73'])

    sections_compat_path = out_dir / 'sections_compat.jsonl'
    sec_part = sections_compat_path.with_name(sections_compat_path.name + '.part')
    with sec_part.open('w', encoding='utf-8') as dst:
        for key in section_order:
            rec = {k: v for k, v in merged_sections[key].items() if k != '_canon'}
            dst.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(sec_part, sections_compat_path)

    # 2. Compute MV-67 doc sizes & MV-64-only doc areas and verify verbatim 24/24 MV-74 fold parity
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
        mv74_fold_of_doc = _read_fold_of_doc_from_table_compat(mv74_table_compat_path, 'MV-74')
        if mv74_fold_of_doc != fold_of_doc:
            raise SystemExit('refused: computed 24-doc fold assignment does not match MV-74 table_compat.jsonl')

    # 3. Stream MV-67, MV-64, then MV-73 rows into table_compat.jsonl + slice_map.json
    table_compat_path = out_dir / 'table_compat.jsonl'
    tbl_part = table_compat_path.with_name(table_compat_path.name + '.part')
    seen_keys: set[tuple[str, str, int]] = set()
    slice_entries: dict[str, str] = {}
    counts_by_src = {'mv67': 0, 'mv64': 0, 'mv73': 0}
    masked_refute = 0

    with tbl_part.open('w', encoding='utf-8') as dst:
        for src_label, tbl_path in (
            ('mv67', Path(mv67_table_path)),
            ('mv64', Path(mv64_table_path)),
            ('mv73', Path(mv73_table_path)),
        ):
            with tbl_path.open('r', encoding='utf-8') as src:
                for line_no, raw in enumerate(src, 1):
                    if not raw.strip():
                        continue
                    row = json.loads(raw)
                    for req in ('doc', 'section', 'sentence', 'area', 'role', 'marks'):
                        if req not in row:
                            raise SystemExit(f'refused: {src_label} table line {line_no} missing {req}')
                    doc, sec, sent = row['doc'], row['section'], row['sentence']
                    if '\t' in doc or '\t' in sec:
                        raise SystemExit('refused: tab character in doc or section identifier')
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

    total_rows = sum(counts_by_src.values())
    slice_map_path = out_dir / 'slice_map.json'
    slice_map_doc = {
        'version': 1,
        'counts': {
            'mv67': counts_by_src['mv67'],
            'mv64': counts_by_src['mv64'],
            'mv73': counts_by_src['mv73'],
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
        'shared_sections_64_67': shared_64_67,
        'shared_sections_64_73': shared_64_73,
        'shared_sections_67_73': shared_67_73,
        'unique_sections': len(section_order),
        'mv67_rows': counts_by_src['mv67'],
        'mv64_rows': counts_by_src['mv64'],
        'mv73_rows': counts_by_src['mv73'],
        'total_rows': total_rows,
        'masked_refute_or_reject_rows': masked_refute,
        'mv74_docs_folds_preserved': len(fold_of_doc),
        'mv67_docs_folds_preserved': len(mv67_fold_of_doc),
        'mv73_docs_folds_preserved': len(mv73_docs),
        'mv64_only_docs_assigned': len(mv64_extra_docs),
        'fold_of_doc': fold_of_doc,
        'mv67_docs': set(mv67_fold_of_doc),
        'mv73_docs': mv73_docs,
        'mv64_only_docs': set(mv64_extra_docs),
    }


def build_config(
    report_marks: list[str],
    *,
    skip_marks: list[str] | None = None,
    encoder_cfg: dict | None = None,
    model_dir: Path = MODERNBERT_DIR,
    model_files_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Build explicit zero-hidden-default MV-58 config.json with MV-69/MV-74 balanced loss_weights and MV-75 seeds."""
    cfg = d112p.build_config(
        report_marks,
        skip_marks=skip_marks,
        encoder_cfg=encoder_cfg,
        model_dir=model_dir,
        model_files_sha256=model_files_sha256,
    )
    cfg['training']['seeds'] = list(BASE_SEEDS)
    cfg['training']['replacement_seeds'] = list(REPLACEMENT_SEEDS)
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
    """Compute per-fold source breakdown and per-head agreed positive counts (pooled vs MV-67 vs MV-64 vs MV-73)."""
    slice_entries = mtm._load_json(slice_map_path, 'slice_map.json')['entries']
    fold_src_docs = {f: {'mv67': set(), 'mv73': set(), 'mv64_only': set()} for f in range(n_folds)}
    fold_src_sents = {f: {'mv67': 0, 'mv64': 0, 'mv73': 0} for f in range(n_folds)}
    fold_src_secs = {f: set() for f in range(n_folds)}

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
            fold_src_secs[fold].add(sec)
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
    """Build exact MV-75 Step 2 RTX 3090 fit, predict, read, compare, and move_tagger_serve commands."""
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
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 240m '
            f'-n "embed-write MV-75 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 20m '
            f'-n "embed-write MV-75 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-75 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'compare_subsets': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-75 compare subsets" -- '
            f'{py_gate} -m experiments.d112_pooled_3x_rehearsal compare '
            f'--out {out_str} --mv69-dir {MV69_DIR} --mv68-dir {MV68_DIR} --mv74-dir {MV74_DIR} '
            f'--write {out_str}/subset_compare.json'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-75 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m '
            f'-n "embed-write MV-75 serve score" -- '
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
    model_dir: Path = MODERNBERT_DIR,
    mv33_dir: Path | None = MV33_DIR,
    mv69_table_compat_path: Path | None = MV69_DIR / 'table_compat.jsonl',
    mv74_table_compat_path: Path | None = MV74_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_mv73_sha256: dict[str, str] = MV73_SHA256,
    expected_mv74_table_compat_sha256: str | None = MV74_TABLE_COMPAT_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-75 Step 1 freeze (0 fits, 0 model requests, $0.00 USD) and write freeze + preregistration."""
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
    pooled_info = build_pooled_3x_compat(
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
        'adapter': 'mv75_pooled_3x_mv67_mv64_mv73_to_move_tagger_multi_report_compat_v1',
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
            'subset_bootstrap_seeds': dict(SUBSET_BOOTSTRAP_SEEDS),
        },
    }

    code_sha256 = {
        Path(__file__).name: mtm._sha256_file(__file__),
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
        'version': 'pooled-3x-v2-v3-v4rollup',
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
            'version': 'pooled-3x-v2-v3-v4rollup',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                '3x pooled-data scaling (MV-64 + MV-67 + MV-73 rolled-up, 3,633 sentences) balanced-loss '
                'multi-head ModernBERT-base rehearsal (10 active heads: role [8 D-112 v3 roles + other] '
                'weight 1.0, each of 9 marks weight 1/9, sum 2.0; 26 MV-64 refute_or_reject rows masked '
                'for role while preserving all 9 marks; 24/24 MV-74 folds preserved verbatim). NOT MV-46 '
                'operator-edited scheme and decides nothing for MV-33, MV-43, MV-44, or MV-46. Zero fits '
                'run, zero model requests sent.'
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


def _verify_predictions_metadata(run_dir: Path, label: str, expected_plan_sha256: str) -> str:
    """Fail-closed cross-check of predictions.npz against predictions.json metadata & SHA-256."""
    npz_path = run_dir / 'predictions.npz'
    meta_path = run_dir / 'predictions.json'
    if not npz_path.is_file():
        raise SystemExit(f'refused: {label} predictions.npz is missing: {npz_path}')
    if not meta_path.is_file():
        raise SystemExit(f'refused: {label} predictions.json is missing: {meta_path}')

    meta = mtm._load_json(meta_path, f'{label} predictions.json')
    if not isinstance(meta, dict):
        raise SystemExit(f'refused: {label} predictions.json is not a JSON object')
    if meta.get('complete') is not True:
        raise SystemExit(f'refused: {label} predictions.json reports complete != true')
    if meta.get('short'):
        raise SystemExit(f'refused: {label} predictions.json reports short predictions')
    if meta.get('nonfinite'):
        raise SystemExit(f'refused: {label} predictions.json reports nonfinite predictions')
    if meta.get('plan_sha256') != expected_plan_sha256:
        raise SystemExit(f'refused: {label} predictions.json plan_sha256 mismatch')

    npz_sha = mtm._sha256_file(npz_path)
    if meta.get('predictions_sha256') != npz_sha:
        raise SystemExit(f'refused: {label} predictions.json predictions_sha256 mismatch')
    return npz_sha


def _evaluate_standalone_subset(
    *,
    subset_name: str,
    target_slice: str,
    pooled_plan: mtm.Plan,
    pooled_npz,
    slice_entries: dict[str, str],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Evaluate MV-75 standalone held-out kappas with document-level bootstrap on one slice (e.g. mv73)."""
    pooled_idx_map = d112p._plan_key_to_index(pooled_plan)

    slice_keys: list[tuple[str, str, int]] = []
    for k_str, src in slice_entries.items():
        if src != target_slice:
            continue
        doc, sec, sent_s = k_str.split('\t')
        slice_keys.append((doc, sec, int(sent_s)))
    if not slice_keys:
        raise SystemExit(f'refused: slice_map has no entries for {target_slice}')

    eval_pairs: list[tuple[str, int]] = []
    subset_docs: set[str] = set()
    for key in slice_keys:
        if key not in pooled_idx_map:
            raise SystemExit(f'refused: {subset_name} key missing from pooled plan')
        gp = pooled_idx_map[key]
        subset_docs.add(key[0])
        if pooled_plan.eval_mask[gp]:
            eval_pairs.append((key[0], gp))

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
        p_full = pooled_npz[arr_key]
        if not np.all(np.isfinite(p_full)):
            raise SystemExit(f'refused: non-finite probabilities for {arr_key}')

        eval_docs: list[str] = []
        eval_truth: list[str] = []
        p_indices: list[int] = []
        for doc, gp in eval_pairs:
            tp = pooled_plan.truth[head][gp]
            if tp is None:
                continue
            eval_docs.append(doc)
            eval_truth.append(tp)
            p_indices.append(gp)
        if not eval_docs:
            raise SystemExit(f'refused: {subset_name} has zero agreed sentences for {arr_key}')

        p_preds = mtm._predicted_classes(p_full[:, p_indices, :].mean(axis=0), pooled_plan.head_classes[head])

        def _metric_fn(weights):
            return {'kappa': mi.kappa(p_preds, eval_truth, weights)}

        boot = mtm._bootstrap_ci(eval_docs, bootstrap_draws, bootstrap_seed + offset, _metric_fn)
        metrics_out[arr_key] = boot['kappa']

    return {
        'slice': target_slice,
        'documents': len(subset_docs),
        'eval_sentences': len(eval_pairs),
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
    bootstrap_draws: int = 2000,
    out_path: Path | None = None,
) -> dict:
    """Compare MV-75 predictions against MV-69, MV-68, standalone MV-73, and optionally MV-74."""
    pooled_dir = Path(pooled_dir)
    mv69_dir = Path(mv69_dir)
    mv68_dir = Path(mv68_dir)
    mv74_path = Path(mv74_dir) if mv74_dir is not None else None

    pooled_plan, pooled_plan_sha = mtm._planned(pooled_dir)
    mv69_plan, mv69_plan_sha = mtm._planned(mv69_dir)
    mv68_plan, mv68_plan_sha = mtm._planned(mv68_dir)

    slice_map = mtm._load_json(pooled_dir / 'slice_map.json', 'slice_map.json')
    slice_entries = slice_map.get('entries')
    if not isinstance(slice_entries, dict) or not slice_entries:
        raise SystemExit('refused: slice_map.json is missing or empty')

    # Cross-check predictions.json metadata & SHA-256 on all runs
    pred_sha = {
        'mv75': _verify_predictions_metadata(pooled_dir, 'mv75', pooled_plan_sha),
        'mv69': _verify_predictions_metadata(mv69_dir, 'mv69', mv69_plan_sha),
        'mv68': _verify_predictions_metadata(mv68_dir, 'mv68', mv68_plan_sha),
    }
    plan_sha = {
        'mv75': pooled_plan_sha,
        'mv69': mv69_plan_sha,
        'mv68': mv68_plan_sha,
    }

    mv74_plan = None
    if mv74_path is not None:
        mv74_plan, mv74_plan_sha = mtm._planned(mv74_path)
        plan_sha['mv74'] = mv74_plan_sha
        pred_sha['mv74'] = _verify_predictions_metadata(mv74_path, 'mv74', mv74_plan_sha)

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
        comparisons['mv73_subset'] = _evaluate_standalone_subset(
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
        description='MV-75: D-112 3x pooled-data scaling (MV-64 + MV-67 + MV-73) multi-head rehearsal freeze & compare.'
    )
    sub = parser.add_subparsers(dest='stage', required=True)

    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv64-dir', type=Path, default=MV64_DIR)
    p_freeze.add_argument('--mv67-dir', type=Path, default=MV67_DIR)
    p_freeze.add_argument('--mv73-dir', type=Path, default=MV73_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_DIR)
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
            bootstrap_draws=args.bootstrap_draws,
            out_path=args.write,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
