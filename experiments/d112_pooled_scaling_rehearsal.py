"""MV-74 Step 1: review-gated freeze of D-112 pooled-data scaling (MV-64 + MV-67) multi-head rehearsal.

Pools D-023-audited MV-64 (24 non-MV-33 discovery docs, 7 areas, 61 sections, 1,220 sentences) and
MV-67 (14 subset docs, 5 areas, 62 sections, 1,212 sentences; 0 sentence-key overlap, 10/10 exact
shared-section paragraph match -> 113 unique sections, 2,432 sentences) under MV-69's balanced-loss
multi-head ``ModernBERT-base`` recipe (``loss_weights = {"role": 1.0, <each of 9 marks>: 1/9}``,
sum ``2.0``, ``skip_marks = []``, ``arms = ["shared", "only:role"]``, ``lr = 1e-4``, ``epochs = 24``,
``warmup_share = 0.1``, ``stall = {epoch_share: 0.5, threshold: 0.95, max_replacements: 2}``) and
fresh MV-74 seeds (``74001..74005``, ``bootstrap_seed = 74100``).

Drops MV-64's retired v2 role ``refute_or_reject`` cleanly without inventing a label mapping: any
MV-64 row where either reader answered ``refute_or_reject`` (verified count ``26``) has its role
cell masked (``{"A": None, "B": None, "soft": None}``) so ``move_tagger_multi`` skips role loss and
role eval on those rows while preserving all 9 shared marks verbatim.

Strictly LLM-built provisional rehearsal (D-110, D-112, D-034) — NOT MV-46's final operator-edited
scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or
MV-46. Step 1 runs ZERO GPU fits and sends ZERO model requests (``$0.00`` USD cloud spend).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_pooled_scaling_rehearsal freeze --out /work/embed-write/output/moves/mv74-r313
    python -m experiments.d112_pooled_scaling_rehearsal compare --out /work/embed-write/output/moves/mv74-r313

Reuses verified helpers from ``experiments.d112_v3_multihead_rehearsal``,
``experiments.d112_v2_balanced_loss_rehearsal``, and ``experiments.d112_v2_multihead_rehearsal``
without modifying any of them, and delegates tokenization/plan to unmodified
``experiments.move_tagger_multi.plan``.
Memory: O(2,432) sentences (streams ``table.jsonl`` and ``sections.jsonl`` in bounded memory).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import math
import os
from pathlib import Path
import random

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_inventory as mi
from experiments import preregistration

ROW = 'MV-74'
GATE = 'd112_pooled_scaling_rehearsal'
MV64_DIR = d112m.MV64_DIR
MV67_DIR = d112v3.MV67_DIR
MV68_DIR = Path('/work/embed-write/output/moves/mv68-r313')
MV69_DIR = Path('/work/embed-write/output/moves/mv69-r313')
MV33_DIR = Path('/work/embed-write/output/moves/mv33-r313')
OUT = Path('/work/embed-write/output/moves/mv74-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
MODERNBERT_DIR = d112m.MODERNBERT_DIR

MV64_SHA256 = d112m.MV64_SHA256
MV67_SHA256 = d112v3.MV67_SHA256
MODERNBERT_SHA256 = d112m.MODERNBERT_SHA256

D112_V3_ROLES = d112v3.D112_V3_ROLES
D112_V3_MARKS = d112v3.D112_V3_MARKS
DROPPED_V2_ROLE = 'refute_or_reject'

ROLE_LOSS_WEIGHT = d112b.ROLE_LOSS_WEIGHT
TOTAL_MARK_LOSS_WEIGHT = d112b.TOTAL_MARK_LOSS_WEIGHT
BALANCED_LOSS_WEIGHTS: dict[str, float] = d112b.build_balanced_loss_weights(list(D112_V3_MARKS))

MV47_AUDITED_LR_GRID = list(d112m.MV47_AUDITED_LR_GRID)
SELECTED_LR = 1e-4
EPOCHS = 24
WARMUP_SHARE = 0.1
EXTRA_FOLDS_SEED = 74000
BASE_SEEDS = [74001, 74002, 74003]
REPLACEMENT_SEEDS = [74004, 74005]
BOOTSTRAP_SEED = 74100
STALL_RULE = {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2}
STALL_JUDGE_EPOCH = max(1, min(EPOCHS, math.ceil(EPOCHS * STALL_RULE['epoch_share'])))

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-74 Step 1 must pass independent strong-model D-034 review and merge to main.'
    ),
}

STEP2_COMPARISON_RULES = {
    'paired_bootstrap_draws': 2000,
    'bootstrap_seed': BOOTSTRAP_SEED,
    'resampling_unit': 'document',
    'comparisons': [
        {
            'name': 'mv67_subset_vs_mv69',
            'description': 'MV-74 minus MV-69 paired document-level bootstrap on MV-67 subset (14 docs / 1,212 sents, identical MV-67 folds).',
            'baseline_row': 'MV-69',
            'baseline_dir': str(MV69_DIR),
            'requires_identical_folds': True,
            'heads': ['shared__role', 'only:role__role', *(f'shared__{m}' for m in D112_V3_MARKS)],
        },
        {
            'name': 'mv64_subset_vs_mv68',
            'description': 'MV-74 minus MV-68 paired document-level bootstrap on MV-64 subset (24 docs / 1,220 sents; 26 refute_or_reject rows masked for role, all 9 marks evaluated on full agreed intersection).',
            'baseline_row': 'MV-68',
            'baseline_dir': str(MV68_DIR),
            'requires_identical_folds': False,
            'heads': ['shared__role', 'only:role__role', *(f'shared__{m}' for m in D112_V3_MARKS)],
        },
    ],
}

DISCLAIMER = (
    'Strictly LLM-built/provisional pooled rehearsal on D-023-audited MV-64 + MV-67 table.jsonl '
    '(D-110, D-112). NOT MV-46 operator-edited scheme; carries zero expert/operator judgment; '
    'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)


def _collect_mv33_docs(mv33_dir: Path | None) -> set[str]:
    """Collect any document IDs recorded under mv33_dir if present."""
    if mv33_dir is None:
        return set()
    mv33_dir = Path(mv33_dir)
    if not mv33_dir.is_dir():
        return set()
    docs: set[str] = set()
    sec_path = mv33_dir / 'sections.jsonl'
    if sec_path.is_file():
        with sec_path.open('r', encoding='utf-8') as fh:
            for raw in fh:
                if raw.strip():
                    obj = json.loads(raw)
                    if isinstance(obj.get('doc'), str):
                        docs.add(obj['doc'])
    for gold in sorted(mv33_dir.glob('key-moves-gold-*.json')):
        try:
            payload = json.loads(gold.read_text(encoding='utf-8'))
        except Exception:
            continue
        if isinstance(payload, dict):
            for item in payload.get('items', []):
                if isinstance(item, dict) and isinstance(item.get('doc'), str):
                    docs.add(item['doc'])
            for sec in payload.get('sections', []):
                if isinstance(sec, dict) and isinstance(sec.get('doc'), str):
                    docs.add(sec['doc'])
    return docs


def _read_table_keys_and_docs(table_path: Path) -> tuple[set[tuple[str, str, int]], set[str]]:
    keys: set[tuple[str, str, int]] = set()
    docs: set[str] = set()
    with Path(table_path).open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc = row.get('doc')
            sec = row.get('section')
            sent = row.get('sentence')
            if not isinstance(doc, str) or not isinstance(sec, str) or not isinstance(sent, int) or isinstance(sent, bool):
                raise SystemExit(f'refused: malformed key on line {line_no} of {table_path}')
            key = (doc, sec, sent)
            if key in keys:
                raise SystemExit(f'refused: duplicate sentence key within {table_path} at line {line_no}')
            keys.add(key)
            docs.add(doc)
    return keys, docs


def verify_inputs(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    model_dir: Path = MODERNBERT_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
) -> dict:
    """Strictly verify all 5 MV-64, 6 MV-67, and 5 ModernBERT files + zero MV-33 & sentence-key overlap."""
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

    # Verify exact mark compatibility and exact v3-subset role relationship
    if v64['marks'] != v67['marks'] or v67['marks'] != list(D112_V3_MARKS):
        raise SystemExit('refused: MV-64 and MV-67 mark lists do not match D-112 v3 marks')
    if v67['roles'] != [*D112_V3_ROLES, 'other']:
        raise SystemExit('refused: MV-67 role list does not match D-112 v3 roles + other')
    role_diff = set(v64['roles']) - set(v67['roles'])
    if role_diff != {DROPPED_V2_ROLE} or not (set(v67['roles']) < set(v64['roles'])):
        raise SystemExit('refused: MV-64 roles must equal MV-67 roles plus dropped refute_or_reject')

    # Verify zero MV-33 and test-half overlap from provenance
    for label, frz in (('MV-64', v64['mv64_freeze']), ('MV-67', v67['mv67_freeze'])):
        excl = frz.get('slice', {}).get('exclusions', {})
        if 'mv33_docs_overlap' in excl and excl['mv33_docs_overlap'] != 0:
            raise SystemExit(f'refused: {label} freeze.json reports non-zero MV-33 overlap ({excl["mv33_docs_overlap"]})')
        if 'test_half_docs_overlap' in excl and excl['test_half_docs_overlap'] != 0:
            raise SystemExit(
                f'refused: {label} freeze.json reports non-zero test-half overlap ({excl["test_half_docs_overlap"]})'
            )

    # Verify strict 0 sentence-key overlap between MV-64 and MV-67
    keys64, docs64 = _read_table_keys_and_docs(v64['paths']['run/table.jsonl'])
    keys67, docs67 = _read_table_keys_and_docs(v67['paths']['run/table.jsonl'])
    overlap = keys64 & keys67
    if overlap:
        raise SystemExit(f'refused: non-zero sentence-key overlap between MV-64 and MV-67 ({len(overlap)} sentences)')

    # Verify direct MV-33 doc disjointness if mv33_dir is available
    mv33_docs = _collect_mv33_docs(mv33_dir)
    all_docs = docs64 | docs67
    mv33_overlap = mv33_docs & all_docs
    if mv33_overlap:
        raise SystemExit(f'refused: non-zero MV-33 document overlap ({len(mv33_overlap)} docs)')

    return {
        'mv64': v64,
        'mv67': v67,
        'mv64_sha256': v64['mv64_sha256'],
        'mv67_sha256': v67['mv67_sha256'],
        'model_sha256': v67['model_sha256'],
        'roles': list(v67['roles']),
        'marks': list(v67['marks']),
        'folds_number': v67['folds_number'],
        'mv67_folds_seed': v67['folds_seed'],
        'sentence_key_overlap': 0,
        'mv33_docs_overlap': 0,
        'mv33_docs_checked': len(mv33_docs),
        'mv64_docs_count': len(docs64),
        'mv67_docs_count': len(docs67),
        'mv67_subset_of_mv64_docs': docs67 <= docs64,
    }


def _assign_pooled_folds(
    mv67_sizes: Counter[str],
    mv64_extra_docs: dict[str, str],
    *,
    n_folds: int,
    mv67_folds_seed: int,
    extra_folds_seed: int = EXTRA_FOLDS_SEED,
    mv69_table_compat_path: Path | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Preserve MV-67's exact fold assignment and assign MV-64-only docs stratified by area."""
    mv67_folds = cl.make_folds(mv67_sizes, number=n_folds, seed=mv67_folds_seed)
    mv67_fold_of_doc = {doc: k for k, fold in enumerate(mv67_folds) for doc in fold}

    if mv69_table_compat_path is not None:
        p69 = Path(mv69_table_compat_path)
        if not p69.is_file():
            raise SystemExit(f'refused: MV-69 table_compat.jsonl not found: {p69}')
        mv69_fold_of_doc: dict[str, int] = {}
        with p69.open('r', encoding='utf-8') as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                r = json.loads(raw)
                d, f = r['doc'], r['fold']
                if d in mv69_fold_of_doc and mv69_fold_of_doc[d] != f:
                    raise SystemExit('refused: MV-69 table_compat.jsonl has document in multiple folds')
                mv69_fold_of_doc[d] = f
        if mv69_fold_of_doc != mv67_fold_of_doc:
            raise SystemExit('refused: computed MV-67 fold assignment does not match MV-69 table_compat.jsonl')

    # Deterministic area-stratified assignment for MV-64-only docs
    by_area: dict[str, list[str]] = defaultdict(list)
    for doc in sorted(mv64_extra_docs):
        by_area[mv64_extra_docs[doc]].append(doc)
    rng = random.Random(extra_folds_seed)
    area_queues: list[list[str]] = []
    for area in sorted(by_area):
        docs_in_area = list(by_area[area])
        rng.shuffle(docs_in_area)
        area_queues.append(docs_in_area)

    # Interleave across areas round-robin so every area is spread across distinct folds
    ordered_extra: list[str] = []
    while any(area_queues):
        for q in area_queues:
            if q:
                ordered_extra.append(q.pop(0))

    # Order folds by current MV-67 sentence count (ascending, tie-break by fold index)
    mv67_fold_sents = {f: sum(mv67_sizes[d] for d, ff in mv67_fold_of_doc.items() if ff == f) for f in range(n_folds)}
    fold_order = sorted(range(n_folds), key=lambda f: (mv67_fold_sents[f], f))

    fold_of_doc = dict(mv67_fold_of_doc)
    for idx, doc in enumerate(ordered_extra):
        fold_of_doc[doc] = fold_order[idx % n_folds]

    # Verify every fold has docs from both sources (when enough extra docs exist)
    mv67_set = set(mv67_fold_of_doc)
    extra_set = set(mv64_extra_docs)
    for f in range(n_folds):
        docs_f = {d for d, ff in fold_of_doc.items() if ff == f}
        if not (docs_f & mv67_set):
            raise SystemExit(f'refused: fold {f} holds no MV-67 documents')
        if len(extra_set) >= n_folds and not (docs_f & extra_set):
            raise SystemExit(f'refused: fold {f} holds no MV-64-only documents')

    return fold_of_doc, mv67_fold_of_doc


def _mask_refute_if_present(role_cell: dict) -> tuple[dict, bool]:
    """Deterministically mask role cell if either reader answered dropped refute_or_reject."""
    ra = role_cell.get('A')
    rb = role_cell.get('B')
    rsoft = role_cell.get('soft')
    has_refute = (
        ra == DROPPED_V2_ROLE
        or rb == DROPPED_V2_ROLE
        or (isinstance(rsoft, dict) and DROPPED_V2_ROLE in rsoft)
    )
    if has_refute:
        return {'A': None, 'B': None, 'soft': None}, True
    return role_cell, False


def build_pooled_compat(
    *,
    mv67_sections_path: Path,
    mv64_sections_path: Path,
    mv67_table_path: Path,
    mv64_table_path: Path,
    out_dir: Path,
    mv67_folds_number: int,
    mv67_folds_seed: int,
    extra_folds_seed: int = EXTRA_FOLDS_SEED,
    mv69_table_compat_path: Path | None = None,
) -> dict:
    """Merge MV-67 and MV-64 sections & tables into MV-58 compat adapters + private slice_map.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # 1. Merge sections.jsonl -> sections_compat.jsonl, verifying exact match on shared (doc, section)
    merged_sections: dict[tuple[str, str], dict] = {}
    section_order: list[tuple[str, str]] = []
    mv67_sec_keys: set[tuple[str, str]] = set()
    mv64_sec_keys: set[tuple[str, str]] = set()
    mv67_sec_lines = 0
    mv64_sec_lines = 0

    for src_label, sec_path in (('mv67', Path(mv67_sections_path)), ('mv64', Path(mv64_sections_path))):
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
                if src_label == 'mv67':
                    mv67_sec_lines += 1
                    mv67_sec_keys.add(key)
                else:
                    mv64_sec_lines += 1
                    mv64_sec_keys.add(key)
                canon = mtm._sha256_obj([area, heading, paras])
                if key in merged_sections:
                    if merged_sections[key]['_canon'] != canon:
                        raise SystemExit(
                            f'refused: shared section mismatch between MV-67 and MV-64 '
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

    mv67_sec_count = len(mv67_sec_keys)
    mv64_sec_count = len(mv64_sec_keys)
    shared_sec_count = len(mv67_sec_keys & mv64_sec_keys)

    sections_compat_path = out_dir / 'sections_compat.jsonl'
    sec_part = sections_compat_path.with_name(sections_compat_path.name + '.part')
    with sec_part.open('w', encoding='utf-8') as dst:
        for key in section_order:
            rec = {k: v for k, v in merged_sections[key].items() if k != '_canon'}
            dst.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + '\n')
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(sec_part, sections_compat_path)

    # 2. Pass 1 over tables: compute MV-67 doc sizes and MV-64-only doc areas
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

    fold_of_doc, mv67_fold_of_doc = _assign_pooled_folds(
        mv67_sizes,
        mv64_extra_docs,
        n_folds=mv67_folds_number,
        mv67_folds_seed=mv67_folds_seed,
        extra_folds_seed=extra_folds_seed,
        mv69_table_compat_path=mv69_table_compat_path,
    )

    # 3. Pass 2: stream MV-67 then MV-64 rows into table_compat.jsonl + slice_map.json
    table_compat_path = out_dir / 'table_compat.jsonl'
    tbl_part = table_compat_path.with_name(table_compat_path.name + '.part')
    seen_keys: set[tuple[str, str, int]] = set()
    slice_entries: dict[str, str] = {}
    mv67_rows = 0
    mv64_rows = 0
    masked_refute = 0

    with tbl_part.open('w', encoding='utf-8') as dst:
        for src_label, tbl_path in (('mv67', Path(mv67_table_path)), ('mv64', Path(mv64_table_path))):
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
                        role_cell, was_masked = _mask_refute_if_present(role_cell)
                        if was_masked:
                            masked_refute += 1
                        mv64_rows += 1
                    else:
                        mv67_rows += 1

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

    slice_map_path = out_dir / 'slice_map.json'
    slice_map_doc = {
        'version': 1,
        'counts': {
            'mv67': mv67_rows,
            'mv64': mv64_rows,
            'total': mv67_rows + mv64_rows,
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
        'mv67_sections': mv67_sec_count,
        'mv64_sections': mv64_sec_count,
        'shared_sections': shared_sec_count,
        'shared_sections_exact_match': shared_sec_count,
        'unique_sections': len(section_order),
        'mv67_rows': mv67_rows,
        'mv64_rows': mv64_rows,
        'total_rows': mv67_rows + mv64_rows,
        'masked_refute_or_reject_rows': masked_refute,
        'mv67_docs_folds_preserved': len(mv67_fold_of_doc),
        'mv64_only_docs_assigned': len(mv64_extra_docs),
        'fold_of_doc': fold_of_doc,
        'mv67_docs': set(mv67_fold_of_doc),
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
    """Build explicit zero-hidden-default MV-58 config.json with MV-69 balanced loss_weights and MV-74 seeds."""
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


def _summarize_pooled_by_source(
    table_compat_path: Path,
    slice_map_path: Path,
    roles: list[str],
    marks: list[str],
    n_folds: int,
    mv67_docs: set[str],
) -> tuple[dict, dict]:
    """Compute per-fold source breakdown and per-head agreed positive counts (pooled vs MV-67 vs MV-64)."""
    slice_entries = mtm._load_json(slice_map_path, 'slice_map.json')['entries']
    fold_src_docs = {f: {'mv67': set(), 'mv64_only': set()} for f in range(n_folds)}
    fold_src_sents = {f: {'mv67': 0, 'mv64': 0} for f in range(n_folds)}
    fold_src_secs = {f: set() for f in range(n_folds)}

    role_agreed = {r: {'pooled': 0, 'mv67': 0, 'mv64': 0} for r in roles}
    mark_agreed_yes = {m: {'pooled': 0, 'mv67': 0, 'mv64': 0} for m in marks}
    head_agreed_total = {h: {'pooled': 0, 'mv67': 0, 'mv64': 0} for h in ['role', *marks]}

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
            'mv64_only_documents': len(fold_src_docs[f]['mv64_only']),
            'mv67_sentences': fold_src_sents[f]['mv67'],
            'mv64_sentences': fold_src_sents[f]['mv64'],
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
    """Build exact MV-74 Step 2 RTX 3090 fit, predict, read, compare, and move_tagger_serve commands."""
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
            f'/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 180m '
            f'-n "embed-write MV-74 fit folds {all_folds}" -- '
            f'{py_train} -m experiments.move_tagger_multi fit --out {out_str} --folds {all_folds}'
        ),
        'predict': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 20m '
            f'-n "embed-write MV-74 predict" -- '
            f'{py_train} -m experiments.move_tagger_multi predict --out {out_str}'
        ),
        'read': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-74 read" -- '
            f'{py_gate} -m experiments.move_tagger_multi read --out {out_str}'
        ),
        'compare_subsets': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-74 compare subsets" -- '
            f'{py_gate} -m experiments.d112_pooled_scaling_rehearsal compare '
            f'--out {out_str} --mv69-dir {MV69_DIR} --mv68-dir {MV68_DIR} '
            f'--write {out_str}/subset_compare.json'
        ),
        'serve_export_fold0': (
            f'/work/gpuqueue/bin/gq run -c cpu:4 -e 5m '
            f'-n "embed-write MV-74 serve export" -- '
            f'{py_gate} -m experiments.move_tagger_serve export '
            f'--run-dir {out_str} --arm shared --fold 0 --out {out_str}/bundle-fold0'
        ),
        'serve_score_fold0': (
            f'/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m '
            f'-n "embed-write MV-74 serve score" -- '
            f'{py_train} -m experiments.move_tagger_serve score '
            f'--bundle {out_str}/bundle-fold0 --sections {sec_str} '
            f'--out {out_str}/serve-preds-fold0.jsonl --device cuda'
        ),
    }


def freeze(
    mv64_dir: Path = MV64_DIR,
    mv67_dir: Path = MV67_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    *,
    model_dir: Path = MODERNBERT_DIR,
    mv33_dir: Path | None = MV33_DIR,
    mv69_table_compat_path: Path | None = MV69_DIR / 'table_compat.jsonl',
    expected_mv64_sha256: dict[str, str] = MV64_SHA256,
    expected_mv67_sha256: dict[str, str] = MV67_SHA256,
    expected_model_sha256: dict[str, str] = MODERNBERT_SHA256,
    encoder_cfg: dict | None = None,
) -> dict:
    """Execute MV-74 Step 1 freeze (0 fits, 0 model requests, $0.00 USD) and write freeze + preregistration."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists() or (out / 'plan.json').exists():
        raise SystemExit('refused: freeze.json or plan.json already exists')

    verified = verify_inputs(
        mv64_dir=mv64_dir,
        mv67_dir=mv67_dir,
        model_dir=model_dir,
        mv33_dir=mv33_dir,
        expected_mv64_sha256=expected_mv64_sha256,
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
    pooled_info = build_pooled_compat(
        mv67_sections_path=verified['mv67']['paths']['sections.jsonl'],
        mv64_sections_path=verified['mv64']['paths']['sections.jsonl'],
        mv67_table_path=verified['mv67']['paths']['run/table.jsonl'],
        mv64_table_path=verified['mv64']['paths']['run/table.jsonl'],
        out_dir=out,
        mv67_folds_number=verified['folds_number'],
        mv67_folds_seed=verified['mv67_folds_seed'],
        extra_folds_seed=EXTRA_FOLDS_SEED,
        mv69_table_compat_path=mv69_table_compat_path,
    )

    report_compat = {
        'adapter': 'mv74_pooled_mv67_mv64_to_move_tagger_multi_report_compat_v1',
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
    fold_breakdown, per_head_source = _summarize_pooled_by_source(
        pooled_info['table_compat_path'],
        pooled_info['slice_map_path'],
        roles,
        marks,
        n_folds,
        pooled_info['mv67_docs'],
    )
    for f_key, stats in fold_summary.items():
        stats.update(fold_breakdown[f_key])

    forbidden = (
        d112m._collect_forbidden_tokens(verified['mv67']['paths']['sections.jsonl'], all_docs, all_sections)
        | d112m._collect_forbidden_tokens(verified['mv64']['paths']['sections.jsonl'], all_docs, all_sections)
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
        'sources': ['MV-67 (D-112 v3)', 'MV-64 (D-112 v2, refute_or_reject role masked)'],
        'mv67_documents': verified['mv67_docs_count'],
        'mv64_documents': verified['mv64_docs_count'],
        'mv67_subset_of_mv64_docs': verified['mv67_subset_of_mv64_docs'],
        'mv64_only_documents': pooled_info['mv64_only_docs_assigned'],
        'mv67_sections': pooled_info['mv67_sections'],
        'mv64_sections': pooled_info['mv64_sections'],
        'shared_sections': pooled_info['shared_sections'],
        'shared_sections_exact_match': pooled_info['shared_sections_exact_match'],
        'unique_sections': pooled_info['unique_sections'],
        'mv67_sentences': pooled_info['mv67_rows'],
        'mv64_sentences': pooled_info['mv64_rows'],
        'pooled_sentences': pooled_info['total_rows'],
        'sentence_key_overlap': verified['sentence_key_overlap'],
        'mv33_docs_overlap': verified['mv33_docs_overlap'],
        'mv33_docs_checked': verified['mv33_docs_checked'],
        'masked_refute_or_reject_rows': pooled_info['masked_refute_or_reject_rows'],
        'mv67_docs_folds_preserved': pooled_info['mv67_docs_folds_preserved'],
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
        },
    }

    code_sha256 = {
        Path(__file__).name: mtm._sha256_file(__file__),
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
        'version': 'pooled-v2-v3',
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
            'version': 'pooled-v2-v3',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated freeze (D-034, D-110, D-112). Strictly LLM-built provisional '
                'pooled-data scaling (MV-64 + MV-67, 2x sentences) balanced-loss multi-head '
                'ModernBERT-base rehearsal (10 active heads: role [8 D-112 v3 roles + other] '
                'weight 1.0, each of 9 marks weight 1/9, sum 2.0; 26 refute_or_reject rows masked '
                'for role while preserving all 9 marks). NOT MV-46 operator-edited scheme and '
                'decides nothing for MV-33, MV-43, MV-44, or MV-46. Zero fits run, zero model requests sent.'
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


def _plan_key_to_index(plan_obj: mtm.Plan) -> dict[tuple[str, str, int], int]:
    """Map every (doc, section, sentence) in plan_obj.sections to its global sentence index."""
    mapping: dict[tuple[str, str, int], int] = {}
    for sec_info in plan_obj.sections:
        doc = sec_info['doc']
        sec = sec_info['section']
        start = sec_info['start']
        for local_i in range(sec_info['sentences']):
            mapping[(doc, sec, local_i)] = start + local_i
    return mapping


def _compare_one_subset(
    *,
    subset_name: str,
    target_slice: str,
    pooled_plan: mtm.Plan,
    pooled_npz,
    base_plan: mtm.Plan,
    base_npz,
    slice_entries: dict[str, str],
    require_identical_folds: bool,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Run paired document-level bootstrap comparison on one verified subset (pooled minus baseline)."""
    pooled_idx_map = _plan_key_to_index(pooled_plan)
    base_idx_map = _plan_key_to_index(base_plan)

    # Collect ordered slice keys belonging to target_slice
    slice_keys: list[tuple[str, str, int]] = []
    for k_str, src in slice_entries.items():
        if src != target_slice:
            continue
        doc, sec, sent_s = k_str.split('\t')
        slice_keys.append((doc, sec, int(sent_s)))
    if not slice_keys:
        raise SystemExit(f'refused: slice_map has no entries for {target_slice}')

    # Verify exact sentence and fold alignment
    aligned_pairs: list[tuple[str, int, int]] = []
    subset_docs: set[str] = set()
    folds_identical = True
    for key in slice_keys:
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
        'slice': target_slice,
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
    bootstrap_draws: int = 2000,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    out_path: Path | None = None,
) -> dict:
    """Compare MV-74 predictions against MV-69 (MV-67 subset) and MV-68 (MV-64 subset) via paired bootstrap."""
    pooled_dir = Path(pooled_dir)
    mv69_dir = Path(mv69_dir)
    mv68_dir = Path(mv68_dir)

    pooled_plan, pooled_plan_sha = mtm._planned(pooled_dir)
    mv69_plan, mv69_plan_sha = mtm._planned(mv69_dir)
    mv68_plan, mv68_plan_sha = mtm._planned(mv68_dir)

    slice_map = mtm._load_json(pooled_dir / 'slice_map.json', 'slice_map.json')
    slice_entries = slice_map.get('entries')
    if not isinstance(slice_entries, dict) or not slice_entries:
        raise SystemExit('refused: slice_map.json is missing or empty')

    for label, d in (('pooled', pooled_dir), ('mv69', mv69_dir), ('mv68', mv68_dir)):
        if not (d / 'predictions.npz').is_file():
            raise SystemExit(f'refused: {label} predictions.npz is missing: {d / "predictions.npz"}')

    with (
        np.load(pooled_dir / 'predictions.npz') as npz_pooled,
        np.load(mv69_dir / 'predictions.npz') as npz_mv69,
        np.load(mv68_dir / 'predictions.npz') as npz_mv68,
    ):
        cmp_mv67 = _compare_one_subset(
            subset_name='mv67_subset_vs_mv69',
            target_slice='mv67',
            pooled_plan=pooled_plan,
            pooled_npz=npz_pooled,
            base_plan=mv69_plan,
            base_npz=npz_mv69,
            slice_entries=slice_entries,
            require_identical_folds=True,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed,
        )
        cmp_mv64 = _compare_one_subset(
            subset_name='mv64_subset_vs_mv68',
            target_slice='mv64',
            pooled_plan=pooled_plan,
            pooled_npz=npz_pooled,
            base_plan=mv68_plan,
            base_npz=npz_mv68,
            slice_entries=slice_entries,
            require_identical_folds=False,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=bootstrap_seed + 100,
        )

    result = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'plan_sha256': {
            'mv74': pooled_plan_sha,
            'mv69': mv69_plan_sha,
            'mv68': mv68_plan_sha,
        },
        'predictions_sha256': {
            'mv74': mtm._sha256_file(pooled_dir / 'predictions.npz'),
            'mv69': mtm._sha256_file(mv69_dir / 'predictions.npz'),
            'mv68': mtm._sha256_file(mv68_dir / 'predictions.npz'),
        },
        'comparisons': {
            'mv67_subset_vs_mv69': cmp_mv67,
            'mv64_subset_vs_mv68': cmp_mv64,
        },
    }

    # Privacy guard & zero-NaN check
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
        description='MV-74: D-112 pooled-data scaling (MV-64 + MV-67) multi-head rehearsal freeze & subset compare.'
    )
    sub = parser.add_subparsers(dest='stage', required=True)

    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--mv64-dir', type=Path, default=MV64_DIR)
    p_freeze.add_argument('--mv67-dir', type=Path, default=MV67_DIR)
    p_freeze.add_argument('--model-dir', type=Path, default=MODERNBERT_DIR)
    p_freeze.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
    p_freeze.add_argument('--mv69-table-compat', type=Path, default=MV69_DIR / 'table_compat.jsonl')
    p_freeze.add_argument('--out', type=Path, default=OUT)
    p_freeze.add_argument('--record', type=Path, default=RECORD)

    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('--out', type=Path, default=OUT)
    p_cmp.add_argument('--mv69-dir', type=Path, default=MV69_DIR)
    p_cmp.add_argument('--mv68-dir', type=Path, default=MV68_DIR)
    p_cmp.add_argument('--bootstrap-draws', type=int, default=2000)
    p_cmp.add_argument('--bootstrap-seed', type=int, default=BOOTSTRAP_SEED)
    p_cmp.add_argument('--write', type=Path, default=None)

    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        res = freeze(
            mv64_dir=args.mv64_dir,
            mv67_dir=args.mv67_dir,
            out=args.out,
            record_path=args.record,
            model_dir=args.model_dir,
            mv33_dir=args.mv33_dir,
            mv69_table_compat_path=args.mv69_table_compat,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.stage == 'compare':
        res = compare_subsets(
            pooled_dir=args.out,
            mv69_dir=args.mv69_dir,
            mv68_dir=args.mv68_dir,
            bootstrap_draws=args.bootstrap_draws,
            bootstrap_seed=args.bootstrap_seed,
            out_path=args.write,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
