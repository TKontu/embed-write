"""MV-78 (D-112 v3 Scale-Up Batch): 2,400-Sentence Fresh Zero-Overlap Freeze, Dual-3090 Runner & Evaluation.

Caller: its own command line (unwired in product code by design)::

    python -m experiments.d112_v3_scale_batch freeze [--moves-dir DIR] [--out DIR] [--prereg FILE]
    python -m experiments.d112_v3_scale_batch label A|B [--out DIR] [--prereg FILE]
    python -m experiments.d112_v3_scale_batch read [--out DIR] [--prereg FILE]
    python -m experiments.d112_v3_scale_batch compare [--out DIR] [--mv67-dir DIR] [--prereg FILE]

Scientific motivation (D-110, D-112, D-034, D-023, D-102):
- D-023-audited MV-75 (PR #1514) showed unsaturated monotonic 1x -> 2x -> 3x scaling across
  3,633 zero-overlap sentences while 722 unused non-MV-33 stretches (8,553 sentences across
  9 discovery documents spanning all 5 verbatim MV-75 document folds) remain untouched.
- MV-78 freezes a balanced ~2,400-sentence fresh zero-overlap batch (per-doc cap <= 650,
  fresh seed 78001) under MV-67's EXACT audited D-112 v3 8-role + 9-mark scheme (reusing
  experiments/d112_v3_scheme.py verbatim without modifying any frozen file) for dual local
  RTX 3090 readers (c0.qwen3.8-27b-hq Reader A, c2.gemma-26b Reader B, $0.00 USD cloud spend).
- Strictly LLM-built / provisional experiment ($0.00 USD cloud spend, zero expert/operator
  judgment, NOT MV-44's or MV-46's final operator-edited scheme, decides nothing for
  MV-33/MV-43/MV-44/MV-46).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

from experiments import card_rule
from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import d112_v4_hybrid_scheme as v4
from experiments import moves_zones as mz
from experiments import open_labels as ol

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_OUTPUT = REPO / 'output' if (REPO / 'output' / 'moves' / 'mv67-r313').is_dir() else MAIN_OUTPUT
DEFAULT_MOVES_DIR = DEFAULT_OUTPUT / 'moves'
DEFAULT_MV67_DIR = DEFAULT_MOVES_DIR / 'mv67-r313'
DEFAULT_OUT_DIR = DEFAULT_MOVES_DIR / 'mv78-r313'
DEFAULT_PREREG = REPO / 'experiments' / 'preregistration' / 'd112_v3_scale_batch.json'

TARGET_SENTENCES = 2400
PER_DOC_CAP = 650
MIN_DOCUMENTS = 9
MIN_AREAS = 4
MIN_FOLDS = 5

READER_A_MODEL = 'c0.qwen3.8-27b-hq'
READER_B_MODEL = 'c2.gemma-26b'
LOCAL_CARD_RE = v4.LOCAL_CARD_RE
MAX_PARSE_ATTEMPTS = v4.MAX_PARSE_ATTEMPTS
STEP2_CONTRACT = v4.STEP2_CONTRACT
MV67_AUDITED_BASELINE = v4.MV67_AUDITED_BASELINE

PINNED_MV67_HASHES = dict(v4.PINNED_MV67_HASHES)
PINNED_MV73_HASHES = {
    'sections.jsonl': '6f00a9af9d5c58c7c8031cbb5689696e329646da699dd61c66ab0ae1ed642e46',
    'freeze.json': 'eb78ff50ee1600d13cd36687968fce3b064159cab9cb0474c3528887104ec89a',
}
PINNED_MV75_HASHES = {
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
}

# Re-export exact MV-67 v3 scheme, prompt builders, and parsers verbatim (zero modification)
build_v3_scheme = v3.build_v3_scheme
build_role_prompt = v3.build_role_prompt
build_mark_prompt = v3.build_mark_prompt
parse_roles = v3.parse_roles
parse_marks = v3.parse_marks

# Re-export verified helpers from d112_v4_hybrid_scheme without modifying upstream modules
_utc_now = v4._utc_now
_active_lease_id = v4._active_lease_id
_sha256_file = v4._sha256_file
_atomic_write_text = v4._atomic_write_text
scan_6gram_leaks = v4.scan_6gram_leaks
_check_local_endpoint = v4._check_local_endpoint
_default_base_url = v4._default_base_url
LocalClient = v4.LocalClient
_build_jobs = v4._build_jobs
_append_jsonl = v4._append_jsonl
_load_journal = v4._load_journal
_compute_first_requests = v4._compute_first_requests
_population_stats = v4._population_stats
_doc_bootstrap_weights = v4._doc_bootstrap_weights
_evaluate_table_rows = v4._evaluate_table_rows

PREREGISTERED_VERDICT_SPEC = {
    'preconditions': {
        'min_answered_role_share': 0.95,
        'min_relabel_micro_share': 0.85,
        'require_all_10_relabel_tasks_hold': True,
        'population_mode': 'fresh_zero_overlap_balanced_non_mv33_stretches',
        'comparison_mode': 'unpaired_fresh_scale_population_vs_mv67_reference',
    },
    'replicates_v3_at_scale': {
        'description': (
            'All four conditions hold simultaneously (given valid run): '
            '(R1) outside_mean <= 0.05 and both readers outside <= 0.15; '
            '(R2) overall_role_kappa >= 0.58; '
            '(R3) >= 6/8 roles achieve kappa >= 0.60; '
            '(R4) >= 7/9 marks achieve kappa >= 0.60.'
        ),
        'max_outside_mean_share': 0.05,
        'max_reader_outside_share': 0.15,
        'min_overall_role_kappa': 0.58,
        'min_roles_passing_060': 6,
        'min_marks_passing_060': 7,
    },
    'fails_replication': {
        'description': (
            'Triggered if ANY failure condition holds (given valid run): '
            '(F1) outside_mean > 0.10; OR '
            '(F2) overall_role_kappa < 0.50; OR '
            '(F3) < 4/8 roles achieve kappa >= 0.60; OR '
            '(F4) < 5/9 marks achieve kappa >= 0.60.'
        ),
        'max_outside_mean_share_fail': 0.10,
        'min_overall_role_kappa_floor': 0.50,
        'min_roles_passing_floor': 4,
        'min_marks_passing_floor': 5,
    },
    'partial_replication': {
        'description': (
            'All remaining valid runs where neither replicates_v3_at_scale nor '
            'fails_replication triggers.'
        ),
    },
    'invalid_run': {
        'description': (
            'Triggered if n_both_roles / n_total < 0.95, OR either reader fails 10% relabel '
            'stability (micro_share < 0.85 or any of the 10 tasks fails to hold), OR any '
            'core metric is missing.'
        ),
    },
}


# --- Dual-card local config & validation (0.00 USD cloud spend) ---------------------------------------------------

def build_config() -> dict:
    """Build MV-78 Step 2 config: c0.qwen3.8-27b-hq + c2.gemma-26b, fresh seeds 78001..78005."""
    return {
        'readers': [
            {
                'provider': 'local',
                'model': READER_A_MODEL,
                'base_url': None,
                'price': None,
                'cap_usd': None,
                'timeout': 300,
                'max_tokens': 4096,
                'roles_a_request': 10,
                'marks_a_request': 10,
                'tokens_per_byte': 0.5,
            },
            {
                'provider': 'local',
                'model': READER_B_MODEL,
                'base_url': None,
                'price': None,
                'cap_usd': None,
                'timeout': 300,
                'max_tokens': 4096,
                'roles_a_request': 10,
                'marks_a_request': 10,
                'tokens_per_byte': 0.5,
            },
        ],
        'decoding': {
            'temperature': 0,
            'presence_penalty': 0,
            'max_tokens': 4096,
        },
        'gates': {
            'kappa': {'least': 0.60},
            'outside': {'most': 0.15},
            'bootstrap': {'resamples': 2000, 'seed': 78001, 'unit': 'whole_document', 'ci': 0.95},
            'soft': {'most_without': 0.05},
            'relabel': {'share': 0.10, 'least': 0.85, 'seed': 78002},
            'examples': {'least': 10, 'documents': 2, 'areas': 2, 'seed': 78003},
            'folds': {'number': 5, 'seed': 78004},
            'audit': {'number': 40, 'seed': 78005},
        },
        'step2_contract': STEP2_CONTRACT,
    }


def check_dual_local_config(config: dict) -> dict:
    """Validate MV-78 dual-card local config supporting independent c0 + c2 readers (0.00 USD)."""
    cl._need(config, dict(readers=cl._list, gates=lambda x: isinstance(x, dict)), 'the config')
    readers = config['readers']
    if len(readers) != 2:
        raise SystemExit('refused: the config must name exactly two readers')
    cards = []
    for i, r in enumerate(readers, 1):
        where = f'reader {i}'
        cl._need(r, cl.READER, where)
        if r['provider'] != cl.LOCAL:
            raise SystemExit(f'refused: {where}: MV-78 requires local provider (0.00 USD cloud spend)')
        if r.get('base_url') is not None or r.get('price') is not None or r.get('cap_usd') is not None:
            raise SystemExit(
                f'refused: {where}: local reader must have base_url, price, and cap_usd set to null'
            )
        model = r['model']
        if 'split' in model.lower() or not LOCAL_CARD_RE.match(model):
            raise SystemExit(f'refused: {where}: model must be a non-split c0. or c2. alias')
        cards.append(card_rule.card_of(model))
    if readers[0]['model'] == readers[1]['model']:
        raise SystemExit('refused: both readers cannot be the same model')
    if set(cards) != {'c0', 'c2'}:
        raise SystemExit('refused: MV-78 readers must run on independent cards c0 and c2')
    for gate, fields in cl.GATES.items():
        cl._need(config['gates'].get(gate), fields, f'gate {gate}')
    cl._need(config['gates'].get('outside'), {'most': cl._share}, 'gate outside')
    cl._need(
        config['gates'].get('bootstrap'),
        {'resamples': cl._count, 'seed': cl._seed, 'unit': cl._text, 'ci': cl._share},
        'gate bootstrap',
    )
    return config


# --- Balanced zero-overlap discovery slice selection (excluding MV-33..MV-73 + per-doc cap <= 650) ----------------

def _stretches_to_sentence_keys(
    stretches: set[tuple[tuple[str, str], int, int]] | list[tuple[tuple[str, str], int, int]],
) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    for (doc, sec), start, end in stretches:
        for idx in range(start, end):
            keys.add((doc, sec, idx))
    return keys


def _load_mv75_doc_folds(table_compat_path: Path) -> tuple[dict[str, int], str]:
    """Read-only extraction of doc -> MV-75 fold mapping and SHA-256 from mv75-r313/table_compat.jsonl."""
    if not table_compat_path.is_file():
        raise SystemExit(f'refused: missing required MV-75 fold mapping {table_compat_path}')
    raw = table_compat_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc_to_fold: dict[str, int] = {}
    for line in raw.decode('utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        doc = row['doc']
        fold = int(row['fold'])
        prev = doc_to_fold.get(doc)
        if prev is not None and prev != fold:
            raise SystemExit(f'refused: inconsistent MV-75 fold assignment for a document ({prev} vs {fold})')
        doc_to_fold[doc] = fold
    return doc_to_fold, sha


def select_balanced_scale_stretches(
    moves_dir: Path,
    *,
    target_sentences: int = TARGET_SENTENCES,
    per_doc_cap: int = PER_DOC_CAP,
    min_documents: int = MIN_DOCUMENTS,
    min_folds: int = MIN_FOLDS,
) -> tuple[list[tuple[tuple[str, str], int, int]], dict]:
    """Select strictly disjoint balanced non-MV-33 stretches excluding all prior slices PLUS MV-73.

    Deterministic round-robin algorithm (zero RNG, exact tie-break):
    1. Load and hash all required upstream freezes (mv40, mv56, mv33, mv42, mv43, mv51, mv37),
       all 6 prior closed-labelled sections.jsonl files (mv61, mv63, mv64, mv67, mv71, mv73),
       and mv75-r313/table_compat.jsonl (read-only doc -> fold mapping).
    2. Exclude MV-33, MV-40 test-half, MV-42, MV-43 docs; MV-51, MV-37 sections; and all
       stretches from MV-61, MV-63, MV-64, MV-67, MV-71, and MV-73.
    3. Order remaining eligible documents by first appearance in mv40['discovery']['order'],
       then any remainder document in tier1_unread. Within each doc, place Tier 1
       ('unread_post_mv56') stretches first, then Tier 2 ('mv40_mv56_open_only').
    4. Draw round-robin (1 stretch per doc per pass). Once adding a doc's next stretch would
       exceed ``per_doc_cap``, mark that doc capped and stop adding stretches to it. Stop
       globally once ``cumulative_sentences >= target_sentences`` after finishing the current
       stretch.
    5. Mechanically assert 0 doc/section/stretch overlap AND 0 sentence-key (doc, section, sent)
       overlap against all prior closed-labelled slices (MV-61, MV-63, MV-64, MV-67, MV-71, MV-73).
    """
    required_json = (
        'mv40-r313/freeze.json',
        'mv56-r313/freeze.json',
        'mv33-r313/freeze.json',
        'mv42-r313/freeze.json',
        'mv43-r313/freeze.json',
        'mv51-r313/freeze.json',
        'mv37-r313/freeze.json',
    )
    required_jsonl = (
        'mv61-r313/sections.jsonl',
        'mv63-r313/sections.jsonl',
        'mv64-r313/sections.jsonl',
        'mv67-r313/sections.jsonl',
        'mv71-r313/sections.jsonl',
        'mv73-r313/sections.jsonl',
    )

    freezes: dict[str, dict] = {}
    inputs_sha256: dict[str, str] = {}
    for rel in required_json:
        p = moves_dir / rel
        if not p.is_file():
            raise SystemExit(f'refused: missing required freeze {rel}')
        raw = p.read_bytes()
        inputs_sha256[rel] = hashlib.sha256(raw).hexdigest()
        freezes[rel] = json.loads(raw)

    jsonl_stretches: dict[str, set[tuple[tuple[str, str], int, int]]] = {}
    for rel in required_jsonl:
        p = moves_dir / rel
        if not p.is_file():
            raise SystemExit(f'refused: missing required sections file {rel}')
        raw = p.read_bytes()
        inputs_sha256[rel] = hashlib.sha256(raw).hexdigest()
        jsonl_stretches[rel] = v3._load_sections_jsonl_stretches(p)

    doc_to_fold, mv75_table_sha = _load_mv75_doc_folds(moves_dir / 'mv75-r313' / 'table_compat.jsonl')
    inputs_sha256['mv75-r313/table_compat.jsonl'] = mv75_table_sha

    mv40 = freezes['mv40-r313/freeze.json']
    mv56 = freezes['mv56-r313/freeze.json']
    mv33 = freezes['mv33-r313/freeze.json']
    mv42 = freezes['mv42-r313/freeze.json']
    mv43 = freezes['mv43-r313/freeze.json']
    mv51 = freezes['mv51-r313/freeze.json']
    mv37 = freezes['mv37-r313/freeze.json']

    mv40_disc_order = [v3._stretch_tuple(s) for s in mv40['discovery']['order']]
    mv40_disc_drawn = set(mv40_disc_order[:mv40['discovery']['drawn']])
    mv40_test_docs = {s['section'][0] for s in mv40['test']['order']}

    mv56_order = [v3._stretch_tuple(s) for s in mv56['discovery']['order']]
    mv56_drawn = set(mv56_order[:mv56['discovery']['drawn']])
    mv56_remainder = mv56_order[mv56['discovery']['drawn']:]

    mv33_docs = {s['key'][0] for s in mv33['sections']}
    mv42_docs = v3._extract_mv42_docs(mv42)
    mv43_docs = {s['document'] for s in mv43['sections']}
    mv51_sections = {tuple(s['section']) for s in mv51['sections']}
    mv37_sections = {tuple(s['section']) for s in mv37['sections']}

    mv61_stretches = jsonl_stretches['mv61-r313/sections.jsonl']
    mv63_stretches = jsonl_stretches['mv63-r313/sections.jsonl']
    mv64_stretches = jsonl_stretches['mv64-r313/sections.jsonl']
    mv67_stretches = jsonl_stretches['mv67-r313/sections.jsonl']
    mv71_stretches = jsonl_stretches['mv71-r313/sections.jsonl']
    mv73_stretches = jsonl_stretches['mv73-r313/sections.jsonl']

    excl_docs = mv33_docs | mv40_test_docs | mv42_docs | mv43_docs
    excl_sections = mv51_sections | mv37_sections
    excl_stretches = (
        mv61_stretches
        | mv63_stretches
        | mv64_stretches
        | mv67_stretches
        | mv71_stretches
        | mv73_stretches
    )
    excl_sentence_keys = _stretches_to_sentence_keys(excl_stretches)
    open_drawn_set = mv40_disc_drawn | mv56_drawn

    def _is_eligible(item: tuple[tuple[str, str], int, int]) -> bool:
        return (
            item[0][0] not in excl_docs
            and item[0] not in excl_sections
            and item not in excl_stretches
        )

    tier1_unread: list[tuple[tuple[str, str], int, int]] = []
    seen_items: set[tuple[tuple[str, str], int, int]] = set()
    for item in mv56_remainder:
        if item in seen_items or item in open_drawn_set or not _is_eligible(item):
            continue
        seen_items.add(item)
        tier1_unread.append(item)

    tier2_open_only: list[tuple[tuple[str, str], int, int]] = []
    for item in mv40_disc_order:
        if item in seen_items or item not in open_drawn_set or not _is_eligible(item):
            continue
        seen_items.add(item)
        tier2_open_only.append(item)

    if not tier1_unread and not tier2_open_only:
        raise SystemExit('refused: no eligible fresh discovery stretches remain after exclusions')

    eligible_doc_set = {sec[0] for sec, _, _ in tier1_unread} | {sec[0] for sec, _, _ in tier2_open_only}
    doc_order: list[str] = []
    seen_docs: set[str] = set()
    for sec, _, _ in mv40_disc_order:
        d = sec[0]
        if d in eligible_doc_set and d not in seen_docs:
            seen_docs.add(d)
            doc_order.append(d)
    for sec, _, _ in tier1_unread:
        d = sec[0]
        if d not in seen_docs:
            seen_docs.add(d)
            doc_order.append(d)

    per_doc: dict[str, list[tuple[str, tuple[tuple[str, str], int, int]]]] = defaultdict(list)
    for item in tier1_unread:
        per_doc[item[0][0]].append(('unread_post_mv56', item))
    for item in tier2_open_only:
        per_doc[item[0][0]].append(('mv40_mv56_open_only', item))

    drawn: list[tuple[str, tuple[tuple[str, str], int, int]]] = []
    cum = 0
    doc_sents: Counter[str] = Counter()
    capped: set[str] = set()
    pos = {d: 0 for d in doc_order}
    while cum < target_sentences:
        progressed = False
        for d in doc_order:
            if d in capped or pos[d] >= len(per_doc[d]):
                continue
            src, item = per_doc[d][pos[d]]
            n_sent = item[2] - item[1]
            if doc_sents[d] + n_sent > per_doc_cap:
                capped.add(d)
                continue
            pos[d] += 1
            drawn.append((src, item))
            doc_sents[d] += n_sent
            cum += n_sent
            progressed = True
            if cum >= target_sentences:
                break
        if not progressed:
            break

    if cum < target_sentences and len(capped) < len(doc_order):
        raise SystemExit(
            f'refused: remaining eligible discovery pools yielded only {cum} sentences (< {target_sentences})'
        )
    if not drawn:
        raise SystemExit('refused: balanced draw selected zero stretches')

    selected = [item for _, item in drawn]
    sel_docs = {sec[0] for sec, _, _ in selected}
    sel_secs = {sec for sec, _, _ in selected}
    sel_set = set(selected)
    sel_sent_keys = _stretches_to_sentence_keys(selected)

    if len(sel_docs) < min_documents:
        raise SystemExit(
            f'refused: selected only {len(sel_docs)} distinct documents (< min_documents={min_documents})'
        )
    max_doc_s = max(doc_sents.values())
    if max_doc_s > per_doc_cap:
        raise SystemExit(f'refused: per-doc cap violated ({max_doc_s} > {per_doc_cap})')

    # Hard assertions of strict zero overlap across ALL prior slices + MV-73 + sentence keys
    if sel_docs & mv33_docs:
        raise SystemExit('refused: MV-33 document leaked into MV-78 selection')
    if sel_docs & mv40_test_docs:
        raise SystemExit('refused: MV-40 test-half document leaked into MV-78 selection')
    if sel_docs & mv42_docs:
        raise SystemExit('refused: MV-42 document leaked into MV-78 selection')
    if sel_docs & mv43_docs:
        raise SystemExit('refused: MV-43 document leaked into MV-78 selection')
    if sel_secs & mv51_sections:
        raise SystemExit('refused: MV-51 section leaked into MV-78 selection')
    if sel_secs & mv37_sections:
        raise SystemExit('refused: MV-37 section leaked into MV-78 selection')
    if sel_set & mv61_stretches:
        raise SystemExit('refused: MV-61 stretch leaked into MV-78 selection')
    if sel_set & mv63_stretches:
        raise SystemExit('refused: MV-63 stretch leaked into MV-78 selection')
    if sel_set & mv64_stretches:
        raise SystemExit('refused: MV-64 stretch leaked into MV-78 selection')
    if sel_set & mv67_stretches:
        raise SystemExit('refused: MV-67 stretch leaked into MV-78 selection')
    if sel_set & mv71_stretches:
        raise SystemExit('refused: MV-71 stretch leaked into MV-78 selection')
    if sel_set & mv73_stretches:
        raise SystemExit('refused: MV-73 stretch leaked into MV-78 selection')
    sent_overlap = sel_sent_keys & excl_sentence_keys
    if sent_overlap:
        raise SystemExit(
            f'refused: sentence-key overlap detected against prior closed slices ({len(sent_overlap)} keys)'
        )

    # Aggregate MV-75 fold coverage (zero doc IDs stored!)
    fold_docs: dict[int, set[str]] = defaultdict(set)
    fold_stretches: Counter[int] = Counter()
    fold_sents: Counter[int] = Counter()
    unmapped_docs = 0
    for (doc, _), start, end in selected:
        if doc not in doc_to_fold:
            unmapped_docs += 1
            continue
        f = doc_to_fold[doc]
        fold_docs[f].add(doc)
        fold_stretches[f] += 1
        fold_sents[f] += end - start
    if unmapped_docs > 0:
        raise SystemExit(f'refused: {unmapped_docs} selected stretches belong to docs absent from MV-75 fold map')
    if len(fold_docs) < min_folds:
        raise SystemExit(f'refused: selected stretches cover only {len(fold_docs)} MV-75 folds (< {min_folds})')

    mv75_folds = {
        str(f): {
            'documents': len(fold_docs[f]),
            'stretches': fold_stretches[f],
            'sentences': fold_sents[f],
        }
        for f in sorted(fold_docs)
    }

    def _pool_stats(items: list[tuple[tuple[str, str], int, int]]) -> dict:
        return {
            'stretches': len(items),
            'sentences': sum(e - s for _, s, e in items),
            'documents': len({sec[0] for sec, _, _ in items}),
            'sections': len({sec for sec, _, _ in items}),
        }

    unread_sel = [item for src, item in drawn if src == 'unread_post_mv56']
    open_sel = [item for src, item in drawn if src == 'mv40_mv56_open_only']
    sorted_doc_counts = sorted(doc_sents.values(), reverse=True)

    meta = {
        'inputs_sha256': inputs_sha256,
        'selection_rule': (
            'deterministic_balanced_round_robin_across_remaining_eligible_non_mv33_discovery_docs_'
            'excluding_mv61_to_mv73_prioritizing_unread_post_mv56_then_mv40_mv56_open_only_'
            f'per_doc_cap_{per_doc_cap}_target_{target_sentences}'
        ),
        'target_sentences': target_sentences,
        'per_doc_cap': per_doc_cap,
        'max_doc_sentences': max_doc_s,
        'max_doc_share': round(max_doc_s / cum, 4),
        'per_doc_sentence_counts_desc': sorted_doc_counts,
        'eligible_pools': {
            'unread_post_mv56': _pool_stats(tier1_unread),
            'mv40_mv56_open_only': _pool_stats(tier2_open_only),
            'combined': _pool_stats(tier1_unread + tier2_open_only),
        },
        'selected': _pool_stats(selected),
        'source_breakdown': {
            'unread_post_mv56': _pool_stats(unread_sel),
            'mv40_mv56_open_only': _pool_stats(open_sel),
        },
        'mv75_folds': mv75_folds,
        'exclusions': {
            'mv33_docs_excluded': len(mv33_docs),
            'mv33_docs_overlap': 0,
            'test_half_docs_excluded': len(mv40_test_docs),
            'test_half_docs_overlap': 0,
            'mv42_docs_excluded': len(mv42_docs),
            'mv42_docs_overlap': 0,
            'mv43_docs_excluded': len(mv43_docs),
            'mv43_docs_overlap': 0,
            'mv51_sections_excluded': len(mv51_sections),
            'mv51_sections_overlap': 0,
            'mv37_sections_excluded': len(mv37_sections),
            'mv37_sections_overlap': 0,
            'mv61_stretches_excluded': len(mv61_stretches),
            'mv61_stretches_overlap': 0,
            'mv63_stretches_excluded': len(mv63_stretches),
            'mv63_stretches_overlap': 0,
            'mv64_stretches_excluded': len(mv64_stretches),
            'mv64_stretches_overlap': 0,
            'mv67_stretches_excluded': len(mv67_stretches),
            'mv67_stretches_overlap': 0,
            'mv71_stretches_excluded': len(mv71_stretches),
            'mv71_stretches_overlap': 0,
            'mv73_stretches_excluded': len(mv73_stretches),
            'mv73_stretches_overlap': 0,
            'sentence_keys_excluded': len(excl_sentence_keys),
            'sentence_keys_overlap': 0,
        },
    }
    return selected, meta


def _step2_commands_plan() -> dict:
    return {
        'label_A_c0': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_A_MODEL} -e 180m -n "embed-write MV-78 label A" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
            '/work/embed-write/.venv/bin/python -m experiments.d112_v3_scale_batch label A '
            '--out /work/embed-write/output/moves/mv78-r313 '
            '--prereg experiments/preregistration/d112_v3_scale_batch.json'
        ),
        'label_B_c2': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_B_MODEL} -e 120m -n "embed-write MV-78 label B" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
            '/work/embed-write/.venv/bin/python -m experiments.d112_v3_scale_batch label B '
            '--out /work/embed-write/output/moves/mv78-r313 '
            '--prereg experiments/preregistration/d112_v3_scale_batch.json'
        ),
        'unload_c0_d089': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_A_MODEL} -e 1m -n "embed-write MV-78 unload c0" -- bash -c \''
            'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
            '. /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' '
            f'_ {READER_A_MODEL}'
        ),
        'unload_c2_d089': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_B_MODEL} -e 1m -n "embed-write MV-78 unload c2" -- bash -c \''
            'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
            '. /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' '
            f'_ {READER_B_MODEL}'
        ),
        'read_report': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-78 read" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            '/work/embed-write/.venv/bin/python -m experiments.d112_v3_scale_batch read '
            '--out /work/embed-write/output/moves/mv78-r313 '
            '--prereg experiments/preregistration/d112_v3_scale_batch.json'
        ),
        'compare_vs_mv67': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-78 compare" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            '/work/embed-write/.venv/bin/python -m experiments.d112_v3_scale_batch compare '
            '--out /work/embed-write/output/moves/mv78-r313 '
            '--mv67-dir /work/embed-write/output/moves/mv67-r313 '
            '--prereg experiments/preregistration/d112_v3_scale_batch.json'
        ),
    }


def freeze(
    moves_dir: Path = DEFAULT_MOVES_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    prereg_path: Path = DEFAULT_PREREG,
    *,
    target_sentences: int = TARGET_SENTENCES,
    per_doc_cap: int = PER_DOC_CAP,
    min_documents: int = MIN_DOCUMENTS,
    min_areas: int = MIN_AREAS,
    min_folds: int = MIN_FOLDS,
    views_override: dict | None = None,
    areas_override: dict | None = None,
    verify_pinned_upstream: bool = True,
) -> dict:
    """Freeze MV-78 Step 1 exact MV-67 v3 scheme, balanced zero-overlap sections, first_requests, and prereg.

    STRICT D-034 STEP 1 DISCIPLINE: ZERO model requests, ZERO fits, $0.00 USD, strictly 4 private
    freeze files (scheme.json, sections.jsonl, first_requests.json, freeze.json), ZERO run/ or journals.
    """
    moves_dir = Path(moves_dir)
    out_dir = Path(out_dir)
    prereg_path = Path(prereg_path)

    upstream_files: dict[str, tuple[Path, str | None]] = {
        'mv67-r313/scheme.json': (moves_dir / 'mv67-r313' / 'scheme.json', PINNED_MV67_HASHES['scheme.json']),
        'mv67-r313/sections.jsonl': (moves_dir / 'mv67-r313' / 'sections.jsonl', PINNED_MV67_HASHES['sections.jsonl']),
        'mv67-r313/freeze.json': (moves_dir / 'mv67-r313' / 'freeze.json', PINNED_MV67_HASHES['freeze.json']),
        'mv67-r313/run/report.json': (moves_dir / 'mv67-r313' / 'run' / 'report.json', PINNED_MV67_HASHES['run/report.json']),
        'mv73-r313/sections.jsonl': (moves_dir / 'mv73-r313' / 'sections.jsonl', PINNED_MV73_HASHES['sections.jsonl']),
        'mv73-r313/freeze.json': (moves_dir / 'mv73-r313' / 'freeze.json', PINNED_MV73_HASHES['freeze.json']),
        'mv75-r313/table_compat.jsonl': (
            moves_dir / 'mv75-r313' / 'table_compat.jsonl',
            PINNED_MV75_HASHES['table_compat.jsonl'],
        ),
    }
    upstream_sha256: dict[str, str] = {}
    for label, (path, expected) in upstream_files.items():
        if not path.is_file():
            raise SystemExit(f'refused: missing required upstream file {label}')
        got = _sha256_file(path)
        if verify_pinned_upstream and expected is not None and got != expected:
            raise SystemExit(
                f'refused: SHA-256 mismatch on {label} (expected {expected[:12]}, got {got[:12]})'
            )
        upstream_sha256[label] = got

    scheme = build_v3_scheme()
    config = check_dual_local_config(build_config())

    selected, slice_meta = select_balanced_scale_stretches(
        moves_dir,
        target_sentences=target_sentences,
        per_doc_cap=per_doc_cap,
        min_documents=min_documents,
        min_folds=min_folds,
    )

    if views_override is not None and areas_override is not None:
        views = views_override
        area_of = areas_override
    else:
        root = moves_dir.parent
        pinned, _, sections_map, paths = mz._stage_setup(root, moves_dir / 'zones2-r313', None, mz.GATE_2)
        area_of = mz.areas_of(paths['frame.jsonl'])
        needed_keys = sorted({sec for sec, _, _ in selected})
        views = ol._checked_views(root, pinned, sections_map, needed_keys)

    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (out_dir / 'run').exists():
        raise SystemExit('refused: unexpected run/ directory exists in Step 1 freeze target')
    if list(out_dir.rglob('labels-*.jsonl')) or list(out_dir.rglob('requests-*.jsonl')):
        raise SystemExit('refused: unexpected labels/requests journal found in Step 1 freeze target')

    scheme_path = out_dir / 'scheme.json'
    sections_path = out_dir / 'sections.jsonl'
    first_req_path = out_dir / 'first_requests.json'
    freeze_path = out_dir / 'freeze.json'

    scheme_sha = _atomic_write_text(
        scheme_path,
        json.dumps(scheme, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    if scheme_sha != PINNED_MV67_HASHES['scheme.json']:
        raise SystemExit(
            'refused: MV-78 scheme.json SHA-256 does not match MV-67 v3 scheme.json '
            f'({scheme_sha[:12]} != {PINNED_MV67_HASHES["scheme.json"][:12]})'
        )

    section_lines = []
    for (doc, sec), start, end in selected:
        v = views[(doc, sec)]
        row = {
            'doc': doc,
            'section': sec,
            'area': area_of[doc],
            'use': 'main',
            'heading': v.get('heading'),
            'paragraphs': v['paragraphs'],
            'stretch': [start, end],
        }
        section_lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
    sections_sha = _atomic_write_text(
        sections_path,
        '\n'.join(section_lines) + '\n',
        mode=0o600,
    )

    sections = cl.Sections(sections_path, scheme)
    population = _population_stats(sections)
    if population['main']['areas'] < min_areas:
        raise SystemExit(
            f"refused: selected only {population['main']['areas']} areas (< min_areas={min_areas})"
        )

    first_requests = _compute_first_requests(sections, scheme, config)
    first_requests_obj = {
        'row': 'MV-78-step1',
        'decision': 'D-112',
        'version': 'd112-v3-scale-batch',
        'model_requests_sent': 0,
        'tasks_count': 1 + len(scheme['marks']),
        'tasks': ['roles', *(f'mark {k}' for k in range(1, len(scheme['marks']) + 1))],
        'readers': {
            'A': {'model': READER_A_MODEL, 'card': 'c0', 'provider': 'local'},
            'B': {'model': READER_B_MODEL, 'card': 'c2', 'provider': 'local'},
        },
        'first_requests': first_requests,
        'combined_total': first_requests['A']['total'] + first_requests['B']['total'],
    }
    first_req_sha = _atomic_write_text(
        first_req_path,
        json.dumps(first_requests_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )

    code_sha256 = {
        'd112_v3_scale_batch.py': _sha256_file(Path(__file__)),
        'd112_v3_scheme.py': _sha256_file(Path(v3.__file__)),
        'd112_v4_hybrid_scheme.py': _sha256_file(Path(v4.__file__)),
        'closed_labelling.py': _sha256_file(Path(cl.__file__)),
        'card_rule.py': _sha256_file(Path(card_rule.__file__)),
    }
    step2_commands = _step2_commands_plan()

    freeze_obj = {
        'row': 'MV-78-step1',
        'decision': 'D-112',
        'version': 'd112-v3-scale-batch',
        'scheme_identity': 'exact_mv67_v3_8roles_9marks_verbatim',
        'status': 'LLM-built scale-up batch frozen under D-034 (zero model requests, zero fits)',
        'model_requests_sent': 0,
        'fits_run': 0,
        'cloud_spend_usd': 0.0,
        'sha256': {
            'scheme.json': scheme_sha,
            'sections.jsonl': sections_sha,
            'first_requests.json': first_req_sha,
        },
        'upstream_sha256': upstream_sha256,
        'inputs_freezes_sha256': slice_meta['inputs_sha256'],
        'code_sha256': code_sha256,
        'population': population,
        'slice': slice_meta,
        'mv75_folds': slice_meta['mv75_folds'],
        'readers': {
            'A': {'model': READER_A_MODEL, 'card': 'c0', 'provider': 'local'},
            'B': {'model': READER_B_MODEL, 'card': 'c2', 'provider': 'local'},
        },
        'config': config,
        'categories': {
            'roles': len(scheme['roles']),
            'marks': len(scheme['marks']),
        },
        'first_requests': first_requests,
        'mv67_baseline': MV67_AUDITED_BASELINE,
        'verdict_rules': PREREGISTERED_VERDICT_SPEC,
        'step2_commands': step2_commands,
    }
    freeze_sha = _atomic_write_text(
        freeze_path,
        json.dumps(freeze_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )

    prereg_obj = {
        'row': 'MV-78',
        'decision': 'D-112',
        'phase': 'Step 1 freeze / Step 2 preregistration (frozen under D-034, D-112 v3 scale-up batch)',
        'basis': (
            'LLM-built provisional D-112 v3 2,400-sentence fresh zero-overlap scale-up batch '
            '(reusing MV-67 exact audited 8-role + 9-mark scheme verbatim); NOT MV-44/MV-46 '
            'operator-edited final scheme; zero expert/operator judgment; zero model requests, '
            'zero fits, $0.00 USD cloud spend; decides nothing for MV-33/MV-43/MV-44/MV-46'
        ),
        'model_requests_sent': 0,
        'fits_run': 0,
        'cloud_spend_usd': 0.0,
        'readers': {
            'A': {
                'model': READER_A_MODEL,
                'card': 'c0',
                'provider': 'local',
                'base_url': None,
                'price': None,
                'cap_usd': None,
            },
            'B': {
                'model': READER_B_MODEL,
                'card': 'c2',
                'provider': 'local',
                'base_url': None,
                'price': None,
                'cap_usd': None,
            },
        },
        'decoding': config['decoding'],
        'scheme_structure': {
            'version': 'd112-v3',
            'mv67_scheme_sha256_exact_match': True,
            'roles_count': len(scheme['roles']),
            'role_names': [r['name'] for r in scheme['roles']],
            'marks_count': len(scheme['marks']),
            'mark_names': [m['name'] for m in scheme['marks']],
            'examples_origin': 'strictly synthetic technical-report sentences (zero private corpus text)',
        },
        'population': population,
        'slice_selection_rule': slice_meta['selection_rule'],
        'slice_balance': {
            'target_sentences': slice_meta['target_sentences'],
            'per_doc_cap': slice_meta['per_doc_cap'],
            'max_doc_sentences': slice_meta['max_doc_sentences'],
            'max_doc_share': slice_meta['max_doc_share'],
            'per_doc_sentence_counts_desc': slice_meta['per_doc_sentence_counts_desc'],
        },
        'slice_eligible_pools': slice_meta['eligible_pools'],
        'slice_source_breakdown': slice_meta['source_breakdown'],
        'mv75_folds': slice_meta['mv75_folds'],
        'slice_exclusions': slice_meta['exclusions'],
        'mv67_baseline': MV67_AUDITED_BASELINE,
        'verdict_rules': PREREGISTERED_VERDICT_SPEC,
        'gates': config['gates'],
        'step2_contract': config['step2_contract'],
        'first_requests': first_requests,
        'step2_commands': step2_commands,
        'sha256': {
            'scheme.json': scheme_sha,
            'sections.jsonl': sections_sha,
            'first_requests.json': first_req_sha,
            'freeze.json': freeze_sha,
        },
        'upstream_sha256': upstream_sha256,
        'inputs_freezes_sha256': slice_meta['inputs_sha256'],
        'code_sha256': code_sha256,
    }
    prereg_sha = _atomic_write_text(
        prereg_path,
        json.dumps(prereg_obj, indent=2, ensure_ascii=False) + '\n',
    )

    if (out_dir / 'run').exists() or list(out_dir.rglob('labels-*.jsonl')) or list(out_dir.rglob('requests-*.jsonl')):
        raise SystemExit('refused: unexpected run/journal artifact detected after Step 1 freeze')

    return {
        'row': 'MV-78-step1',
        'decision': 'D-112',
        'stage': 'freeze',
        'model_requests_sent': 0,
        'fits_run': 0,
        'cloud_spend_usd': 0.0,
        'population': population,
        'slice_balance': prereg_obj['slice_balance'],
        'mv75_folds': slice_meta['mv75_folds'],
        'source_breakdown': slice_meta['source_breakdown'],
        'exclusions': slice_meta['exclusions'],
        'first_requests': first_requests,
        'sha256': {
            'scheme.json': scheme_sha,
            'sections.jsonl': sections_sha,
            'first_requests.json': first_req_sha,
            'freeze.json': freeze_sha,
            'preregistration': prereg_sha,
        },
    }


# --- Step 2 Freeze Verification & Local Reader Execution ----------------------------------------------------------

def verify_freeze(
    out_dir: Path,
    *,
    prereg_path: Path = DEFAULT_PREREG,
) -> tuple[Path, dict, dict, cl.Sections, dict, dict[str, str]]:
    """Verify tracked preregistration & all 4 private freeze files + code SHA-256s before Step 2."""
    out_dir = Path(out_dir)
    prereg_path = Path(prereg_path)
    if not prereg_path.is_file():
        raise SystemExit(f'refused: missing preregistration file {prereg_path}')
    prereg = json.loads(prereg_path.read_bytes())

    rel_paths = {
        'scheme.json': out_dir / 'scheme.json',
        'sections.jsonl': out_dir / 'sections.jsonl',
        'first_requests.json': out_dir / 'first_requests.json',
        'freeze.json': out_dir / 'freeze.json',
    }
    actual_hashes: dict[str, str] = {}
    expected_hashes = prereg.get('sha256', {})
    for rel, path in rel_paths.items():
        if not path.is_file():
            raise SystemExit(f'refused: missing freeze artifact {rel}')
        got = _sha256_file(path)
        exp_sha = expected_hashes.get(rel)
        if not exp_sha or got != exp_sha:
            raise SystemExit(
                f'refused: freeze hash mismatch for {rel} '
                f'(expected {str(exp_sha or "<missing>")[:12]}, got {got[:12]})'
            )
        actual_hashes[rel] = got

    expected_code = prereg.get('code_sha256', {})
    code_files = {
        'd112_v3_scale_batch.py': Path(__file__),
        'd112_v3_scheme.py': Path(v3.__file__),
        'd112_v4_hybrid_scheme.py': Path(v4.__file__),
        'closed_labelling.py': Path(cl.__file__),
        'card_rule.py': Path(card_rule.__file__),
    }
    for name, path in code_files.items():
        exp_c = expected_code.get(name)
        got_c = _sha256_file(path)
        if not exp_c or got_c != exp_c:
            raise SystemExit(
                f'refused: code hash mismatch for {name} '
                f'(expected {str(exp_c or "<missing>")[:12]}, got {got_c[:12]})'
            )

    scheme = cl.check_scheme(json.loads(rel_paths['scheme.json'].read_bytes()))
    freeze_obj = json.loads(rel_paths['freeze.json'].read_bytes())
    config = check_dual_local_config(freeze_obj['config'])
    sections = cl.Sections(rel_paths['sections.jsonl'], scheme)
    return out_dir, scheme, config, sections, freeze_obj, actual_hashes


def label_reader(
    reader: str,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    prereg_path: Path = DEFAULT_PREREG,
    base_url: str | None = None,
    env_file: Path | None = None,
    backoff_base: float = 2.0,
) -> dict:
    """Run Step 2 local labelling for Reader A (c0) or Reader B (c2) with strict gq lease & F1 guards."""
    if reader not in ('A', 'B'):
        raise SystemExit(f'refused: reader must be A or B, got {reader!r}')

    lease_id = _active_lease_id()
    if not lease_id:
        raise SystemExit('refused: active gq lease required (set GQ_LEASE_ID or GQ_LEASE via gq run)')

    out_dir, scheme, config, sections, _, hashes = verify_freeze(out_dir, prereg_path=prereg_path)
    rcfg = config['readers'][0 if reader == 'A' else 1]
    model = rcfg['model']
    url = base_url or _default_base_url()
    _check_local_endpoint(url)

    client = LocalClient(url, env_file=env_file)
    probe = client.probe_model(model)
    max_model_len = probe.get('max_model_len')

    run_dir = out_dir / 'run'
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    journal_path = run_dir / f'requests-{reader}.jsonl'
    done, _ = _load_journal(journal_path)

    _append_jsonl(
        journal_path,
        {
            'event': 'header',
            'row': 'MV-78-step2',
            'reader': reader,
            'model': model,
            'lease_id': lease_id,
            'max_model_len': max_model_len,
            'freeze_sha256': hashes,
            'started_at': _utc_now(),
        },
    )

    jobs = _build_jobs(sections, scheme, config, reader)
    role_names = [r['name'] for r in scheme['roles']]
    marks_by_task = {f'mark {k}': m for k, m in enumerate(scheme['marks'], 1)}

    ok_cnt = partial_cnt = err_cnt = skipped_cnt = unans_new = 0
    t_start = time.monotonic()

    for job in jobs:
        jkey = job['job_key']
        prev = done.get(jkey)
        if prev is not None and prev.get('status') == 'ok':
            ok_cnt += 1
            skipped_cnt += 1
            continue

        sec_idx = job['section_index']
        start, end = job['chunk']
        n_chunk = end - start
        view = sections.view(sec_idx)
        if job['task'] == 'roles':
            prompt = build_role_prompt(view, (start, end), scheme)
        else:
            prompt = build_mark_prompt(view, (start, end), marks_by_task[job['task']])

        prompt_bytes = len(prompt.encode('utf-8'))
        labels: list = [None] * n_chunk
        status = 'error'
        err_msg: str | None = None
        finish_reason: str | None = None
        returned_model: str | None = None
        prompt_tokens: int | None = None
        cut = False
        attempts = 0
        req_seconds = 0.0

        for attempt in range(1, MAX_PARSE_ATTEMPTS + 1):
            attempts = attempt
            t0 = time.monotonic()
            try:
                resp = client.chat(
                    model,
                    prompt,
                    max_tokens=int(rcfg['max_tokens']),
                    timeout=float(rcfg['timeout']),
                )
            except Exception as exc:  # noqa: BLE001
                req_seconds += time.monotonic() - t0
                err_msg = f'request_error:{type(exc).__name__}:{exc}'
                status = 'error'
                if backoff_base > 0:
                    time.sleep(backoff_base * attempt)
                continue
            req_seconds += float(resp.get('seconds', time.monotonic() - t0))
            reply = resp.get('text') or ''
            finish_reason = resp.get('finish_reason')
            returned_model = resp.get('model')
            prompt_tokens = resp.get('prompt_tokens')
            cut = bool(resp.get('cut'))

            parsed = (
                parse_roles(reply, n_chunk, role_names)
                if job['task'] == 'roles'
                else parse_marks(reply, n_chunk)
            )
            labels = parsed
            n_none = sum(1 for x in parsed if x is None)
            if n_none == 0:
                status = 'ok'
                err_msg = None
                break
            elif n_none < n_chunk:
                status = 'partial'
                err_msg = f'incomplete_parse:{n_none}/{n_chunk}'
            else:
                status = 'error'
                err_msg = f'incomplete_parse:{n_none}/{n_chunk}'

        n_unans = sum(1 for x in labels if x is None)
        unans_new += n_unans
        if status == 'ok':
            ok_cnt += 1
        elif status == 'partial':
            partial_cnt += 1
        else:
            err_cnt += 1

        rec = {
            'event': 'job',
            'job_key': jkey,
            'stage': job['stage'],
            'task': job['task'],
            'section_index': sec_idx,
            'chunk': [start, end],
            'status': status,
            'attempts': attempts,
            'unanswered': n_unans,
            'labels': labels,
            'error': err_msg,
            'finish_reason': finish_reason,
            'cut': cut,
            'prompt_bytes': prompt_bytes,
            'prompt_tokens': prompt_tokens,
            'returned_model': returned_model,
            'max_model_len': max_model_len,
            'lease_id': lease_id,
            'seconds': round(req_seconds, 3),
            'finished_at': _utc_now(),
        }
        _append_jsonl(journal_path, rec)

    return {
        'row': 'MV-78-step2',
        'stage': 'label',
        'reader': reader,
        'model': model,
        'lease_id': lease_id,
        'total_jobs': len(jobs),
        'ok': ok_cnt,
        'partial': partial_cnt,
        'errors': err_cnt,
        'skipped_ok': skipped_cnt,
        'unanswered_new': unans_new,
        'elapsed_seconds': round(time.monotonic() - t_start, 2),
        'journal_sha256': _sha256_file(journal_path),
    }


# --- Evaluation, Pre-Registered Replication Verdict Rules, Read & Compare -----------------------------------------

def evaluate_verdict(
    *,
    total_sentences: int,
    n_both_roles: int,
    relabel_summary: dict,
    outside_A: float | None,
    outside_B: float | None,
    outside_mean: float | None,
    overall_role_kappa: float | None,
    roles_kappas: dict[str, float | None],
    marks_kappas: dict[str, float | None],
) -> dict:
    """Mechanically evaluate the exhaustive, mutually exclusive D-034 / MV-78 replication verdict rules."""
    answered_share = (n_both_roles / total_sentences) if total_sentences > 0 else 0.0
    rel_a = relabel_summary.get('A', {})
    rel_b = relabel_summary.get('B', {})
    relabel_ok = bool(
        rel_a.get('holds')
        and rel_b.get('holds')
        and rel_a.get('all_tasks_hold', False)
        and rel_b.get('all_tasks_hold', False)
    )
    metrics_present = all(
        x is not None
        for x in (outside_A, outside_B, outside_mean, overall_role_kappa)
    )
    if answered_share < 0.95 or not relabel_ok or not metrics_present:
        return {
            'verdict': 'invalid_run',
            'answered_role_share': round(answered_share, 4),
            'relabel_holds': relabel_ok,
            'metrics_present': metrics_present,
        }

    roles_060 = sum(1 for k in roles_kappas.values() if k is not None and float(k) >= 0.60)
    marks_060 = sum(1 for k in marks_kappas.values() if k is not None and float(k) >= 0.60)
    out_a = float(outside_A)
    out_b = float(outside_B)
    out_m = float(outside_mean)
    role_k = float(overall_role_kappa)

    r1_outside = out_m <= 0.05 and out_a <= 0.15 and out_b <= 0.15
    r2_role_kappa = role_k >= 0.58
    r3_roles_passing = roles_060 >= 6
    r4_marks_passing = marks_060 >= 7

    f1_outside = out_m > 0.10
    f2_role_kappa = role_k < 0.50
    f3_roles_passing = roles_060 < 4
    f4_marks_passing = marks_060 < 5

    if r1_outside and r2_role_kappa and r3_roles_passing and r4_marks_passing:
        verdict = 'replicates_v3_at_scale'
    elif f1_outside or f2_role_kappa or f3_roles_passing or f4_marks_passing:
        verdict = 'fails_replication'
    else:
        verdict = 'partial_replication'

    return {
        'verdict': verdict,
        'checks': {
            'R1_outside_controlled': r1_outside,
            'R2_overall_role_kappa_ge_058': r2_role_kappa,
            'R3_roles_passing_ge_6_of_8': r3_roles_passing,
            'R4_marks_passing_ge_7_of_9': r4_marks_passing,
            'F1_outside_gt_010': f1_outside,
            'F2_overall_role_kappa_lt_050': f2_role_kappa,
            'F3_roles_passing_lt_4_of_8': f3_roles_passing,
            'F4_marks_passing_lt_5_of_9': f4_marks_passing,
        },
        'summary_figures': {
            'answered_role_share': round(answered_share, 4),
            'overall_role_kappa': round(role_k, 4),
            'outside_mean_share': round(out_m, 4),
            'outside_A': round(out_a, 4),
            'outside_B': round(out_b, 4),
            'roles_passing_060': roles_060,
            'marks_passing_060': marks_060,
        },
    }


def read_report(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    prereg_path: Path = DEFAULT_PREREG,
) -> dict:
    """Aggregate Step 2 journals into ``run/table.jsonl`` and ``run/report.json`` (D-112 v3 scale metrics)."""
    out_dir, scheme, config, sections, _, hashes = verify_freeze(out_dir, prereg_path=prereg_path)
    run_dir = out_dir / 'run'
    role_names = [r['name'] for r in scheme['roles']]
    all_role_labels = ['other', *role_names]
    mark_names = [m['name'] for m in scheme['marks']]
    tasks = ['roles', *(f'mark {k}' for k in range(1, len(mark_names) + 1))]

    journals: dict[str, dict[str, dict]] = {}
    journal_headers: dict[str, list[dict]] = {}
    journal_hashes: dict[str, str] = {}
    for reader in ('A', 'B'):
        jpath = run_dir / f'requests-{reader}.jsonl'
        if not jpath.is_file():
            raise SystemExit(f'refused: missing journal requests-{reader}.jsonl')
        journals[reader], journal_headers[reader] = _load_journal(jpath)
        journal_hashes[reader] = _sha256_file(jpath)

    rows = [(i, j) for i, span in enumerate(sections.spans) for j in range(*span)]
    row_index = {pos: idx for idx, pos in enumerate(rows)}
    n_total = len(rows)
    docs = [sections.keys[i][0] for i, _ in rows]
    areas = [sections.areas[i] for i, _ in rows]

    answers: dict[str, dict[str, list]] = {
        reader: {task: [None] * n_total for task in tasks} for reader in ('A', 'B')
    }
    relabel_pairs: dict[str, dict[str, list[tuple]]] = {
        reader: {task: [] for task in tasks} for reader in ('A', 'B')
    }
    req_stats: dict[str, dict] = {}

    for reader in ('A', 'B'):
        jobs = _build_jobs(sections, scheme, config, reader)
        jmap = journals[reader]
        ok_cnt = partial_cnt = err_cnt = attempts_sum = unans_sum = cut_cnt = 0
        sec_sum = 0.0
        max_prompt_bytes = 0
        max_prompt_tokens: int | None = None
        finish_reasons: Counter[str] = Counter()
        returned_models: set[str] = set()
        lease_ids: set[str] = set()
        max_len = None
        for h in journal_headers[reader]:
            if h.get('max_model_len') is not None:
                max_len = h['max_model_len']
            if h.get('lease_id'):
                lease_ids.add(h['lease_id'])

        for job in jobs:
            rec = jmap.get(job['job_key'])
            sec_idx = job['section_index']
            start, end = job['chunk']
            n_chunk = end - start
            if rec is None:
                err_cnt += 1
                unans_sum += n_chunk
                labels = [None] * n_chunk
            else:
                st = rec.get('status')
                if st == 'ok':
                    ok_cnt += 1
                elif st == 'partial':
                    partial_cnt += 1
                else:
                    err_cnt += 1
                attempts_sum += int(rec.get('attempts', 0))
                sec_sum += float(rec.get('seconds', 0.0))
                unans_sum += int(rec.get('unanswered', 0))
                if rec.get('cut'):
                    cut_cnt += 1
                fr = rec.get('finish_reason')
                if fr is not None:
                    finish_reasons[str(fr)] += 1
                pb_val = rec.get('prompt_bytes')
                if isinstance(pb_val, int) and pb_val > max_prompt_bytes:
                    max_prompt_bytes = pb_val
                pt_val = rec.get('prompt_tokens')
                if isinstance(pt_val, int):
                    max_prompt_tokens = (
                        pt_val if max_prompt_tokens is None else max(max_prompt_tokens, pt_val)
                    )
                if rec.get('returned_model'):
                    returned_models.add(rec['returned_model'])
                if rec.get('lease_id'):
                    lease_ids.add(rec['lease_id'])
                if rec.get('max_model_len') is not None:
                    max_len = rec['max_model_len']
                labels = rec.get('labels', [None] * n_chunk)

            if job['stage'] == 'label':
                for offset, val in enumerate(labels):
                    answers[reader][job['task']][row_index[(sec_idx, start + offset)]] = val
            else:
                for offset, val in enumerate(labels):
                    first_val = answers[reader][job['task']][row_index[(sec_idx, start + offset)]]
                    relabel_pairs[reader][job['task']].append((first_val, val))

        req_stats[reader] = {
            'model': config['readers'][0 if reader == 'A' else 1]['model'],
            'total_jobs': len(jobs),
            'ok': ok_cnt,
            'partial': partial_cnt,
            'errors': err_cnt,
            'total_attempts': attempts_sum,
            'unanswered_sentences': unans_sum,
            'cut_count': cut_cnt,
            'finish_reasons': dict(sorted(finish_reasons.items())),
            'max_prompt_bytes': max_prompt_bytes,
            'max_prompt_tokens': max_prompt_tokens,
            'total_seconds': round(sec_sum, 2),
            'max_model_len': max_len,
            'returned_models': sorted(returned_models),
            'lease_ids': sorted(lease_ids),
            'journal_sha256': journal_hashes[reader],
        }

    relabel_bar = float(config['gates']['relabel']['least'])
    relabel_tasks: dict[str, list[dict]] = {'A': [], 'B': []}
    relabel_summary: dict[str, dict] = {}
    for reader in ('A', 'B'):
        tot_pairs = tot_comp = tot_same = 0
        for task in tasks:
            ps = relabel_pairs[reader][task]
            full = [p for p in ps if p[0] is not None and p[1] is not None]
            same = sum(1 for a, b in full if a == b)
            share = same / len(ps) if ps else None
            tot_pairs += len(ps)
            tot_comp += len(full)
            tot_same += same
            relabel_tasks[reader].append(
                {
                    'task': task,
                    'total': len(ps),
                    'compared': len(full),
                    'identical': same,
                    'unanswered': len(ps) - len(full),
                    'share': round(share, 4) if share is not None else None,
                    'holds': bool(full) and share is not None and share >= relabel_bar,
                }
            )
        micro = tot_same / tot_pairs if tot_pairs > 0 else None
        relabel_summary[reader] = {
            'total': tot_pairs,
            'compared': tot_comp,
            'identical': tot_same,
            'unanswered': tot_pairs - tot_comp,
            'micro_share': round(micro, 4) if micro is not None else None,
            'all_tasks_hold': all(t['holds'] for t in relabel_tasks[reader]),
            'holds': micro is not None and micro >= relabel_bar,
            'bar': relabel_bar,
        }

    table_rows: list[dict] = []
    table_path = run_dir / 'table.jsonl'
    table_part = table_path.with_name(table_path.name + '.part')
    table_part.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with table_part.open('w', encoding='utf-8') as out_f:
        for n, (sec_idx, sent_idx) in enumerate(rows):
            a_r = answers['A']['roles'][n]
            b_r = answers['B']['roles'][n]
            a_name = None if a_r is None else all_role_labels[a_r]
            b_name = None if b_r is None else all_role_labels[b_r]
            line_obj = {
                'doc': docs[n],
                'section': sections.keys[sec_idx][1],
                'sentence': sent_idx,
                'area': areas[n],
                'role': {'A': a_name, 'B': b_name, 'soft': cl.soft_role(a_name, b_name)},
                'marks': {
                    m_name: {
                        'A': answers['A'][f'mark {m_idx}'][n],
                        'B': answers['B'][f'mark {m_idx}'][n],
                        'soft': cl.soft_mark(
                            answers['A'][f'mark {m_idx}'][n],
                            answers['B'][f'mark {m_idx}'][n],
                        ),
                    }
                    for m_idx, m_name in enumerate(mark_names, 1)
                },
            }
            table_rows.append(line_obj)
            out_f.write(json.dumps(line_obj, ensure_ascii=False, allow_nan=False) + '\n')
        out_f.flush()
        os.fsync(out_f.fileno())
    os.chmod(table_part, 0o600)
    os.replace(table_part, table_path)
    table_sha = _sha256_file(table_path)

    boot_cfg = config['gates']['bootstrap']
    resamples = int(boot_cfg['resamples'])
    seed = int(boot_cfg['seed'])
    ci_level = float(boot_cfg['ci'])
    unique_docs, weights = _doc_bootstrap_weights(docs, resamples, seed)
    eval_res = _evaluate_table_rows(
        table_rows,
        role_names,
        mark_names,
        unique_docs=unique_docs,
        weights=weights,
        ci_level=ci_level,
        kappa_bar=float(config['gates']['kappa']['least']),
        outside_bar=float(config['gates']['outside']['most']),
    )
    eval_res.pop('_boot', None)
    eval_res['overall_role_kappa'].pop('raw_kappa', None)
    eval_res['outside'].pop('raw_mean_share', None)

    verdict = evaluate_verdict(
        total_sentences=n_total,
        n_both_roles=eval_res['overall_role_kappa']['n_both'],
        relabel_summary=relabel_summary,
        outside_A=eval_res['outside']['share_A'],
        outside_B=eval_res['outside']['share_B'],
        outside_mean=eval_res['outside']['mean_share'],
        overall_role_kappa=eval_res['overall_role_kappa']['kappa'],
        roles_kappas={r['name']: r['kappa'] for r in eval_res['roles']},
        marks_kappas={m['name']: m['kappa'] for m in eval_res['marks']},
    )

    report_obj = {
        'row': 'MV-78-step2',
        'decision': 'D-112',
        'version': 'd112-v3-scale-batch',
        'basis': (
            'LLM-built, unaudited until D-023 clean-room audit; zero expert/operator judgment; '
            'decides nothing for MV-33/MV-43/MV-44/MV-46'
        ),
        'generated_at': _utc_now(),
        'freeze_sha256': hashes,
        'table_sha256': table_sha,
        'population': {
            'sentences': n_total,
            'documents': len(unique_docs),
            'areas': len(set(areas)),
            'sections': len(set(sections.keys)),
            'bootstrap_resamples': resamples,
            'bootstrap_seed': seed,
            'bootstrap_unit': 'whole_document',
            'bootstrap_ci': ci_level,
        },
        'overall_role_kappa': eval_res['overall_role_kappa'],
        'outside': eval_res['outside'],
        'roles': eval_res['roles'],
        'roles_passing_kappa': eval_res['roles_passing_kappa'],
        'marks': eval_res['marks'],
        'marks_passing_kappa': eval_res['marks_passing_kappa'],
        'mean_mark_kappa': eval_res['mean_mark_kappa'],
        'relabel': {'summary': relabel_summary, 'tasks': relabel_tasks},
        'confusion': eval_res['confusion'],
        'verdict': verdict,
        'requests': req_stats,
    }
    report_path = run_dir / 'report.json'
    report_sha = _atomic_write_text(
        report_path,
        json.dumps(report_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    report_obj['report_sha256'] = report_sha
    return report_obj


def compare_with_mv67(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    mv67_dir: Path = DEFAULT_MV67_DIR,
    prereg_path: Path = DEFAULT_PREREG,
) -> dict:
    """Benchmark MV-78 v3 scale batch unpaired against pinned D-023-audited MV-67 v3 baseline."""
    out_dir, scheme, _, _, freeze_obj, hashes = verify_freeze(out_dir, prereg_path=prereg_path)
    run_dir = out_dir / 'run'
    table_path = run_dir / 'table.jsonl'
    report_path = run_dir / 'report.json'
    if not table_path.is_file() or not report_path.is_file():
        raise SystemExit('refused: run read before compare (missing run/table.jsonl or run/report.json)')

    mv67_report_path = Path(mv67_dir) / 'run' / 'report.json'
    if not mv67_report_path.is_file():
        raise SystemExit(f'refused: missing MV-67 baseline report {mv67_report_path}')
    exp_mv67_rep_sha = freeze_obj.get('upstream_sha256', {}).get('mv67-r313/run/report.json')
    got_mv67_rep_sha = _sha256_file(mv67_report_path)
    if exp_mv67_rep_sha and got_mv67_rep_sha != exp_mv67_rep_sha:
        raise SystemExit('refused: MV-67 report.json SHA-256 mismatch against frozen Step 1 record')

    report = json.loads(report_path.read_bytes())
    role_names = [r['name'] for r in scheme['roles']]
    mark_names = [m['name'] for m in scheme['marks']]
    role_by_name = {r['name']: r for r in report['roles']}
    mark_by_name = {m['name']: m for m in report['marks']}
    base = MV67_AUDITED_BASELINE

    def _diff(a: float | None, b: float | None) -> float | None:
        return None if (a is None or b is None) else round(float(a) - float(b), 4)

    deltas = {
        'overall_role_kappa_vs_mv67': _diff(report['overall_role_kappa']['kappa'], base['overall_role_kappa']),
        'outside_mean_share_vs_mv67': _diff(report['outside']['mean_share'], base['outside_mean_share']),
        'mean_mark_kappa_vs_mv67': _diff(report['mean_mark_kappa'], base['mean_mark_kappa']),
        'per_role_kappa': {
            rname: _diff(role_by_name[rname]['kappa'], base['per_role_kappa'][rname])
            for rname in role_names
        },
        'per_mark_kappa': {
            mname: _diff(mark_by_name[mname]['kappa'], base['per_mark_kappa'][mname])
            for mname in mark_names
        },
    }

    verdict = evaluate_verdict(
        total_sentences=report['population']['sentences'],
        n_both_roles=report['overall_role_kappa']['n_both'],
        relabel_summary=report['relabel']['summary'],
        outside_A=report['outside']['share_A'],
        outside_B=report['outside']['share_B'],
        outside_mean=report['outside']['mean_share'],
        overall_role_kappa=report['overall_role_kappa']['kappa'],
        roles_kappas={r['name']: r['kappa'] for r in report['roles']},
        marks_kappas={m['name']: m['kappa'] for m in report['marks']},
    )

    comparison_obj = {
        'row': 'MV-78-step2-compare',
        'decision': 'D-112',
        'version': 'd112-v3-scale-batch',
        'comparison_mode': 'unpaired_fresh_scale_population_vs_mv67_reference',
        'generated_at': _utc_now(),
        'freeze_sha256': hashes,
        'mv78_table_sha256': _sha256_file(table_path),
        'mv78_report_sha256': _sha256_file(report_path),
        'mv67_v3_report_sha256': got_mv67_rep_sha,
        'population': report['population'],
        'mv78': {
            'overall_role_kappa': report['overall_role_kappa'],
            'outside': report['outside'],
            'roles': report['roles'],
            'roles_passing_kappa': report['roles_passing_kappa'],
            'marks': report['marks'],
            'marks_passing_kappa': report['marks_passing_kappa'],
            'mean_mark_kappa': report['mean_mark_kappa'],
        },
        'mv67_reference': base,
        'deltas': deltas,
        'verdict': verdict,
    }
    comp_path = run_dir / 'comparison.json'
    comp_sha = _atomic_write_text(
        comp_path,
        json.dumps(comparison_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    comparison_obj['comparison_sha256'] = comp_sha
    return comparison_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-78 (D-112 v3 scale-up batch): 2,400-sentence freeze, local labelling, read & compare.'
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_freeze = sub.add_parser('freeze', help='Step 1 freeze (0 model requests, 0 fits, $0.00 USD).')
    p_freeze.add_argument('--moves-dir', type=Path, default=DEFAULT_MOVES_DIR)
    p_freeze.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_freeze.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    p_freeze.add_argument('--target-sentences', type=int, default=TARGET_SENTENCES)
    p_freeze.add_argument('--per-doc-cap', type=int, default=PER_DOC_CAP)
    p_freeze.add_argument('--min-documents', type=int, default=MIN_DOCUMENTS)

    p_label = sub.add_parser('label', help='Step 2 local labelling for Reader A (c0) or Reader B (c2).')
    p_label.add_argument('reader', choices=('A', 'B'))
    p_label.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_label.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    p_label.add_argument('--base-url', type=str, default=None)
    p_label.add_argument('--env-file', type=Path, default=None)

    p_read = sub.add_parser('read', help='Step 2 aggregate journals into report.json and table.jsonl.')
    p_read.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_read.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)

    p_comp = sub.add_parser(
        'compare',
        help='Step 2 benchmark MV-78 v3 scale batch unpaired against MV-67 reference and score verdict.',
    )
    p_comp.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_comp.add_argument('--mv67-dir', type=Path, default=DEFAULT_MV67_DIR)
    p_comp.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)

    args = parser.parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze(
            moves_dir=args.moves_dir,
            out_dir=args.out,
            prereg_path=args.prereg,
            target_sentences=args.target_sentences,
            per_doc_cap=args.per_doc_cap,
            min_documents=args.min_documents,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0
    if args.cmd == 'label':
        res = label_reader(
            args.reader,
            args.out,
            prereg_path=args.prereg,
            base_url=args.base_url,
            env_file=args.env_file,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if (res['errors'] == 0 and res['partial'] == 0) else 2
    if args.cmd == 'read':
        res = read_report(args.out, prereg_path=args.prereg)
        summary = {
            'row': res['row'],
            'report_sha256': res['report_sha256'],
            'table_sha256': res['table_sha256'],
            'population': res['population'],
            'overall_role_kappa': res['overall_role_kappa'],
            'outside': res['outside'],
            'roles_passing_kappa': res['roles_passing_kappa'],
            'marks_passing_kappa': res['marks_passing_kappa'],
            'relabel_summary': res['relabel']['summary'],
            'verdict': res['verdict'],
        }
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    res = compare_with_mv67(args.out, mv67_dir=args.mv67_dir, prereg_path=args.prereg)
    summary = {
        'row': res['row'],
        'comparison_sha256': res['comparison_sha256'],
        'verdict': res['verdict'],
        'deltas': res['deltas'],
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
