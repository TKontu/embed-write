"""MV-61 step 1: review-gated freeze of a provisional-scheme closed-labelling rehearsal (D-110, D-034).

Clearly labelled LLM-built/provisional — NOT MV-44's operator-edited scheme. Sends ZERO model requests.
Caller: its own command line, unwired by design::

    python -m experiments.provisional_closed_rehearsal freeze

Builds private ``scheme.json``, ``config.json``, ``sections.jsonl``, ``freeze.json``, and ``run/plan.json``
(via ``experiments.closed_labelling.plan``) under ``/work/embed-write/output/moves/mv61-r313/``, plus the
tracked preregistration record ``experiments/preregistration/provisional_closed_rehearsal.json`` (counts
and hashes only — zero corpus text, zero candidate names, zero document IDs).

Memory: loads only the 10 upstream freeze/result JSONs and the drawn discovery sections' text (81 sections
for the 1,500-sentence rehearsal), never the full corpus.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path

from experiments import closed_labelling as cl
from experiments import moves_zones as mz
from experiments import open_labels as ol
from experiments import preregistration

GATE = 'provisional_closed_rehearsal'
ROW = 'MV-61'
ROOT = ol.ROOT
OUT = ol.OUT.with_name('mv61-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
TARGET_SENTENCES = 1500

# Pinned sha256 digests of the 10 audited/frozen upstream artifacts on disk.
UPSTREAM_SHA256 = {
    'mv40-r313/freeze.json': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588',
    'mv56-r313/freeze.json': '282b098eebb987a62d3ca216f1bb26d0ad3d7716e702a990e76ddc8522741c63',
    'mv42-r313/results.json': '70d6a89ee8fca2e4fb73af06d0ad4555268af20f2fe0425957b3d882128855f8',
    'mv42-r313/list.json': '86b2cc08313d73f6c6fe23c77c18837975d3d060cc971abefbc408af86b0c99f',
    'mv42-r313/revisions.json': 'f1e6d7df26fe54fa3571d05bfd41b45816c8d9bb69cb9d60a2ca6544c25ac986',
    'mv42-r313/freeze.json': '2648cf1ca7919e86d5b9011dbf86cfff70d62f6b75c227604262a59ed580dc92',
    'mv43-r313/freeze.json': '0889e6a5b60c35e0d04c6152d8f13d6670286feb160df050f52d5aed1f2b67d7',
    'mv33-r313/freeze.json': 'a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b',
    'mv51-r313/freeze.json': 'ddfb82c7a765c1d73c200b820a0658df1f0eb492f41f20233eb0a4feb714bddd',
    'mv37-r313/freeze.json': 'f888cc808ab1acbfbeee71c78509c550f5afafb42e029cb4d46798f99932f1c3',
}

# Two independent local c0 readers (0.00 USD cloud spend), matching MV-40/MV-42/MV-57 conventions.
READERS = [
    {
        'provider': 'local',
        'model': 'c0.qwen3.8-27b-hq',
        'base_url': None,
        'price': None,
        'cap_usd': None,
        'timeout': 900,
        'max_tokens': 4096,
        'roles_a_request': 10,
        'marks_a_request': 10,
        'tokens_per_byte': 0.5,
    },
    {
        'provider': 'local',
        'model': 'c0.gemma-26b',
        'base_url': None,
        'price': None,
        'cap_usd': None,
        'timeout': 900,
        'max_tokens': 4096,
        'roles_a_request': 10,
        'marks_a_request': 10,
        'tokens_per_byte': 0.5,
    },
]

# Explicit mechanical gates conforming strictly to closed_labelling.check_config (zero hidden defaults).
DEFAULT_GATES = {
    'kappa': {'least': 0.60},
    'soft': {'most_without': 0.15},
    'relabel': {'share': 0.10, 'least': 0.85, 'seed': 61001},
    'examples': {'least': 50, 'documents': 3, 'areas': 2, 'seed': 61002},
    'folds': {'number': 5, 'seed': 61003},
    'audit': {'number': 30, 'seed': 61004},
}


def load_verified(root: Path, expected_hashes: dict[str, str] = UPSTREAM_SHA256) -> tuple[dict[str, dict], dict[str, str]]:
    """Load and hash-verify every pinned upstream JSON file; refuse on any missing or tampered file."""
    loaded: dict[str, dict] = {}
    actual: dict[str, str] = {}
    moves = Path(root) / 'moves'
    for rel, want in expected_hashes.items():
        path = moves / rel
        if not path.is_file():
            raise SystemExit(f'refused: upstream file missing: {rel}')
        got = mz.ec.sha256(path)
        if got != want:
            raise SystemExit(f'refused: upstream sha256 mismatch for {rel}: got {got}, expected {want}')
        loaded[rel] = json.loads(path.read_bytes())
        actual[rel] = got
    return loaded, actual


def build_scheme(
    mv42_results: dict,
    mv42_list: dict,
    mv42_revisions: dict,
    mv42_freeze: dict,
    mv43_freeze: dict,
) -> tuple[dict, dict]:
    """Build provisional MV-57 scheme.json from MV-42 audited outcomes + MV-43 M+D-agreed examples."""
    passing_roles = sorted(
        (c for c in mv42_results['candidates'] if c['kind'] == 'role' and str(c.get('outcome', '')).startswith('passed')),
        key=lambda c: c['number'],
    )
    passing_marks = sorted(
        (c for c in mv42_results['candidates'] if c['kind'] == 'mark' and str(c.get('outcome', '')).startswith('passed')),
        key=lambda c: c['number'],
    )
    if not passing_roles:
        raise SystemExit('refused: no passing roles in MV-42 results')

    rev_by_key = {(x['kind'], x['number']): x['new'] for x in mv42_revisions.get('stand', [])}
    marks_by_num = {m['number']: m for m in mv42_list['marks']}

    role_examples: dict[str, list[dict]] = {c['name']: [] for c in passing_roles}
    mark_examples: dict[str, list[dict]] = {c['name']: [] for c in passing_marks}
    example_docs: set[str] = set()
    example_sections: set[tuple[str, str]] = set()

    for sec in mv43_freeze['sections']:
        doc = sec['document']
        heading = sec['heading']
        example_docs.add(doc)
        example_sections.add((doc, heading))
        for para in sec['paragraphs']:
            for sent in para['sentences']:
                role_name = sent.get('role')
                if role_name in role_examples and len(role_examples[role_name]) < 3:
                    role_examples[role_name].append({'text': sent['text'], 'doc': doc, 'section': heading})
                for mark_name in sent.get('marks', []):
                    if mark_name in mark_examples and len(mark_examples[mark_name]) < 3:
                        mark_examples[mark_name].append({'text': sent['text'], 'doc': doc, 'section': heading})

    revised_slots: list[str] = []
    roles = []
    for c in passing_roles:
        num = c['number']
        if c.get('revision') == 'stands':
            if ('role', num) not in rev_by_key:
                raise SystemExit(f'refused: standing revision missing for role-{num}')
            definition = rev_by_key[('role', num)]['definition']
            test_text = rev_by_key[('role', num)]['test']
            revised_slots.append(f'role-{num}')
        else:
            definition = c['definition']
            test_text = c['test']
        exs = role_examples[c['name']]
        if len(exs) not in (2, 3):
            raise SystemExit(f'refused: role-{num} has {len(exs)} examples, need 2 to 3')
        roles.append({'name': c['name'], 'definition': definition, 'test': test_text, 'examples': exs})

    marks = []
    for c in passing_marks:
        num = c['number']
        if num not in marks_by_num:
            raise SystemExit(f'refused: mark-{num} missing from MV-42 list.json')
        m_list = marks_by_num[num]
        if c.get('revision') == 'stands':
            if ('mark', num) not in rev_by_key:
                raise SystemExit(f'refused: standing revision missing for mark-{num}')
            definition = rev_by_key[('mark', num)]['definition']
            test_text = rev_by_key[('mark', num)]['test']
            revised_slots.append(f'mark-{num}')
        else:
            definition = c['definition']
            test_text = c['test']
        exs = mark_examples[c['name']]
        if len(exs) not in (2, 3):
            raise SystemExit(f'refused: mark-{num} has {len(exs)} examples, need 2 to 3')
        marks.append({
            'name': c['name'],
            'definition': definition,
            'test': test_text,
            'no': m_list['no'],
            'yes_line': m_list.get('source') == 'list 2',
            'examples': exs,
        })

    scheme = {
        'other': mv42_freeze['texts']['other'],
        'examples_line': bool(mv42_list['examples']),
        'roles': roles,
        'marks': marks,
    }
    cl.check_scheme(scheme)

    meta = {
        'roles': len(roles),
        'marks': len(marks),
        'role_slots': [c['number'] for c in passing_roles],
        'mark_slots': [c['number'] for c in passing_marks],
        'revised_slots': revised_slots,
        'examples_per_role': [len(r['examples']) for r in roles],
        'examples_per_mark': [len(m['examples']) for m in marks],
        'example_sections': len(example_sections),
        'example_documents': len(example_docs),
    }
    return scheme, meta


def _section_set(freeze_data: dict, field: str = 'sections', key_name: str = 'section') -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for item in freeze_data.get(field, []):
        if isinstance(item, dict) and key_name in item:
            out.add((item[key_name][0], item[key_name][1]))
    return out


def select_stretches(upstream: dict[str, dict], *, target_sentences: int = TARGET_SENTENCES) -> tuple[list[dict], dict]:
    """Select strictly disjoint unread discovery-half stretches after MV-56's stop."""
    mv40 = upstream['mv40-r313/freeze.json']
    mv56 = upstream['mv56-r313/freeze.json']
    mv33 = upstream['mv33-r313/freeze.json']
    mv42 = upstream['mv42-r313/freeze.json']
    mv43 = upstream['mv43-r313/freeze.json']
    mv51 = upstream['mv51-r313/freeze.json']
    mv37 = upstream['mv37-r313/freeze.json']

    mv40_stop = mv40['discovery']['drawn']
    mv40_drawn = {(tuple(x['section']), x['start'], x['end']) for x in mv40['discovery']['order'][:mv40_stop]}
    test_docs = {x['section'][0] for x in mv40['test']['order']}

    mv56_stop = mv56['discovery']['drawn']
    mv56_order = mv56['discovery']['order']
    mv56_drawn = {(tuple(x['section']), x['start'], x['end']) for x in mv56_order[:mv56_stop]}
    mv56_rest = mv56_order[mv56_stop:]

    # Document-level exclusions: MV-33, test half, MV-43, and MV-42 (test half + MV-33 + any explicit sections)
    mv33_docs = {x['key'][0] for x in mv33['sections']}
    mv43_docs = {x['document'] for x in mv43['sections']}
    mv42_extra_docs = {doc for doc, _ in _section_set(mv42, 'sections', 'section')}
    mv42_docs = test_docs | mv33_docs | mv42_extra_docs

    # Section-level exclusions: MV-51, MV-37, and prompt-example sections (already covered by mv43_docs)
    mv51_secs = _section_set(mv51, 'sections', 'section')
    mv37_secs = _section_set(mv37, 'sections', 'section')

    excl_counts = Counter()
    eligible: list[dict] = []
    for item in mv56_rest:
        sec_key = (item['section'][0], item['section'][1])
        doc = sec_key[0]
        stretch_key = (sec_key, item['start'], item['end'])
        excluded = False
        if doc in mv33_docs:
            excl_counts['mv33_docs'] += 1
            excluded = True
        if doc in test_docs:
            excl_counts['test_half_docs'] += 1
            excluded = True
        if doc in mv43_docs:
            excl_counts['mv43_docs'] += 1
            excluded = True
        if doc in mv42_extra_docs:
            excl_counts['mv42_docs'] += 1
            excluded = True
        if stretch_key in mv40_drawn:
            excl_counts['mv40_stretches'] += 1
            excluded = True
        if stretch_key in mv56_drawn:
            excl_counts['mv56_stretches'] += 1
            excluded = True
        if sec_key in mv51_secs:
            excl_counts['mv51_sections'] += 1
            excluded = True
        if sec_key in mv37_secs:
            excl_counts['mv37_sections'] += 1
            excluded = True
        if not excluded:
            eligible.append(item)

    drawn: list[dict] = []
    total = 0
    for item in eligible:
        drawn.append(item)
        total += item['end'] - item['start']
        if total >= target_sentences:
            break
    if total < target_sentences:
        raise SystemExit(f'refused: eligible pool has {total} sentences, fewer than target {target_sentences}')

    # Explicit overlap verification on drawn stretches
    drawn_docs = {x['section'][0] for x in drawn}
    drawn_secs = {tuple(x['section']) for x in drawn}
    drawn_stretches = {(tuple(x['section']), x['start'], x['end']) for x in drawn}
    overlap_checks = {
        'mv33_docs': len(drawn_docs & mv33_docs),
        'test_half_docs': len(drawn_docs & test_docs),
        'mv42_docs': len(drawn_docs & mv42_docs),
        'mv43_docs': len(drawn_docs & mv43_docs),
        'mv40_stretches': len(drawn_stretches & mv40_drawn),
        'mv56_stretches': len(drawn_stretches & mv56_drawn),
        'mv51_sections': len(drawn_secs & mv51_secs),
        'mv37_sections': len(drawn_secs & mv37_secs),
    }
    if any(v != 0 for v in overlap_checks.values()):
        raise SystemExit(f'refused: non-zero overlap detected: {overlap_checks}')

    remaining = eligible[len(drawn):]
    meta = {
        'target_sentences': target_sentences,
        'after_mv56_stop': {
            'stretches': len(mv56_rest),
            'sentences': sum(x['end'] - x['start'] for x in mv56_rest),
        },
        'excluded_from_mv56_rest': {
            'mv33_docs': excl_counts['mv33_docs'],
            'test_half_docs': excl_counts['test_half_docs'],
            'mv42_docs': excl_counts['mv42_docs'],
            'mv43_docs': excl_counts['mv43_docs'],
            'mv40_stretches': excl_counts['mv40_stretches'],
            'mv56_stretches': excl_counts['mv56_stretches'],
            'mv51_sections': excl_counts['mv51_sections'],
            'mv37_sections': excl_counts['mv37_sections'],
        },
        'eligible_pool': {
            'stretches': len(eligible),
            'sentences': sum(x['end'] - x['start'] for x in eligible),
            'sections': len({tuple(x['section']) for x in eligible}),
            'documents': len({x['section'][0] for x in eligible}),
        },
        'drawn': {
            'stretches': len(drawn),
            'sentences': total,
            'sections': len(drawn_secs),
            'documents': len(drawn_docs),
        },
        'remaining_unread_discovery': {
            'stretches': len(remaining),
            'sentences': sum(x['end'] - x['start'] for x in remaining),
            'sections': len({tuple(x['section']) for x in remaining}),
            'documents': len({x['section'][0] for x in remaining}),
        },
        'overlap_checks': overlap_checks,
    }
    return drawn, meta


def build_config(gates: dict | None = None) -> dict:
    """Build explicit MV-57 config.json for two local c0 readers (0.00 USD cloud spend)."""
    cfg = {
        'readers': copy.deepcopy(READERS),
        'gates': copy.deepcopy(DEFAULT_GATES if gates is None else gates),
    }
    cl.check_config(cfg)
    return cfg


def _default_views_loader(root: Path, keys: list[tuple[str, str]]) -> tuple[dict, dict, dict]:
    source = root / 'moves/zones2-r313'
    record, _, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    area_of = mz.areas_of(paths['frame.jsonl'])
    views = ol._checked_views(root, record, sections, sorted(keys))
    sizes = {k: len(sections[k]['sentences']) for k in keys}
    return views, area_of, sizes


def _write_json_atomic(path: Path, data: dict) -> None:
    cl._put(path, [json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)])


def write_sections_jsonl(path: Path, drawn: list[dict], views: dict, area_of: dict) -> None:
    """Emit exact MV-57 sections.jsonl with stretch, use='main', whole-section paragraphs, heading, area."""
    lines = []
    for item in drawn:
        doc, sec = item['section'][0], item['section'][1]
        view = views[(doc, sec)]
        row = {
            'doc': doc,
            'section': sec,
            'area': area_of[doc],
            'use': 'main',
            'heading': view.get('heading'),
            'paragraphs': view['paragraphs'],
            'stretch': [item['start'], item['end']],
        }
        lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
    cl._put(path, lines)


def freeze(
    root: Path = ROOT,
    out: Path = OUT,
    record_path: Path = RECORD,
    *,
    target_sentences: int = TARGET_SENTENCES,
    expected_hashes: dict[str, str] = UPSTREAM_SHA256,
    views_loader=None,
) -> dict:
    """Execute MV-61 step 1 freeze (ZERO model requests) and write private + preregistration artifacts."""
    out = Path(out)
    record_path = Path(record_path)
    run_dir = out / 'run'
    if (out / 'freeze.json').exists() or (run_dir / 'plan.json').exists():
        raise SystemExit('refused: freeze.json or run/plan.json already exists')

    upstream, upstream_hashes = load_verified(Path(root), expected_hashes)
    scheme, scheme_meta = build_scheme(
        upstream['mv42-r313/results.json'],
        upstream['mv42-r313/list.json'],
        upstream['mv42-r313/revisions.json'],
        upstream['mv42-r313/freeze.json'],
        upstream['mv43-r313/freeze.json'],
    )
    drawn, selection_meta = select_stretches(upstream, target_sentences=target_sentences)
    config = build_config()

    num_docs = selection_meta['drawn']['documents']
    if num_docs < config['gates']['folds']['number']:
        raise SystemExit(f"refused: drawn documents ({num_docs}) < folds ({config['gates']['folds']['number']})")

    keys = sorted({(x['section'][0], x['section'][1]) for x in drawn})
    loader = _default_views_loader if views_loader is None else views_loader
    views, area_of, sizes = loader(Path(root), keys)

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    scheme_path = out / 'scheme.json'
    config_path = out / 'config.json'
    sections_path = out / 'sections.jsonl'
    _write_json_atomic(scheme_path, scheme)
    _write_json_atomic(config_path, config)
    write_sections_jsonl(sections_path, drawn, views, area_of)

    # Call MV-57 closed_labelling.plan (zero model requests)
    plan_summary = cl.plan(
        {'scheme': scheme_path, 'config': config_path, 'sections': sections_path},
        run_dir,
    )
    for key in cl.KEYS:
        if (run_dir / f'requests-{key}.jsonl').exists():
            raise SystemExit(f'refused: unexpected journal requests-{key}.jsonl created during freeze')

    # Numbered-area distribution (sorted by area name; never exposes area names or doc IDs)
    all_areas = sorted(set(area_of.values()))
    area_num = {a: i for i, a in enumerate(all_areas, 1)}
    per_area: Counter[int] = Counter()
    per_doc: Counter[str] = Counter()
    long_sentences = 0
    for item in drawn:
        key = (item['section'][0], item['section'][1])
        n = item['end'] - item['start']
        per_area[area_num[area_of[key[0]]]] += n
        per_doc[key[0]] += n
        if sizes[key] > ol.LONG:
            long_sentences += n
    total_sentences = selection_meta['drawn']['sentences']
    word_counts = [ol._words(views[k]) for k in keys]

    population_stats = {
        'areas_represented': len(per_area),
        'area_numbered_sentences': {f'area_{k}': v for k, v in sorted(per_area.items())},
        'largest_document_share': round(max(per_doc.values()) / total_sentences, 4),
        'sentences_of_sections_over_40': long_sentences,
        'section_words': {'min': min(word_counts), 'median': sorted(word_counts)[len(word_counts) // 2], 'max': max(word_counts)},
    }

    code_sha256 = {
        Path(__file__).name: mz.ec.sha256(__file__),
        Path(cl.__file__).name: mz.ec.sha256(cl.__file__),
    }
    artifacts_sha256 = {
        'scheme.json': mz.ec.sha256(scheme_path),
        'config.json': mz.ec.sha256(config_path),
        'sections.jsonl': mz.ec.sha256(sections_path),
        'run/plan.json': plan_summary['plan_sha256'],
    }

    freeze_doc = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv44_final_scheme': True,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'readers': {'A': config['readers'][0]['model'], 'B': config['readers'][1]['model']},
        'scheme': scheme_meta,
        'selection': selection_meta,
        'population_stats': population_stats,
        'gates': config['gates'],
        'first_requests': plan_summary['first_requests'],
        'plan_population': plan_summary['population'],
        'artifacts_sha256': artifacts_sha256,
        'upstream_sha256': upstream_hashes,
        'code_sha256': code_sha256,
    }
    freeze_path = out / 'freeze.json'
    _write_json_atomic(freeze_path, freeze_doc)
    freeze_sha256 = mz.ec.sha256(freeze_path)

    # Tracked preregistration record: counts & hashes ONLY (zero corpus text, candidate names, or doc IDs).
    record_doc = {
        'gate': GATE,
        'row': ROW,
        'provisional_rehearsal': True,
        'not_mv44_final_scheme': True,
        'status': (
            'Step 1 review-gated freeze (D-034, D-110). Strictly LLM-built provisional-scheme rehearsal; '
            'NOT MV-44 operator-edited scheme and decides nothing for MV-43 or MV-44. Zero model requests sent.'
        ),
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'readers': {'A': config['readers'][0]['model'], 'B': config['readers'][1]['model']},
        'lease_claims': {
            'A': f"llm={config['readers'][0]['model']}",
            'B': f"llm={config['readers'][1]['model']}",
        },
        'reader_settings': {
            key: {k: r[k] for k in ('provider', 'model', 'timeout', 'max_tokens', 'roles_a_request', 'marks_a_request', 'tokens_per_byte')}
            for key, r in zip(cl.KEYS, config['readers'], strict=True)
        },
        'gates': config['gates'],
        'scheme': scheme_meta,
        'selection': selection_meta,
        'population_stats': population_stats,
        'first_requests': plan_summary['first_requests'],
        'plan_population': plan_summary['population'],
        'freeze_sha256': freeze_sha256,
        'plan_sha256': plan_summary['plan_sha256'],
        'artifacts_sha256': artifacts_sha256,
        'upstream_sha256': upstream_hashes,
        'code_sha256': code_sha256,
    }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(record_path, record_doc)

    return {
        'row': ROW,
        'provisional_rehearsal': True,
        'not_mv44_final_scheme': True,
        'requests_sent': 0,
        'scheme': scheme_meta,
        'drawn': selection_meta['drawn'],
        'overlap_checks': selection_meta['overlap_checks'],
        'first_requests': plan_summary['first_requests'],
        'plan_sha256': plan_summary['plan_sha256'],
        'freeze_sha256': freeze_sha256,
        'record_sha256': mz.ec.sha256(record_path),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='MV-61 step 1: provisional closed-labelling rehearsal freeze (zero requests).')
    sub = parser.add_subparsers(dest='stage', required=True)
    p_freeze = sub.add_parser('freeze')
    p_freeze.add_argument('--root', type=Path, default=ROOT)
    p_freeze.add_argument('--out', type=Path, default=OUT)
    p_freeze.add_argument('--record', type=Path, default=RECORD)
    p_freeze.add_argument('--target-sentences', type=int, default=TARGET_SENTENCES)
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        result = freeze(
            root=args.root,
            out=args.out,
            record_path=args.record,
            target_sentences=args.target_sentences,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
