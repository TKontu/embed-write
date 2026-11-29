"""Genre-file scaffold for the expert's seed list (todo-09 CO-13, feeds MV-01).

    python -m service.genre_scaffold new OUT.json --name NAME [--moves N]
        [--section-types a,b] [--force]
    python -m service.genre_scaffold check PATH
    python -m service.genre_scaffold section-types HEADINGS_JSON OUT_JSON
        [--min-docs N] [--genre PATH] [--variants] [--force]

``new`` writes a genre file that passes ``service.genre.validate_genre`` with
N (default 3) placeholder moves. Every field the expert must write holds a
"TODO-" marker; no move content is invented (choosing moves is MV-01 [H]).
Legend colours are a fixed neutral palette the expert may change. Output is
deterministic: same arguments give byte-identical files.

``check`` loads and validates a file, then exits 1 listing every field that
still holds a scaffold marker ("TODO-move-" or "TODO-section-") (exit 0 when none remain, 2 when invalid).
Comment keys ("_"-prefixed) are skipped.

``section-types`` reads the ``headings.json`` of ``experiments.heading_inventory``
and writes one placeholder section-type candidate per heading found in at least
N (default 2) documents, most documents first, each with the normalized heading
as its only alias and an ``_evidence`` comment key (ignored by validation and by
``check``). With ``--variants`` each candidate also gets ``_variants``: the
below-threshold, unmapped headings that contain its heading as a whole-word
phrase (each listed once, under the longest matching candidate; candidates
shorter than 4 characters get none), most documents first, and
``_evidence.variants`` counts them. Variants are suggestions the expert may
copy into ``headings``; the tool never adds them. The expert merges, renames and deletes candidates and pastes them
into the genre file (HI-04 [H]); the tool never edits a genre file. Stdout holds
counts only, never heading text.

Production caller: the expert (MV-01) via this CLI. Pure stdlib.
"""

import argparse
import json
import os
import re
import sys

from service.genre import (MAX_MOVES, GenreFileError, load_genre, normalize_heading,
                           validate_genre)

MARK = 'TODO'
_MARKER = re.compile(rf'{MARK}-(move|section)-')
_PALETTE = ('#4f7cac', '#c0504d', '#4f9d69', '#d08b2c', '#8064a2',
            '#4bacc6', '#9b6a3c', '#c9539b', '#6b8e23', '#5a6b7c')
_OTHER = '#9a9a9a'
_COMMENT = (
    'Scaffold written by service.genre_scaffold; it holds no move content. '
    'Replace every "TODO-move-" / "TODO-section-" placeholder with your own: each move needs an id '
    '(short, unique, not "other"), a name, a one-sentence definition, at least two '
    'positive_examples and one near_miss. Rename legend.colors keys to match the '
    'move ids. Add or remove moves (1-10). Run "python -m service.genre_scaffold '
    'check FILE" until it exits 0. Bump "version" on any later content change.')


def scaffold(name, moves=3, section_types=()):
    """Return the scaffold genre object (validated)."""
    if not 1 <= moves <= MAX_MOVES:
        raise GenreFileError(f'moves: must be between 1 and {MAX_MOVES}')
    mv = []
    for i in range(1, moves + 1):
        p = f'{MARK}-move-{i}'
        mv.append({
            'id': p,
            'name': f'{p}-name',
            'definition': f'{p}-definition: one sentence in your words.',
            'positive_examples': [f'{p}-example-1', f'{p}-example-2'],
            'near_miss': f'{p}-near-miss',
        })
    obj = {
        '_comment': _COMMENT,
        'genre': name,
        'version': 1,
        'moves': mv,
        'legend': {
            'colors': {m['id']: _PALETTE[i] for i, m in enumerate(mv)},
            'other': _OTHER,
        },
    }
    if section_types:
        obj['section_types'] = [
            {'id': t, 'name': f'{MARK}-section-{t}-name',
             'headings': [f'{MARK}-section-{t}-heading']}
            for t in section_types]
    return validate_genre(obj)


def placeholders(value, path=''):
    """Paths of non-comment fields (keys or values) still holding a scaffold marker."""
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k.startswith('_'):
                continue
            sub = f'{path}.{k}' if path else k
            if _MARKER.search(k):
                found.append(f'{sub} (key)')
            found.extend(placeholders(v, sub))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            found.extend(placeholders(v, f'{path}[{i}]'))
    elif isinstance(value, str) and _MARKER.search(value):
        found.append(path)
    return found


def dumps(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False) + '\n'


def _cmd_new(a):
    if os.path.exists(a.out) and not a.force:
        print(f'error: {a.out} exists; pass --force to overwrite', file=sys.stderr)
        return 2
    types = [t.strip() for t in a.section_types.split(',') if t.strip()] if a.section_types else []
    try:
        obj = scaffold(a.name, a.moves, types)
    except GenreFileError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    parent = os.path.dirname(a.out)
    if parent and not os.path.isdir(parent):
        print(f'error: parent directory not found: {parent}', file=sys.stderr)
        return 2
    with open(a.out, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(dumps(obj))
    print(f'wrote {a.out}: {a.moves} placeholder moves; fill the TODO fields, then run check')
    return 0


def _cmd_check(a):
    try:
        obj = load_genre(a.path)
    except GenreFileError as exc:
        print(f'invalid: {exc}', file=sys.stderr)
        return 2
    left = placeholders(obj)
    if left:
        print(f'{len(left)} placeholder field(s) remain:')
        for p in left:
            print(f'  {p}')
        return 1
    print(f'ok: {a.path} is valid with no placeholders')
    return 0


def _count(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _well_formed(head, e):
    if not isinstance(head, str) or not isinstance(e, dict):
        return False
    if not all(k in e for k in ('documents', 'areas', 'occurrences')):
        return False
    if not (_count(e['documents']) and _count(e['occurrences'])):
        return False
    areas = e['areas']
    if isinstance(areas, dict):
        return all(_count(v) for v in areas.values())
    return isinstance(areas, list)


_WORD = re.compile(r'\w+')
MIN_VARIANT_BASE = 4


def _attach_variants(out, pool):
    """Give each candidate in ``out`` its ``_variants`` from ``pool`` [(norm, docs)].

    Candidates are indexed by their first word, so each pool heading is checked
    only against candidates sharing one of its words (no all-pairs scan).
    """
    rank = sorted(range(len(out)), key=lambda i: (-len(out[i]['headings'][0]),
                                                  -out[i]['_evidence']['documents'],
                                                  out[i]['headings'][0]))
    order = {i: r for r, i in enumerate(rank)}
    by_word, loose, pat = {}, [], {}
    for i, c in enumerate(out):
        h = c['headings'][0]
        if len(h) < MIN_VARIANT_BASE:
            continue
        pat[i] = re.compile(r'(?<!\w)' + re.escape(h) + r'(?!\w)')
        m = _WORD.match(h)
        (by_word.setdefault(m.group(), []) if m else loose).append(i)
    lists = [[] for _ in out]
    for head, docs in pool:
        best = None
        tried = set()
        for m in _WORD.finditer(head):
            for i in by_word.get(m.group(), ()):
                if i not in tried and pat[i].search(head):
                    if best is None or order[i] < order[best]:
                        best = i
                tried.add(i)
        for i in loose:
            if pat[i].search(head) and (best is None or order[i] < order[best]):
                best = i
        if best is not None:
            lists[best].append({'heading': head, 'documents': docs})
    for c, v in zip(out, lists):
        v.sort(key=lambda x: (-x['documents'], x['heading']))
        c['_evidence']['variants'] = len(v)
        c['_variants'] = v


def section_candidates(inventory, min_docs=2, mapped=frozenset(), variants=False):
    """Return (candidates, stats) from a heading inventory object.

    ``stats`` holds counts only: below, mapped, empty (keys normalizing to ""),
    merged (keys of colliding aliases whose keys are all below the threshold;
    such an alias appears once in the variants pool with its maximum documents).
    A colliding alias with a key at or above the threshold raises GenreFileError.
    With ``variants`` each candidate also gets ``_variants`` (a suggestion list:
    below-threshold, unmapped headings containing its heading as a whole-word
    phrase, each under the longest matching candidate) and ``_evidence.variants``.
    """
    if not isinstance(inventory, dict):
        raise GenreFileError('inventory: must be an object')
    if not _count(min_docs) or min_docs < 1:
        raise GenreFileError('--min-docs: must be at least 1')
    rows, seen, atmin = [], {}, set()
    pool = {}
    stats = {'below': 0, 'mapped': 0, 'empty': 0, 'merged': 0}
    for i, (head, e) in enumerate(inventory.items()):
        if not _well_formed(head, e):
            raise GenreFileError(f'inventory entry #{i + 1}: malformed')
        norm = normalize_heading(head)
        if not norm:
            stats['empty'] += 1
            continue
        seen[norm] = seen.get(norm, 0) + 1
        if e['documents'] < min_docs:
            stats['below'] += 1
            if norm not in mapped:
                pool[norm] = max(pool.get(norm, 0), e['documents'])
        elif norm in mapped:
            stats['mapped'] += 1
        else:
            rows.append((head, e))
        if e['documents'] >= min_docs:
            atmin.add(norm)
    colliding = sum(n for a, n in seen.items() if n > 1 and a in atmin)
    if colliding:
        raise GenreFileError(f'inventory: {colliding} inventory keys normalize to an alias '
                             'shared with another key')
    stats['merged'] = sum(n for n in seen.values() if n > 1)
    rows.sort(key=lambda r: (-r[1]['documents'], r[0]))
    out = []
    for n, (head, e) in enumerate(rows, 1):
        p = f'{MARK}-section-{n}'
        out.append({'id': p, 'name': f'{p}-name', 'headings': [normalize_heading(head)],
                    '_evidence': {'documents': e['documents'], 'areas': len(e['areas']),
                                  'occurrences': e['occurrences']}})
    if variants:
        _attach_variants(out, list(pool.items()))
    return out, stats


def _cmd_section_types(a):
    if os.path.exists(a.out) and not a.force:
        print(f'error: {a.out} exists; pass --force to overwrite', file=sys.stderr)
        return 2
    try:
        with open(a.headings, encoding='utf-8') as fh:
            inv = json.load(fh)
    except (OSError, ValueError):
        print('error: cannot read HEADINGS_JSON as JSON', file=sys.stderr)
        return 2
    try:
        mapped = set()
        if a.genre:
            for t in load_genre(a.genre).get('section_types', []):
                mapped.update(normalize_heading(h) for h in t['headings'])
        cands, st = section_candidates(inv, a.min_docs, mapped, a.variants)
    except GenreFileError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    parent = os.path.dirname(a.out)
    if parent and not os.path.isdir(parent):
        print(f'error: parent directory not found: {parent}', file=sys.stderr)
        return 2
    with open(a.out, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(dumps({'section_types': cands}))
    msg = (f'{len(cands)} candidate(s) written; {st["below"]} below threshold '
           f'(--min-docs {a.min_docs}); {st["mapped"]} already mapped')
    if st['merged']:
        msg += f'; {st["merged"]} colliding below-threshold key(s) merged'
    if st['empty']:
        msg += f'; {st["empty"]} empty heading(s) skipped'
    if a.variants:
        listed = sum(c['_evidence']['variants'] for c in cands)
        with_v = sum(1 for c in cands if c['_variants'])
        msg += f'; {listed} variant(s) listed; {with_v} candidate(s) with variants'
    print(msg)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m service.genre_scaffold')
    sub = ap.add_subparsers(dest='cmd', required=True)
    n = sub.add_parser('new', help='write a placeholder genre file')
    n.add_argument('out')
    n.add_argument('--name', required=True)
    n.add_argument('--moves', type=int, default=3)
    n.add_argument('--section-types', default='')
    n.add_argument('--force', action='store_true')
    c = sub.add_parser('check', help='validate and list remaining placeholders')
    c.add_argument('path')
    s = sub.add_parser('section-types', help='draft section-type candidates from headings.json')
    s.add_argument('headings')
    s.add_argument('out')
    s.add_argument('--min-docs', type=int, default=2)
    s.add_argument('--genre')
    s.add_argument('--variants', action='store_true',
                   help='list likely variant headings per candidate (suggestions only)')
    s.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    return {'new': _cmd_new, 'check': _cmd_check,
            'section-types': _cmd_section_types}[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
