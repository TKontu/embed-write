"""CO-15: candidate genres by kind of writing (D-018) -- automatic groupings, never genres.

    python -m experiments.genre_candidates report CONVERTED_DIR
        --section-types SECTION_TYPES.json --discovery MOVE_DISCOVERY.json OUT_DIR
        [--k-min 2] [--k-max 6] [--seed 0] [--force]

Groups the corpus's documents by structure, ignoring subject area, for several k. It proposes;
it never picks a k and never names a candidate (naming, merging, splitting and rejecting is the
expert's ``[H]`` half of CO-15).

Inputs: the converted Markdown folder; the ``--variants`` output of
``service.genre_scaffold section-types`` (``{"section_types": [{id, name, headings, _variants:
[{heading, documents}]}]}``); a schema-4 ``experiments.move_discovery report`` (its clusters carry
``by_document``). Documents are read with ``experiments.heading_inventory``'s walk, heading
extraction and normalisation; doc_id is the posix path relative to CONVERTED_DIR (the discovery
report's doc_id) and the group (area) is the first path component, ``"."`` at the root.

Per document three feature families:
(a) structure: 1/0 per section-type candidate (a heading counts when it normalises to one of the
    candidate's ``headings`` or listed ``_variants``), plus log(1 + heading count);
(b) discovery: share of the document's sampled sentences in each discovery cluster (one column
    per section type x cluster); documents with fewer than 10 sampled sentences are ``thin`` and
    left out of this family (out of the discovery-only grouping; zero = the mean in the combined);
(c) size: log(1 + sentence count), sentences as ``experiments.annotation_sample`` segments them.

Scaling: each column is z-scored over the documents it is defined for (constant columns
dropped), then each family is multiplied by 1/sqrt(its column count), so every family has total
variance 1 and none dominates by its width. The rows then go through ``move_discovery``'s seeded
cosine k-means (k-means++), the same implementation, no new dependency.

Outputs in OUT_DIR (refused if it exists, unless --force):
- ``summary.json``: text-free counts (no document id, heading, candidate label or area name).
- ``candidates.json``: private, never committed; document ids per candidate for the expert.
NMI and its 200-shuffle permutation baseline follow ``move_discovery``'s definitions. All
figures are automatic counts over LLM-built groupings, not expert judgment, not gate evidence.

Expert naming (CO-15 [H] half):

    python -m experiments.genre_candidates sheet CANDIDATES.json CONVERTED_DIR OUT_DIR
        [--k K ...] [--force]
    python -m experiments.genre_candidates check-split SPLIT.json CONVERTED_DIR [--show-ids]

``sheet`` reads ``candidates.json`` and writes two private files: ``candidates.md`` (each
candidate under a neutral label with its size, over-represented section-type candidates,
discovery profile and documents with their first heading) and ``genre-split.json``, the file the
expert edits (``documents``: doc_id -> genre name, ``null`` = left out, ``""`` = undecided;
with exactly one ``--k`` prefilled with placeholders ``candidate-<n>``). ``check-split`` exits 0
only for a complete expert decision and prints text-free counts (a split with every document
``null`` is valid: the expert may reject every candidate). ``sheet`` warns on stderr, counts
only, when CONVERTED_DIR holds documents no candidate lists. ``load_split`` is the single
reader that applies the rules; its production callers are ``check-split`` and ``genre-folders``.
Memory: one document's text at a time while reading first headings; otherwise the candidate
file and one doc_id map.

Per-genre runs (CO-16):

    python -m experiments.genre_candidates genre-folders SPLIT.json CONVERTED_DIR OUT_DIR [--force]

Reads the split only through ``load_split`` (any problem: exit 2, nothing written; a split that
names no genre: exit 2) and copies each genre's documents, bytes identical at their path
relative to CONVERTED_DIR, into ``OUT_DIR/genre-<n>/`` (n by size, largest first, ties by
case-folded name; folder names never carry the genre name), so every per-corpus tool (intake
``run`` SRC, ``annotation_sample --corpus``, ``move_discovery report``, ``g02_pool --corpus``,
``heading_inventory``) runs on one genre unchanged. ``OUT_DIR/index.json`` (private) maps each
folder to the expert's genre name; its reader is the operator, no code reads it yet. stdout is
one line of text-free counts. Memory: one doc_id map plus one file copied at a time (streamed);
disk: one copy of every assigned document.

Memory bound: one document's text at a time while reading headings and counting sentences;
afterwards per-document summaries only (documents x (section-type candidates + discovery
clusters + 2) floats). Production caller: this CLI, run by the planner/operator before the
expert's naming session (D-018). Helpers are private.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
from collections import Counter

from experiments.annotation_sample import document_sentences
from experiments.heading_inventory import _documents, extract_headings
from experiments.move_discovery import (PERMUTATIONS, SCHEMA_VERSION as DISCOVERY_SCHEMA,
                                        _kmeans, _nmi_table)
from service.genre import normalize_heading
from service.normalize import l2_normalize

SUMMARY_SCHEMA = 1
THIN = 10
STABILITY_SEEDS = 20
REACH = (20, 10)
TOP_SECTION_TYPES = 8
GROUPINGS = ('structure', 'discovery', 'combined')
_NOTE = ('Private. Candidates are LLM-built automatic groupings of documents, not genres, and '
         'k is not chosen: the expert opens a few documents per candidate and names, merges, '
         'splits or rejects (CO-15 [H]).')
_SUMMARY_NOTE = ('Automatic counts over LLM-built groupings; placeholder genre; not expert '
                 'judgment; not gate evidence; no k is recommended.')


class CandidateError(ValueError):
    """An input is missing, malformed or too small."""


def _alias_index(types):
    """normalised heading or variant -> candidate index (first candidate wins)."""
    index = {}
    for i, t in enumerate(types):
        names = list(t.get('headings') or []) + [v['heading'] for v in t.get('_variants') or []]
        for h in names:
            norm = normalize_heading(h)
            if norm:
                index.setdefault(norm, i)
    return index


def _structure_row(heads, index, n_types):
    row = [0.0] * n_types
    for h in heads:
        if h in index:
            row[index[h]] = 1.0
    return row


def _read_documents(converted):
    """[(doc_id, area, set of normalised headings, heading count, sentence count)]."""
    out = []
    for path in _documents(converted):
        rel = os.path.relpath(path, converted)
        area = rel.split(os.sep)[0] if os.sep in rel else '.'
        doc_id = rel.replace(os.sep, '/')
        with open(path, encoding='utf-8', errors='replace') as fh:
            text = fh.read()
        heads = [normalize_heading(raw) for _, raw in extract_headings(text.splitlines())]
        heads = [h for h in heads if h]
        sentences = len(document_sentences(doc_id, text, {}))
        del text
        out.append((doc_id, area, frozenset(heads), len(heads), sentences))
    return out


def _discovery_columns(report):
    if not isinstance(report, dict) or report.get('schema_version') != DISCOVERY_SCHEMA:
        version = report.get('schema_version') if isinstance(report, dict) else None
        raise CandidateError(f'--discovery needs a schema_version {DISCOVERY_SCHEMA} '
                             f'move_discovery report, got {version!r}; rerun report')
    columns, counts = [], {}
    for section_type in sorted(report['clusters']):
        for cluster in sorted(report['clusters'][section_type], key=lambda c: c['cluster_id']):
            j = len(columns)
            columns.append(f"{section_type}/{cluster['cluster_id']}")
            for doc_id, n in cluster['by_document'].items():
                counts.setdefault(doc_id, Counter())[j] += int(n)
    return columns, counts


def _scale(rows, defined):
    """z-score columns over defined rows, drop constant ones, weight by 1/sqrt(width)."""
    if not rows:
        return []
    use = [r for r, d in zip(rows, defined) if d]
    keep, stats = [], []
    for j in range(len(rows[0])):
        vals = [r[j] for r in use]
        if not vals:
            continue
        mean = math.fsum(vals) / len(vals)
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in vals) / len(vals))
        if sd > 1e-12:
            keep.append(j)
            stats.append((mean, sd))
    if not keep:
        return [[] for _ in rows]
    w = 1.0 / math.sqrt(len(keep))
    return [[(w * (r[j] - m) / s) if d else 0.0 for j, (m, s) in zip(keep, stats)]
            for r, d in zip(rows, defined)]


def _unit(row):
    """L2-normalise for cosine k-means; a tiny constant dimension keeps zero rows valid."""
    return tuple(l2_normalize(list(row) + [1e-6]))


def _cluster(rows, k, seed, key):
    """Seeded k-means labels, renumbered by size (desc) then first member."""
    assignment, _ = _kmeans([_unit(r) for r in rows], k, seed, key)
    members = {}
    for i, c in enumerate(assignment):
        members.setdefault(c, []).append(i)
    order = sorted(members, key=lambda c: (-len(members[c]), members[c][0]))
    rank = {c: r for r, c in enumerate(order)}
    return [rank[c] for c in assignment]


def _nmi(a, b):
    table = {}
    for x, y in zip(a, b):
        table.setdefault(x, Counter())[y] += 1
    return _nmi_table([table[x] for x in sorted(table)])


def _permutation_test(a, b, seed_key):
    nmi = _nmi(a, b)
    rng = random.Random(seed_key)
    shuffled = list(b)
    values = []
    for _ in range(PERMUTATIONS):
        rng.shuffle(shuffled)
        values.append(_nmi(a, shuffled) or 0.0)
    values.sort()
    p95 = values[math.ceil(0.95 * len(values)) - 1]
    return {'nmi': nmi, 'permutation': {'n': PERMUTATIONS, 'mean': math.fsum(values) / len(values),
                                        'p95': p95},
            'exceeds_p95': nmi is not None and nmi > p95}


def _sizes(labels):
    counts = Counter(labels)
    sizes = sorted(counts.values(), reverse=True)
    out = {'sizes': sizes}
    for n in REACH:
        out[f'reach_{n}'] = sum(1 for s in sizes if s >= n)
    return out


def build(converted, section_types, discovery, *, k_min=2, k_max=6, seed=0):
    """Return (summary, candidates); raises CandidateError for unusable inputs."""
    if type(k_min) is not int or type(k_max) is not int or not 2 <= k_min <= k_max:
        raise CandidateError('need 2 <= --k-min <= --k-max')
    types = section_types.get('section_types') if isinstance(section_types, dict) else None
    if not isinstance(types, list) or not all(isinstance(t, dict) for t in types):
        raise CandidateError('--section-types: no "section_types" list')
    columns, disc_counts = _discovery_columns(discovery)
    docs = _read_documents(converted)
    n = len(docs)
    if n < k_max:
        raise CandidateError(f'{n} documents is fewer than --k-max {k_max}')
    index = _alias_index(types)
    structure = [_structure_row(heads, index, len(types)) + [math.log1p(nh)]
                 for _, _, heads, nh, _ in docs]
    disc_raw, thin = [], []
    for doc_id, *_ in docs:
        c = disc_counts.get(doc_id, Counter())
        total = sum(c.values())
        thin.append(total < THIN)
        disc_raw.append([c[j] / total if total else 0.0 for j in range(len(columns))])
    size = [[math.log1p(s)] for *_, s in docs]
    all_rows = [True] * n
    s_scaled = _scale(structure, all_rows)
    d_defined = [not t for t in thin]
    d_scaled = _scale(disc_raw, d_defined)
    z_scaled = _scale(size, all_rows)
    combined = [a + b + c for a, b, c in zip(s_scaled, d_scaled, z_scaled)]
    dense = [i for i in range(n) if d_defined[i]]
    areas = [area for _, area, *_ in docs]
    area_codes = {a: i for i, a in enumerate(sorted(set(areas)))}
    area_labels = [area_codes[a] for a in areas]

    per_k, cand_k = {}, {}
    for k in range(k_min, k_max + 1):
        lab_s = _cluster(s_scaled, k, seed, f'genre:structure:{k}')
        lab_c = _cluster(combined, k, seed, f'genre:combined:{k}')
        entry = {'groupings': {'structure': _sizes(lab_s), 'combined': _sizes(lab_c)}}
        if len(dense) >= k:
            lab_d = _cluster([d_scaled[i] for i in dense], k, seed, f'genre:discovery:{k}')
            entry['groupings']['discovery'] = _sizes(lab_d)
            entry['agreement_structure_discovery'] = _permutation_test(
                [lab_s[i] for i in dense], lab_d, f'agreement:{seed}:{k}')
            entry['agreement_structure_discovery']['documents'] = len(dense)
        else:
            entry['groupings']['discovery'] = None
            entry['agreement_structure_discovery'] = None
        runs = [lab_c] + [_cluster(combined, k, seed + s, f'genre:combined:{k}')
                          for s in range(1, STABILITY_SEEDS)]
        pairs = [(_nmi(a, b) or 0.0) for a, b in itertools.combinations(runs, 2)]
        entry['stability_combined'] = {'seeds': STABILITY_SEEDS, 'pairs': len(pairs),
                                       'mean_pairwise_nmi': math.fsum(pairs) / len(pairs)}
        entry['combined_vs_group'] = (_permutation_test(lab_c, area_labels, f'group:{seed}:{k}')
                                      if len(area_codes) > 1 else None)
        per_k[str(k)] = entry
        cand_k[str(k)] = {'candidates': _describe(lab_c, docs, types, structure, disc_raw,
                                                  thin, columns)}

    summary = {
        'schema_version': SUMMARY_SCHEMA,
        'kind': 'genre_candidates_summary',
        'note': _SUMMARY_NOTE,
        'documents': n,
        'groups': len(area_codes),
        'section_type_candidates': len(types),
        'discovery_clusters': len(columns),
        'discovery_report': {'schema_version': discovery['schema_version'],
                             'k': discovery.get('k'), 'seed': discovery.get('seed'),
                             'embedder': (discovery.get('embedder') or {}).get('model_id')},
        'documents_without_section_type': sum(1 for r in structure if not any(r[:-1])),
        'thin_documents': sum(thin),
        'thin_below': THIN,
        'discovery_documents_not_in_corpus': len(set(disc_counts) - {d[0] for d in docs}),
        'seed': seed, 'k_min': k_min, 'k_max': k_max,
        'scaling': 'z-score per column, constant columns dropped, family weight 1/sqrt(width)',
        'per_k': per_k,
    }
    candidates = {'schema_version': SUMMARY_SCHEMA, 'kind': 'genre_candidates_private',
                  'note': _NOTE, 'seed': seed,
                  'thin': [d[0] for d, t in zip(docs, thin) if t], 'per_k': cand_k}
    return summary, candidates


def _describe(labels, docs, types, structure, disc_raw, thin, columns):
    out = []
    n = len(labels)
    for c in sorted(set(labels)):
        inside = [i for i in range(n) if labels[i] == c]
        outside = [i for i in range(n) if labels[i] != c]
        over = []
        for j, t in enumerate(types):
            s_in = sum(structure[i][j] for i in inside) / len(inside)
            s_out = sum(structure[i][j] for i in outside) / len(outside) if outside else 0.0
            if s_in > s_out:
                over.append((s_in - s_out, j, s_in, s_out))
        over.sort(key=lambda x: (-x[0], x[1]))
        dense = [i for i in inside if not thin[i]]
        profile = ({columns[j]: math.fsum(disc_raw[i][j] for i in dense) / len(dense)
                    for j in range(len(columns))} if dense else None)
        out.append({
            'candidate': c + 1,
            'size': len(inside),
            'documents': [docs[i][0] for i in inside],
            'over_represented_section_types': [
                {'id': types[j].get('id'), 'heading': (types[j].get('headings') or [None])[0],
                 'share_inside': si, 'share_outside': so} for _, j, si, so in
                over[:TOP_SECTION_TYPES]],
            'mean_discovery_profile': profile,
        })
    return out


def _sha(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _load(path, what):
    try:
        with open(path, encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        raise CandidateError(f'{what}: cannot read ({type(exc).__name__})') from exc


SPLIT_SCHEMA = 1
SPLIT_KIND = 'genre-split'
_PLACEHOLDER = re.compile(r'candidate-\d+')


def _doc_ids(converted):
    """Sorted doc_ids (posix path relative to CONVERTED_DIR) of every Markdown document."""
    return [os.path.relpath(p, converted).replace(os.sep, '/') for p in _documents(converted)]


def _first_heading(path):
    with open(path, encoding='utf-8', errors='replace') as fh:
        text = fh.read()
    for _, raw in extract_headings(text.splitlines()):
        if raw.strip():
            return raw.strip()
    return None


def _is_schema(value, want):
    """True only for the int ``want``; a JSON ``true`` is not 1."""
    return type(value) is int and value == want


def _unlisted(cands, converted):
    """How many documents of CONVERTED_DIR no candidate of any k lists."""
    listed = {d for entry in cands['per_k'].values() for c in entry['candidates']
              for d in c['documents']}
    return sum(1 for d in _doc_ids(converted) if d not in listed)


def _check_candidates(cands):
    if (not isinstance(cands, dict) or cands.get('kind') != 'genre_candidates_private'
            or not _is_schema(cands.get('schema_version'), SUMMARY_SCHEMA)
            or not isinstance(cands.get('per_k'), dict)):
        raise CandidateError(f'CANDIDATES.json: need kind genre_candidates_private schema_version '
                             f'{SUMMARY_SCHEMA} (the candidates.json report writes)')
    for k, entry in cands['per_k'].items():
        lst = entry.get('candidates') if isinstance(entry, dict) else None
        if not isinstance(lst, list) or not all(
                isinstance(c, dict) and isinstance(c.get('documents'), list) for c in lst):
            raise CandidateError(f'CANDIDATES.json: k={k} has no per-candidate document lists')


def build_sheet(cands, converted, ks=None, candidates_sha256=None):
    """Return (candidates.md text, genre-split dict); raises CandidateError."""
    _check_candidates(cands)
    available = sorted(cands['per_k'], key=int)
    given = bool(ks)
    if ks:
        missing = [k for k in ks if str(k) not in cands['per_k']]
        if missing:
            raise CandidateError(f'--k {missing[0]} is not in CANDIDATES.json '
                                 f'(has {",".join(available)})')
        ks = sorted({str(k) for k in ks}, key=int)
    else:
        ks = available
    paths = _documents(converted)
    ids = [os.path.relpath(p, converted).replace(os.sep, '/') for p in paths]
    first = {d: _first_heading(p) for d, p in zip(ids, paths)}
    lines = ['# Genre candidates (private, never commit)', '', cands.get('note', ''), '',
             '## How to use this', '',
             'Each candidate below is an automatic grouping. Open a few of its documents, then '
             'edit `genre-split.json` (next to this file): give every document the name of the '
             'genre (kind of writing) it belongs to, or `null` to leave it out of every genre; '
             'any candidate may be renamed, merged, split or rejected. Placeholders '
             '`candidate-<n>` and `""` mean undecided. Put your name in `confirmed_by`, then '
             'run `python -m experiments.genre_candidates check-split genre-split.json '
             'CONVERTED_DIR`; it exits 0 when the split is complete.', '']
    for k in ks:
        lst = cands['per_k'][k]['candidates']
        lines += [f'## k={k}', '']
        for i, c in enumerate(lst, 1):
            lines += [f'### k={k}, candidate {i} of {len(lst)}', '',
                      f'- size: {c.get("size", len(c["documents"]))} documents']
            over = c.get('over_represented_section_types') or []
            lines.append('- over-represented section-type candidates:' + ('' if over else ' none'))
            for o in over:
                lines.append(f'  - `{o.get("id")}` {o.get("heading")}: inside '
                             f'{o.get("share_inside", 0):.2f}, outside {o.get("share_outside", 0):.2f}')
            prof = c.get('mean_discovery_profile')
            lines.append('- discovery profile:' + ('' if prof else ' none (no dense documents)'))
            for col in sorted(prof or {}):
                lines.append(f'  - `{col}`: {prof[col]:.3f}')
            lines += ['- documents:']
            for d in c['documents']:
                h = first.get(d)
                note = h if h is not None else ('(no heading)' if d in first
                                                else '(not in CONVERTED_DIR)')
                lines.append(f'  - `{d}`: {note}')
            lines.append('')
    prefill = int(ks[0]) if given and len(ks) == 1 else None
    values = {d: '' for d in ids}
    if prefill is not None:
        for i, c in enumerate(cands['per_k'][str(prefill)]['candidates'], 1):
            for d in c['documents']:
                if d in values:
                    values[d] = f'candidate-{i}'
    split = {'schema_version': SPLIT_SCHEMA, 'kind': SPLIT_KIND, 'confirmed_by': '',
             'source': {'candidates_sha256': candidates_sha256, 'prefill_k': prefill},
             'documents': dict(sorted(values.items()))}
    return '\n'.join(lines).rstrip('\n') + '\n', split


def _problems(split, doc_ids):
    """[(message, ids)] for every kind of problem; ids are for --show-ids only."""
    if (not isinstance(split, dict) or split.get('kind') != SPLIT_KIND
            or not _is_schema(split.get('schema_version'), SPLIT_SCHEMA)
            or not isinstance(split.get('documents'), dict)):
        return [(f'not a {SPLIT_KIND} file with schema_version {SPLIT_SCHEMA}', [])]
    docs = split['documents']
    known = set(doc_ids)
    out = []
    by = lambda pred: sorted(d for d, v in docs.items() if d in known and pred(v))
    conf = split.get('confirmed_by')
    if not isinstance(conf, str) or not conf.strip():
        out.append(('confirmed_by is empty', []))
    missing = sorted(known - set(docs))
    if missing:
        out.append((f'{len(missing)} documents missing', missing))
    unknown = sorted(set(docs) - known)
    if unknown:
        out.append((f'{len(unknown)} unknown doc_ids', unknown))
    bad = by(lambda v: v is not None and not isinstance(v, str))
    if bad:
        out.append((f'{len(bad)} documents with a value that is not a name or null', bad))
    undecided = by(lambda v: isinstance(v, str) and not v.strip())
    if undecided:
        out.append((f'{len(undecided)} documents undecided', undecided))
    placeholder = by(lambda v: isinstance(v, str)
                     and _PLACEHOLDER.fullmatch(v.strip().casefold()) is not None)
    if placeholder:
        out.append((f'{len(placeholder)} documents still on a placeholder', placeholder))
    spellings = {}
    for v in docs.values():
        if isinstance(v, str) and v.strip():
            spellings.setdefault(v.strip().casefold(), set()).add(v.strip())
    clash = sorted(k for k, s in spellings.items() if len(s) > 1)
    if clash:
        out.append((f'{len(clash)} genre names spelled more than one way',
                    sorted(n for k in clash for n in spellings[k])))
    return out


def load_split(path, doc_ids):
    """Read an expert's genre-split.json -> {doc_id: genre name (stripped) or None}.

    The single place that applies the completeness rules (check-split). Raises CandidateError,
    one line per kind of problem (counts only); ``.problems`` holds (message, ids). Unwired
    A split that leaves every document out (``null`` everywhere) is valid: the expert may
    reject every candidate. Production callers: ``check-split`` and ``genre-folders`` (CO-16).
    """
    split = _load(path, 'SPLIT.json')
    problems = _problems(split, doc_ids)
    if problems:
        err = CandidateError('\n'.join(m for m, _ in problems))
        err.problems = problems
        raise err
    return {d: (None if v is None else v.strip()) for d, v in sorted(split['documents'].items())}


def _split_counts(split):
    sizes = sorted(Counter(v for v in split.values() if v is not None).values(), reverse=True)
    out = {'genres': len(sizes), 'sizes': sizes}
    for n in REACH:
        out[f'reach_{n}'] = sum(1 for s in sizes if s >= n)
    out['left_out'] = sum(1 for v in split.values() if v is None)
    out['confirmed'] = True
    return out


def _write(out_dir, files):
    os.makedirs(out_dir, exist_ok=True)
    for name, text in files:
        with open(os.path.join(out_dir, name), 'w', encoding='utf-8') as fh:
            fh.write(text)


def _main_sheet(a):
    if not os.path.isdir(a.converted_dir):
        print('error: CONVERTED_DIR is not a directory', file=sys.stderr)
        return 2
    if os.path.exists(a.out_dir) and not a.force:
        print('error: OUT_DIR exists; pass --force to overwrite', file=sys.stderr)
        return 2
    try:
        cands = _load(a.candidates, 'CANDIDATES.json')
        md, split = build_sheet(cands, a.converted_dir, a.k,
                                candidates_sha256=_sha(a.candidates))
        unlisted = _unlisted(cands, a.converted_dir)
    except (CandidateError, KeyError, TypeError, AttributeError, ValueError) as exc:
        msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f'error: {msg}', file=sys.stderr)
        return 2
    _write(a.out_dir, (('candidates.md', md), ('genre-split.json', json.dumps(
        split, indent=2, sort_keys=True, ensure_ascii=False) + '\n')))
    if unlisted:
        print(f'warning: {unlisted} documents of CONVERTED_DIR are in no candidate',
              file=sys.stderr)
    print(f"wrote candidates.md and genre-split.json: {len(split['documents'])} documents, "
          f"prefill_k {split['source']['prefill_k']}")
    return 0


def _main_check(a):
    if not os.path.isdir(a.converted_dir):
        print('error: CONVERTED_DIR is not a directory', file=sys.stderr)
        return 2
    try:
        split = load_split(a.split, _doc_ids(a.converted_dir))
    except CandidateError as exc:
        for msg, ids in getattr(exc, 'problems', [(str(exc), [])]):
            print(f'error: {msg}', file=sys.stderr)
            if a.show_ids:
                for d in ids:
                    print(f'  {d}', file=sys.stderr)
        return 2
    print(json.dumps(_split_counts(split), sort_keys=True))
    return 0


FOLDERS_SCHEMA = 1
FOLDERS_KIND = 'genre-folders'
_FOLDER = re.compile(r'genre-[1-9]\d*')


def _earlier_folders(out_dir):
    """Folder names an earlier genre-folders run recorded in OUT_DIR/index.json, else None."""
    try:
        with open(os.path.join(out_dir, 'index.json'), encoding='utf-8') as fh:
            index = json.load(fh)
    except (OSError, ValueError):
        return None
    if (not isinstance(index, dict) or index.get('kind') != FOLDERS_KIND
            or not _is_schema(index.get('schema_version'), FOLDERS_SCHEMA)
            or not isinstance(index.get('genres'), list)):
        return None
    names = [g.get('folder') if isinstance(g, dict) else None for g in index['genres']]
    if not all(isinstance(n, str) and _FOLDER.fullmatch(n) for n in names):
        return None
    return names


def genre_folders(split_path, converted, out_dir, force=False):
    """Copy each confirmed genre's documents to OUT_DIR/genre-<n>/; return stdout counts.

    ``<n>`` numbers genres by size (largest first), ties by case-folded name; folder names never
    carry the genre name. OUT_DIR/index.json (private) maps folders to the expert's names; its
    reader is the operator, no code reads it yet. Raises CandidateError before writing anything
    for an unusable split, an all-``null`` split, or an OUT_DIR it may not replace. ``--force``
    removes only the ``genre-<n>`` folders an earlier run's index names, and the index.
    Memory: one doc_id map plus one file in flight (copied in chunks). Disk: one copy of every
    assigned document. Production caller: the operator CLI (run sheet step 0.0).
    """
    import shutil
    if not os.path.isdir(converted):
        raise CandidateError('CONVERTED_DIR is not a directory')
    split = load_split(split_path, _doc_ids(converted))
    groups = {}
    for d, g in split.items():
        if g is not None:
            groups.setdefault(g, []).append(d)
    if not groups:
        raise CandidateError('the split names no genre')
    earlier = None
    if os.path.lexists(out_dir):
        if not force:
            raise CandidateError('OUT_DIR exists; pass --force to replace an earlier run')
        earlier = _earlier_folders(out_dir) if os.path.isdir(out_dir) else None
        if earlier is None:
            raise CandidateError('OUT_DIR has no valid genre-folders index.json; nothing removed')
    order = sorted(groups, key=lambda g: (-len(groups[g]), g.casefold()))
    index = {'schema_version': FOLDERS_SCHEMA, 'kind': FOLDERS_KIND,
             'split_sha256': _sha(split_path),
             'genres': [{'folder': f'genre-{n}', 'name': g, 'documents': len(groups[g])}
                        for n, g in enumerate(order, 1)],
             'left_out': sum(1 for v in split.values() if v is None)}
    if earlier is not None:
        mine = [(n, True) for n in dict.fromkeys(list(earlier) + [f['folder'] for f in
                                                                  index['genres']])]
        mine.append(('index.json', False))
        for name, is_folder in mine:
            path = os.path.join(out_dir, name)
            if os.path.islink(path) or (is_folder and os.path.lexists(path)
                                        and not os.path.isdir(path)):
                raise CandidateError(f'{name} in OUT_DIR is a symlink or not a directory; '
                                     'nothing changed')
    try:
        if earlier is not None:
            for name in earlier:
                path = os.path.join(out_dir, name)
                if os.path.isdir(path):
                    shutil.rmtree(path)
            os.remove(os.path.join(out_dir, 'index.json'))
        os.makedirs(out_dir, exist_ok=True)
        # The index goes first, so an interrupted run can still be replaced with --force.
        with open(os.path.join(out_dir, 'index.json'), 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(index, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
        files = nbytes = 0
        for n, g in enumerate(order, 1):
            for d in sorted(groups[g]):
                dst = os.path.join(out_dir, f'genre-{n}', *d.split('/'))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(os.path.join(converted, *d.split('/')), dst)
                files += 1
                nbytes += os.path.getsize(dst)
    except OSError as exc:
        raise CandidateError(f'{type(exc).__name__} while writing') from None
    counts = _split_counts(split)
    del counts['confirmed']
    counts.update(files=files, bytes=nbytes)
    return counts


def _main_folders(a):
    try:
        counts = genre_folders(a.split, a.converted_dir, a.out_dir, force=a.force)
    except CandidateError as exc:
        print(f'error: {str(exc).splitlines()[0]}', file=sys.stderr)
        return 2
    print(json.dumps(counts, sort_keys=True))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m experiments.genre_candidates')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('report', help='group documents by structure for several k')
    r.add_argument('converted_dir')
    r.add_argument('out_dir')
    r.add_argument('--section-types', required=True)
    r.add_argument('--discovery', required=True)
    r.add_argument('--k-min', type=int, default=2)
    r.add_argument('--k-max', type=int, default=6)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--force', action='store_true')
    sh = sub.add_parser('sheet', help='write the expert naming sheet and split file')
    sh.add_argument('candidates')
    sh.add_argument('converted_dir')
    sh.add_argument('out_dir')
    sh.add_argument('--k', type=int, action='append')
    sh.add_argument('--force', action='store_true')
    ck = sub.add_parser('check-split', help='check an expert genre split is complete')
    ck.add_argument('split')
    ck.add_argument('converted_dir')
    ck.add_argument('--show-ids', action='store_true')
    gf = sub.add_parser('genre-folders', help='one folder of documents per confirmed genre')
    gf.add_argument('split')
    gf.add_argument('converted_dir')
    gf.add_argument('out_dir')
    gf.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'genre-folders':
        return _main_folders(a)
    if a.cmd == 'sheet':
        return _main_sheet(a)
    if a.cmd == 'check-split':
        return _main_check(a)
    if not os.path.isdir(a.converted_dir):
        print('error: CONVERTED_DIR is not a directory', file=sys.stderr)
        return 2
    if os.path.exists(a.out_dir) and not a.force:
        print('error: OUT_DIR exists; pass --force to overwrite', file=sys.stderr)
        return 2
    try:
        summary, candidates = build(
            a.converted_dir, _load(a.section_types, '--section-types'),
            _load(a.discovery, '--discovery'), k_min=a.k_min, k_max=a.k_max, seed=a.seed)
    except (CandidateError, KeyError, TypeError, AttributeError) as exc:
        msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f'error: {msg}', file=sys.stderr)
        return 2
    summary['inputs_sha256'] = {'section_types': _sha(a.section_types),
                                'discovery': _sha(a.discovery)}
    os.makedirs(a.out_dir, exist_ok=True)
    for name, obj in (('summary.json', summary), ('candidates.json', candidates)):
        with open(os.path.join(a.out_dir, name), 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
    print(f"wrote summary.json and candidates.json: {summary['documents']} documents, "
          f"k {a.k_min}..{a.k_max}, {summary['thin_documents']} thin")
    return 0


if __name__ == '__main__':
    sys.exit(main())
