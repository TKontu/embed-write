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
    a = ap.parse_args(argv)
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
