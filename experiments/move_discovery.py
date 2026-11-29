"""MV-02: move-discovery support — cluster sentence embeddings per section type.

This is a **suggestion for the expert**, never an inventory: it writes a JSON
cluster report (per section type: cluster sizes and the example sentences
nearest each centroid, optionally an LLM-proposed name and definition). Choosing
moves, definitions and examples stays with the expert (MV-03/MV-04, ``[H]``).

Sentences and section types come from ``experiments.annotation_sample.
document_sentences``; ``unknown`` (text before any ATX heading or under an
unmapped heading) is kept as its own section type. Documents stream through
``experiments.corpus.iter_documents``. Each section type keeps a seeded
reservoir sample of at most ``max_per_type`` sentences (texts only), so memory
and embedding work are bounded by that cap, not by the corpus. Only the retained
texts are embedded, in batches of 64 through ``service.embedder.embed``; the
CLI's default ``HashEmbedder`` is development-only and the report says so.

Clustering is a stdlib k-means with k-means++ seeding on L2-normalised vectors
(cosine similarity), a fixed iteration cap and a seeded RNG, so a seed
reproduces a report. ``k`` is clipped per section type to the sample size.
Names are optional: pass ``model`` (a callable ``prompt -> reply``, e.g.
``experiments.prelabel.local_model``, which enforces the network guard). A
strict JSON reply (an object with exactly non-empty string ``name`` and
``definition``) fills ``name``/``definition`` with ``proposed_by: "LLM"``; any
other reply or a raising model leaves them null with an ``error`` string and
never aborts the report. Reports are LLM-built suggestions and are not validated
against the corpus.

Unwired by design: the CLI is the production entry point; the operator runs it
on the private corpus to prepare MV-03.

CLI: python -m experiments.move_discovery report CORPUS_DIR GENRE.json OUT.json
     [--k N] [--max-per-type M] [--max-per-doc M] [--examples E] [--seed S]
     [--model-url URL] [--model-name NAME] [--force]
     [--embedder hash | --embedder onnx --model-dir DIR [--candidate bge-m3]]

``--max-per-doc M`` caps each document's contribution per section type at M
sentences (a seeded per-document reservoir) before the per-type reservoir.
Each cluster records ``documents`` (distinct member documents) and ``groups``
(first path component of the doc_id -> member count; root-level files count
under ``"."``); ``sections[type]['groups']`` counts all sampled items. Since
schema 4 each cluster also records ``by_document`` (doc_id -> sampled-sentence
count, sorted by doc_id; sums to ``size``; at most documents x clusters integers)
for ``experiments.genre_candidates`` (CO-15). It names documents, so the report
stays private; ``spread`` ignores it.

     python -m experiments.move_discovery spread REPORT.json [--out SUMMARY.json]

``spread`` prints a text-free summary (counts, group shares and the normalised
mutual information between cluster and group per section type). It is an
automatic measurement, not evidence for any gate. Unwired by design: an operator
and expert CLI; MV-02 wires it into intake --discover when that is next touched.

``--embedder onnx`` loads ``service.candidates.OnnxEmbedder`` (CPU onnxruntime)
from a local DIR holding model.onnx and tokenizer.json (see
``scripts/export_onnx.py``); nothing is downloaded. A missing DIR or file exits
2 before any document is read.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

from experiments.annotation_sample import document_sentences, heading_map
from experiments.corpus import iter_documents
from experiments.prelabel import local_model
from service.candidates import CANDIDATES, OnnxEmbedder
from service.embedder import HashEmbedder, embed
from service.genre import load_genre, version_key
from service.normalize import l2_normalize
from service.vectors import Level

SCHEMA_VERSION = 4
POSITION_BINS = 10
PERMUTATIONS = 200
MIN_GROUP_SAMPLED = 100
DEFAULT_K = 8
DEFAULT_MAX_PER_TYPE = 2000
DEFAULT_EXAMPLES = 5
DEFAULT_SEED = 0
MAX_ITERATIONS = 100
EMBED_BATCH = 64
MEMORY_BOUND = ('O(max_per_type) sampled sentence texts and vectors per section type; '
                'with --max-per-doc M also at most M texts per section type for the current '
                'document; one document text at a time; no corpus-sized vector set')

Model = Callable[[str], str]

_NOTE = ('LLM-built discovery suggestion for MV-03 [H]: clusters are candidates, not an '
         'inventory, and no move is chosen here.')
_NAMING_RULES = ('Reply with strict JSON only: an object with exactly the keys "name" and '
                 '"definition", both non-empty strings. No Markdown fences, no commentary.')


class DiscoveryError(ValueError):
    """The discovery input or an intermediate result is unusable."""


def group_of(doc_id: str) -> str:
    """First path component of a corpus-relative doc_id; ``"."`` for a root-level file."""
    parts = doc_id.split('/')
    return parts[0] if len(parts) > 1 else '.'


def _check_max_per_doc(max_per_doc):
    if max_per_doc is not None and (type(max_per_doc) is not int or max_per_doc < 1):
        raise DiscoveryError('max_per_doc must be a positive integer or None')


def _validate(k, max_per_type, examples, seed):
    if type(k) is not int or k < 1:
        raise DiscoveryError('k must be a positive integer')
    if type(max_per_type) is not int or max_per_type < 1:
        raise DiscoveryError('max_per_type must be a positive integer')
    if type(examples) is not int or examples < 0:
        raise DiscoveryError('examples must be a non-negative integer')
    if type(seed) is not int:
        raise DiscoveryError('seed must be an integer')


def sample_section_type(documents: Iterable[tuple[str, str]], genre, *, max_per_type: int,
                        seed: int, max_per_doc: int | None = None
                        ) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Seeded reservoir sample per section type.

    Returns ``({type: [item...]}, {type: seen_count})`` where item is
    ``{doc_id, sentence_id, text, ordinal, sentence_count}``: ``ordinal`` is the 0-based
    place of the sentence among all the document's sentences and ``sentence_count`` counts every
    sentence the document yields (also unsampled ones and other section types). Retains at most ``max_per_type`` items per
    type, independent of the number of documents; documents are never held.
    With ``max_per_doc`` each document first passes through its own seeded
    reservoir of at most that many sentences per type; ``seen`` still counts
    every sentence. Retained items are sorted by ``(doc_id, sentence_id)`` so later stages do not
    depend on reservoir internals.
    """
    if type(max_per_type) is not int or max_per_type < 1:
        raise DiscoveryError('max_per_type must be a positive integer')
    _check_max_per_doc(max_per_doc)
    headings = heading_map(genre)
    rngs: dict[str, random.Random] = {}
    samples: dict[str, list[dict]] = {}
    seen: Counter = Counter()
    offered: Counter = Counter()

    def offer(section_type, item):
        offered[section_type] += 1
        retained = samples.setdefault(section_type, [])
        if len(retained) < max_per_type:
            retained.append(item)
            return
        rng = rngs.get(section_type)
        if rng is None:
            rng = rngs[section_type] = random.Random(f'{seed}:{section_type}')
        pick = rng.randrange(offered[section_type])
        if pick < max_per_type:
            retained[pick] = item

    for doc_id, markdown in documents:
        per_doc: dict[str, list[dict]] = {}
        doc_seen: Counter = Counter()
        doc_rngs: dict[str, random.Random] = {}
        rows = document_sentences(doc_id, markdown, headings)
        for row in rows:
            section_type = row['section_type']
            seen[section_type] += 1
            item = {'doc_id': doc_id, 'sentence_id': row['sentence_id'], 'text': row['text'],
                    'ordinal': row['ordinal'], 'sentence_count': len(rows)}
            if max_per_doc is None:
                offer(section_type, item)
                continue
            doc_seen[section_type] += 1
            kept = per_doc.setdefault(section_type, [])
            if len(kept) < max_per_doc:
                kept.append(item)
                continue
            rng = doc_rngs.get(section_type)
            if rng is None:
                rng = doc_rngs[section_type] = random.Random(
                    f'doc:{seed}:{section_type}:{doc_id}')
            pick = rng.randrange(doc_seen[section_type])
            if pick < max_per_doc:
                kept[pick] = item
        for section_type in sorted(per_doc):
            for item in sorted(per_doc[section_type], key=lambda i: i['sentence_id']):
                offer(section_type, item)
    for retained in samples.values():
        retained.sort(key=lambda item: (item['doc_id'], item['sentence_id']))
    return samples, dict(seen)


def _position_bin(ordinal: int, sentence_count: int) -> int:
    """Decile of a sentence's place in its document: min(9, floor(10 * ordinal / count))."""
    return min(POSITION_BINS - 1, POSITION_BINS * ordinal // sentence_count)


def _report_positions(items, members):
    """``(positions, positions_by_group)`` bin counts of one cluster for build_report."""
    positions = [0] * POSITION_BINS
    by_group: dict[str, list[int]] = {}
    for i in members:
        b = _position_bin(items[i]['ordinal'], items[i]['sentence_count'])
        positions[b] += 1
        by_group.setdefault(group_of(items[i]['doc_id']), [0] * POSITION_BINS)[b] += 1
    return positions, dict(sorted(by_group.items()))


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _mean_centroid(vectors, members):
    mean = [math.fsum(vectors[i][d] for i in members) / len(members)
            for d in range(len(vectors[members[0]]))]
    try:
        return tuple(l2_normalize(mean))
    except ValueError as exc:
        raise DiscoveryError(f'cluster centroid cannot be normalised: {exc}') from exc


def _init_centroids(vectors, k, rng):
    """k-means++ seeding with cosine distance; deterministic for ``rng``."""
    n = len(vectors)
    chosen = [rng.randrange(n)]
    distance = [max(0.0, 1.0 - _cosine(v, vectors[chosen[0]])) ** 2 for v in vectors]
    while len(chosen) < k:
        total = math.fsum(distance)
        if total <= 0.0:
            pick = rng.randrange(n)
        else:
            target = rng.random() * total
            pick, cumulative = n - 1, 0.0
            for index, weight in enumerate(distance):
                cumulative += weight
                if cumulative > target:
                    pick = index
                    break
        chosen.append(pick)
        centre = vectors[pick]
        distance = [min(distance[i], max(0.0, 1.0 - _cosine(vectors[i], centre)) ** 2)
                    for i in range(n)]
    return [vectors[index] for index in chosen]


def _assign(vectors, centroids):
    assignment = []
    for vector in vectors:
        best, best_similarity = 0, _cosine(vector, centroids[0])
        for index in range(1, len(centroids)):
            similarity = _cosine(vector, centroids[index])
            if similarity > best_similarity:
                best, best_similarity = index, similarity
        assignment.append(best)
    return assignment


def _update(vectors, assignment, centroids):
    groups: list[list[int]] = [[] for _ in centroids]
    for index, cluster in enumerate(assignment):
        groups[cluster].append(index)
    return [(_mean_centroid(vectors, members) if members else centroids[cluster])
            for cluster, members in enumerate(groups)]


def _kmeans(vectors, k, seed, section_type):
    """Cosine k-means; returns ``(assignment, centroids)``. Empty clusters keep their centre."""
    n = len(vectors)
    k = min(k, n)
    if n == 0:
        return [], []
    rng = random.Random(f'kmeans:{seed}:{section_type}')
    centroids = _init_centroids(vectors, k, rng)
    assignment = None
    for _ in range(MAX_ITERATIONS):
        updated = _assign(vectors, centroids)
        if updated == assignment:
            assignment = updated
            break
        assignment = updated
        centroids = _update(vectors, assignment, centroids)
    else:
        assignment = _assign(vectors, centroids)
    centroids = _update(vectors, assignment, centroids)
    return assignment, centroids


def _examples(items, vectors, members, centroid, limit):
    if not members or limit == 0:
        return []
    ranked = sorted(members,
                    key=lambda i: (-_cosine(vectors[i], centroid),
                                   items[i]['doc_id'], items[i]['sentence_id']))
    return [items[i]['text'] for i in ranked[:limit]]


def build_naming_prompt(section_type, examples, size):
    lines = ['A researcher is naming a cluster of sentences from one section type of a corpus.',
             f'Section type: {section_type}',
             f'Cluster size: {size}',
             'Example sentences:']
    lines.extend(f'- {example}' for example in examples)
    lines += ['',
              'Propose a short name for the rhetorical move these sentences suggest and a',
              'one-sentence definition. ' + _NAMING_RULES,
              '{"name": "...", "definition": "..."}']
    return '\n'.join(lines)


def parse_naming(reply) -> tuple[str, str]:
    """Strictly parse ``{"name": ..., "definition": ...}``; raise ValueError otherwise."""
    if not isinstance(reply, str):
        raise ValueError('reply must be a string')
    data = json.loads(reply)
    if not isinstance(data, dict):
        raise ValueError('reply must be a JSON object')
    if set(data) != {'name', 'definition'}:
        raise ValueError('reply must have exactly the keys "name" and "definition"')
    name, definition = data['name'], data['definition']
    for key, value in (('name', name), ('definition', definition)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{key} must be a non-empty string')
    return name.strip(), definition.strip()


def _name_clusters(clusters, model, section_type):
    """Fill naming fields in place. One model call per non-empty cluster."""
    for cluster in clusters:
        cluster['name'] = None
        cluster['definition'] = None
        cluster['proposed_by'] = None
        cluster['error'] = None
    if model is None:
        return
    for cluster in clusters:
        if cluster['size'] == 0:
            continue  # nothing to name; reported as a size-0 cluster
        prompt = build_naming_prompt(section_type, cluster['examples'], cluster['size'])
        try:
            name, definition = parse_naming(model(prompt))
        except Exception as exc:  # a bad or failing model must not abort the report
            cluster['error'] = f'{type(exc).__name__}: {exc}'
            continue
        cluster['name'] = name
        cluster['definition'] = definition
        cluster['proposed_by'] = 'LLM'


def build_report(corpus_dir, genre, *, embedder, k: int = DEFAULT_K,
                 max_per_type: int = DEFAULT_MAX_PER_TYPE, examples: int = DEFAULT_EXAMPLES,
                 seed: int = DEFAULT_SEED, model: Model | None = None,
                 max_per_doc: int | None = None) -> dict:
    """Build the cluster report; corpus documents are streamed and never retained.

    Raises DiscoveryError for invalid arguments and FileNotFoundError when
    ``corpus_dir`` is not a directory.
    """
    _validate(k, max_per_type, examples, seed)
    _check_max_per_doc(max_per_doc)
    root = Path(corpus_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'corpus directory not found: {root}')
    documents = ((document.path.relative_to(root).as_posix(), document.text)
                 for document in iter_documents(root))
    samples, seen = sample_section_type(documents, genre, max_per_type=max_per_type, seed=seed,
                                        max_per_doc=max_per_doc)

    clusters_by_type: dict[str, list[dict]] = {}
    sections: dict[str, dict] = {}
    for section_type in sorted(samples):
        items = samples[section_type]
        vectors = [tuple(l2_normalize(vector.values))
                   for vector in embed(embedder, [item['text'] for item in items],
                                       Level.SENTENCE, batch_size=EMBED_BATCH)]
        k_effective = min(k, len(items))
        assignment, centroids = _kmeans(vectors, k_effective, seed, section_type)
        groups: list[list[int]] = [[] for _ in range(k_effective)]
        for index, cluster in enumerate(assignment):
            groups[cluster].append(index)
        order = sorted(range(k_effective),
                       key=lambda c: (-len(groups[c]),
                                      groups[c][0] if groups[c] else len(items), c))
        clusters = []
        for cluster_id, group in enumerate(order):
            members = groups[group]
            positions, positions_by_group = _report_positions(items, members)
            clusters.append({
                'cluster_id': cluster_id,
                'size': len(members),
                'documents': len({items[i]['doc_id'] for i in members}),
                'groups': dict(Counter(group_of(items[i]['doc_id']) for i in members)),
                'by_document': dict(sorted(Counter(items[i]['doc_id']
                                                   for i in members).items())),
                'positions': positions,
                'positions_by_group': positions_by_group,
                'examples': _examples(items, vectors, members, centroids[group], examples),
                'name': None,
                'definition': None,
                'proposed_by': None,
                'error': None,
            })
        _name_clusters(clusters, model, section_type)
        clusters_by_type[section_type] = clusters
        sections[section_type] = {'seen': seen[section_type], 'sampled': len(items),
                                  'k': k_effective,
                                  'groups': dict(Counter(group_of(item['doc_id'])
                                                         for item in items))}

    development_only = isinstance(embedder, HashEmbedder)
    warnings = (['hash-stub is a development-only embedder; these clusters are not semantic']
                if development_only else [])
    model_id = getattr(model, 'model_id', None) if model is not None else None
    return {
        'schema_version': SCHEMA_VERSION,
        'note': _NOTE,
        'memory_bound': MEMORY_BOUND,
        'genre': version_key(genre),
        'embedder': {
            'model_id': embedder.model_id,
            'model_version': embedder.model_version,
            'dims': embedder.dims,
            'development_only': development_only,
        },
        'warnings': warnings,
        'k': k,
        'seed': seed,
        'examples': examples,
        'max_per_type': max_per_type,
        'max_per_doc': max_per_doc,
        'sections': sections,
        'sentences': {'seen': sum(seen.values()),
                      'sampled': sum(len(items) for items in samples.values())},
        'naming': {'model': model_id, 'proposed_by': 'LLM' if model is not None else None},
        'clusters': clusters_by_type,
    }


def write_report(report, out, force: bool = False) -> None:
    """Write the report as sorted-key JSON; refuse to overwrite unless force."""
    data = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + '\n'
    with open(out, 'w' if force else 'x', encoding='utf-8') as handle:
        handle.write(data)


_SPREAD_NOTE = ('Automatic measurement of how LLM-built clusters spread over corpus groups; '
                'not expert judgment and not evidence for any gate. No corpus text.')


def _entropy(counts) -> float:
    total = sum(counts)
    return -math.fsum((c / total) * math.log(c / total) for c in counts if c)


def _nmi_table(table: list[dict]) -> float | None:
    """NMI over a contingency table given as one ``{column: count}`` dict per row."""
    table = [row for row in table if sum(row.values())]
    total = sum(sum(row.values()) for row in table)
    if total == 0:
        return None
    column_totals: Counter = Counter()
    for row in table:
        column_totals.update(row)
    h_row = _entropy([sum(row.values()) for row in table])
    h_column = _entropy([n for n in column_totals.values() if n])
    if h_row <= 0.0 or h_column <= 0.0:
        return None
    mutual = math.fsum(
        (n / total) * math.log(n * total / (sum(row.values()) * column_totals[name]))
        for row in table for name, n in row.items() if n)
    return max(0.0, min(1.0, 2.0 * mutual / (h_row + h_column)))


def _spread_permutation(rows: list[list[int]], seed_key: str) -> dict:
    """Seeded shuffle of the bin labels among the items of a cluster x bin count table.

    Uses counts only: the label multisets are rebuilt from the table. O(PERMUTATIONS x items).
    """
    clusters = [c for c, row in enumerate(rows) for _ in range(sum(row))]
    bins = [b for b in range(POSITION_BINS) for _ in range(sum(row[b] for row in rows))]
    rng = random.Random(seed_key)
    values = []
    for _ in range(PERMUTATIONS):
        rng.shuffle(bins)
        table = [Counter() for _ in rows]
        for c, b in zip(clusters, bins):
            table[c][b] += 1
        values.append(_nmi_table(table) or 0.0)
    values.sort()
    return {'n': PERMUTATIONS, 'mean': math.fsum(values) / len(values),
            'p95': values[math.ceil(0.95 * len(values)) - 1]}


def _spread_position_test(rows, seed, seed_key):
    nmi = _nmi_table([dict(enumerate(row)) for row in rows])
    permutation = _spread_permutation(rows, seed_key)
    permutation['seed'] = seed
    permutation['exceeds_p95'] = nmi is not None and nmi > permutation['p95']
    return nmi, permutation


def _spread_position(section_type, clusters, seed) -> dict:
    """Text-free cluster x position-bin figures for one section type of spread_summary."""
    rows = [[int(n) for n in c['positions']] for c in clusters]
    nmi, permutation = _spread_position_test(rows, seed, f'position:{seed}:{section_type}')
    per_cluster = []
    for c, row in zip(clusters, rows):
        size = sum(row)
        per_cluster.append({'cluster_id': c['cluster_id'], 'position_bins': row,
                            'position_entropy': (_entropy(row) / math.log(POSITION_BINS)
                                                 if size else None)})
    names = sorted({g for c in clusters for g in c['positions_by_group']})
    per_group = {}
    for name in names:
        group_rows = [[int(n) for n in c['positions_by_group'].get(name, [0] * POSITION_BINS)]
                      for c in clusters]
        sampled = sum(map(sum, group_rows))
        if sampled < MIN_GROUP_SAMPLED:
            per_group[name] = {'sampled': sampled, 'too_few': True}
            continue
        g_nmi, g_perm = _spread_position_test(group_rows, seed,
                                              f'position:{seed}:{section_type}:{name}')
        per_group[name] = {'sampled': sampled, 'too_few': False, 'nmi_cluster_position': g_nmi,
                           'permutation_mean': g_perm['mean'], 'permutation_p95': g_perm['p95'],
                           'exceeds_p95': g_perm['exceeds_p95']}
    return {'bins': POSITION_BINS, 'nmi_cluster_position': nmi, 'permutation': permutation,
            'clusters': per_cluster, 'per_group': per_group}


def normalised_mutual_information(clusters: list[dict]) -> float | None:
    """NMI (arithmetic-mean normalisation) between cluster and group.

    0 = clusters independent of group, 1 = clusters are the groups. None when
    there are no members, only one non-empty cluster or only one group (an
    entropy of zero leaves NMI undefined).
    """
    return _nmi_table([c['groups'] for c in clusters if c['size']])


def spread_summary(report: dict) -> dict:
    """Text-free spread summary of a current-schema report; raises DiscoveryError otherwise."""
    if not isinstance(report, dict) or report.get('schema_version') != SCHEMA_VERSION:
        version = report.get('schema_version') if isinstance(report, dict) else None
        raise DiscoveryError(f'spread needs a schema_version {SCHEMA_VERSION} report, '
                             f'got {version!r}; rerun report')
    embedder = report.get('embedder') or {}
    sections = {}
    for section_type, info in sorted(report['sections'].items()):
        base = {name: int(n) for name, n in info['groups'].items()}
        base_total = sum(base.values())
        clusters = []
        for cluster in report['clusters'].get(section_type, []):
            groups = {name: int(n) for name, n in cluster['groups'].items()}
            top = min(groups, key=lambda name: (-groups[name], name)) if groups else None
            clusters.append({
                'cluster_id': cluster['cluster_id'],
                'size': cluster['size'],
                'documents': cluster['documents'],
                'groups': dict(sorted(groups.items())),
                'top_group': top,
                'top_share': groups[top] / cluster['size'] if top else None,
                'top_group_base_share': base[top] / base_total if top and base_total else None,
            })
        sections[section_type] = {
            'sampled': info['sampled'],
            'groups': dict(sorted(base.items())),
            'nmi': normalised_mutual_information(report['clusters'].get(section_type, [])),
            'single_document_clusters': sum(1 for c in clusters if c['documents'] == 1),
            'clusters': clusters,
            'position': _spread_position(section_type,
                                         report['clusters'].get(section_type, []),
                                         int(report.get('seed', DEFAULT_SEED))),
        }
    return {
        'schema_version': 2,
        'kind': 'move_discovery_spread',
        'note': _SPREAD_NOTE,
        'report_schema_version': report['schema_version'],
        'embedder': {'model_id': embedder.get('model_id'),
                     'development_only': embedder.get('development_only')},
        'sections': sections,
    }


def _spread_main(args) -> int:
    try:
        with open(args.report, encoding='utf-8') as handle:
            report = json.load(handle)
        summary = spread_summary(report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        message = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f'error: {message}', file=sys.stderr)
        return 2
    data = json.dumps(summary, indent=2, sort_keys=True) + '\n'
    if args.out:
        try:
            with open(args.out, 'w' if args.force else 'x', encoding='utf-8') as handle:
                handle.write(data)
        except FileExistsError:
            print(f'error: {args.out} exists; use --force to overwrite', file=sys.stderr)
            return 1
    sys.stdout.write(data)
    return 0


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f'not an integer: {value!r}') from None
    if number < 1:
        raise argparse.ArgumentTypeError('must be an integer >= 1')
    return number


CANDIDATE_NAMES = {c.model_id.split('/')[-1]: c for c in CANDIDATES}
ONNX_FILES = ('model.onnx', 'tokenizer.json')


def make_embedder(name: str, model_dir: str | None = None, candidate: str = 'bge-m3'):
    """Build the CLI's embedder; raises DiscoveryError for a missing model_dir or file."""
    if name == 'hash':
        return HashEmbedder()
    if name != 'onnx':
        raise DiscoveryError(f'unknown embedder: {name}')
    if not model_dir:
        raise DiscoveryError('--embedder onnx needs --model-dir')
    if not Path(model_dir).is_dir():
        raise DiscoveryError(f'model directory not found: {model_dir}')
    for file_name in ONNX_FILES:
        if not (Path(model_dir) / file_name).is_file():
            raise DiscoveryError(f'missing {file_name} in model directory {model_dir}')
    if candidate not in CANDIDATE_NAMES:
        raise DiscoveryError(f'unknown candidate: {candidate}')
    return OnnxEmbedder(CANDIDATE_NAMES[candidate], model_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m experiments.move_discovery')
    sub = parser.add_subparsers(dest='cmd', required=True)
    command = sub.add_parser('report', help='write a cluster report over a Markdown corpus')
    command.add_argument('corpus')
    command.add_argument('genre')
    command.add_argument('out')
    command.add_argument('--k', type=int, default=DEFAULT_K,
                         help=f'clusters per section type (default {DEFAULT_K}; clipped to sample)')
    command.add_argument('--max-per-type', type=int, default=DEFAULT_MAX_PER_TYPE,
                         help=f'sentences sampled per section type (default {DEFAULT_MAX_PER_TYPE})')
    command.add_argument('--max-per-doc', type=_positive_int, default=None,
                         help='at most M sentences per document per section type (default off)')
    command.add_argument('--examples', type=int, default=DEFAULT_EXAMPLES,
                         help=f'example sentences per cluster (default {DEFAULT_EXAMPLES})')
    command.add_argument('--seed', type=int, default=DEFAULT_SEED,
                         help=f'sampling and k-means seed (default {DEFAULT_SEED})')
    command.add_argument('--model-url', default=None,
                         help='loopback OpenAI-compatible endpoint for cluster naming')
    command.add_argument('--model-name', default=None,
                         help='model name sent to --model-url (default "local")')
    command.add_argument('--embedder', choices=('hash', 'onnx'), default='hash',
                         help='hash is a development-only stub, not a semantic model; '
                              'onnx runs a local model from --model-dir')
    command.add_argument('--model-dir', default=None,
                         help='directory with model.onnx and tokenizer.json (--embedder onnx)')
    command.add_argument('--candidate', choices=sorted(CANDIDATE_NAMES), default='bge-m3',
                         help='candidate model record for --embedder onnx (default bge-m3)')
    command.add_argument('--force', action='store_true', help='overwrite an existing OUT')
    spread = sub.add_parser('spread', help='text-free cluster/group spread summary of a report')
    spread.add_argument('report')
    spread.add_argument('--out', default=None, help='also write the summary JSON here')
    spread.add_argument('--force', action='store_true', help='overwrite an existing --out')
    args = parser.parse_args(argv)
    if args.cmd == 'spread':
        return _spread_main(args)
    if args.model_name and not args.model_url:
        parser.error('--model-name needs --model-url')
    if args.embedder != 'onnx' and args.model_dir:
        parser.error('--model-dir needs --embedder onnx')
    try:
        embedder = make_embedder(args.embedder, args.model_dir, args.candidate)
    except DiscoveryError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    if not Path(args.corpus).is_dir():
        print(f'error: corpus directory not found: {args.corpus}', file=sys.stderr)
        return 2
    if Path(args.out).exists() and not args.force:
        print(f'error: {args.out} exists; use --force to overwrite', file=sys.stderr)
        return 1
    try:
        genre = load_genre(args.genre)
        model = (local_model(args.model_url, model=args.model_name or 'local')
                 if args.model_url else None)
        report = build_report(args.corpus, genre, embedder=embedder, k=args.k,
                              max_per_type=args.max_per_type, examples=args.examples,
                              seed=args.seed, model=model, max_per_doc=args.max_per_doc)
        write_report(report, args.out, force=args.force)
    except PermissionError as exc:  # network guard: fail closed before writing anything
        print(f'error: {exc}', file=sys.stderr)
        return 2
    except FileExistsError:
        print(f'error: {args.out} exists; use --force to overwrite', file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    except OSError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    sections = len(report['sections'])
    print(f"wrote {args.out}: {sections} section types, "
          f"{report['sentences']['sampled']} of {report['sentences']['seen']} sentences sampled")
    return 0


if __name__ == '__main__':
    sys.exit(main())
